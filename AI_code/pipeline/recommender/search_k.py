"""
클러스터 수 K 탐색 (SigLIP 2 임베딩, K = 4~100)

K마다
    1. 클러스터링: 11/1 이전에 올라온 피드 임베딩으로 K-means (faiss, 코사인) → 임베딩 있는 전체 피드 할당
    2. AI 모델 학습: train_october.py와 같은 방식 (학습 스냅샷 7/1~10/1, 검증 10/15로 반복 수 결정 → 합쳐 다시 학습)
       = 10월 데이터까지 학습
    3. 평가 (K와 무관한 피드 단위): 11/1 시점으로 유저별 피드 100개를 채택 방식대로 (비율 상위 min(50, K)개 클러스터,
       클러스터 안 최신순, 본 피드·연락한 상대·다른 언어 제외, 작성자당 2개) 만들고
       11/1~11/7에 그 유저가 먼저 연락한 상대가 상위 20/40/60/80/100개 안에 몇 명 들었나
       대상 = 그 기간 피드를 보고 10분 안에 첫 연락을 보낸 유저
       클러스터 적중률은 K가 작을수록 당연히 높아져 K끼리 비교에 못 씀
기준선: 앱 최신순, 지금 채택 모델(K=1000, mix_k1000_v2_oct)을 같은 시점·유저로

데이터: raw_cache_live.pkl (DB에서 새로 받은 원본, 11/7 이후까지 포함)
결과: output/recommender/k_search/result_k{K}.json, 모델은 k_search/k{K}/ (중심점, model.txt)
      summary.json (K별 평균·기준선 대비 95% 구간), runs.jsonl (실행마다 중간 수치 기록) → 분석 뷰어 /lab/k-search
실행: python pipeline/recommender/search_k.py --ks 4,5,6,8,10 --workers 6
      (데이터를 한 번 읽고 K마다 프로세스를 나눠 병렬로 학습·평가)
      기준선은 따로: --baselines --ks ""  (부모에서 LightGBM을 돌린 뒤 fork하면 OpenMP가 멈출 수 있어서)
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import argparse
import bisect
import dataclasses
import json
import multiprocessing as mp
import time
from collections import defaultdict
from datetime import datetime, timedelta

import numpy as np

from pipeline.recommender.data import OUT_DIR, load_dataset, load_raw, log
from pipeline.recommender.live_compare import LIVE_CACHE

AS_OF = datetime(2026, 11, 1)
PERIODS = {"week": datetime(2026, 11, 8), "nov": datetime(2026, 12, 1), "daily": datetime(2026, 12, 1)}
# 평가: week = 11/1 목록 → 11/1~11/7, nov = 11/1 목록 → 11월 전체,
#       daily = 11월 하루하루가 테스트 케이스 (그날 0시 데이터로 목록 → 그날 연락, 30개 케이스, 날짜 단위로 평균·구간)
from pipeline.recommender.daily_eval import DAYS as DAILY_DAYS, day_key, day_messages   # 한국시간 08:00 ~ 다음날 08:00, 30일
DAY_USERS = 300   # 날짜마다 연락 평가 유저 상한 (무작위)
UNTIL = PERIODS["week"]               # --period로 바꿈 (fork 전에 정해서 워커도 같은 값)
DEPTHS = [20, 40, 60, 80, 100]
LIST_N = max(DEPTHS)                  # 유저별 목록 길이 (상위 20~100개를 20개 단위로 채점)
CLUSTERS = 50
MEMBER_CAP = 5000
RESULT_DIR = os.path.join(OUT_DIR, "k_search")   # 클러스터 중심점·모델 (평가 기간과 무관)
EVAL_DIR = RESULT_DIR                             # 평가 결과 (week는 그대로, nov는 k_search/nov/)
_shared = {}


def kmeans_labels(ds, k, seed=42):
    """11/1 이전 피드로 학습한 중심점에 전체 임베딩 피드 할당 → ({feedId: 클러스터}, 중심점)"""
    import faiss
    faiss.omp_set_num_threads(_shared.get("threads", 4))
    fit_rows = np.array([i for i, f in enumerate(ds.feed_ids.tolist())
                         if ds.created_of.get(f) is not None and ds.created_of[f] < AS_OF])
    x = np.ascontiguousarray(ds.embeddings[fit_rows])
    km = faiss.Kmeans(x.shape[1], k, niter=25, seed=seed, spherical=True, verbose=False, max_points_per_centroid=2000)
    km.train(x)
    _, assign = km.index.search(np.ascontiguousarray(ds.embeddings), 1)
    return {int(f): int(c) for f, c in zip(ds.feed_ids.tolist(), assign[:, 0].tolist())}, km.centroids


def test_users(ds, raw):
    from experiments.analysis.contact_insights import first_contacts
    sent = defaultdict(set)
    for (u, t), ts in first_contacts(raw).items():
        if AS_OF <= ts < UNTIL:
            sent[u].add(t)
    users = sorted({u for u, _, ts, _ in ds.events if AS_OF <= ts < UNTIL})
    return users, sent


def daily_cases(ds, raw):
    """[(날짜 시작(UTC), 평가 유저, {유저: 그날 연락한 상대 전부})]
    날짜 = 한국시간 08:00 ~ 다음날 08:00. 유저 = 그날 연락을 보냈고 그날 피드 활동(조회·반응)이 있는 유저, 하루 최대 DAY_USERS명 무작위"""
    msgs = day_messages()
    cases = []
    for day in DAILY_DAYS:
        end = day + timedelta(days=1)
        sent = msgs.get(day_key(day), {})
        active = set()
        for u in sent:
            lst = ds.actions.get(u)
            if lst and u in ds.language_of and bisect.bisect_left(lst, end, key=lambda r: r[0]) > bisect.bisect_left(lst, day, key=lambda r: r[0]):
                active.add(u)
        users = sorted(active)
        if len(users) > DAY_USERS:
            users = sorted(np.random.default_rng(42).choice(users, DAY_USERS, replace=False).tolist())
        cases.append((day, users, defaultdict(set, sent)))
    return cases


def latest_lister(ds, as_of):
    """앱 최신순: as_of 직전 추천 가능 피드(같은 언어, 본인 제외)를 최신 순으로 LIST_N개"""
    latest = defaultdict(list)
    for f, lang in ds.eligible_lang.items():
        t = ds.created_of.get(f)
        if t is not None and t < as_of:
            latest[lang].append((t, f))
    latest = {lang: [f for _, f in sorted(v, reverse=True)] for lang, v in latest.items()}

    def make(u):
        out = []
        for f in latest.get(ds.language_of.get(u), []):
            if ds.owner_of.get(f) != u:
                out.append(f)
                if len(out) >= LIST_N:
                    break
        return out
    return make


def score_lists(ds, users, sent, make_list):
    rows = {d: [] for d in DEPTHS}
    for u in users:
        feeds = make_list(u)
        for d in DEPTHS:
            rows[d].append(len({ds.owner_of[f] for f in feeds[:d]} & sent[u]))
    return rows


def recommender_for(ds, k, model_dir_name, as_of=None):
    from pipeline.recommender.recommend import ADOPTED_MATCH_WEIGHTS, AdoptedRecommender, ClusterMixRecommender
    as_of = as_of or AS_OF

    class Rec(AdoptedRecommender):
        def __init__(self):
            ClusterMixRecommender.__init__(self, k, as_of=as_of, ds=ds, model_file="model.txt",
                                           match_weights=ADOPTED_MATCH_WEIGHTS, model_dir_name=model_dir_name)
            members = defaultdict(list)
            for fid, cid in ds.cluster_of.items():
                created = ds.created_of.get(fid)
                if fid in ds.eligible_lang and created is not None and created < as_of:
                    members[cid].append(fid)
            # 클러스터당 최신 MEMBER_CAP개만 후보로 (한 클러스터가 받는 칸은 최대 500개라 결과는 같고, 작은 K에서 평가가 빨라짐)
            self.members = {c: sorted(v, key=lambda f: ds.created_of[f], reverse=True)[:MEMBER_CAP] for c, v in members.items()}

    return Rec()


def run_k(k):
    """한 K: 클러스터링 → 학습 → 평가 (부모 프로세스가 읽어 둔 데이터를 fork로 공유)"""
    seed = _shared.get("seed", 42)
    tag = f"k{k}" if seed == 42 else f"k{k}_s{seed}"
    import lightgbm as lgb
    from pipeline.recommender import train as train_mod
    from pipeline.recommender.features import build_cluster_table
    from pipeline.recommender.train_october import train_model
    train_mod.PARAMS["num_threads"] = _shared["threads"]
    ds0, users, sent = _shared["ds"], _shared["users"], _shared["sent"]
    start = time.time()
    out_dir = os.path.join(RESULT_DIR, tag)
    if _shared.get("eval_only"):
        # 저장된 중심점으로 다시 할당하고 저장된 모델로 평가만 (학습은 10월까지라 평가 기간과 무관)
        import lightgbm as lgb
        labels = assign_saved(ds0, os.path.join(out_dir, "centroids.npy"))
        iters = lgb.Booster(model_file=os.path.join(out_dir, "model.txt")).current_iteration()
        ds = dataclasses.replace(ds0, cluster_of=labels)
    else:
        labels, centroids = kmeans_labels(ds0, k, seed)
        ds = dataclasses.replace(ds0, cluster_of=labels)
        table = build_cluster_table(ds)
        model, iters = train_model(ds, table, [], "contact")
        os.makedirs(out_dir, exist_ok=True)
        model.save_model(os.path.join(out_dir, "model.txt"))
        np.save(os.path.join(out_dir, "centroids.npy"), centroids)
    top = min(CLUSTERS, k)
    daily = None
    if _shared.get("cases"):
        daily = {}
        for day, d_users, d_sent in _shared["cases"]:
            rec = recommender_for(ds, k, f"k_search/{tag}", as_of=day)
            daily[day_key(day)] = score_lists(ds, d_users, d_sent, lambda u: [f["feedId"] for f in rec.recommend(u, LIST_N, top)["feeds"]])
        rows = {d: [v for r in daily.values() for v in r[d]] for d in DEPTHS}   # 유저·날짜 케이스를 모두 이어 붙인 값 (참고)
    else:
        rec = recommender_for(ds, k, f"k_search/{tag}")
        rows = score_lists(ds, users, sent, lambda u: [f["feedId"] for f in rec.recommend(u, LIST_N, top)["feeds"]])
    sizes = np.bincount(np.array(list(labels.values())), minlength=k)
    out = {"k": k, "seed": seed, "iterations": iters, "clustersUsed": top, "seconds": round(time.time() - start),
           "clusterSize": {"min": int(sizes.min()), "median": int(np.median(sizes)), "max": int(sizes.max())},
           "rows": {str(d): v for d, v in rows.items()}, "settings": settings(),
           **({"daily": {day: {str(d): v for d, v in r.items()} for day, r in daily.items()}} if daily else {}), "finishedAt": datetime.now().isoformat(timespec="seconds")}
    with open(os.path.join(EVAL_DIR, f"result_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f)
    record({"event": "k_done", "k": k, "seed": seed, "seconds": out["seconds"], "iterations": iters, "clusterSize": out["clusterSize"],
            **{f"owners@{d}": round(float(np.mean(v)), 4) for d, v in rows.items()}})
    log(f"K={k} seed={seed} 완료 ({out['seconds']}초, 반복 {iters}) " + "  ".join(f"@{d} {np.mean(v):.3f}" for d, v in rows.items()))
    return k


def assign_saved(ds, path):
    """저장된 중심점(코사인)으로 임베딩 피드 할당"""
    c = np.load(path).astype(np.float32)
    c /= np.linalg.norm(c, axis=1, keepdims=True) + 1e-9
    out = {}
    for i in range(0, len(ds.feed_ids), 50000):
        part = np.argmax(ds.embeddings[i:i + 50000] @ c.T, axis=1)
        out.update(zip(ds.feed_ids[i:i + 50000].tolist(), part.tolist()))
    return {int(f): int(x) for f, x in out.items()}


def settings():
    return {"period": _shared.get("period", "week"), "asOf": AS_OF.isoformat(), "until": UNTIL.isoformat(), "clusters": CLUSTERS, "memberCap": MEMBER_CAP, "listN": LIST_N, "depths": DEPTHS,
            "kmeans": "faiss spherical, niter 25, seed 42, 11/1 이전 피드로 학습", "threads": _shared.get("threads"),
            "train": "스냅샷 7/1~10/1 보름 간격, 검증 10/15 (train_october.py와 같음)", "data": os.path.basename(LIVE_CACHE)}


def record(row):
    """실험 중간 수치 기록 (runs.jsonl에 한 줄씩 추가, 실험 페이지에 그대로 표시)"""
    os.makedirs(EVAL_DIR, exist_ok=True)
    with open(os.path.join(EVAL_DIR, "runs.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": datetime.now().isoformat(timespec="seconds"), **row}, ensure_ascii=False) + "\n")


def _ci(diff, idx):
    bs = diff[idx].mean(axis=1)
    return [round(float(diff.mean()), 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]


def summarize():
    """K별 결과 + 기준선 → summary.json (평균, 최신순·K=1000·최고 K 대비 차이와 95% 부트스트랩 구간)"""
    import glob
    with open(os.path.join(EVAL_DIR, "baselines.json"), encoding="utf-8") as f:
        base = {m: {d: np.array(v, dtype=float) for d, v in r.items()} for m, r in json.load(f).items()}
    by_k = defaultdict(list)
    for path in glob.glob(os.path.join(EVAL_DIR, "result_k*.json")):
        with open(path, encoding="utf-8") as f:
            r = json.load(f)
        by_k[r["k"]].append(r)
    depths = [str(d) for d in DEPTHS]
    if not by_k:
        log("요약 생략: 아직 K 결과 없음")
        return {"best": {}}
    n = len(base["latest"][depths[0]])
    idx = np.random.default_rng(42).integers(0, n, size=(2000, n))
    # seed가 여러 개면 유저별로 평균 (K-means 초깃값에 따른 흔들림을 줄임)
    arr = {k: {d: np.mean([np.array(r["rows"][d], dtype=float) for r in rs], axis=0) for d in depths} for k, rs in by_k.items()}
    runs = {k: min(rs, key=lambda r: r.get("seed", 42)) | {"seeds": sorted(r.get("seed", 42) for r in rs),
            "perSeed": {str(r.get("seed", 42)): {d: round(float(np.mean(r["rows"][d])), 4) for d in depths} for r in rs}}
            for k, rs in by_k.items()}
    best = {d: max(arr, key=lambda k: arr[k][d].mean()) for d in depths}
    best_all = max(arr, key=lambda k: np.mean([arr[k][d].mean() / arr[best[d]][d].mean() for d in depths]))   # 20~100 전체: 깊이별 최고 대비 비율의 평균
    rows = []
    for k in sorted(runs):
        r = runs[k]
        row = {"k": k, "seeds": r["seeds"], "perSeed": r["perSeed"], "iterations": r["iterations"], "seconds": r["seconds"], "clustersUsed": r["clustersUsed"],
               "clusterSize": r["clusterSize"], "finishedAt": r.get("finishedAt")}
        for d in depths:
            a = arr[k][d]
            row[f"owners@{d}"] = round(float(a.mean()), 4)
            row[f"users@{d}"] = round(float(np.mean([(np.array(x["rows"][d]) > 0).mean() for x in by_k[k]])), 4)  # seed별 비율의 평균
            row[f"vsLatest@{d}"] = _ci(a - base["latest"][d], idx)
            row[f"vsK1000@{d}"] = _ci(a - base["k1000_adopted"][d], idx)
            row[f"vsBest@{d}"] = _ci(a - arr[best[d]][d], idx)
            row[f"vsBestAll@{d}"] = _ci(a - arr[best_all][d], idx)
        rows.append(row)
    baselines_out = {m: {f"owners@{d}": round(float(v[d].mean()), 4) for d in depths} | {f"users@{d}": round(float((v[d] > 0).mean()), 4) for d in depths}
                     for m, v in base.items()}
    out = {"settings": settings(), "users": n, "best": best, "bestAll": best_all, "baselines": baselines_out, "ks": rows,
           "updatedAt": datetime.now().isoformat(timespec="seconds")}
    with open(os.path.join(EVAL_DIR, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    log(f"요약: 최고 K " + ", ".join(f"@{d} K={best[d]}" for d in depths))
    return out


def _run_pair(pair):
    _shared["seed"] = pair[1]
    return run_k(pair[0])


def baselines_daily(ds, raw, cases):
    """날짜별 앱 최신순, 지금 채택 모델 (K=1000)"""
    ds1000 = load_dataset(1000, raw=raw)
    out = {"latest": {}, "k1000_adopted": {}}
    for day, users, sent in cases:
        key = day_key(day)
        out["latest"][key] = score_lists(ds, users, sent, latest_lister(ds, day))
        rec = recommender_for(ds1000, 1000, "mix_k1000_v2_oct", as_of=day)
        out["k1000_adopted"][key] = score_lists(ds1000, users, sent, lambda u: [f["feedId"] for f in rec.recommend(u, LIST_N, CLUSTERS)["feeds"]])
        log(f"  기준선 {key}: 유저 {len(users)}명")
    with open(os.path.join(EVAL_DIR, "baselines.json"), "w", encoding="utf-8") as f:
        json.dump({m: {day: {str(d): v for d, v in r.items()} for day, r in days.items()} for m, days in out.items()}, f)
    means = {m: {d: float(np.mean([np.mean(r[d]) for r in days.values() if r[d]])) for d in DEPTHS} for m, days in out.items()}
    record({"event": "baselines", **{f"{m}@{d}": round(v, 4) for m, r in means.items() for d, v in r.items()}})
    for m, r in means.items():
        log(f"{m}: " + "  ".join(f"@{d} {v:.3f}" for d, v in r.items()) + " (날짜 평균)")


def summarize_daily():
    """날짜 = 케이스 30개: 날짜별 유저 평균 → 날짜 평균, 차이 구간은 날짜 단위 부트스트랩 (같은 날짜끼리 짝)"""
    import glob
    with open(os.path.join(EVAL_DIR, "baselines.json"), encoding="utf-8") as f:
        base = json.load(f)
    by_k = defaultdict(list)
    for path in glob.glob(os.path.join(EVAL_DIR, "result_k*.json")):
        with open(path, encoding="utf-8") as f:
            r = json.load(f)
        by_k[r["k"]].append(r)
    depths = [str(d) for d in DEPTHS]
    days = [d for d in sorted(base["latest"]) if base["latest"][d][depths[0]]]   # 평가 유저가 있는 날만

    def day_means(daily):
        return {d: np.array([np.mean(daily[day][d]) for day in days]) for d in depths}

    arr = {k: {d: np.mean([day_means(r["daily"])[d] for r in rs], axis=0) for d in depths} for k, rs in by_k.items() if all("daily" in r for r in rs)}
    barr = {m: day_means(v) for m, v in base.items()}
    if not arr:
        log("요약 생략: 아직 K 결과 없음")
        return {"best": {}}
    idx = np.random.default_rng(42).integers(0, len(days), size=(2000, len(days)))
    best = {d: max(arr, key=lambda k: arr[k][d].mean()) for d in depths}
    best_all = max(arr, key=lambda k: np.mean([arr[k][d].mean() / arr[best[d]][d].mean() for d in depths]))   # 20~100 전체: 깊이별 최고 대비 비율의 평균
    rows = []
    for k in sorted(arr):
        rs = by_k[k]
        r = min(rs, key=lambda x: x.get("seed", 42))
        row = {"k": k, "seeds": sorted(x.get("seed", 42) for x in rs), "iterations": r["iterations"], "seconds": r["seconds"],
               "clustersUsed": r["clustersUsed"], "clusterSize": r["clusterSize"], "finishedAt": r.get("finishedAt"),
               "perSeed": {str(x.get("seed", 42)): {d: round(float(day_means(x["daily"])[d].mean()), 4) for d in depths} for x in rs},
               "daily": {d: [round(float(v), 4) for v in arr[k][d]] for d in depths}}
        for d in depths:
            a = arr[k][d]
            row[f"owners@{d}"] = round(float(a.mean()), 4)
            row[f"users@{d}"] = round(float(np.mean([np.mean([np.mean(np.array(x["daily"][day][d]) > 0) for day in days]) for x in rs])), 4)
            row[f"vsLatest@{d}"] = _ci(a - barr["latest"][d], idx)
            row[f"vsK1000@{d}"] = _ci(a - barr["k1000_adopted"][d], idx)
            row[f"vsBest@{d}"] = _ci(a - arr[best[d]][d], idx)
            row[f"vsBestAll@{d}"] = _ci(a - arr[best_all][d], idx)
        rows.append(row)
    baselines_out = {m: {f"owners@{d}": round(float(v[d].mean()), 4) for d in depths}
                     | {f"users@{d}": round(float(np.mean([np.mean(np.array(base[m][day][d]) > 0) for day in days])), 4) for d in depths}
                     | {"daily": {d: [round(float(x), 4) for x in v[d]] for d in depths}} for m, v in barr.items()}
    cases = sum(len(base["latest"][day][depths[0]]) for day in days)
    out = {"settings": settings(), "users": cases, "days": days, "dailyMode": True, "best": best, "bestAll": best_all,
           "baselines": baselines_out, "ks": rows,
           "updatedAt": datetime.now().isoformat(timespec="seconds")}
    with open(os.path.join(EVAL_DIR, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    log(f"요약(날짜 {len(days)}개, 유저·날짜 케이스 {cases:,}): 최고 K " + ", ".join(f"@{d} K={best[d]}" for d in depths) + f", 20~100 종합 K={best_all}")
    return out


def baselines(ds, raw, users, sent):
    """앱 최신순, 지금 채택 모델 (K=1000)"""
    path = os.path.join(EVAL_DIR, "baselines.json")
    latest = defaultdict(list)
    for f, lang in ds.eligible_lang.items():
        t = ds.created_of.get(f)
        if t is not None and t < AS_OF:
            latest[lang].append((t, f))
    latest = {lang: [f for _, f in sorted(v, reverse=True)] for lang, v in latest.items()}

    def latest_list(u):
        out = []
        for f in latest.get(ds.language_of.get(u), []):
            if ds.owner_of.get(f) != u:
                out.append(f)
                if len(out) >= LIST_N:
                    break
        return out

    out = {"latest": score_lists(ds, users, sent, latest_list)}
    ds1000 = load_dataset(1000, raw=raw)
    rec = recommender_for(ds1000, 1000, "mix_k1000_v2_oct")
    out["k1000_adopted"] = score_lists(ds1000, users, sent, lambda u: [f["feedId"] for f in rec.recommend(u, LIST_N, CLUSTERS)["feeds"]])
    with open(path, "w", encoding="utf-8") as f:
        json.dump({m: {str(d): v for d, v in r.items()} for m, r in out.items()}, f)
    record({"event": "baselines", **{f"{m}@{d}": round(float(np.mean(v)), 4) for m, r in out.items() for d, v in r.items()}})
    for m, r in out.items():
        log(f"{m}: " + "  ".join(f"@{d} {np.mean(v):.3f}" for d, v in r.items()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ks", default="4,5,6,8,10,12,15,20,25,30,40,50,60,70,80,90,100")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--threads", type=int, default=4, help="워커당 LightGBM 스레드")
    parser.add_argument("--baselines", action="store_true")
    parser.add_argument("--seeds", default="42", help="K-means 초깃값 목록 (여러 개면 K마다 반복, 요약은 seed 평균)")
    parser.add_argument("--summarize", action="store_true", help="학습 없이 저장된 결과로 summary.json만 다시 만듦")
    parser.add_argument("--period", choices=list(PERIODS), default="week", help="평가: week = 11/1~11/7, nov = 11월 전체, daily = 11월 날짜별 30케이스")
    parser.add_argument("--eval-only", action="store_true", help="저장된 중심점·모델로 평가만 (--ks 없으면 저장된 K·seed 전부)")
    args = parser.parse_args()
    global UNTIL, EVAL_DIR
    UNTIL = PERIODS[args.period]
    EVAL_DIR = RESULT_DIR if args.period == "week" else os.path.join(RESULT_DIR, args.period)
    os.makedirs(EVAL_DIR, exist_ok=True)
    daily = args.period == "daily"
    _shared["period"] = args.period
    if args.summarize:
        summarize_daily() if daily else summarize()
        return
    raw = load_raw(cache=LIVE_CACHE)
    ds = load_dataset(1000, raw=raw)
    if daily:
        cases = daily_cases(ds, raw)
        users, sent = sorted({u for _, us, _ in cases for u in us}), None
        _shared["cases"] = cases
        log(f"평가: 날짜 {len(cases)}개, 유저·날짜 케이스 {sum(len(us) for _, us, _ in cases):,} (하루 {min(len(us) for _, us, _ in cases)}~{max(len(us) for _, us, _ in cases)}명)")
    else:
        users, sent = test_users(ds, raw)
        log(f"평가 유저 {len(users):,}명 ({AS_OF:%m-%d} ~ {UNTIL:%m-%d} 전)")
    ks = [int(k) for k in args.ks.split(",") if k]
    _shared["threads"] = args.threads
    seeds = [int(x) for x in args.seeds.split(",") if x]
    pairs = [(k, sd) for sd in seeds for k in ks]
    if args.eval_only and args.ks == parser.get_default("ks"):
        import glob
        import re
        pairs = sorted((int(m.group(1)), int(m.group(2) or 42)) for d in glob.glob(os.path.join(RESULT_DIR, "k*"))
                       if (m := re.fullmatch(r"k(\d+)(?:_s(\d+))?", os.path.basename(d))) and os.path.exists(os.path.join(d, "model.txt")))
        ks = sorted({k for k, _ in pairs})
    _shared["eval_only"] = args.eval_only
    record({"event": "start", "ks": ks, "seeds": sorted({sd for _, sd in pairs}), "pairs": len(pairs), "evalOnly": args.eval_only, "period": args.period, "workers": args.workers, "users": len(users), "baselines": args.baselines, **settings()})
    if args.baselines:
        baselines_daily(ds, raw, _shared["cases"]) if daily else baselines(ds, raw, users, sent)
    _shared.update(ds=ds, users=users, sent=sent)
    if ks:
        with mp.get_context("fork").Pool(args.workers, maxtasksperchild=1) as pool:
            for _ in pool.imap_unordered(_run_pair, pairs):
                pass
    out = summarize_daily() if daily else summarize()
    record({"event": "summary", "best": out["best"]})


if __name__ == "__main__":
    main()

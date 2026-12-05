"""
반응성 추천 모델: 연락 데이터를 입력과 정답에서 빼고, 피드 반응(조회·좋아요·댓글·스크랩)으로 학습·평가 (K=80)

버전 (둘 다 학습해서 더 좋은 쪽 채택)
    A  no_contact      연락에서 계산되는 입력 8개만 뺌 (사람 조건·작성자 구성은 유지)
    B  behavior_only   행동 입력만 남김 (= 기존 v3_behavior_only 구성)
정답: 기간 안 반응(조회·좋아요·댓글·스크랩, 가중치 1)의 클러스터 비율 (future_behavior_labels, 기간 행동 5회 이상 유저)
학습: train_october.py와 같은 스냅샷 (7/1~10/1 보름 간격, 검증 10/15로 반복 수 결정 → 합쳐 다시 학습) = 10월 데이터까지
클러스터: K 탐색에서 고른 K=80 (k_search/k80 중심점, 11/1 이전 피드로 학습)

평가 (11/1 시점, 11월 전체 11/1~11/30)
    피드 목록: 채택 방식 (AI 비율 상위 50개 클러스터 → 클러스터 안 최신순 100개, 본 피드·연락한 상대·다른 언어 제외, 작성자당 2개)
    반응 지표: 그 기간 유저가 반응한 피드가 상위 20/40/60/80/100개 안에 몇 개 들었나 (조회 포함 / 직접 반응(좋아요·댓글·스크랩)만 따로)
    참고: 연락 지표 (그 기간 먼저 연락한 상대가 몇 명 들었나, 연락 유저만)
    대상: 그 기간 반응 5회 이상 유저 (EVAL_USERS명 무작위, seed 42)
    비교: 앱 최신순, 같은 K=80의 연락 모델(k_search/k80, 연락 입력·정답)
    조회는 앱 최신순 화면을 보고 생기므로 최신순에 유리하게 나옴

결과: output/recommender/reaction/ (result.json, runs.jsonl, 모델 k80_{버전}/model.txt) → 분석 뷰어 /lab/reaction
실행: python pipeline/recommender/train_reaction.py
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
from pipeline.recommender.features import FEATURES
from pipeline.recommender.live_compare import LIVE_CACHE
from pipeline.recommender.search_k import AS_OF, recommender_for
from pipeline.recommender.train import BEHAVIOR_FEATURES

K = 80
UNTIL = datetime(2026, 12, 1)   # 평가 = 11월 전체 (학습은 10월까지라 겹치지 않음)
K_DIR = os.path.join(OUT_DIR, "k_search", f"k{K}")
RESULT_DIR = os.path.join(OUT_DIR, "reaction")      # K=80 (처음 실행) 결과, 다른 K는 reaction/k{K}/
REL_DIR = "reaction"                                 # OUT_DIR 기준 모델 위치
CONTACT_MODEL_DIR = f"k_search/k{K}"


def configure(k):
    """--k: 클러스터 수. 1000이면 지금 채택된 클러스터·연락 모델(mix_k1000_v2_oct), 그 밖은 K 탐색의 k_search/k{K}"""
    global K, K_DIR, RESULT_DIR, REL_DIR, CONTACT_MODEL_DIR, DAILY_DIR
    K = k
    K_DIR = os.path.join(OUT_DIR, "k_search", f"k{k}")
    REL_DIR = "reaction" if k == 80 else f"reaction/k{k}"
    RESULT_DIR = os.path.join(OUT_DIR, REL_DIR)
    DAILY_DIR = os.path.join(RESULT_DIR, "daily")
    CONTACT_MODEL_DIR = "mix_k1000_v2_oct" if k == 1000 else f"k_search/k{k}"
DEPTHS = [20, 40, 60, 80, 100]
LIST_N = max(DEPTHS)   # 유저별 목록 길이 (상위 20~100개를 20개 단위로 채점)
MIN_ACTIONS = 5
EVAL_USERS = 3000
CONTACT_INPUTS = ["past_contact_share", "log_past_contacts", "log_cluster_contacts", "conversion_multiplier",
                  "global_contact_share", "type_contact_share", "log_user_contacts", "type_target_match"]
VERSIONS = {
    "no_contact": {"label": "A · 연락 입력 8개만 뺌", "drop": CONTACT_INPUTS},
    "behavior_only": {"label": "B · 행동 입력만", "drop": [f for f in FEATURES if f not in BEHAVIOR_FEATURES]},
}
DIRECT = {"like", "comment", "scrap"}
_shared = {}


def model_rel(name):
    return f"reaction/k{K}_{name}" if K == 80 else f"{REL_DIR}/{name}"


def record(row):
    os.makedirs(RESULT_DIR, exist_ok=True)
    with open(os.path.join(RESULT_DIR, "runs.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": datetime.now().isoformat(timespec="seconds"), **row}, ensure_ascii=False) + "\n")


def k80_dataset(ds):
    """저장된 K 중심점으로 임베딩 피드 할당 (K 탐색과 같은 클러스터). K=1000은 지금 채택된 클러스터 그대로"""
    if K == 1000:
        return ds
    centroids = np.load(os.path.join(K_DIR, "centroids.npy")).astype(np.float32)
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-9
    labels = {}
    for i in range(0, len(ds.feed_ids), 50000):
        part = np.argmax(ds.embeddings[i:i + 50000] @ centroids.T, axis=1)
        labels.update(zip(ds.feed_ids[i:i + 50000].tolist(), part.tolist()))
    return dataclasses.replace(ds, cluster_of={int(f): int(c) for f, c in labels.items()})


def test_users(ds, raw):
    """연락 지표 대상: 기간 안 피드를 보고 10분 안에 첫 연락을 보낸 유저와, 그 기간 먼저 연락한 상대"""
    from experiments.analysis.contact_insights import first_contacts
    sent = defaultdict(set)
    for (u, t), ts in first_contacts(raw).items():
        if AS_OF <= ts < UNTIL:
            sent[u].add(t)
    return sorted({u for u, _, ts, _ in ds.events if AS_OF <= ts < UNTIL}), sent


def reaction_targets(ds, start=None, end=None, cap=EVAL_USERS):
    """평가 유저와 기간 반응: ({유저: 반응한 피드}, {유저: 직접 반응한 피드})"""
    start, end = start or AS_OF, end or UNTIL
    every, direct = {}, {}
    for u, lst in ds.actions.items():
        lo = bisect.bisect_left(lst, start, key=lambda r: r[0])
        hi = bisect.bisect_left(lst, end, key=lambda r: r[0])
        if hi - lo >= MIN_ACTIONS and u in ds.type_of:
            every[u] = {f for _, f, _ in lst[lo:hi]}
            direct[u] = {f for _, f, a in lst[lo:hi] if a in DIRECT}
    users = sorted(every)
    if len(users) > cap:
        users = sorted(np.random.default_rng(42).choice(users, cap, replace=False).tolist())
    return users, every, direct


def score(ds, make_list, users, every, direct, c_users, sent):
    out = {f"react@{d}": [] for d in DEPTHS} | {f"direct@{d}": [] for d in DEPTHS} | {f"contact@{d}": [] for d in DEPTHS}
    lists = {}
    for u in sorted(set(users) | set(c_users)):
        lists[u] = make_list(u)
    for u in users:
        feeds = lists[u]
        for d in DEPTHS:
            out[f"react@{d}"].append(len(set(feeds[:d]) & every[u]))
            out[f"direct@{d}"].append(len(set(feeds[:d]) & direct[u]))
    for u in c_users:
        feeds = lists[u]
        for d in DEPTHS:
            out[f"contact@{d}"].append(len({ds.owner_of[f] for f in feeds[:d]} & sent[u]))
    return out


def run_version(name):
    from pipeline.recommender import train as train_mod
    from pipeline.recommender.features import build_cluster_table
    from pipeline.recommender.train_october import train_model
    train_mod.PARAMS["num_threads"] = _shared["threads"]
    ds = _shared["ds"]
    start = time.time()
    out_dir = os.path.join(RESULT_DIR, f"k{K}_{name}") if K == 80 else os.path.join(RESULT_DIR, name)
    if _shared.get("eval_only"):
        import lightgbm as lgb
        iters = lgb.Booster(model_file=os.path.join(out_dir, "model.txt")).current_iteration()
        train_sec = None
    else:
        model, iters = train_model(ds, build_cluster_table(ds), VERSIONS[name]["drop"], "behavior")
        os.makedirs(out_dir, exist_ok=True)
        model.save_model(os.path.join(out_dir, "model.txt"))
        train_sec = round(time.time() - start)
        record({"event": "trained", "version": name, "iterations": iters, "seconds": train_sec})
    log(f"[{name}] 학습 완료 (반복 {iters}, {train_sec}초)")
    if not _shared["eval"][0]:   # --daily --train: 평가는 날짜별로 따로
        return name
    rec = recommender_for(ds, K, model_rel(name))
    rows = score(ds, lambda u: [f["feedId"] for f in rec.recommend(u, LIST_N, 50)["feeds"]], *_shared["eval"])
    result = {"version": name, "iterations": iters, "trainSeconds": train_sec, "seconds": round(time.time() - start), "rows": rows}
    with open(os.path.join(RESULT_DIR, f"rows_{name}.json"), "w", encoding="utf-8") as f:
        json.dump(result, f)
    record({"event": "evaluated", "version": name, "until": UNTIL.isoformat(), **{k: round(float(np.mean(v)), 4) for k, v in rows.items()}})
    log(f"[{name}] " + "  ".join(f"{k} {np.mean(v):.3f}" for k, v in rows.items()))
    return name


def baseline_rows(ds):
    """앱 최신순, 같은 K=80 연락 모델"""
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

    out = {}
    for name, make in (("latest", lambda: latest_list), ("contact_model", lambda: (lambda rec: lambda u: [f["feedId"] for f in rec.recommend(u, LIST_N, 50)["feeds"]])(recommender_for(ds, K, CONTACT_MODEL_DIR)))):
        start = time.time()
        rows = score(ds, make(), *_shared["eval"])
        out[name] = {"rows": rows, "seconds": round(time.time() - start)}
        record({"event": "evaluated", "version": name, "until": UNTIL.isoformat(), **{k: round(float(np.mean(v)), 4) for k, v in rows.items()}})
        log(f"[{name}] " + "  ".join(f"{k} {np.mean(v):.3f}" for k, v in rows.items()))
    with open(os.path.join(RESULT_DIR, "rows_baselines.json"), "w", encoding="utf-8") as f:
        json.dump(out, f)


def _ci(diff, idx):
    bs = diff[idx].mean(axis=1)
    return [round(float(diff.mean()), 4), round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)]


def summarize():
    rows = {}
    with open(os.path.join(RESULT_DIR, "rows_baselines.json"), encoding="utf-8") as f:
        for name, r in json.load(f).items():
            rows[name] = r
    meta = {}
    for name in VERSIONS:
        path = os.path.join(RESULT_DIR, f"rows_{name}.json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                r = json.load(f)
            rows[name], meta[name] = r, {"iterations": r["iterations"], "trainSeconds": r["trainSeconds"]}
    metrics = list(rows["latest"]["rows"])
    arr = {m: {k: np.array(v["rows"][k], dtype=float) for k in metrics} for m, v in rows.items()}
    idx = {k: np.random.default_rng(42).integers(0, len(arr["latest"][k]), size=(2000, len(arr["latest"][k]))) for k in metrics}
    versions = [v for v in VERSIONS if v in arr]
    winner = max(versions, key=lambda v: sum(arr[v][f"react@{d}"].mean() for d in DEPTHS)) if versions else None   # 상위 20~100 반응 합
    out = {"k": K, "asOf": AS_OF.isoformat(), "until": UNTIL.isoformat(), "minActions": MIN_ACTIONS,
           "users": len(arr["latest"]["react@20"]), "contactUsers": len(arr["latest"]["contact@20"]),
           "versions": {v: {"label": VERSIONS[v]["label"], "drop": VERSIONS[v]["drop"], **meta.get(v, {})} for v in versions},
           "winner": winner, "methods": {}, "updatedAt": datetime.now().isoformat(timespec="seconds")}
    for m, a in arr.items():
        row = {k: round(float(a[k].mean()), 4) for k in metrics}
        for ref in ("latest", "contact_model", *[v for v in versions if v != m]):
            if ref != m:
                row[f"vs_{ref}"] = {k: _ci(a[k] - arr[ref][k], idx[k]) for k in metrics}
        out["methods"][m] = row
    with open(os.path.join(RESULT_DIR, "result.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    record({"event": "summary", "winner": winner})
    log(f"요약: 채택 {winner}")
    return out


DAILY_DIR = os.path.join(RESULT_DIR, "daily")   # configure()에서 K에 맞춰 바뀜
DAY_USERS = 300   # 날짜마다 반응 평가 유저 상한 (무작위)


def daily_method(name):
    """한 방식을 11월 날짜마다: 그날 08시(한국) 데이터로 목록 → 그날 반응·연락으로 채점"""
    from pipeline.recommender.search_k import latest_lister
    from pipeline.recommender.daily_eval import day_key
    ds, cases = _shared["ds"], _shared["cases"]
    start, out = time.time(), {}
    for day, users, every, direct, c_users, sent in cases:
        if name == "latest":
            make = latest_lister(ds, day)
        else:
            model_dir = CONTACT_MODEL_DIR if name == "contact_model" else model_rel(name)
            rec = recommender_for(ds, K, model_dir, as_of=day)
            make = lambda u, rec=rec: [f["feedId"] for f in rec.recommend(u, LIST_N, 50)["feeds"]]
        out[day_key(day)] = score(ds, make, users, every, direct, c_users, sent)
    with open(os.path.join(DAILY_DIR, f"rows_{name}.json"), "w", encoding="utf-8") as f:
        json.dump({"method": name, "seconds": round(time.time() - start), "daily": out}, f)
    means = {k: float(np.mean([np.mean(r[k]) for r in out.values() if r[k]])) for k in next(iter(out.values()))}
    record_daily({"event": "evaluated", "version": name, "seconds": round(time.time() - start), **{k: round(v, 4) for k, v in means.items()}})
    log(f"[daily {name}] " + "  ".join(f"{k} {v:.3f}" for k, v in means.items()))
    return name


def record_daily(row):
    os.makedirs(DAILY_DIR, exist_ok=True)
    with open(os.path.join(DAILY_DIR, "runs.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": datetime.now().isoformat(timespec="seconds"), **row}, ensure_ascii=False) + "\n")


def summarize_daily():
    """날짜 = 케이스: 날짜별 유저 평균 → 날짜 평균, 차이 구간은 날짜 단위 부트스트랩 (같은 날짜끼리 짝)"""
    data = {}
    for m in ("latest", "contact_model", *VERSIONS):
        path = os.path.join(DAILY_DIR, f"rows_{m}.json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                data[m] = json.load(f)["daily"]
    days = sorted(data["latest"])
    metrics = list(data["latest"][days[0]])
    arr = {m: {k: np.array([np.mean(v[day][k]) if v[day][k] else np.nan for day in days]) for k in metrics} for m, v in data.items()}
    ok = {k: ~np.isnan(arr["latest"][k]) for k in metrics}
    idx_for = lambda n: np.random.default_rng(42).integers(0, n, size=(2000, n))   # 평가 유저가 있는 날만 다시 뽑음
    versions = [v for v in VERSIONS if v in arr]
    winner = max(versions, key=lambda v: sum(np.nanmean(arr[v][f"react@{d}"]) for d in DEPTHS)) if versions else None   # 상위 20~100 반응 합
    out = {"k": K, "dailyMode": True, "days": days, "asOf": days[0], "until": UNTIL.isoformat(), "minActions": MIN_ACTIONS, "dayUsersCap": DAY_USERS,
           "users": sum(len(data["latest"][d]["react@20"]) for d in days), "contactUsers": sum(len(data["latest"][d]["contact@20"]) for d in days),
           "versions": {v: {"label": VERSIONS[v]["label"], "drop": VERSIONS[v]["drop"]} for v in versions},
           "winner": winner, "methods": {}, "updatedAt": datetime.now().isoformat(timespec="seconds")}
    for m, a in arr.items():
        row = {k: round(float(np.nanmean(a[k])), 4) for k in metrics}
        row["daily"] = {k: [None if np.isnan(x) else round(float(x), 4) for x in a[k]] for k in metrics}
        for ref in ("latest", "contact_model", *versions):
            if ref != m and ref in arr:
                row[f"vs_{ref}"] = {k: _ci((a[k] - arr[ref][k])[ok[k]], idx_for(ok[k].sum())) for k in metrics}
        out["methods"][m] = row
    with open(os.path.join(DAILY_DIR, "result.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    record_daily({"event": "summary", "winner": winner})
    log(f"요약(날짜별): 채택 {winner}")
    return out


def main_daily(args):
    from pipeline.recommender.search_k import DAILY_DAYS, daily_cases
    raw = load_raw(cache=LIVE_CACHE)
    ds = k80_dataset(load_dataset(1000, raw=raw))
    contact_cases = {d: (us, sent) for d, us, sent in daily_cases(ds, raw)}
    cases = []
    for day in DAILY_DAYS:
        end = day + timedelta(days=1)
        users, every, direct = reaction_targets(ds, day, end, DAY_USERS)
        cases.append((day, users, every, direct, *contact_cases[day]))
    log(f"날짜별 평가: {len(cases)}일, 반응 케이스 {sum(len(c[1]) for c in cases):,}, 연락 케이스 {sum(len(c[4]) for c in cases):,}")
    record_daily({"event": "start", "k": K, "days": len(cases), "users": sum(len(c[1]) for c in cases),
                  "contactUsers": sum(len(c[4]) for c in cases), "dayUsersCap": DAY_USERS, "minActions": MIN_ACTIONS,
                  "versions": {v: VERSIONS[v]["label"] for v in VERSIONS}})
    _shared.update(ds=ds, cases=cases, threads=args.threads)
    if args.train:
        # 학습만 (평가는 아래 날짜별로) — 학습 함수가 평가까지 하지 않게 평가 대상을 비워 둠
        _shared["eval"] = ([], {}, {}, [], {})
        with mp.get_context("fork").Pool(len(VERSIONS), maxtasksperchild=1) as pool:
            list(pool.imap_unordered(run_version, VERSIONS))
    with mp.get_context("fork").Pool(4, maxtasksperchild=1) as pool:
        list(pool.imap_unordered(daily_method, ["latest", *([] if args.no_contact_model else ["contact_model"]), *VERSIONS]))
    summarize_daily()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--eval-only", action="store_true", help="저장된 A·B 모델로 평가만 다시 (평가 기간을 바꿨을 때)")
    parser.add_argument("--daily", action="store_true", help="11월 날짜별 30케이스로 평가 (결과는 {결과 폴더}/daily/)")
    parser.add_argument("--k", type=int, default=80, help="클러스터 수 (1000 = 지금 채택된 클러스터, 그 밖은 k_search/k{K} 중심점)")
    parser.add_argument("--train", action="store_true", help="--daily와 함께: 먼저 A·B를 학습")
    parser.add_argument("--versions", default=None, help="이 버전만 (예: no_contact) · K 탐색용")
    parser.add_argument("--no-contact-model", action="store_true", help="--daily: 같은 K 연락 모델 채점 생략")
    args = parser.parse_args()
    if args.versions:
        for v in [v for v in VERSIONS if v not in args.versions.split(",")]:
            del VERSIONS[v]
    configure(args.k)
    os.makedirs(RESULT_DIR, exist_ok=True)
    if args.daily:
        os.makedirs(DAILY_DIR, exist_ok=True)
        summarize_daily() if args.summarize else main_daily(args)
        return
    os.makedirs(RESULT_DIR, exist_ok=True)
    if args.summarize:
        summarize()
        return
    raw = load_raw(cache=LIVE_CACHE)
    ds = k80_dataset(load_dataset(1000, raw=raw))
    users, every, direct = reaction_targets(ds)
    c_users, sent = test_users(ds, raw)
    log(f"평가 유저: 반응 {len(users):,}명, 연락 {len(c_users):,}명")
    record({"event": "start", "k": K, "evalOnly": args.eval_only, "asOf": AS_OF.isoformat(), "until": UNTIL.isoformat(), "users": len(users), "contactUsers": len(c_users), "evalUsersCap": EVAL_USERS,
            "minActions": MIN_ACTIONS, "versions": {v: VERSIONS[v]["label"] for v in VERSIONS}, "threads": args.threads})
    _shared.update(ds=ds, threads=args.threads, eval=(users, every, direct, c_users, sent))
    _shared["eval_only"] = args.eval_only
    with mp.get_context("fork").Pool(len(VERSIONS), maxtasksperchild=1) as pool:
        names = list(pool.imap_unordered(run_version, VERSIONS))
    log(f"학습·평가 완료: {names}")
    baseline_rows(ds)   # 부모의 LightGBM 사용은 fork 뒤에만 (OpenMP 멈춤 방지)
    summarize()


if __name__ == "__main__":
    main()

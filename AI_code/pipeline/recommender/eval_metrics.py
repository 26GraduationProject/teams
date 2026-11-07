"""
유저별 클러스터 추천을 여러 정답·지표로 평가 (10/1 시점 예측, 10/1~10/30 정답, K=1000)

정답:
    contact_10m  첫 연락 10분 전 안에 본 상대 피드의 클러스터 (학습 목표)
    contact_1h / contact_1d  같은 기준, 1시간 / 1일
    scrap / like  기간 내 스크랩 / 좋아요한 피드의 클러스터 (학습 목표가 아닌 다른 행동)

지표 (유저별 계산 후 평균):
    hit@N      정답 클러스터가 상위 N개에 하나라도 있는 유저 비율
    recall@N   유저 정답 비중 중 상위 N개에 든 비율 (= 예측률)
    precision@N 상위 N개 중 정답 클러스터 비율
    ndcg@N     정답 비중을 이득으로 쓴 순위 품질 (위에 있을수록 높음)
    mrr        첫 정답 클러스터 순위의 역수 평균
    mass@N     상위 N개 비율대로 배분했을 때 정답에 배정된 비중
    ce         전체 비율 분포의 교차 엔트로피 (낮을수록 좋음)
비교: 최신순 (지금 앱 피드). 모든 유저에게 같은 목록이므로 최신 피드가 몰린 클러스터 순서로 바꿔 평가
    latest_during     기간(10/1~10/30) 중 올라온 추천 가능 피드(유저와 같은 언어)의 클러스터 분포 = 그 기간 최신순 화면에 가장 가까움
    latest_before500  10/1 직전 최신 피드 500개의 클러스터 분포 (예측 시점에 알 수 있는 정보만)
    정답 연락 자체가 지금의 최신순 화면에서 나왔으므로 이 비교는 최신순에 유리하게 치우쳐 있음
추천 다양성 (전체): coverage@20 상위 20개에 한 번이라도 나온 클러스터 비율, top10pct@20 상위 10% 클러스터의 점유
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import json
import pickle
from collections import Counter, defaultdict
from datetime import timedelta

import lightgbm as lgb
import numpy as np

from pipeline.recommender.data import CACHE, OUT_DIR, build_events, load_dataset, log
from pipeline.recommender.features import FEATURES, SnapshotStats, build_cluster_table, user_rows
from pipeline.recommender.train import TEST_END, TEST_SNAPSHOT, baseline_dists, softmax

K = 1000
TOP_NS = [3, 7, 20, 50]
BOOTSTRAP = 1000
V1_FEATURES = FEATURES.index("user_type") + 1
METHODS = ["v2", "v2_nocontact", "v3_behavior_input", "v3_behavior_only", "v1", "count_x_conversion", "count", "type_popular",
           "latest_during", "latest_before500"]
COMPARE = ["recall@20", "ndcg@20", "mrr", "hit@20", "precision@20", "mass@20"]


def contact_labels(raw, ds, window):
    per = defaultdict(list)
    for u, f, ts, t in build_events(raw, window)[0]:
        if TEST_SNAPSHOT <= ts < TEST_END:
            per[(u, t)].append(f)
    out = defaultdict(Counter)
    for (u, _), fs in per.items():
        for f in fs:
            c = ds.cluster_of.get(f)
            if c is not None:
                out[u][c] += 1 / len(fs)
    return out


def action_labels(raw, ds, key):
    out = defaultdict(Counter)
    for u, f, ts in raw[key]:
        if ts is not None and TEST_SNAPSHOT <= ts < TEST_END:
            c = ds.cluster_of.get(f)
            if c is not None:
                out[u][c] += 1
    return out


def latest_counts(ds):
    """언어 → (기간 중 올라온 피드, 10/1 직전 500개) 클러스터 수. 해당 언어가 없으면 None 키의 전체 값 사용"""
    feeds = sorted(((ds.created_of[f], f, lang) for f, lang in ds.eligible_lang.items() if f in ds.cluster_of and ds.created_of.get(f)), reverse=True)
    out = {}
    for lang in [None, *set(ds.eligible_lang.values())]:
        mine = [(t, f) for t, f, l in feeds if lang is None or l == lang]
        out[lang] = (Counter(ds.cluster_of[f] for t, f in mine if TEST_SNAPSHOT <= t < TEST_END),
                     Counter(ds.cluster_of[f] for t, f in [x for x in mine if x[0] < TEST_SNAPSHOT][:500]))
    return out


def user_metrics(p, target):
    order = np.argsort(-p)
    t = target[order]
    m = {}
    pos = np.flatnonzero(t > 0)
    m["mrr"] = 1 / (pos[0] + 1) if len(pos) else 0.0
    ideal = np.sort(target)[::-1]
    disc = 1 / np.log2(np.arange(2, len(t) + 2))
    for n in TOP_NS:
        top = t[:n]
        m[f"hit@{n}"] = float(top.sum() > 0)
        m[f"recall@{n}"] = float(top.sum())
        m[f"precision@{n}"] = float((top > 0).mean())
        best = (ideal[:n] * disc[:n]).sum()
        m[f"ndcg@{n}"] = float((top * disc[:n]).sum() / best) if best > 0 else 0.0
        ratio = p[order[:n]] / p[order[:n]].sum()
        m[f"mass@{n}"] = float((ratio * top).sum())
    smooth = 0.99 * p + 0.01 / len(p)
    m["ce"] = float(-(target * np.log(smooth)).sum())
    return m


def main():
    ds = load_dataset(K)
    table = build_cluster_table(ds)
    with open(CACHE, "rb") as f:
        raw = pickle.load(f)
    stats = SnapshotStats(ds, TEST_SNAPSHOT)
    v2 = lgb.Booster(model_file=os.path.join(OUT_DIR, f"mix_k{K}_v2", "model.txt"))
    v1 = lgb.Booster(model_file=os.path.join(OUT_DIR, f"mix_k{K}", "model.txt"))
    # 아래 모델들은 제외한 입력을 상수로 두고 학습해서 해당 입력을 쓰지 않음
    nocontact = lgb.Booster(model_file=os.path.join(OUT_DIR, f"mix_k{K}_v2_nocontact", "model.txt"))
    behavior_input = lgb.Booster(model_file=os.path.join(OUT_DIR, f"mix_k{K}_v3_behavior_input", "model.txt"))
    behavior_only = lgb.Booster(model_file=os.path.join(OUT_DIR, f"mix_k{K}_v3_behavior_only", "model.txt"))

    labels = {
        "contact_10m": contact_labels(raw, ds, timedelta(minutes=10)),
        "contact_1h": contact_labels(raw, ds, timedelta(hours=1)),
        "contact_1d": contact_labels(raw, ds, timedelta(days=1)),
        "scrap": action_labels(raw, ds, "scraps"),
        "like": action_labels(raw, ds, "likes"),
    }
    latest = latest_counts(ds)
    rng_tie = np.random.default_rng(0)  # 최신 피드가 없는 클러스터끼리의 동점은 무작위로 풂
    users = set().union(*[set(v) for v in labels.values()])
    log(f"예측할 유저 {len(users):,}명")
    dists = {}
    for i, u in enumerate(users):
        r = user_rows(ds, table, stats, u)
        d = baseline_dists(r)
        d["v2"] = softmax(v2.predict(r.X))
        d["v1"] = softmax(v1.predict(r.X[:, :V1_FEATURES]))
        d["v2_nocontact"] = softmax(nocontact.predict(r.X))
        d["v3_behavior_input"] = softmax(behavior_input.predict(r.X))
        d["v3_behavior_only"] = softmax(behavior_only.predict(r.X))
        during, before = latest.get(ds.language_of.get(u)) or latest[None]
        for name, c in (("latest_during", during), ("latest_before500", before)):
            v = np.array([c.get(cl, 0) for cl in r.clusters], dtype=np.float64) + rng_tie.random(len(r.clusters)) * 1e-6
            d[name] = v / v.sum()
        dists[u] = (r.clusters, {m: d[m].astype(np.float32) for m in METHODS}, sum(1 for x in r.counts if x > 0))
    index = {c: i for i, c in enumerate(dists[next(iter(users))][0])}

    results = {"k": K, "period": [TEST_SNAPSHOT.isoformat(), TEST_END.isoformat()], "labels": {}}
    rng = np.random.default_rng(42)
    for name, lab in labels.items():
        us = [u for u in lab if sum(lab[u].values()) > 0]
        per = {m: defaultdict(list) for m in METHODS}
        for u in us:
            total = sum(lab[u].values())
            target = np.zeros(len(index), dtype=np.float32)
            for c, v in lab[u].items():
                if c in index:
                    target[index[c]] = v / total
            for m in METHODS:
                for k, v in user_metrics(dists[u][1][m], target).items():
                    per[m][k].append(v)
        n = len(us)
        idx = rng.integers(0, n, size=(BOOTSTRAP, n))
        out = {"users": n, "mean": {m: {k: round(float(np.mean(v)), 4) for k, v in per[m].items()} for m in METHODS}, "v2VsConversion": {}, "v2VsV1": {}, "v2VsNoContact": {}, "noContactVsConversion": {}, "behaviorInputVsV2": {}, "behaviorOnlyVsV2": {}, "behaviorOnlyVsCount": {}, "behaviorInputVsCount": {}}
        for base, ref, key in (("v2", "count_x_conversion", "v2VsConversion"), ("v2", "v1", "v2VsV1"), ("v2", "v2_nocontact", "v2VsNoContact"),
                               ("v2_nocontact", "count_x_conversion", "noContactVsConversion"),
                               ("v3_behavior_input", "v2", "behaviorInputVsV2"), ("v3_behavior_only", "v2", "behaviorOnlyVsV2"),
                               ("v3_behavior_input", "count", "behaviorInputVsCount"), ("v3_behavior_only", "count", "behaviorOnlyVsCount")):
            for k in COMPARE:
                d = np.array(per[base][k]) - np.array(per[ref][k])
                b = d[idx].mean(axis=1)
                out[key][k] = [round(float(d.mean()), 4), round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4)]
        results["labels"][name] = out
        log(f"{name}: 유저 {n:,}명 완료")

    diversity = {}
    n_clusters = len(index)
    for m in METHODS:
        cnt = Counter()
        for u in labels["contact_10m"]:
            clusters, d, _ = dists[u]
            cnt.update(clusters[i] for i in np.argsort(-d[m])[:20])
        total = sum(cnt.values())
        diversity[m] = {"coverage@20": round(len(cnt) / n_clusters, 4),
                        "top10pct@20": round(sum(v for _, v in cnt.most_common(n_clusters // 10)) / total, 4)}
    results["diversity"] = diversity
    with open(os.path.join(OUT_DIR, f"mix_k{K}_v2", "metrics_all.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    for name, r in results["labels"].items():
        print(f"\n== {name} (유저 {r['users']:,})")
        print(f"{'':20s}" + "".join(f"{k:>13s}" for k in ["hit@7", "hit@20", "recall@7", "recall@20", "prec@20", "ndcg@20", "mrr", "mass@20", "ce"]))
        for m in METHODS:
            v = r["mean"][m]
            print(f"{m:20s}" + "".join(f"{v[k]:13.4f}" for k in ["hit@7", "hit@20", "recall@7", "recall@20", "precision@20", "ndcg@20", "mrr", "mass@20", "ce"]))
        for key in ("behaviorInputVsV2", "behaviorOnlyVsV2", "behaviorInputVsCount", "behaviorOnlyVsCount"):
            print(f"  {key}:", {k: r[key][k] for k in ['recall@20', 'hit@20']})
    print("\n다양성:", diversity)


if __name__ == "__main__":
    main()

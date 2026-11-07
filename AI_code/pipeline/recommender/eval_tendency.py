"""
성향 기반 500개 추천 평가: --as-of 시점 데이터로 추천 → --until 전까지 실제 연락과 비교

    예측률   유저의 실제 연락 중 추천에 포함된 클러스터에 속한 비율 (유저별 평균, 클러스터 기준)
    상대 적중 실제 연락한 상대의 피드가 500개 안에 있는 비율
비교: 같은 유저에게 같은 수의 클러스터를 고른 '행동 상위', '유형별 행동 인기' (단순 비교 기준)
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime

import numpy as np

from pipeline.recommender.data import OUT_DIR, load_dataset, log
from pipeline.recommender.features import future_labels
from pipeline.recommender.tendency import K, TendencyRecommender

BOOTSTRAP = 1000
FEEDS = 500


def main(as_of, until):
    ds = load_dataset(K)
    rec = TendencyRecommender(K, as_of=as_of, ds=ds)
    labels = future_labels(ds, as_of, until)
    receivers = defaultdict(set)
    for u, _, ts, t in ds.events:
        if as_of <= ts < until:
            receivers[u].add(t)
    rows = []
    for i, (u, y) in enumerate(labels.items()):
        t = rec.tendency(u)
        result = rec.recommend(u, FEEDS)
        with_slots = [m["clusterId"] for m in result["mix"] if m["slots"] > 0]
        n = len(with_slots)
        counts = rec._counts(u)
        popular = rec.stats.type_actions.get(ds.type_of.get(u)) or Counter(rec.stats.views)
        rate = lambda cs: sum(y.get(c, 0) for c in cs)
        owners = {ds.owner_of.get(f["feedId"]) for f in result["feeds"]}
        rows.append({"label": t["label"], "clusters": n, "feeds": len(result["feeds"]),
                     "rate": rate(with_slots), "rateCount": rate([c for c, _ in counts.most_common(n)]),
                     "ratePopular": rate([c for c, _ in popular.most_common(n)]),
                     "owner": len(receivers[u] & owners) / max(1, len(receivers[u])),
                     "personalRate": rate([m["clusterId"] for m in result["mix"] if m["source"] == "personal" and m["slots"] > 0]),
                     "feedShortage": FEEDS - len(result["feeds"])})
        if (i + 1) % 300 == 0:
            log(f"  {i + 1}명")
    idx = np.random.default_rng(42).integers(0, len(rows), size=(BOOTSTRAP, len(rows)))
    arr = lambda k: np.array([r[k] for r in rows], dtype=float)
    out = {"users": len(rows), "k": K, "feeds": FEEDS, "meanClusters": round(float(arr("clusters").mean()), 1), "meanFeeds": round(float(arr("feeds").mean()), 1),
           "rate": round(float(arr("rate").mean()), 4), "rateCount": round(float(arr("rateCount").mean()), 4), "ratePopular": round(float(arr("ratePopular").mean()), 4),
           "ownerRecall": round(float(arr("owner").mean()), 4), "diff": {}, "byLabel": {}}
    for name, key in (("count", "rateCount"), ("popular", "ratePopular")):
        d = arr("rate") - arr(key)
        b = d[idx].mean(axis=1)
        out["diff"][name] = [round(float(d.mean()), 4), round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4)]
    labels_arr = np.array([r["label"] for r in rows])
    for l in sorted(set(labels_arr)):
        m = labels_arr == l
        out["byLabel"][l] = {"users": int(m.sum()), "clusters": round(float(arr("clusters")[m].mean()), 1), "rate": round(float(arr("rate")[m].mean()), 4),
                             "rateCount": round(float(arr("rateCount")[m].mean()), 4), "ratePopular": round(float(arr("ratePopular")[m].mean()), 4),
                             "personalRate": round(float(arr("personalRate")[m].mean()), 4), "owner": round(float(arr("owner")[m].mean()), 4)}
    dist = Counter(rec.tendency(u)["label"] for u in ds.actions)
    out["allUsersTendency"] = dict(dist)
    out["period"] = [as_of.isoformat(), until.isoformat()]
    path = os.path.join(OUT_DIR, f"tendency_k{K}_eval_{as_of:%m%d}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--as-of", default="2026-10-13", help="이 시점 데이터로 추천")
    parser.add_argument("--until", default="2026-10-31", help="이 시점 전까지의 연락을 정답으로 사용")
    args = parser.parse_args()
    main(datetime.fromisoformat(args.as_of), datetime.fromisoformat(args.until))

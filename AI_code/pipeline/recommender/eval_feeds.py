"""
피드 50개 추천 평가 (사람 기준 적중 중심)

1. 검증 시점(9/1, 학습 스냅샷만 쓴 모델)에서 클러스터 안 사람 조건 가중치를 좌표 탐색으로 결정 → rec_config.json
2. 테스트 시점(train.TEST_SNAPSHOT)에서 평가:
    model          클러스터 비율 + 사람 조건 일치 반영
    model_no_match 같은 모델, 클러스터 안 사람 조건 가중치 0 (클러스터 특징 효과만)
    popular        안 본 피드 중 조회 인기순
같은 제외 규칙·작성자당 상한 적용. owner = 연락한 상대의 피드가 50개 안에 있는 비율
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import json
from collections import Counter, defaultdict

import numpy as np

from pipeline.recommender.data import OUT_DIR, load_dataset, log
from pipeline.recommender.recommend import FEED_COUNT, MATCH_KEYS, MAX_PER_OWNER, MODEL_DIR_NAME, ClusterMixRecommender
from pipeline.recommender.train import HORIZON, TEST_END, TEST_SNAPSHOT, VAL_SNAPSHOT

BOOTSTRAP = 1000
GRID = [0.0, 0.05, 0.1, 0.2, 0.4]
K = 500


def labels_between(ds, s, end):
    feeds, receivers = defaultdict(set), defaultdict(set)
    for u, f, ts, t in ds.events:
        if s <= ts < end:
            feeds[u].add(f)
            receivers[u].add(t)
    return feeds, receivers


def owner_recall(rec, labels, receivers):
    out = []
    for u, targets in receivers.items():
        owners = {rec.ds.owner_of.get(f["feedId"]) for f in rec.recommend(u)["feeds"]}
        out.append(len(targets & owners) / len(targets))
    return float(np.mean(out))


def popular_list(rec, u, by_pop):
    allowed, owners, out = rec._allowed(u), Counter(), []
    for f in by_pop:
        if allowed(f):
            o = rec.ds.owner_of.get(f)
            if owners[o] < MAX_PER_OWNER:
                owners[o] += 1
                out.append(f)
                if len(out) == FEED_COUNT:
                    break
    return out


def main():
    ds = load_dataset(K)
    log("[1] 검증 시점에서 사람 조건 가중치 결정")
    val_feeds, val_recv = labels_between(ds, VAL_SNAPSHOT, VAL_SNAPSHOT + HORIZON)
    rec = ClusterMixRecommender(K, as_of=VAL_SNAPSHOT, ds=ds, model_file="model_train.txt", match_weights={k: 0.0 for k in MATCH_KEYS})
    best = owner_recall(rec, val_feeds, val_recv)
    log(f"  - 가중치 0: {best:.4f}")
    for key in MATCH_KEYS:
        chosen = rec.match_weights[key]
        for v in GRID[1:]:
            rec.match_weights[key] = v
            score = owner_recall(rec, val_feeds, val_recv)
            if score > best:
                best, chosen = score, v
        rec.match_weights[key] = chosen
        log(f"  - {key} = {chosen} (검증 {best:.4f})")
    weights = dict(rec.match_weights)
    model_dir = os.path.join(OUT_DIR, MODEL_DIR_NAME.format(k=K))
    with open(os.path.join(model_dir, "rec_config.json"), "w", encoding="utf-8") as f:
        json.dump({"matchWeights": weights, "valOwnerRecall": round(best, 4)}, f, ensure_ascii=False, indent=1)

    log("[2] 테스트 시점 평가")
    feeds, recv = labels_between(ds, TEST_SNAPSHOT, TEST_END)
    rec = ClusterMixRecommender(K, as_of=TEST_SNAPSHOT, ds=ds, match_weights=weights)
    no_match = ClusterMixRecommender(K, as_of=TEST_SNAPSHOT, ds=ds, match_weights={k: 0.0 for k in MATCH_KEYS})
    by_pop = sorted((f for fs in rec.members.values() for f in fs), key=lambda f: -rec.stats.feed_views[f])
    res = {m: {"feed": [], "owner": []} for m in ("model", "model_no_match", "popular")}
    types = []
    for u, fs in feeds.items():
        lists = {"model": [x["feedId"] for x in rec.recommend(u)["feeds"]],
                 "model_no_match": [x["feedId"] for x in no_match.recommend(u)["feeds"]],
                 "popular": popular_list(rec, u, by_pop)}
        for m, lst in lists.items():
            res[m]["feed"].append(len(fs & set(lst)) / len(fs))
            res[m]["owner"].append(len(recv[u] & {ds.owner_of.get(f) for f in lst}) / len(recv[u]))
        types.append(ds.type_of.get(u))
    n = len(feeds)
    idx = np.random.default_rng(42).integers(0, n, size=(BOOTSTRAP, n))
    types = np.array([str(t) for t in types])
    out = {"users": n, "matchWeights": weights, "mean": {m: {k: round(float(np.mean(v)), 4) for k, v in d.items()} for m, d in res.items()},
           "ownerDiff": {}, "ownerByType": {}}
    for ref in ("model_no_match", "popular"):
        d = np.array(res["model"]["owner"]) - np.array(res[ref]["owner"])
        boots = d[idx].mean(axis=1)
        out["ownerDiff"][f"model-{ref}"] = [round(float(d.mean()), 4), round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)]
    for t in sorted(set(types)):
        mask = types == t
        out["ownerByType"][t] = {"users": int(mask.sum()), **{m: round(float(np.array(res[m]["owner"])[mask].mean()), 4) for m in res}}
    with open(os.path.join(model_dir, "feed_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

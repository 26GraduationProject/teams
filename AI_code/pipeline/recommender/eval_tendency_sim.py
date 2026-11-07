"""
성향별 개인 선호 클러스터 수(N)에 따른 예측률 표: 뷰어 /tendency 슬라이더용

리뉴얼 경계로 잡은 10/1 시점 데이터로 추천 → 10/31까지 연락으로 평가 (SNAPSHOTS). 시점을 더 넣으면 구간별로 나눠 평가
유저마다 N = 0~200 전부 계산해 성향별 평균을 저장
    rate      개인 상위 N개 + 탐색 50개 안에 실제 연락 클러스터가 든 비율
    personal  개인 상위 N개만
    popular   같은 수의 클러스터를 유형별 행동 인기순으로 고른 경우 (비교 기준)
피드 500개 배분은 돌리지 않으므로 슬롯을 못 받은 클러스터도 포함한 값 (eval_tendency.py와 약간 다를 수 있음)

정답 (--target)
    contact   평가 기간 연락의 클러스터 비율 (10분 내 조회로 연결)
    behavior  평가 기간 전체 활동(조회·좋아요·댓글·스크랩)의 클러스터 점유율, 활동이 1회 이상인 유저

결과: output/recommender/tendency_sim_k1000.json (contact), tendency_sim_behavior_k1000.json (behavior)
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import argparse
import json
from collections import defaultdict
from datetime import datetime

import numpy as np

from pipeline.recommender.data import OUT_DIR, load_dataset, log
from pipeline.recommender.features import future_behavior_labels, future_labels
from pipeline.recommender.tendency import EXPLORE_CLUSTERS, K, TENDENCY_POLICY, TendencyRecommender

N_MAX = 200
SNAPSHOTS = [datetime(2026, 10, 1), datetime(2026, 10, 31)]
MISSING = 10 ** 9


def user_curves(rec, user, y):
    """(rate, personal, popular, clusters) 각각 길이 N_MAX + 1"""
    ranked = [c for c, _ in rec._counts(user).most_common()]
    rank_of = {c: i for i, c in enumerate(ranked)}
    order, _ = rec._explore_order(user)
    pos = {c: i for i, c in enumerate(order)}
    popular_rank = {c: i for i, (c, _) in enumerate(rec._popular(user).most_common())}

    ranked_pos = np.array([pos.get(c, MISSING) for c in ranked[:N_MAX]], dtype=np.int64)
    ns = np.arange(N_MAX + 1)
    taken = np.minimum(ns, len(ranked_pos))
    in_order = np.concatenate([[0], np.cumsum(ranked_pos < MISSING)])[taken]
    n_explore = np.minimum(EXPLORE_CLUSTERS, len(order) - in_order)
    clusters = taken + n_explore

    rate, personal, popular = np.zeros(N_MAX + 1), np.zeros(N_MAX + 1), np.zeros(N_MAX + 1)
    for c, w in y.items():
        is_personal = ns > rank_of.get(c, MISSING)
        personal[is_personal] += w
        hit = is_personal
        if c in pos:
            # N개가 빠진 뒤 이 클러스터의 탐색 순위
            before = np.concatenate([[0], np.cumsum(ranked_pos < pos[c])])[taken]
            hit = hit | (pos[c] - before < n_explore)
        rate[hit] += w
        popular[clusters > popular_rank.get(c, MISSING)] += w
    return rate, personal, popular, clusters


def snapshot_rows(ds, as_of, until, rows, target):
    """as_of 시점 데이터로 추천 → [as_of, until) 정답으로 평가. {성향: {유저: 곡선 합·횟수}}에 누적"""
    rec = TendencyRecommender(K, as_of=as_of, ds=ds)
    labels = future_labels(ds, as_of, until) if target == "contact" else future_behavior_labels(ds, as_of, until, min_actions=1)
    hits = []
    for user, y in labels.items():
        label = rec.tendency(user)["label"]
        curves = np.array(user_curves(rec, user, y), dtype=float)
        slot = rows[label].get(user)
        rows[label][user] = (curves, 1) if slot is None else (slot[0] + curves, slot[1] + 1)
        hits.append(curves[0][40])
    log(f"  {as_of:%m/%d} ~ {until:%m/%d}: {len(labels):,}명, N=40 예측률 {np.mean(hits):.4f}")
    return {"from": as_of.isoformat(), "to": until.isoformat(), "users": len(labels), "rateN40": round(float(np.mean(hits)), 4)}


def main(target):
    ds = load_dataset(K)
    rows = defaultdict(dict)
    windows = [snapshot_rows(ds, s, e, rows, target) for s, e in zip(SNAPSHOTS, SNAPSHOTS[1:])]
    users = {u for by_user in rows.values() for u in by_user}
    out = {"period": [SNAPSHOTS[0].isoformat(), SNAPSHOTS[-1].isoformat()], "target": target, "k": K, "nMax": N_MAX, "explore": EXPLORE_CLUSTERS,
           "uniqueUsers": len(users), "windows": windows, "labels": {}}
    for label, by_user in rows.items():
        # 유저가 여러 달에 나오면 그 성향 안에서 평균 내어 1명으로 계산
        rate, personal, popular, clusters = (np.array(a) for a in zip(*[c / n for c, n in by_user.values()]))
        out["labels"][label] = {
            "users": len(by_user), "exploreRatio": TENDENCY_POLICY[label]["explore"],
            "rate": rate.mean(axis=0).round(4).tolist(),
            "se": (rate.std(axis=0) / len(by_user) ** 0.5).round(4).tolist(),
            "personal": personal.mean(axis=0).round(4).tolist(),
            "popular": popular.mean(axis=0).round(4).tolist(),
            "clusters": clusters.mean(axis=0).round(1).tolist(),
        }
    path = os.path.join(OUT_DIR, f"tendency_sim_k{K}.json" if target == "contact" else f"tendency_sim_{target}_k{K}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    log(f"저장: {path}")
    print("유저", len(users), {l: v["users"] for l, v in out["labels"].items()})
    for name, ns in (("40개 통일", {l: 40 for l in out["labels"]}), ("이전 설정", {"탐색형": 20, "소량형": 20, "집중형": 30, "보통형": 60, "분산형": 100})):
        total = sum(v["users"] for v in out["labels"].values())
        print(name, round(sum(v["rate"][ns[l]] * v["users"] for l, v in out["labels"].items()) / total, 4),
              {l: (v["rate"][ns[l]], v["popular"][ns[l]]) for l, v in out["labels"].items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", choices=["contact", "behavior"], default="contact")
    main(parser.parse_args().target)

"""
행동별 가중치를 바꿨을 때의 성향별 N=0~200 예측률 (뷰어 /tendency/behavior 슬라이더용)

10/1 시점 추천 → 10/30까지 전체 활동이 정답. 처음 한 번 유저별 행동 수를 모아 두고, 요청마다 가중치만 곱해 다시 계산
    입력 가중치  개인 선호 순위에 쓰는 클러스터 점수 = Σ 가중치 × 행동 수
    정답 가중치  평가 기간 점유율 = 클러스터별 Σ 가중치 × 행동 수의 비율
성향 분류와 탐색 클러스터는 기본값(eval_tendency_sim.py)으로 고정
"""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from pipeline.recommender.eval_tendency_sim import MISSING, N_MAX, SNAPSHOTS
from pipeline.recommender.features import ACTIONS
from pipeline.recommender.tendency import EXPLORE_CLUSTERS, K, TendencyRecommender

ACTION_INDEX = {a: i for i, a in enumerate(ACTIONS)}
NS = np.arange(N_MAX + 1)


@dataclass
class UserData:
    label: str
    past: np.ndarray            # 입력 클러스터 × 행동 수
    past_pos: np.ndarray        # 입력 클러스터의 탐색 순위
    future: np.ndarray          # 정답 클러스터 × 행동 수
    future_pos: np.ndarray      # 정답 클러스터의 탐색 순위
    future_past: np.ndarray     # 정답 클러스터의 입력 배열 위치 (없으면 -1)
    future_popular: np.ndarray  # 정답 클러스터의 유형별 인기 순위
    order_len: int


def _action_counts(rows, cluster_of):
    """클러스터가 처음 나온 순서를 유지한 (클러스터 목록, 클러스터 × 행동 수)"""
    index, counts = {}, []
    for _, fid, action in rows:
        c = cluster_of.get(fid)
        if c is None:
            continue
        i = index.setdefault(c, len(counts))
        if i == len(counts):
            counts.append([0.0] * len(ACTIONS))
        counts[i][ACTION_INDEX[action]] += 1
    return list(index), np.array(counts, dtype=np.float64).reshape(-1, len(ACTIONS))


class BehaviorWeightSim:
    def __init__(self, ds):
        as_of, until = SNAPSHOTS
        rec = TendencyRecommender(K, as_of=as_of, ds=ds)
        self.users = []
        for user, rows in ds.actions.items():
            times = [r[0] for r in rows]
            lo, hi = np.searchsorted(times, as_of), np.searchsorted(times, until)
            future_c, future = _action_counts(rows[lo:hi], ds.cluster_of)
            if not future_c:
                continue
            past_c, past = _action_counts(rows[:lo], ds.cluster_of)
            order, _ = rec._explore_order(user)
            pos = {c: i for i, c in enumerate(order)}
            popular = {c: i for i, (c, _) in enumerate(rec._popular(user).most_common())}
            past_at = {c: i for i, c in enumerate(past_c)}
            self.users.append(UserData(
                label=rec.tendency(user)["label"], past=past,
                past_pos=np.array([pos.get(c, MISSING) for c in past_c], dtype=np.int64),
                future=future,
                future_pos=np.array([pos.get(c, MISSING) for c in future_c], dtype=np.int64),
                future_past=np.array([past_at.get(c, -1) for c in future_c], dtype=np.int64),
                future_popular=np.array([popular.get(c, MISSING) for c in future_c], dtype=np.int64),
                order_len=len(order)))

    def compute(self, input_weights, answer_weights):
        """{성향: {users, rate, se, personal, popular, clusters}} — 가중치는 ACTIONS 순서"""
        w_in, w_out = np.array(input_weights, dtype=np.float64), np.array(answer_weights, dtype=np.float64)
        acc = defaultdict(lambda: {"n": 0, "rate": 0.0, "rate2": 0.0, "personal": 0.0, "popular": 0.0, "clusters": 0.0})
        for u in self.users:
            y = u.future @ w_out
            total = y.sum()
            if total <= 0:
                continue
            keep = y > 0
            y = (y[keep] / total)[:, None]
            score = u.past @ w_in
            ranked = np.argsort(-score, kind="stable")[:N_MAX]
            ranked = ranked[score[ranked] > 0]
            ranked_pos = u.past_pos[ranked]
            taken = np.minimum(NS, len(ranked))
            in_order = np.concatenate([[0], np.cumsum(ranked_pos < MISSING)])[taken]
            n_explore = np.minimum(EXPLORE_CLUSTERS, u.order_len - in_order)
            clusters = taken + n_explore

            rank_of = np.full(len(u.past) + 1, MISSING, dtype=np.int64)  # 마지막 칸: 입력에 없는 클러스터(-1)
            rank_of[ranked] = np.arange(len(ranked))
            is_personal = NS > rank_of[u.future_past[keep]][:, None]
            pos = u.future_pos[keep][:, None]
            before = np.concatenate([np.zeros((len(pos), 1), dtype=np.int64), np.cumsum(ranked_pos < pos, axis=1)], axis=1)[:, taken]
            is_explore = (pos < MISSING) & (pos - before < n_explore)
            is_popular = clusters > u.future_popular[keep][:, None]

            rate = ((is_personal | is_explore) * y).sum(axis=0)
            a = acc[u.label]
            a["n"] += 1
            a["rate"] = a["rate"] + rate
            a["rate2"] = a["rate2"] + rate ** 2
            a["personal"] = a["personal"] + (is_personal * y).sum(axis=0)
            a["popular"] = a["popular"] + (is_popular * y).sum(axis=0)
            a["clusters"] = a["clusters"] + clusters
        labels = {}
        for label, a in acc.items():
            n = a["n"]
            mean = a["rate"] / n
            labels[label] = {"users": n, "rate": mean.round(4).tolist(),
                             "se": (np.sqrt(np.maximum(a["rate2"] / n - mean ** 2, 0)) / n ** 0.5).round(4).tolist(),
                             "personal": (a["personal"] / n).round(4).tolist(), "popular": (a["popular"] / n).round(4).tolist(),
                             "clusters": (a["clusters"] / n).round(1).tolist()}
        return {"uniqueUsers": sum(v["users"] for v in labels.values()), "labels": labels}

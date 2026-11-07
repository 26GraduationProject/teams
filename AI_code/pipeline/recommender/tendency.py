"""
유저 성향 분석 → 클러스터 배분 결정 → 추천 피드 N개 (기본 500개, K=1000)

성향:
    입력 = 기본 정보(유형·성별·지역·분야·페이) + 총 행동 수 + K=1000 상위 20/50개 클러스터 점유율(S20, S50)
    행동이 적으면 점유율이 자동으로 100%에 가까우므로 활동량 구간을 먼저 나누고,
    30회 이상 유저만 같은 구간 안의 상대 순위(하위 1/3, 상위 1/3)로 집중/보통/분산을 판단

배분 (TENDENCY_POLICY): 개인 선호 클러스터 수(상위 40개) + 성향별 탐색 비율
    개인 몫 = 유저 행동 상위 40개, 비율은 점유율의 제곱근에 비례 (클러스터당 최대 15%)
    탐색 몫 = 개인 상위 밖에서 고름 (EXPLORE_MODE). 행동이 없으면 같은 유형 인기로 대체
        popular: 같은 유형 유저의 행동이 많은 클러스터
        nearest: 유저 취향 벡터와 가까운 클러스터
        hybrid : 위 둘의 표준화 점수 합
    연락·전환율은 쓰지 않음 (행동과 기본 정보만 사용)

수치(구간, 탐색 비율, 15%)는 검증으로 맞춘 값이 아니라 초기값
"""

import bisect
from collections import Counter, defaultdict

import numpy as np

from pipeline.recommender.features import user_vector
from pipeline.recommender.recommend import ClusterMixRecommender

K = 1000
ACTIVITY_TIERS = [(30, 100, "30~99회"), (100, 300, "100~299회"), (300, 1000, "300~999회"), (1000, float("inf"), "1000회+")]
PREFERRED_CLUSTERS = 40  # K=1000 상위 40개를 유저의 유의미한 선호로 판단 (임베딩은 SigLIP 2로 확정)
TENDENCY_POLICY = {
    "탐색형": {"clusters": PREFERRED_CLUSTERS, "explore": 0.7},   # 행동 10회 미만: 취향 정보가 거의 없음
    "소량형": {"clusters": PREFERRED_CLUSTERS, "explore": 0.4},   # 행동 10~29회
    "집중형": {"clusters": PREFERRED_CLUSTERS, "explore": 0.1},
    "보통형": {"clusters": PREFERRED_CLUSTERS, "explore": 0.15},
    "분산형": {"clusters": PREFERRED_CLUSTERS, "explore": 0.2},
}
EXPLORE_CLUSTERS = 50
MAX_CLUSTER_RATIO = 0.15
EXPLORE_MODE = "hybrid"  # 검증(10/1~10/13)으로 선택, eval_explore.py


def capped_ratios(weights, total, cap):
    """weights를 합 total로 정규화하되 한 칸이 cap을 넘지 않게 나머지로 재분배"""
    w = np.array(weights, dtype=float)
    r = w / w.sum() * total
    for _ in range(20):
        over = r > cap
        if not over.any():
            break
        excess = (r[over] - cap).sum()
        r[over] = cap
        rest = ~over & (r < cap)
        if not rest.any():
            break
        r[rest] += excess * r[rest] / r[rest].sum()
    return r


class TendencyRecommender(ClusterMixRecommender):
    def __init__(self, k=K, as_of=None, ds=None, policy=None, explore_mode=EXPLORE_MODE):
        self.k = k
        self.explore_mode = explore_mode
        self.policy = policy or TENDENCY_POLICY
        super().__init__(k, as_of=as_of, ds=ds, model_file=None, match_weights={"area": 0.2, "type": 0.1, "sex": 0.0, "field": 0.0})
        # 유형 일치 점수도 연락 대신 행동 기준으로 계산
        self.stats.type_pref = {t: {o: v / sum(c.values()) for o, v in c.items()} for t, c in self.stats.type_owner_actions.items()}
        self._build_thresholds()

    def _counts(self, user_id):
        lst = self.ds.actions.get(user_id, [])
        end = bisect.bisect_left(lst, self.as_of, key=lambda r: r[0])
        return Counter(self.ds.cluster_of[f] for _, f, _ in lst[:end] if f in self.ds.cluster_of)

    @staticmethod
    def _concentration(counts):
        total = sum(counts.values())
        ranked = [v for _, v in counts.most_common()]
        s20, s50 = sum(ranked[:20]) / total, sum(ranked[:50]) / total
        return total, s20, s50

    def s40(self, user_id):
        counts = self._counts(user_id)
        total = sum(counts.values())
        return round(sum(v for _, v in counts.most_common(PREFERRED_CLUSTERS)) / total, 4) if total else None

    def _build_thresholds(self):
        """활동량 구간별 집중도(S20, S50 평균)의 1/3, 2/3 지점"""
        scores = defaultdict(list)
        for user in self.ds.actions:
            counts = self._counts(user)
            if not counts:
                continue
            total, s20, s50 = self._concentration(counts)
            for lo, hi, name in ACTIVITY_TIERS:
                if lo <= total < hi:
                    scores[name].append((s20 + s50) / 2)
        self.thresholds = {name: tuple(np.percentile(v, [100 / 3, 200 / 3])) for name, v in scores.items()}

    def tendency(self, user_id):
        ds = self.ds
        counts = self._counts(user_id)
        info = {
            "type": ds.type_of.get(user_id), "sex": ds.sex_of.get(user_id), "pay": ds.pay_of.get(user_id),
            "areas": len(ds.area_of.get(user_id, ())), "fields": len(ds.field_of.get(user_id, ())),
        }
        if not counts:
            return {**info, "totalActions": 0, "s20": None, "s50": None, "tier": "10회 미만", "label": "탐색형", **self.policy["탐색형"]}
        total, s20, s50 = self._concentration(counts)
        label, tier = None, None
        if total < 10:
            label, tier = "탐색형", "10회 미만"
        elif total < 30:
            label, tier = "소량형", "10~29회"
        else:
            tier = next(name for lo, hi, name in ACTIVITY_TIERS if lo <= total < hi)
            low, high = self.thresholds[tier]
            score = (s20 + s50) / 2
            label = "분산형" if score < low else "집중형" if score >= high else "보통형"
        return {**info, "totalActions": total, "s20": round(s20, 4), "s50": round(s50, 4), "tier": tier, "label": label, **self.policy[label]}

    def _popular(self, user_id):
        return self.stats.type_actions.get(self.ds.type_of.get(user_id)) or Counter(self.stats.views)

    def _explore_order(self, user_id):
        """(탐색 순서대로 정렬한 전체 클러스터, 취향 벡터 여부)"""
        popular = self._popular(user_id)
        uvec = user_vector(self.ds, user_id, self.as_of) if self.explore_mode != "popular" else None
        if uvec is None:
            return [c for c, _ in popular.most_common()], False
        ids = self.table.ids
        score = self.table.centroids @ uvec
        if self.explore_mode == "hybrid":
            pop = np.log1p(np.array([popular[int(c)] for c in ids], dtype=float))
            score = (score - score.mean()) / (score.std() + 1e-9) + (pop - pop.mean()) / (pop.std() + 1e-9)
        return [int(ids[i]) for i in np.argsort(-score)], True

    def _explore_clusters(self, user_id, exclude):
        """탐색 클러스터와 배분 가중치"""
        order, personalized = self._explore_order(user_id)
        chosen = [c for c in order if c not in exclude][:EXPLORE_CLUSTERS]
        if not personalized:
            popular = self._popular(user_id)
            return chosen, [popular[c] for c in chosen]
        return chosen, [1 / (rank + 1) ** 0.5 for rank in range(len(chosen))]

    def mix(self, user_id, top=None):
        """[{clusterId, ratio, source}] 성향에 맞춘 배분. source: personal(개인 상위) / explore(유형별 인기)"""
        memo = self._mix_memo.get(user_id)
        if memo is not None:
            return [dict(m) for m in memo]
        t = self.tendency(user_id)
        counts = self._counts(user_id)
        personal = [c for c, _ in counts.most_common(t["clusters"])]
        explore, explore_weights = self._explore_clusters(user_id, set(personal))
        explore_share = t["explore"] if personal else 1.0
        if not explore:
            explore_share = 0.0
        out = []
        if personal:
            shares = capped_ratios([counts[c] ** 0.5 for c in personal], 1 - explore_share, MAX_CLUSTER_RATIO)
            out += [{"clusterId": int(c), "ratio": float(r), "source": "personal"} for c, r in zip(personal, shares)]
        if explore:
            shares = capped_ratios(explore_weights, explore_share, MAX_CLUSTER_RATIO)
            out += [{"clusterId": int(c), "ratio": float(r), "source": "explore"} for c, r in zip(explore, shares)]
        self._mix_memo[user_id] = out
        return [dict(m) for m in out]

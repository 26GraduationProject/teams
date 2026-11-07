"""
유저 → 클러스터 배분 비율 → 피드 (pipeline/recommender/train.py로 학습한 모델 사용)

채택 (2026-11-07): AI 모델 (연락 데이터 사용, v2) · 10월까지 학습한 mix_k1000_v2_oct (train_october.py)
    SigLIP 2 · K=1000 · 모델 비율 상위 50개 클러스터 → 피드 500개 · adopted_recommender()로 생성
    클러스터 안 순위: 최신순 (2026-11-07 변경). 10/31 시점 → 11/7 연락 648명 비교에서 취향순(유사도 + 인기 + 지역·유형)보다
    목록 500개에 든 실제 연락 상대가 0.77 → 1.08명, 지금 앱 최신순(0.76명)보다도 높음. 피드 나이 중앙값 107일 → 8일
    → 피드는 클러스터 ID만 있으면 후보가 됨 (임베딩 벡터는 유저 취향 입력 계산에만 필요)
    배분의 source: personal = 시점 전에 반응한 적 있는 클러스터, explore = 처음 보는 클러스터 (표시용, 배분에는 안 씀)

제외: 삭제·성인물·미완료 피드, 비정상 계정, 다른 언어 작성자, 유저 본인, 이미 연락한 상대, 이미 반응한 피드
클러스터 안 순위: 취향 벡터 유사도 + 조회 인기 (가중치는 검증으로 맞춘 값이 아니라 초기값)

실행: python pipeline/recommender/recommend.py --user 20202
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import argparse
import bisect
import json
from collections import Counter, defaultdict
from datetime import datetime

import lightgbm as lgb
import numpy as np

from pipeline.recommender.data import OUT_DIR, load_dataset
from pipeline.recommender.features import SnapshotStats, build_cluster_table, user_rows, user_vector


MIX_TOP = 20
FEED_COUNT = 50
MAX_PER_OWNER = 2      # 한 작성자의 피드가 목록을 채우지 않도록 제한
POPULARITY_WEIGHT = 0.1  # 클러스터 안 순위 = 취향 유사도 + 조회 인기 (0~0.1) + 사람 조건 일치
MODEL_DIR_NAME = "mix_k{k}_v2"
MATCH_KEYS = ("area", "type", "sex", "field")
ADOPTED_K = 1000
ADOPTED_MODEL_DIR = "mix_k1000_v2_oct"
ADOPTED_CLUSTERS = 50
ADOPTED_FEEDS = 500
ADOPTED_MATCH_WEIGHTS = {key: 0.0 for key in MATCH_KEYS}  # 클러스터 안이 최신순이라 사용 안 함


def allocate_slots(ratios, n):
    """비율대로 n칸 배분 (최대 나머지 방식)"""
    exact = [r * n for r in ratios]
    slots = [int(x) for x in exact]
    order = sorted(range(len(ratios)), key=lambda i: exact[i] - slots[i], reverse=True)
    for i in order[:n - sum(slots)]:
        slots[i] += 1
    return slots


class ClusterMixRecommender:
    def __init__(self, k=500, as_of=None, ds=None, model_file="model.txt", match_weights=None, model_dir_name=MODEL_DIR_NAME):
        model_dir = os.path.join(OUT_DIR, model_dir_name.format(k=k))
        self.model = lgb.Booster(model_file=os.path.join(model_dir, model_file)) if model_file else None  # 규칙 기반 배분은 모델 없음
        config = os.path.join(model_dir, "rec_config.json")
        if match_weights is None and os.path.exists(config):
            with open(config, encoding="utf-8") as f:
                match_weights = json.load(f)["matchWeights"]
        self.match_weights = match_weights or {key: 0.0 for key in MATCH_KEYS}
        self._mix_memo = {}
        self.temperature = 1.0
        metrics = os.path.join(model_dir, "metrics.json")
        if model_file and os.path.exists(metrics):  # 없으면 온도 1 (순위는 온도와 무관, 비율만 달라짐)
            with open(metrics, encoding="utf-8") as f:
                self.temperature = json.load(f)["temperature"]
        self.ds = ds or load_dataset(k)
        self.table = build_cluster_table(self.ds)
        self.as_of = as_of or datetime.now()
        self.stats = SnapshotStats(self.ds, self.as_of)
        self.max_views = np.log1p(max(self.stats.feed_views.values(), default=1))
        members = defaultdict(list)
        for fid, cid in self.ds.cluster_of.items():
            created = self.ds.created_of.get(fid)
            if fid in self.ds.eligible_lang and fid in self.ds.row_of and created is not None and created < self.as_of:
                members[cid].append(fid)
        self.members = dict(members)
        self.contacted_by = defaultdict(set)
        for (u, t), ts in self.ds.first_contact.items():
            if ts < self.as_of:
                self.contacted_by[u].add(t)
                self.contacted_by[t].add(u)

    def mix(self, user_id, top=MIX_TOP):
        """[{clusterId, ratio}] 상위 top개, 비율 합 1"""
        memo = self._mix_memo.get((user_id, top))
        if memo is not None:
            return [dict(m) for m in memo]
        r = user_rows(self.ds, self.table, self.stats, user_id)
        scores = self.model.predict(r.X) / self.temperature
        p = np.exp(scores - scores.max())
        order = np.argsort(-p)[:top]
        total = p[order].sum()
        out = [{"clusterId": r.clusters[i], "ratio": round(float(p[i] / total), 4),
                "source": "personal" if r.counts[i] > 0 else "explore"} for i in order]
        self._mix_memo[(user_id, top)] = out
        return [dict(m) for m in out]

    def _match_score(self, user_id, fids):
        """각 피드 작성자와 유저의 조건 일치 점수 (가중치는 검증 시점으로 결정, rec_config.json)"""
        ds, w = self.ds, self.match_weights
        if not any(w.values()):
            return np.zeros(len(fids))
        my_areas, my_fields = ds.area_of.get(user_id, set()), ds.field_of.get(user_id, set())
        my_type = ds.type_of.get(user_id)
        type_pref = self.stats.type_pref.get(my_type, {})
        sex_pref = self.stats.sex_pref.get((my_type, ds.sex_of.get(user_id)), {})
        out = np.zeros(len(fids))
        for i, f in enumerate(fids):
            o = ds.owner_of.get(f)
            out[i] = (w["area"] * bool(my_areas & ds.area_of.get(o, set()))
                      + w["type"] * type_pref.get(ds.type_of.get(o), 0)
                      + w["sex"] * sex_pref.get(ds.sex_of.get(o), 0)
                      + w["field"] * bool(my_fields & ds.field_of.get(o, set())))
        return out

    def seen_feeds(self, user_id):
        lst = self.ds.actions.get(user_id, [])
        return {f for _, f, _ in lst[:bisect.bisect_left(lst, self.as_of, key=lambda r: r[0])]}

    def _allowed(self, user_id):
        ds, seen = self.ds, self.seen_feeds(user_id)
        blocked = self.contacted_by.get(user_id, set()) | {user_id}
        language = ds.language_of.get(user_id)
        return lambda f: (f not in seen and ds.owner_of.get(f) not in blocked
                          and (language is None or ds.eligible_lang.get(f) == language))

    def _ranked_in_cluster(self, cid, uvec, allowed, user_id=None):
        fids = [f for f in self.members.get(cid, []) if allowed(f)]
        if not fids:
            return []
        pop = np.log1p([self.stats.feed_views[f] for f in fids]) / max(self.max_views, 1e-9)
        sim = self.ds.embeddings[[self.ds.row_of[f] for f in fids]] @ uvec if uvec is not None else np.zeros(len(fids))
        score = sim + POPULARITY_WEIGHT * pop + self._match_score(user_id, fids)
        return [(fids[i], float(score[i])) for i in np.argsort(-score)]

    def recommend(self, user_id, n=FEED_COUNT, top=MIX_TOP, max_per_owner=MAX_PER_OWNER):
        """유저의 클러스터 비율대로 안 본 피드 n개 선정 → {"mix": [...], "feeds": [...]}"""
        mix = self.mix(user_id, top)
        uvec = user_vector(self.ds, user_id, self.as_of)
        allowed = self._allowed(user_id)
        slots = allocate_slots([m["ratio"] for m in mix], n)
        ranked = {m["clusterId"]: self._ranked_in_cluster(m["clusterId"], uvec, allowed, user_id) for m in mix}
        pointer = {c: 0 for c in ranked}
        owners = Counter()
        chosen = {c: [] for c in ranked}

        def take(cid, count):
            got = 0
            items = ranked[cid]
            while got < count and pointer[cid] < len(items):
                fid, score = items[pointer[cid]]
                pointer[cid] += 1
                if owners[self.ds.owner_of.get(fid)] >= max_per_owner:
                    continue
                owners[self.ds.owner_of.get(fid)] += 1
                chosen[cid].append((fid, score))
                got += 1
            return got

        short = 0
        for m, want in zip(mix, slots):
            short += want - take(m["clusterId"], want)
        for m in mix:  # 피드가 모자란 칸은 비율이 큰 클러스터부터 채움
            if short <= 0:
                break
            short -= take(m["clusterId"], short)

        # 큰 클러스터가 앞에 몰리지 않고 비율대로 섞이게 배치
        feeds = []
        for m in mix:
            items = chosen[m["clusterId"]]
            m["slots"] = len(items)
            for i, (fid, score) in enumerate(items):
                feeds.append({"feedId": int(fid), "clusterId": m["clusterId"], "score": round(score, 4),
                              "_pos": (i + 0.5) / len(items)})
        feeds.sort(key=lambda x: x.pop("_pos"))
        return {"userId": user_id, "mix": mix, "feeds": feeds}


class AdoptedRecommender(ClusterMixRecommender):
    """채택한 추천: AI 모델 배분 상위 50개 → 클러스터마다 최신 피드로 채워 500개"""

    def __init__(self, as_of=None, ds=None):
        super().__init__(ADOPTED_K, as_of=as_of, ds=ds, model_file="model.txt", match_weights=ADOPTED_MATCH_WEIGHTS,
                         model_dir_name=ADOPTED_MODEL_DIR)
        # 후보: 클러스터가 정해진 추천 가능 피드 (임베딩 유무와 무관), 클러스터별 최신순으로 미리 정렬
        members = defaultdict(list)
        for fid, cid in self.ds.cluster_of.items():
            created = self.ds.created_of.get(fid)
            if fid in self.ds.eligible_lang and created is not None and created < self.as_of:
                members[cid].append(fid)
        self.members = {c: sorted(v, key=lambda f: self.ds.created_of[f], reverse=True) for c, v in members.items()}

    def _ranked_in_cluster(self, cid, uvec, allowed, user_id=None):
        """클러스터 안 최신순. score = 작성 후 지난 일수 (표시용)"""
        return [(f, round((self.as_of - self.ds.created_of[f]).total_seconds() / 86400, 2)) for f in self.members.get(cid, []) if allowed(f)]

    def mix(self, user_id, top=ADOPTED_CLUSTERS):
        return super().mix(user_id, top)

    def recommend(self, user_id, n=ADOPTED_FEEDS, top=ADOPTED_CLUSTERS, max_per_owner=MAX_PER_OWNER):
        return super().recommend(user_id, n, top, max_per_owner)


def adopted_recommender(as_of=None, ds=None):
    return AdoptedRecommender(as_of=as_of, ds=ds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", type=int, required=True)
    parser.add_argument("--n", type=int, default=ADOPTED_FEEDS)
    args = parser.parse_args()
    result = adopted_recommender().recommend(args.user, args.n)
    for m in result["mix"]:
        print(f"#{m['clusterId']:<5d} {m['ratio']:.1%} → {m['slots']}개")
    print("피드:", [f["feedId"] for f in result["feeds"]])

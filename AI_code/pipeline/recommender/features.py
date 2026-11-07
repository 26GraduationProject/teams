"""
(유저, 클러스터) 특징 — 스냅샷 시점 s 이전의 데이터만 사용 (미래 정보 누수 방지)

한 유저의 후보 클러스터 = 전체 클러스터 (일부만 후보로 두면 후보 밖 연락을 영영 맞힐 수 없음)
정답 = s 이후 horizon 동안의 연락이 클러스터별로 나뉜 비율 (합 1)
"""

import bisect
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from pipeline.cluster_scoring import multipliers_from_rows

ACTIONS = ["view", "like", "comment", "scrap"]
ACTION_WEIGHT = {"view": 1.0, "like": 2.0, "comment": 3.0, "scrap": 3.0}
USER_TYPES = ["photo", "model", "beauty", "company", "normal"]
SEXES = ["female", "male", "nonBinary"]
PAYS = ["free", "pay", "all"]

FEATURES = [
    *[f"log_{a}" for a in ACTIONS], "share", "rank_pct",
    "log_recent14", "log_recent30", "log_days_since_last",
    "cos_user", "cos_recent", "past_contact_share", "log_past_contacts",
    "log_cluster_views", "log_cluster_contacts", "conversion_multiplier", "global_contact_share", "type_contact_share",
    "log_user_actions", "log_user_clusters", "log_user_contacts", "user_type",
    # 사람 조건: 클러스터에 피드를 올린 작성자들의 구성과 이 유저의 일치 정도
    "area_match", "field_match", "pay_match", "same_sex_share", "owner_female_share",
    "owner_model_share", "owner_photo_share", "owner_beauty_share", "owner_company_share", "type_target_match",
    "user_sex", "user_pay",
]


@dataclass
class ClusterTable:
    ids: np.ndarray
    index: dict
    centroids: np.ndarray  # L2 정규화


def build_cluster_table(ds):
    grouped = defaultdict(list)
    for fid, cid in ds.cluster_of.items():
        row = ds.row_of.get(fid)
        if row is not None:
            grouped[cid].append(row)
    ids = np.array(sorted(grouped))
    centroids = np.stack([ds.embeddings[grouped[c]].mean(axis=0) for c in ids])
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-9
    return ClusterTable(ids=ids, index={int(c): i for i, c in enumerate(ids)}, centroids=centroids)


class SnapshotStats:
    """시점 s 이전 전체 통계"""

    def __init__(self, ds, s):
        self.s = s
        views, contacts = Counter(), Counter()
        self.feed_views = Counter()
        self.type_actions = defaultdict(Counter)        # 유저 유형 → 클러스터별 행동 수
        self.type_owner_actions = defaultdict(Counter)  # 유저 유형 → 피드 작성자 유형별 행동 수
        type_contacts = defaultdict(Counter)
        for user, lst in ds.actions.items():
            end = bisect.bisect_left(lst, s, key=lambda r: r[0])
            utype = ds.type_of.get(user)
            for ts, fid, action in lst[:end]:
                cid = ds.cluster_of.get(fid)
                if cid is not None:
                    self.type_actions[utype][cid] += 1
                self.type_owner_actions[utype][ds.type_of.get(ds.owner_of.get(fid))] += 1
                if action == "view":
                    self.feed_views[fid] += 1
                    if fid in ds.cluster_of:
                        views[ds.cluster_of[fid]] += 1
        self.user_contacts = defaultdict(Counter)
        for u, fid, ts, _ in ds.events:
            c = ds.cluster_of.get(fid)
            if ts < s and c is not None:
                contacts[c] += 1
                type_contacts[ds.type_of.get(u)][c] += 1
                self.user_contacts[u][c] += 1
        self.views, self.contacts, self.type_contacts = views, contacts, type_contacts

        # 클러스터별 작성자 구성 (s 이전 피드 기준)
        comp = defaultdict(lambda: defaultdict(Counter))
        n_feeds = Counter()
        for fid, c in ds.cluster_of.items():
            created = ds.created_of.get(fid)
            if created is None or created >= s:
                continue
            owner = ds.owner_of.get(fid)
            n_feeds[c] += 1
            comp[c]["type"][ds.type_of.get(owner)] += 1
            comp[c]["sex"][ds.sex_of.get(owner)] += 1
            comp[c]["pay"][ds.pay_of.get(owner)] += 1
            comp[c]["area"].update(ds.area_of.get(owner, ()))
            comp[c]["field"].update(ds.field_of.get(owner, ()))
        self.composition = {c: {key: {v: n / n_feeds[c] for v, n in cnt.items()} for key, cnt in d.items()} for c, d in comp.items()}

        # 유저 조건 → 연락 상대 조건 선호 (s 이전 연락 기준)
        type_pref, sex_pref = defaultdict(Counter), defaultdict(Counter)
        for u, _, ts, target in ds.events:
            if ts < s:
                type_pref[ds.type_of.get(u)][ds.type_of.get(target)] += 1
                sex_pref[(ds.type_of.get(u), ds.sex_of.get(u))][ds.sex_of.get(target)] += 1
        normalize = lambda cnt: {k: v / sum(cnt.values()) for k, v in cnt.items()}
        self.type_pref = {k: normalize(v) for k, v in type_pref.items()}
        self.sex_pref = {k: normalize(v) for k, v in sex_pref.items()}
        self.total_contacts = max(1, sum(contacts.values()))
        rows = [{"clusterId": c, "views": views[c], "10분": contacts[c]} for c in set(views) | set(contacts)]
        self.multiplier = multipliers_from_rows(rows)


@dataclass
class UserRows:
    user: int
    clusters: list
    X: np.ndarray
    counts: np.ndarray
    popular: np.ndarray
    type_popular: np.ndarray
    multiplier: np.ndarray


def user_vector(ds, user, s):
    """s 이전 행동의 임베딩 가중 평균 (행동 기록이 없으면 None)"""
    lst = ds.actions.get(user, [])
    past = lst[:bisect.bisect_left(lst, s, key=lambda r: r[0])]
    rows = [(ds.row_of[f], ACTION_WEIGHT[a]) for _, f, a in past if f in ds.row_of]
    if not rows:
        return None
    w = np.array([x[1] for x in rows], dtype=np.float32)[:, None]
    v = (ds.embeddings[[x[0] for x in rows]] * w).sum(axis=0)
    return v / (np.linalg.norm(v) + 1e-9)


def user_rows(ds, table, stats, user):
    """유저 × 전체 클러스터 특징 행렬"""
    lst = ds.actions.get(user, [])
    end = bisect.bisect_left(lst, stats.s, key=lambda r: r[0])
    past = lst[:end]
    day = lambda ts: (stats.s - ts).total_seconds() / 86400

    counts = defaultdict(Counter)
    recent14, recent30, last_seen = Counter(), Counter(), {}
    rows, weights = [], []
    for ts, fid, action in past:
        c = ds.cluster_of.get(fid)
        row = ds.row_of.get(fid)
        if c is None or row is None:
            continue
        counts[c][action] += 1
        d = day(ts)
        if d <= 14:
            recent14[c] += 1
        if d <= 30:
            recent30[c] += 1
        last_seen[c] = d
        rows.append(row)
        weights.append(ACTION_WEIGHT[action])

    if rows:
        arr = ds.embeddings[rows]
        w = np.array(weights, dtype=np.float32)[:, None]
        uvec = (arr * w).sum(axis=0)
        uvec /= np.linalg.norm(uvec) + 1e-9
        rvec = arr[-20:].mean(axis=0)
        rvec /= np.linalg.norm(rvec) + 1e-9
        sim, rsim = table.centroids @ uvec, table.centroids @ rvec
    else:
        sim = rsim = np.zeros(len(table.ids), dtype=np.float32)

    cands = [int(c) for c in table.ids]

    totals = {c: sum(v.values()) for c, v in counts.items()}
    total = sum(totals.values())
    rank = {c: i for i, c in enumerate(sorted(totals, key=lambda c: -totals[c]))}
    my_contacts = stats.user_contacts.get(user, Counter())
    my_total = sum(my_contacts.values())
    utype = ds.type_of.get(user)
    type_c = stats.type_contacts.get(utype, Counter())
    type_total = max(1, sum(type_c.values()))
    type_code = USER_TYPES.index(utype) if utype in USER_TYPES else len(USER_TYPES)
    my_areas, my_fields = ds.area_of.get(user, ()), ds.field_of.get(user, ())
    my_sex, my_pay = ds.sex_of.get(user), ds.pay_of.get(user)
    sex_code = SEXES.index(my_sex) if my_sex in SEXES else len(SEXES)
    pay_code = PAYS.index(my_pay) if my_pay in PAYS else len(PAYS)
    my_type_pref = stats.type_pref.get(utype, {})

    X = np.zeros((len(cands), len(FEATURES)), dtype=np.float32)
    count_vec = np.zeros(len(cands), dtype=np.float32)
    for i, c in enumerate(cands):
        ci = counts.get(c, Counter())
        idx = table.index[c]
        comp = stats.composition.get(c, {})
        types, sexes, pays = comp.get("type", {}), comp.get("sex", {}), comp.get("pay", {})
        areas, fields = comp.get("area", {}), comp.get("field", {})
        X[i] = [
            *[np.log1p(ci[a]) for a in ACTIONS],
            totals.get(c, 0) / total if total else 0,
            1 - rank[c] / max(1, len(rank)) if c in rank else 0,
            np.log1p(recent14[c]), np.log1p(recent30[c]), np.log1p(last_seen.get(c, 365)),
            sim[idx], rsim[idx],
            my_contacts[c] / my_total if my_total else 0, np.log1p(my_contacts[c]),
            np.log1p(stats.views[c]), np.log1p(stats.contacts[c]),
            stats.multiplier.get(c, 1.0), stats.contacts[c] / stats.total_contacts, type_c[c] / type_total,
            np.log1p(total), np.log1p(len(counts)), np.log1p(my_total), type_code,
            min(1.0, sum(areas.get(a, 0) for a in my_areas)), min(1.0, sum(fields.get(x, 0) for x in my_fields)),
            1.0 if my_pay in (None, "all") else pays.get(my_pay, 0) + pays.get("all", 0),
            sexes.get(my_sex, 0), sexes.get("female", 0),
            types.get("model", 0), types.get("photo", 0), types.get("beauty", 0), types.get("company", 0),
            sum(share * my_type_pref.get(t, 0) for t, share in types.items()),
            sex_code, pay_code,
        ]
        count_vec[i] = totals.get(c, 0)
    return UserRows(
        user=user, clusters=cands, X=X, counts=count_vec,
        popular=np.array([stats.contacts[c] for c in cands], dtype=np.float32),
        type_popular=np.array([type_c[c] for c in cands], dtype=np.float32),
        multiplier=np.array([stats.multiplier.get(c, 1.0) for c in cands], dtype=np.float32),
    )


def future_behavior_labels(ds, s, until, min_actions=5):
    """{유저: {클러스터: 비율}} — s 이후 행동(조회·좋아요·댓글·스크랩, 가중치 1)의 클러스터 비율"""
    out = {}
    for u, lst in ds.actions.items():
        lo = bisect.bisect_left(lst, s, key=lambda r: r[0])
        hi = bisect.bisect_left(lst, until, key=lambda r: r[0])
        if hi - lo < min_actions:
            continue
        cnt = Counter(ds.cluster_of[f] for _, f, _ in lst[lo:hi] if f in ds.cluster_of)
        total = sum(cnt.values())
        if total:
            out[u] = {c: v / total for c, v in cnt.items()}
    return out


def future_labels(ds, s, until):
    """{유저: {클러스터: 비율}} — 연락 1건의 무게 1을 그 연락에 연결된 피드들에 나눠 줌"""
    per_contact = defaultdict(list)
    for u, fid, ts, target in ds.events:
        if s <= ts < until:
            per_contact[(u, target)].append(fid)
    out = defaultdict(Counter)
    for (u, _), fids in per_contact.items():
        for fid in fids:
            c = ds.cluster_of.get(fid)
            if c is not None:
                out[u][c] += 1 / len(fids)
    return {u: {c: v / sum(cnt.values()) for c, v in cnt.items()} for u, cnt in out.items()}

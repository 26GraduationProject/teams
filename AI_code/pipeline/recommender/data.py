"""
추천 모델 입력 데이터: DB 원본(필요한 컬럼만, 내용 컬럼 제외) + 로컬 임베딩/클러스터

연락 정답: 첫 연락 10분 전 안에 받는 사람의 피드를 봤으면 "그 피드를 보고 연락했다"로 간주
DB 원본은 CACHE에 저장해 재사용 (refresh=True일 때만 다시 조회)
피드 조회: userFeedLog는 2026-10-02에 멈춤 → 이후는 userActionLog의 feedDetail/main/view로 이어 붙임
           (겹치는 기간 (유저, 피드) 일치율 99.9% 확인)
"""

import bisect
import json
import os
import pickle
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np
from dotenv import load_dotenv

from pipeline import paths
from utils.Mysql import Mysql

load_dotenv()

OUT_DIR = os.path.join(paths.OUTPUT, "recommender")
CACHE = os.path.join(OUT_DIR, "raw_cache.pkl")
PROFILE_CACHE = os.path.join(OUT_DIR, "profile_cache.pkl")
WINDOW = timedelta(minutes=10)
EMBEDDING_MODEL_ID = 3   # SigLIP 2
CONTACT_TYPES = ["normal", "image", "emoji", "video", "recruit", "feedDetail", "userDetail", "recruitDetail",
                 "scrapBookList", "studioDetail", "communityDetail", "campaignDetail", "jobPostingDetail"]


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def _fetch(mysql, label, query, params=None):
    mysql.ensure_connection()
    mysql.cursor.execute(query, params or ())
    rows = mysql.cursor.fetchall()
    log(f"  - {label}: {len(rows):,}행")
    return rows


def _fetch_action_log_views(mysql, after):
    """after 이후의 피드 조회. userActionLog는 시각 인덱스가 없어 PK를 이분 탐색해 범위를 좁힘"""
    mysql.cursor.execute("SELECT MIN(userActionLogId), MAX(userActionLogId) FROM userActionLog")
    lo, hi = mysql.cursor.fetchone()
    while lo < hi:
        mid = (lo + hi) // 2
        mysql.cursor.execute("SELECT createdAt FROM userActionLog WHERE userActionLogId >= %s ORDER BY userActionLogId LIMIT 1", (mid,))
        if mysql.cursor.fetchone()[0] > after:
            hi = mid
        else:
            lo = mid + 1
    return _fetch(mysql, "조회 (userActionLog)", """SELECT userId, targetId, createdAt FROM userActionLog
        WHERE userActionLogId >= %s AND location='feedDetail' AND target='main' AND action='view'
          AND userId IS NOT NULL AND targetId IS NOT NULL""", (lo,))


def load_raw(refresh=False, cache=CACHE):
    """cache: 저장 위치 (실서비스 비교는 raw_cache_live.pkl을 따로 써서 기존 분석 결과가 바뀌지 않게 함)"""
    if os.path.exists(cache) and not refresh:
        log(f"DB 원본 캐시 사용: {cache}")
        with open(cache, "rb") as f:
            return pickle.load(f)
    log("DB 원본 조회")
    mysql = Mysql()
    try:
        marks = ",".join(["%s"] * len(CONTACT_TYPES))
        raw = {
            "views": _fetch(mysql, "조회", "SELECT userId, feedId, createdAt FROM userFeedLog"),
            "likes": _fetch(mysql, "좋아요", "SELECT userId, feedId, createdAt FROM feedRecommend"),
            "comments": _fetch(mysql, "댓글", "SELECT userId, feedId, createdAt FROM feedComment WHERE isDelete='false'"),
            "scraps": _fetch(mysql, "스크랩", """SELECT sb.userId, sbl.targetId, sbl.createdAt FROM scrapBookList sbl
                JOIN scrapBook sb ON sb.scrapBookId = sbl.scrapBookId WHERE sbl.type='feed'"""),
            "pairs": _fetch(mysql, "방향별 첫 메시지", f"""SELECT userId, targetId, MIN(createdAt) FROM message
                WHERE type IN ({marks}) GROUP BY userId, targetId""", CONTACT_TYPES),
            "feeds": _fetch(mysql, "피드", "SELECT feedId, userId, createdAt, isDelete FROM feed"),
            "users": _fetch(mysql, "유저 유형", "SELECT userId, type FROM user"),
            # 추천 가능 피드: 삭제·성인물·미완료 제외, 작성자 정상 계정만 (작성자 언어와 함께)
            "eligible": _fetch(mysql, "추천 가능 피드", """SELECT feed.feedId, user.languageId FROM feed
                JOIN user ON user.userId = feed.userId
                WHERE feed.isDelete='false' AND feed.isAdult='false' AND feed.state='done' AND user.accountState='normal'"""),
            "languages": _fetch(mysql, "유저 언어", "SELECT userId, languageId FROM user"),
        }
        log_end = max(r[2] for r in raw["views"])
        raw["views"] = [*raw["views"], *_fetch_action_log_views(mysql, log_end)]
    finally:
        mysql.conn.close()
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    with open(cache, "wb") as f:
        pickle.dump(raw, f)
    return raw


def load_profiles(refresh=False, cache=PROFILE_CACHE):
    """사람 조건: {userId: 값} — 현재 프로필 기준 (과거 시점 값은 DB에 없음)"""
    if os.path.exists(cache) and not refresh:
        with open(cache, "rb") as f:
            return pickle.load(f)
    log("프로필 조회")
    mysql = Mysql()
    try:
        areas = _fetch(mysql, "지역", """SELECT DISTINCT userArea.userId, city.areaId FROM userArea
            JOIN city ON city.cityId = userArea.cityId WHERE userArea.isDelete='false'""")
        fields = _fetch(mysql, "분야", "SELECT userId, fieldId FROM userField")
        sexes = _fetch(mysql, "성별", "SELECT userId, sex FROM userAuth")
        pays = _fetch(mysql, "페이 유형", "SELECT userId, payType FROM profile")
    finally:
        mysql.conn.close()
    area_of, field_of = defaultdict(set), defaultdict(set)
    for u, a in areas:
        area_of[u].add(a)
    for u, x in fields:
        field_of[u].add(x)
    profiles = {"area": dict(area_of), "field": dict(field_of), "sex": dict(sexes), "pay": dict(pays)}
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    with open(cache, "wb") as f:
        pickle.dump(profiles, f)
    return profiles


@dataclass
class Dataset:
    actions: dict          # userId → 시간순 [(ts, feedId, action)]
    events: list           # [(userId, feedId, 연락 시각, 받는 사람)] 연락으로 이어진 피드
    first_contact: dict    # (보낸 사람, 받는 사람) → 첫 메시지 시각 (방향 무관 최초 기준으로 양쪽 저장)
    owner_of: dict
    created_of: dict
    deleted: set
    type_of: dict
    row_of: dict           # feedId → 임베딩 행
    feed_ids: np.ndarray
    embeddings: np.ndarray # L2 정규화 (N, D) float32
    cluster_of: dict
    eligible_lang: dict    # 추천 가능한 feedId → 작성자 언어
    language_of: dict
    area_of: dict          # userId → 지역 집합
    field_of: dict         # userId → 분야 집합
    sex_of: dict
    pay_of: dict


def build_events(raw, window=WINDOW):
    owner_of = {f: u for f, u, _, _ in raw["feeds"]}
    first = {(u, t): ts for u, t, ts in raw["pairs"]}
    views = defaultdict(list)
    for u, f, ts in raw["views"]:
        views[u].append((ts, f))
    for lst in views.values():
        lst.sort()
    start = min(r[2] for r in raw["views"])
    end = max(r[2] for r in raw["views"])
    events = []
    for (u, t), ts in first.items():
        if u == t or not (start <= ts <= end):
            continue
        rev = first.get((t, u))
        if rev is not None and rev <= ts:
            continue
        lst = views.get(u, [])
        lo, hi = bisect.bisect_left(lst, (ts - window,)), bisect.bisect_right(lst, (ts, float("inf")))
        for f in {f for _, f in lst[lo:hi] if owner_of.get(f) == t}:
            events.append((u, f, ts, t))
    # 두 사람 사이 첫 연락 시각 (이미 연락한 상대를 후보에서 빼는 데 사용)
    contact = {}
    for (u, t), ts in first.items():
        contact[(u, t)] = min(ts, first.get((t, u), ts))
    return events, contact


def load_incremental(name):
    """batch_assign.py가 저장한 새 피드 임베딩 (incremental/*.npz) → (feedIds, 정규화 벡터)"""
    import glob
    ids, vecs = [], []
    for p in sorted(glob.glob(os.path.join(paths.embedding_dir(name), "incremental", "*.npz"))):
        z = np.load(p, allow_pickle=True)
        ids.extend(int(f.split("_")[1]) for f in z["filenames"])
        vecs.append(z["features"].astype(np.float32))
    if not ids:
        return np.zeros(0, dtype=np.int64), np.zeros((0, 0), np.float32)
    v = np.concatenate(vecs)
    v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-9
    return np.array(ids), v


def load_dataset(k=500, refresh=False, raw=None, profiles=None, incremental=False):
    """incremental=True: saved_features_all.npz 뒤에 올라온 새 피드 임베딩(incremental/)도 붙임 (운영 배치용, 실험은 기본값 그대로)"""
    raw = raw if raw is not None else load_raw(refresh)
    profiles = profiles if profiles is not None else load_profiles(refresh)
    log("연락 정답 만들기")
    events, contact = build_events(raw)
    log(f"  - 연락으로 이어진 피드: {len(events):,}건")
    actions = defaultdict(list)
    for key, name in (("views", "view"), ("likes", "like"), ("comments", "comment"), ("scraps", "scrap")):
        for u, f, ts in raw[key]:
            if ts is not None:
                actions[u].append((ts, f, name))
    for lst in actions.values():
        lst.sort(key=lambda r: r[0])

    log("임베딩·클러스터 불러오기")
    cfg = paths.MODELS[EMBEDDING_MODEL_ID]
    emb = np.load(paths.embedding_file(cfg["embedding"]), allow_pickle=True)
    feed_ids = np.array([int(f.split("_")[1]) for f in emb["filenames"]])
    vectors = emb["features"].astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-9
    if incremental:
        inc_ids, inc_vecs = load_incremental(cfg["embedding"])
        have = set(feed_ids.tolist())
        keep = [i for i, f in enumerate(inc_ids.tolist()) if f not in have and not have.add(f)]
        if keep:
            feed_ids = np.concatenate([feed_ids, inc_ids[keep]])
            vectors = np.concatenate([vectors, inc_vecs[keep]])
            log(f"  - 새 피드 임베딩 {len(keep):,}개 추가 (incremental)")
    with open(paths.result_json(EMBEDDING_MODEL_ID, k), encoding="utf-8") as f:
        cluster_of = {r["feedId"]: r["clusterId"] for r in json.load(f)["results"] if r.get("feedId") is not None}
    # 학습 이후 올라온 피드: 저장된 중심점 중 가장 가까운 클러스터로 할당 (실시간 할당과 같은 코사인 기준)
    missing = [i for i, f in enumerate(feed_ids.tolist()) if f not in cluster_of]
    if missing:
        model_dir = paths.model_k_dir(EMBEDDING_MODEL_ID, k)
        centroids = np.load(os.path.join(model_dir, "centroids.npy")).astype(np.float32)
        centroids /= np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-9
        with open(os.path.join(model_dir, "centroids_info.json"), encoding="utf-8") as f:
            cluster_ids = json.load(f)["cluster_ids"]
        nearest = np.argmax(vectors[missing] @ centroids.T, axis=1)
        cluster_of.update({int(feed_ids[i]): cluster_ids[c] for i, c in zip(missing, nearest.tolist())})
        log(f"  - 학습 이후 피드 {len(missing):,}개 클러스터 할당")
    return Dataset(
        actions=dict(actions), events=events, first_contact=contact,
        owner_of={f: u for f, u, _, _ in raw["feeds"]},
        created_of={f: c for f, _, c, _ in raw["feeds"]},
        deleted={f for f, _, _, d in raw["feeds"] if str(d).lower() == "true"},
        type_of=dict(raw["users"]),
        row_of={int(f): i for i, f in enumerate(feed_ids)},
        feed_ids=feed_ids, embeddings=vectors, cluster_of=cluster_of,
        eligible_lang=dict(raw["eligible"]), language_of=dict(raw["languages"]),
        area_of=profiles["area"], field_of=profiles["field"], sex_of=profiles["sex"], pay_of=profiles["pay"],
    )

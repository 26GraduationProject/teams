"""
피드 추천 API: 유저 ID → 추천 피드 ID (채택 모델 adopted_recommender, SigLIP 2 · K=1000 · AI 모델 v2_oct)

    GET /v1/recommend/feeds?userId=123&offset=0&limit=20
        → {"userId", "feedIds": [...], "offset", "nextOffset", "total", "source", "generatedAt", "dataUntil"}
        앱이 스크롤마다 20개씩 받는 구조에 맞춰, 유저별 목록 500개를 한 번 만들어 두고 offset으로 잘라 줌
        nextOffset이 null이면 목록 끝 (앱은 다음 요청을 offset=0, refresh=true로 보내 새 목록을 받음)
        refresh=true: 캐시를 무시하고 새로 만듦 (당겨서 새로고침)
    GET /v1/recommend/clusters?userId=123&feeds=500
        → {"userId", "clusters": [{"clusterId", "ratio", "slots"}], "total", "dataUntil"}
        클러스터와 칸 수만 줌. 백엔드가 feedCluster(K=1000)에서 클러스터별 최신 피드를 slots개씩 위에서부터 채움
        (채울 때 지킬 조건은 아래 "백엔드가 채울 때")
    GET /health → 데이터 기준 시각, 캐시 유저 수

source
    model   채택 모델 추천
    latest  데이터에 없는 유저 (데이터 기준 시각 이후 가입 등) → 최신순 (지금 앱과 같은 동작)
            모델 목록이 limit보다 적게 남으면 뒤를 최신순으로 채우고, 이때도 latest가 섞였음을 표시

백엔드가 채울 때 (feeds 엔드포인트가 하는 것과 같게)
    후보: 삭제·성인물·미완료가 아닌 피드, 정상 계정 작성자, 유저와 같은 언어
    제외: 유저 본인 피드, 이미 본(조회·좋아요·댓글·스크랩) 피드, 이미 연락한 상대의 피드
    작성자당 최대 2개 (목록 전체 기준)
    클러스터 피드가 slots보다 모자라면 비율 큰 클러스터부터 남은 칸을 더 채움

데이터: 서버 시작 시 output/recommender/raw_cache.pkl(DB 원본 캐시)과 로컬 임베딩·클러스터를 한 번 읽음 (DB 조회 없음)
        캐시 이후의 행동·새 피드는 반영되지 않으므로, 캐시를 갱신한 뒤 서버를 다시 시작해야 함
        (갱신 = data.load_raw(refresh=True) + 새 피드 임베딩 추출 + 클러스터 할당)
캐시: 유저별 목록을 CACHE_TTL 동안 메모리에 보관 (최대 CACHE_USERS명, 넘으면 오래된 것부터 삭제)
미리 만들기: 서버가 뜬 뒤 백그라운드에서 최근 WARM_DAYS일 안에 행동한 유저의 목록을 최근 행동 순으로 미리 만들어 둠
             (데이터는 다시 시작할 때까지 그대로라 이 목록은 만료 없이 씀, refresh=true면 새로 만듦)
             첫 요청 응답이 수십 ms → 1ms 수준으로 줄어듦. 진행 상황은 /health의 warm

실행: python pipeline/recommender/api.py   (127.0.0.1:8502, 요청 받기까지 약 10초, 미리 만들기는 그 뒤 백그라운드)
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import threading
import time
from collections import OrderedDict
from datetime import datetime

from fastapi import FastAPI, HTTPException, Query

from pipeline.recommender.data import log
from pipeline.recommender.recommend import ADOPTED_FEEDS, adopted_recommender

PAGE = 20
CACHE_TTL = 30 * 60
CACHE_USERS = 20000
WARM_DAYS = 30

app = FastAPI(title="inpose feed recommend")
_state = {"rec": None, "latest": None, "loadedAt": None, "dataUntil": None, "warm": {"done": 0, "total": 0, "seconds": None}}
_warm = {}               # userId → (만든 시각, feedIds, source), 미리 만든 목록 (만료 없음)
_cache = OrderedDict()   # userId → (만든 시각, feedIds, source)
_lock = threading.Lock()


def load():
    log("추천 모델·데이터 로드")
    rec = adopted_recommender()
    ds = rec.ds
    # 최신순 대체 목록: 추천 가능 피드를 언어별 작성 시각 역순으로
    latest = {}
    for f, lang in ds.eligible_lang.items():
        t = ds.created_of.get(f)
        if t is not None:
            latest.setdefault(lang, []).append((t, f))
    _state.update(rec=rec, latest={k: [f for _, f in sorted(v, reverse=True)] for k, v in latest.items()},
                  loadedAt=datetime.now(), dataUntil=max(a[-1][0] for a in ds.actions.values() if a))
    log("준비 완료")


def _latest_for(user, exclude=(), n=ADOPTED_FEEDS):
    ds = _state["rec"].ds
    lst = _state["latest"].get(ds.language_of.get(user)) or [f for v in _state["latest"].values() for f in v]
    out = []
    for f in lst:
        if f not in exclude and ds.owner_of.get(f) != user:
            out.append(int(f))
            if len(out) >= n:
                break
    return out


def _build(user):
    rec = _state["rec"]
    if user not in rec.ds.type_of:
        return _latest_for(user), "latest"
    return [f["feedId"] for f in rec.recommend(user)["feeds"]], "model"


def warm_up():
    """최근 WARM_DAYS일 안에 행동한 유저 목록을 최근 행동 순으로 미리 만듦"""
    ds = _state["rec"].ds
    since = _state["dataUntil"].timestamp() - WARM_DAYS * 86400
    users = sorted((u for u, a in ds.actions.items() if a and a[-1][0].timestamp() >= since and u in ds.type_of),
                   key=lambda u: ds.actions[u][-1][0], reverse=True)
    _state["warm"]["total"] = len(users)
    log(f"미리 만들기: 최근 {WARM_DAYS}일 행동 유저 {len(users):,}명")
    start = time.time()
    for i, u in enumerate(users, 1):
        try:
            _warm[u] = (time.time(), *_build(u))
        except Exception as e:  # 한 명 실패가 전체를 멈추지 않게
            log(f"  - {u} 실패: {e}")
        _state["warm"]["done"] = i
    _state["warm"]["seconds"] = round(time.time() - start, 1)
    log(f"미리 만들기 완료: {len(_warm):,}명, {_state['warm']['seconds']}초")


def feed_list(user, refresh=False):
    now = time.time()
    if not refresh and user in _warm:
        return _warm[user]
    with _lock:
        hit = _cache.get(user)
        if hit and not refresh and now - hit[0] < CACHE_TTL:
            _cache.move_to_end(user)
            return hit
    built = (now, *_build(user))
    if user in _warm:
        _warm[user] = built
    with _lock:
        _cache[user] = built
        _cache.move_to_end(user)
        while len(_cache) > CACHE_USERS:
            _cache.popitem(last=False)
    return built


@app.on_event("startup")
def startup():
    load()
    threading.Thread(target=warm_up, daemon=True).start()


@app.get("/health")
def health():
    return {"ok": _state["rec"] is not None, "loadedAt": _state["loadedAt"], "dataUntil": _state["dataUntil"],
            "cachedUsers": len(_cache), "warm": _state["warm"]}


@app.get("/v1/recommend/clusters")
def recommend_clusters(userId: int, feeds: int = Query(ADOPTED_FEEDS, ge=1, le=2000)):
    from pipeline.recommender.recommend import allocate_slots
    rec = _state["rec"]
    if rec is None:
        raise HTTPException(503, "로드 중")
    if userId not in rec.ds.type_of:
        raise HTTPException(404, "데이터에 없는 유저 (데이터 기준 시각 이후 가입 등) → 최신순으로 대체하세요")
    mix = rec.mix(userId)
    slots = allocate_slots([m["ratio"] for m in mix], feeds)
    return {"userId": userId, "clusters": [{"clusterId": int(m["clusterId"]), "ratio": round(m["ratio"], 4), "slots": n} for m, n in zip(mix, slots)],
            "total": feeds, "dataUntil": _state["dataUntil"]}


@app.get("/v1/recommend/feeds")
def recommend_feeds(userId: int, offset: int = Query(0, ge=0), limit: int = Query(PAGE, ge=1, le=100), refresh: bool = False):
    if _state["rec"] is None:
        raise HTTPException(503, "로드 중")
    made, ids, source = feed_list(userId, refresh)
    page = ids[offset:offset + limit]
    if len(page) < limit and source == "model":  # 모델 목록이 끝나 가면 최신순으로 채움 (이미 준 피드 제외)
        page += _latest_for(userId, exclude=set(ids), n=limit - len(page))
        source = "model+latest"
    nxt = offset + limit
    return {"userId": userId, "feedIds": page, "offset": offset, "nextOffset": nxt if nxt < len(ids) else None, "total": len(ids),
            "source": source, "generatedAt": datetime.fromtimestamp(made).isoformat(timespec="seconds"),
            "dataUntil": _state["dataUntil"]}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("RECOMMEND_API_PORT", "8502")), log_level="warning")

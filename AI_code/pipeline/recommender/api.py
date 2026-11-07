"""
피드 추천 API: 유저 ID → 추천 피드 ID (채택 모델 adopted_recommender, SigLIP 2 · K=1000 · AI 모델 v2_oct)

    GET /v1/recommend/feeds?userId=123&offset=0&limit=20
        → {"userId", "feedIds": [...], "offset", "nextOffset", "total", "source", "generatedAt", "dataUntil"}
        앱이 스크롤마다 20개씩 받는 구조에 맞춰, 유저별 목록 500개를 한 번 만들어 두고 offset으로 잘라 줌
        nextOffset이 null이면 목록 끝 (앱은 다음 요청을 offset=0, refresh=true로 보내 새 목록을 받음)
        refresh=true: 캐시를 무시하고 새로 만듦 (당겨서 새로고침)
    GET /health → 데이터 기준 시각, 캐시 유저 수

source
    model   채택 모델 추천
    latest  데이터에 없는 유저 (데이터 기준 시각 이후 가입 등) → 최신순 (지금 앱과 같은 동작)
            모델 목록이 limit보다 적게 남으면 뒤를 최신순으로 채우고, 이때도 latest가 섞였음을 표시

데이터: 서버 시작 시 output/recommender/raw_cache.pkl(DB 원본 캐시)과 로컬 임베딩·클러스터를 한 번 읽음 (DB 조회 없음)
        캐시 이후의 행동·새 피드는 반영되지 않으므로, 캐시를 갱신한 뒤 서버를 다시 시작해야 함
        (갱신 = data.load_raw(refresh=True) + 새 피드 임베딩 추출 + 클러스터 할당)
캐시: 유저별 목록을 CACHE_TTL 동안 메모리에 보관 (최대 CACHE_USERS명, 넘으면 오래된 것부터 삭제)

실행: python pipeline/recommender/api.py   (127.0.0.1:8502, 시작에 1~2분)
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

app = FastAPI(title="inpose feed recommend")
_state = {"rec": None, "latest": None, "loadedAt": None, "dataUntil": None}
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


def feed_list(user, refresh=False):
    now = time.time()
    with _lock:
        hit = _cache.get(user)
        if hit and not refresh and now - hit[0] < CACHE_TTL:
            _cache.move_to_end(user)
            return hit
    built = (now, *_build(user))
    with _lock:
        _cache[user] = built
        _cache.move_to_end(user)
        while len(_cache) > CACHE_USERS:
            _cache.popitem(last=False)
    return built


@app.on_event("startup")
def startup():
    load()


@app.get("/health")
def health():
    return {"ok": _state["rec"] is not None, "loadedAt": _state["loadedAt"], "dataUntil": _state["dataUntil"], "cachedUsers": len(_cache)}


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

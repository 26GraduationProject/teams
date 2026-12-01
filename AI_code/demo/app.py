"""
발표 데모 서버 (분석 뷰어와 별개)

    /          파이프라인 데모: 사진 업로드 → SigLIP 2 임베딩 → K=1000 클러스터 → 유저별 AI 배분 → 묶음마다 최신 피드
    /compare   최종 화면: 같은 유저에게 최신순과 AI 추천을 나란히 (기본 발표 모드, ?demo=0 설정 화면, &blur=1 사진 흐림)
    /thumb     피드 썸네일 (CloudFront 원본을 받아 output/viewer_thumbs에 저장, 분석 뷰어와 캐시 공유)

데이터: 추천 데이터(DB 원본 캐시 + 로컬 임베딩·클러스터)를 시작할 때 한 번 읽음. DB 조회 없음
비교 목록은 pipeline/recommender/feed_compare.py (분석 뷰어 /compare와 같은 코드)

실행: python demo/app.py   (127.0.0.1:8503, 데이터 로드에 약 1분, 첫 사진 업로드 전 임베딩 모델 로드 약 20초)
"""

import os
import sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import asyncio
import bisect
import hashlib
import json
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import aiohttp
import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from PIL import Image
from starlette.requests import Request

from pipeline import paths
from pipeline.recommender.feed_compare import AS_OF, METHODS, PAGE, CompareState
from utils.image_url import cdn_url

DEMO_DIR = os.path.dirname(os.path.abspath(__file__))
THUMB_DIR = os.path.join(paths.OUTPUT, "viewer_thumbs")
THUMB_SIZE = 320
MODEL_ID, K = 3, 1000            # 채택: SigLIP 2 · K=1000 (feedAiModelId=3)
MAX_UPLOAD = 15 * 1024 * 1024

app = FastAPI(title="inpose recommend demo")
_state = {"compare": None, "urls": None, "members": None, "embedder": None, "inference": None, "error": None}
_lock = threading.Lock()
_pool = ThreadPoolExecutor(max_workers=8)
_session = None


def log(msg):
    print(f"[demo {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_data():
    """추천 데이터, 피드 이미지 주소, 클러스터별 사진(중심에 가까운 순)"""
    from pipeline.recommender.data import load_dataset
    cfg = paths.MODELS[MODEL_ID]
    data = np.load(paths.embedding_file(cfg["embedding"]), allow_pickle=True)
    urls = {int(f.split("_")[1]): cdn_url(str(u)) for f, u in zip(data["filenames"], data["urls"])}  # 불러오자마자 CloudFront 주소로
    del data
    with open(paths.result_json(MODEL_ID, K), encoding="utf-8") as f:
        rows = json.load(f)["results"]
    members = defaultdict(list)
    for r in rows:
        if r.get("feedId") is not None:
            members[int(r["clusterId"])].append((r.get("distance", 9.0), int(r["feedId"])))
    for lst in members.values():
        lst.sort()
    ds = load_dataset(K)
    _state.update(urls=urls, members=dict(members), compare=CompareState(ds, urls.get))
    log(f"준비 완료: 피드 {len(urls):,}개, 비교 대상 유저 {len(_state['compare'].users):,}명")


def models():
    """임베딩 모델과 K=1000 중심점 (첫 업로드 때 한 번)"""
    with _lock:
        if _state["embedder"] is None and _state["error"] is None:
            try:
                import torch
                from inference.cluster_inference import ClusterInference
                from pipeline.embedders import get_embedder
                _state["embedder"] = get_embedder(paths.MODELS[MODEL_ID]["embedding"], "cuda" if torch.cuda.is_available() else "cpu")
                _state["inference"] = ClusterInference(paths.model_k_dir(MODEL_ID, K))
            except Exception as e:
                _state["error"] = str(e)
    if _state["error"]:
        raise HTTPException(500, f"임베딩 모델 로드 실패: {_state['error']}")
    return _state["embedder"], _state["inference"]


def compare_state():
    if _state["compare"] is None:
        raise HTTPException(503, "데이터를 불러오는 중입니다. 1분쯤 뒤 다시 시도하세요")
    return _state["compare"]


def feed(ds, fid, **extra):
    return {"feedId": int(fid), "url": _state["urls"].get(int(fid)), "ownerType": ds.type_of.get(ds.owner_of.get(fid)), **extra}


@app.on_event("startup")
def startup():
    threading.Thread(target=load_data, daemon=True).start()


@app.get("/")
def demo_page():
    return FileResponse(os.path.join(DEMO_DIR, "demo.html"))


@app.get("/compare")
def compare_page():
    return FileResponse(os.path.join(DEMO_DIR, "compare.html"))


@app.get("/health")
def health():
    return {"ready": _state["compare"] is not None, "embedder": _state["embedder"] is not None, "error": _state["error"]}


@app.post("/api/demo/warm")
def warm():
    """발표 전에 미리 불러 두기"""
    models()
    compare_state()
    return {"ok": True}


@app.post("/api/demo/assign")
async def assign(request: Request):
    """업로드한 이미지 한 장 → 임베딩 → K=1000 클러스터 + 같은 클러스터 사진. 본문은 이미지 바이트 그대로 (저장하지 않음)"""
    data = await request.body()
    if not data or len(data) > MAX_UPLOAD:
        raise HTTPException(400, "이미지 파일(15MB 이하)을 보내 주세요")
    embedder, inference = await asyncio.get_running_loop().run_in_executor(None, models)
    ds = compare_state().ds
    t0 = time.perf_counter()
    try:
        image = Image.open(BytesIO(data)).convert("RGB")
    except Exception:
        raise HTTPException(400, "이미지를 읽을 수 없습니다")
    import torch
    tensor = embedder.preprocess(image)
    t1 = time.perf_counter()
    vec = embedder.encode(torch.stack([tensor]))[0].astype(np.float32)
    t2 = time.perf_counter()
    dist = 1 - (inference.centroids @ vec) / (np.linalg.norm(inference.centroids, axis=1) * np.linalg.norm(vec) + 1e-9)
    order = np.argsort(dist)[:3]
    cid = int(inference.cluster_ids[order[0]])
    t3 = time.perf_counter()
    near = [f for _, f in _state["members"].get(cid, []) if f in ds.eligible_lang][:24]
    unit = vec / (np.linalg.norm(vec) + 1e-9)
    return {
        "width": image.width, "height": image.height, "dim": int(vec.shape[0]),
        "vectorPreview": [round(float(x), 3) for x in unit[:12]],
        "clusterId": cid, "distance": round(float(dist[order[0]]), 4),
        "candidates": [{"clusterId": int(inference.cluster_ids[i]), "distance": round(float(dist[i]), 4)} for i in order],
        "clusterSize": len(_state["members"].get(cid, [])), "numClusters": len(inference.cluster_ids),
        "clusterSamples": [feed(ds, f) for f in near],
        "timingsMs": {"preprocess": round((t1 - t0) * 1000, 1), "embed": round((t2 - t1) * 1000, 1), "assign": round((t3 - t2) * 1000, 1)},
    }


@app.get("/api/demo/user")
def demo_user(userId: int, clusters: int = Query(12, le=50), perCluster: int = Query(4, le=12)):
    """유저 → AI 모델 → 클러스터 50개 비율 → 클러스터마다 최신 피드 (비교 화면과 같은 10/31 시점)"""
    st = compare_state()
    ds, rec = st.ds, st.recs["model"]
    lst = ds.actions.get(userId, [])
    end = bisect.bisect_left(lst, AS_OF, key=lambda r: r[0])
    kinds = Counter(a for _, _, a in lst[:end])
    mix = rec.mix(userId)
    feeds = rec.recommend(userId)["feeds"]
    by_cluster = defaultdict(list)
    for f in feeds:
        by_cluster[f["clusterId"]].append(f["feedId"])
    seen = Counter(ds.cluster_of[f] for _, f, _ in lst[:end] if f in ds.cluster_of)
    out = []
    for rank, m in enumerate(mix[:clusters], 1):
        cid = m["clusterId"]
        rep = [f for _, f in _state["members"].get(cid, []) if f in ds.eligible_lang][:1]
        out.append({"rank": rank, "clusterId": cid, "ratio": round(m["ratio"], 4), "slots": len(by_cluster[cid]),
                    "seen": m.get("source") == "personal", "myActions": seen.get(cid, 0),
                    "representative": feed(ds, rep[0]) if rep else None,
                    "newest": [feed(ds, f, ageDays=round((AS_OF - ds.created_of[f]).total_seconds() / 86400, 1)) for f in by_cluster[cid][:perCluster]]})
    # 유저 소개: 언제부터 활동했는지, 주로 어떤 유형의 사진을 봤는지, 전에 몇 명에게 먼저 연락했는지, 취향 범위
    owner_types = Counter(ds.type_of.get(ds.owner_of.get(f)) for _, f, _ in lst[:end] if ds.owner_of.get(f) is not None)
    top_type, top_n = owner_types.most_common(1)[0] if owner_types else (None, 0)
    tendency = st.recs["rule"].tendency(userId)["label"]
    profile = {"sex": ds.sex_of.get(userId), "since": lst[0][0].strftime("%Y-%m") if end else None,
               "topOwnerType": top_type, "topOwnerShare": round(top_n / sum(owner_types.values()), 3) if owner_types else None,
               "contactsBefore": st.contacted_before.get(userId, 0), "contactsAfter": len(st.contacted_after.get(userId, ())),
               "tendency": tendency}
    return {"userId": userId, "type": ds.type_of.get(userId), "asOf": AS_OF.isoformat(), "profile": profile,
            "actions": {"total": end, **{k: kinds.get(k, 0) for k in ("view", "like", "comment", "scrap")}},
            "clustersSeen": len(seen), "numClusters": len(mix), "feeds": len(feeds),
            "clusters": out, "otherShare": round(1 - sum(m["ratio"] for m in mix[:clusters]), 4)}


@app.get("/api/compare/users")
def compare_users(type: str = "all", limit: int = Query(300, le=2000)):
    return compare_state().users_payload(type, limit)


@app.get("/api/compare")
def compare(userId: int, method: str = "latest", offset: int = 0, limit: int = Query(PAGE, le=100)):
    if method not in METHODS:
        raise HTTPException(400, "method는 latest/model/rule 중 하나")
    return compare_state().page_payload(userId, method, offset, limit)


def _make_thumb(data, path):
    image = Image.open(BytesIO(data)).convert("RGB")
    image.thumbnail((THUMB_SIZE, THUMB_SIZE * 2))
    image.save(path, "JPEG", quality=82)


@app.get("/thumb")
async def thumb(url: str):
    """피드 이미지 URL만 허용. 처음 한 번만 원본을 받아 썸네일을 저장"""
    global _session
    if _state["urls"] is None or not _known(url):
        raise HTTPException(400, "피드 이미지 URL이 아닙니다")
    os.makedirs(THUMB_DIR, exist_ok=True)
    path = os.path.join(THUMB_DIR, hashlib.sha1(url.encode()).hexdigest() + ".jpg")
    if not os.path.exists(path):
        if _session is None:
            _session = aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=32))
        try:
            async with _session.get(url, timeout=aiohttp.ClientTimeout(total=60)) as r:
                if r.status != 200:
                    raise HTTPException(502, f"원본 {r.status}")
                data = await r.read()
            await asyncio.get_running_loop().run_in_executor(_pool, _make_thumb, data, path)
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(502, str(e))
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "max-age=86400"})


_known_set = {"set": None}


def _known(url):
    if _known_set["set"] is None:
        _known_set["set"] = set(_state["urls"].values())
    return url in _known_set["set"]


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("DEMO_PORT", "8503")), log_level="warning")

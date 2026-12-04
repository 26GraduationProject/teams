"""
모델별 클러스터링 결과 비교 뷰어 (로컬 전용)

- 모델 선택 → 클러스터 목록(크기순) → 클러스터 이미지 그리드 (중심점에 가까운 순 / 무작위)
- 이미지 클릭 → 같은 피드가 각 모델에서 어떤 클러스터에 속하는지, 그 클러스터 대표 이미지 비교
- 유저 페이지(/user): 유저의 행동(조회/좋아요/댓글/스크랩)을 모델별 클러스터로 집계한 선호 클러스터 top N
  (pipeline/user_cluster_affinity.py와 같은 규칙: 행동 횟수 합산, 가중치 모두 1)
- S3 원본(평균 1.7MB)은 썸네일로 줄여 디스크에 캐시

실행 (프로젝트 루트에서):
    ~/miniconda3/envs/grade_project/bin/python experiments/viewer/app.py
    → http://127.0.0.1:8501
"""

import os
import sys
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import asyncio
import bisect
import hashlib
import json
import re
from typing import Optional
import random
from datetime import datetime
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import aiohttp
import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, RedirectResponse, Response
from starlette.requests import Request
from PIL import Image

from utils.image_url import cdn_url

OUTPUT = os.path.join(ROOT, "output")
THUMB_DIR = os.path.join(OUTPUT, "viewer_thumbs")
THUMB_SIZE = 320

# (그룹, 표시 이름, 결과 JSON 경로 템플릿) — 그룹 × K 조합마다 결과 하나 (key = "{그룹}_k{K}")
K_OPTIONS = [100, 500, 1000]
MODEL_GROUPS = [
    ("prod1", "운영 1번 · ViT-L/14 · PCA (6월, 교체 전)", "model/1.ViT-L-14_PCA/legacy_202606_k{k}/result_KMeans_k{k}.json"),
    ("m1", "학습 1 · ViT-L/14 · PCA (최신)", "model/1.ViT-L-14_PCA/k{k}/result_KMeans_k{k}.json"),
    ("m2", "학습 2 · ViT-L/14 · PCA 제거", "model/2.ViT-L-14_noPCA/k{k}/result_KMeans_k{k}.json"),
    ("m3", "학습 3 · SigLIP 2", "model/3.SigLIP2/k{k}/result_KMeans_k{k}.json"),
    ("m4", "학습 4 · DINOv2", "model/4.DINOv2/k{k}/result_KMeans_k{k}.json"),
]


# 결과 JSON에 거리가 없는 모델: (중심점 폴더, 임베딩 npz)로 중심점까지 코사인 거리를 계산
DISTANCE_SOURCES = {
    "prod1_k500": ("model/1.ViT-L-14_PCA/legacy_202606_k500", "embeddings/ViT-L-14/saved_features_all_20260605.npz"),
}


def compute_distances(key, data):
    """feedId → 할당된 클러스터 중심점까지의 코사인 거리"""
    centroid_dir, npz = (os.path.join(OUTPUT, p) for p in DISTANCE_SOURCES[key])
    centroids = np.load(os.path.join(centroid_dir, "centroids.npy")).astype(np.float32)
    with open(os.path.join(centroid_dir, "centroids_info.json"), encoding="utf-8") as f:
        index_of = {cid: i for i, cid in enumerate(json.load(f)["cluster_ids"])}
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
    emb = np.load(npz, allow_pickle=True)
    row_of = {int(f.split("_")[1]): i for i, f in enumerate(emb["filenames"])}
    features = emb["features"]
    fids, rows, cids = [], [], []
    for r in data["results"]:
        fid = r.get("feedId")
        if fid in row_of and r["clusterId"] in index_of:
            fids.append(fid); rows.append(row_of[fid]); cids.append(index_of[r["clusterId"]])
    out = {}
    for start in range(0, len(rows), 50000):
        x = features[rows[start:start + 50000]].astype(np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        sims = np.einsum("ij,ij->i", x, centroids[cids[start:start + 50000]])
        out.update(zip(fids[start:start + 50000], (1.0 - sims).tolist()))
    return out


class ModelResult:
    def __init__(self, group, group_label, k, path, url_by_feed):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        key = f"{group}_k{k}"
        self.key, self.group, self.group_label, self.k = key, group, group_label, k
        self.label = f"{group_label} · K={k}"
        computed = compute_distances(key, data) if key in DISTANCE_SOURCES else {}
        self.cluster_of = {}            # feedId → clusterId
        members = defaultdict(list)     # clusterId → [(distance, feedId)]
        for r in data["results"]:
            fid = r.get("feedId")
            if fid is None or fid not in url_by_feed:
                continue
            cid = r["clusterId"]
            self.cluster_of[fid] = cid
            dist = r.get("distance")
            if dist is None:
                dist = computed.get(fid, 9.0)  # 거리를 모르면 맨 뒤로
            members[cid].append((dist, fid))
        for lst in members.values():
            lst.sort()
        self.members = dict(members)

    def cluster_sizes(self):
        return sorted(((cid, len(m)) for cid, m in self.members.items()), key=lambda x: -x[1])

    def sample(self, cid, n, mode, seed=0):
        lst = self.members.get(cid, [])
        if mode == "random":
            picked = random.Random(seed).sample(lst, min(n, len(lst)))
        elif mode == "far":
            picked = lst[-n:][::-1]
        else:
            picked = lst[:n]
        return [{"feedId": fid, "distance": round(d, 4)} for d, fid in picked]


def load_urls():
    # 파일에 원본 S3 주소가 저장돼 있을 수 있으므로 불러오자마자 CloudFront 주소로 변환
    # 새 피드는 SigLIP 2 임베딩에만 추가되므로 두 파일을 합침
    out = {}
    for name in ("ViT-SO400M-14-SigLIP2-378", "ViT-L-14"):
        path = os.path.join(OUTPUT, "embeddings", name, "saved_features_all.npz")
        if os.path.exists(path):
            data = np.load(path, allow_pickle=True)
            out.update({int(f.split("_")[1]): cdn_url(str(u)) for f, u in zip(data["filenames"], data["urls"])})
    return out


print("[viewer] 피드 URL 로드 중...", flush=True)
URL_BY_FEED = load_urls()
KNOWN_URLS = set(URL_BY_FEED.values())  # 썸네일 프록시는 피드 이미지 URL만 허용
RESULTS = {}            # key → ModelResult (그룹 순, K 순)
_results_lock = threading.Lock()


def load_results():
    """아직 안 불러온 결과 JSON을 불러옴 (학습이 끝난 조합을 재시작 없이 추가)"""
    loaded = []
    for group, group_label, template in MODEL_GROUPS:
        for k in K_OPTIONS:
            key = f"{group}_k{k}"
            path = os.path.join(OUTPUT, template.format(k=k))
            if key in RESULTS or not os.path.exists(path):
                continue
            print(f"[viewer] {group_label} · K={k} 로드 중...", flush=True)
            result = ModelResult(group, group_label, k, path, URL_BY_FEED)
            with _results_lock:
                RESULTS[key] = result
                ordered = sorted(RESULTS.values(), key=lambda m: ([g for g, _, _ in MODEL_GROUPS].index(m.group), m.k))
                RESULTS.clear()
                RESULTS.update((m.key, m) for m in ordered)
            loaded.append(key)
    return loaded


load_results()
print("[viewer] 준비 완료 (유저 행동 데이터는 백그라운드에서 로드)", flush=True)

ACTIONS = ["view", "like", "comment", "scrap"]


def rank_clusters(counts):
    """counts: {clusterId: 행동 횟수} → 행동 많은 순 clusterId 목록"""
    return sorted(counts, key=lambda c: (-counts[c], c))

USER_ACTIONS = {}       # userId → [(feedId, action)]
USER_COUNTS = []        # [{"userId", "total", view, like, comment, scrap}] (목록용 미리 집계)
USER_CHATS = {}         # userId → [(feedId, 연락 상대)] 첫 연락 10분 전 안에 본 상대 피드 (채팅연계)


def load_user_chats():
    """저장된 DB 원본(output/recommender/raw_cache.pkl)으로 채팅연계 계산 — DB 조회 없음"""
    import pickle
    from pipeline.recommender.data import CACHE, build_events
    if not os.path.exists(CACHE):
        print("[viewer] 채팅연계 데이터 없음 (pipeline/recommender 실행 후 생성)", flush=True)
        return
    with open(CACHE, "rb") as f:
        raw = pickle.load(f)
    by_user = defaultdict(list)
    for user, fid, _, target in build_events(raw)[0]:
        by_user[user].append((fid, target))
    USER_CHATS.update(by_user)
    print(f"[viewer] 채팅연계 로드 완료: {len(USER_CHATS):,}명", flush=True)
USER_STATE = {"ready": False, "error": None}


def load_user_actions():
    """저장된 DB 원본(output/recommender/raw_cache.pkl)에서 유저 행동 로드 — DB 조회 없음"""
    try:
        import pickle
        from pipeline.recommender.data import CACHE
        with open(CACHE, "rb") as f:
            raw = pickle.load(f)
        by_user = defaultdict(list)
        for action, key in zip(ACTIONS, ("views", "likes", "comments", "scraps")):
            for user_id, feed_id, _ in raw[key]:
                if feed_id in URL_BY_FEED:
                    by_user[int(user_id)].append((int(feed_id), action))
            print(f"[viewer] 유저 행동 로드: {action}", flush=True)
        USER_ACTIONS.update(by_user)
        for user_id, acts in by_user.items():
            counts = {a: 0 for a in ACTIONS}
            for _, a in acts:
                counts[a] += 1
            USER_COUNTS.append({"userId": user_id, "total": len(acts), **counts})
        USER_STATE["ready"] = True
        print(f"[viewer] 유저 행동 로드 완료: {len(USER_ACTIONS):,}명", flush=True)
    except Exception as e:
        USER_STATE["error"] = str(e)
        print(f"[viewer] 유저 행동 로드 실패: {e}", flush=True)
        return
    try:
        load_user_chats()
    except Exception as e:
        print(f"[viewer] 채팅연계 로드 실패: {e}", flush=True)
    try:
        coverage_avg(action="total", minActions=10, maxTop=100)  # 첫 화면 기본값 미리 계산
        print("[viewer] 전체 유저 평균 곡선 계산 완료", flush=True)
    except Exception as e:
        print(f"[viewer] 평균 곡선 미리 계산 실패 (요청 시 다시 계산): {e}", flush=True)


threading.Thread(target=load_user_actions, daemon=True).start()

app = FastAPI()


@app.middleware("http")
async def no_cache_pages(request, call_next):
    """페이지·메뉴·API는 매번 새로 받게 (썸네일만 캐시) → 화면을 고치면 새로고침 한 번으로 반영"""
    response = await call_next(request)
    if request.url.path != "/thumb":
        response.headers["Cache-Control"] = "no-cache"
    return response
os.makedirs(THUMB_DIR, exist_ok=True)
_pool = ThreadPoolExecutor(max_workers=8)
_session = None


def _with_url(items):
    for it in items:
        it["url"] = URL_BY_FEED.get(it["feedId"])
    return items


def _get_model(key):
    if key not in RESULTS:
        raise HTTPException(404, f"모델 없음: {key}")
    return RESULTS[key]


VIEWER_DIR = os.path.dirname(os.path.abspath(__file__))


@app.get("/")
def home(request: Request):
    # 예전 클러스터 페이지 링크(/?model=...&cluster=...)는 새 주소로 연결
    if request.query_params.get("model"):
        return RedirectResponse(f"/clusters?{request.url.query}")
    return FileResponse(os.path.join(VIEWER_DIR, "home.html"))


@app.get("/clusters")
def clusters_page():
    return FileResponse(os.path.join(VIEWER_DIR, "clusters.html"))


@app.get("/recommend")
def recommend_page():
    return FileResponse(os.path.join(VIEWER_DIR, "recommend.html"))


_recommender = {"instance": None, "adopted": None, "error": None}  # instance = 성향 규칙(성향 표시용), adopted = 채택한 AI 모델
_recommender_lock = threading.Lock()


def _load_recommender():
    """처음 요청 때 한 번만 불러옴 (임베딩 2GB + 모델)"""
    with _recommender_lock:
        if _recommender["instance"] is None and _recommender["error"] is None:
            try:
                from pipeline.recommender.recommend import adopted_recommender
                from pipeline.recommender.tendency import TendencyRecommender
                _recommender["instance"] = TendencyRecommender()
                _recommender["adopted"] = adopted_recommender(ds=_recommender["instance"].ds)
            except Exception as e:
                _recommender["error"] = str(e)


_tendency_rows = {"rows": None}


def _tendency_user_rows():
    """전체 유저 성향 (행동 많은 순). 첫 호출에 계산해 저장"""
    _load_recommender()
    if _recommender["error"]:
        raise HTTPException(500, f"추천 모델 로드 실패: {_recommender['error']}")
    rec = _recommender["instance"]
    with _recommender_lock:
        if _tendency_rows["rows"] is None:
            rows = []
            for user in rec.ds.actions:
                t = rec.tendency(user)
                if t["totalActions"]:
                    rows.append({"userId": user, "label": t["label"], "total": t["totalActions"], "type": t["type"]})
            rows.sort(key=lambda r: (-r["total"], r["userId"]))
            _tendency_rows["rows"] = rows
    return _tendency_rows["rows"]


@app.get("/api/recommend/users")
def recommend_users(label: str = "all", minActions: int = 0, q: str = "", offset: int = 0, limit: int = Query(100, le=500)):
    """피드 추천 페이지 유저 목록: 성향별로 거르고 행동 많은 순 정렬"""
    pool = [r for r in _tendency_user_rows() if r["total"] >= minActions and (not q or q in str(r["userId"]))]
    counts = Counter(r["label"] for r in pool)
    picked = [r for r in pool if label == "all" or r["label"] == label]
    return {"count": len(picked), "labelCounts": dict(counts), "total": len(pool), "items": picked[offset:offset + limit]}


@app.get("/api/recommend")
def api_recommend(userId: int, n: int = Query(500, ge=1, le=500)):
    _load_recommender()
    if _recommender["error"]:
        raise HTTPException(500, f"추천 모델 로드 실패: {_recommender['error']}")
    rec = _recommender["instance"]
    result = _recommender["adopted"].recommend(userId, n)
    for f in result["feeds"]:
        f["url"] = URL_BY_FEED.get(f["feedId"])
    lst = rec.ds.actions.get(userId, [])
    result["userType"] = rec.ds.type_of.get(userId)
    result["numActions"] = len(lst)
    result["model"] = f"m3_k{rec.k}"
    result["tendency"] = {**rec.tendency(userId), "s40": rec.s40(userId)}
    return result


_compare = {"state": None, "error": None}
_compare_lock = threading.Lock()


def _compare_state():
    """모의 피드 비교 (pipeline/recommender/feed_compare.py). 발표용 화면은 demo/app.py가 따로 띄움"""
    _load_recommender()
    if _recommender["error"]:
        raise HTTPException(500, f"추천 모델 로드 실패: {_recommender['error']}")
    with _compare_lock:
        if _compare["state"] is None and _compare["error"] is None:
            try:
                from pipeline.recommender.feed_compare import CompareState
                _compare["state"] = CompareState(_recommender["instance"].ds, URL_BY_FEED.get)
            except Exception as e:
                _compare["error"] = str(e)
    if _compare["error"]:
        raise HTTPException(500, f"비교 준비 실패: {_compare['error']}")
    return _compare["state"]


@app.get("/compare")
def compare_page():
    return FileResponse(os.path.join(VIEWER_DIR, "compare.html"))


@app.get("/api/compare/users")
def compare_users(type: str = "all", limit: int = Query(300, le=2000)):
    """비교 대상 유저: 시점 이후 피드를 보고 첫 연락을 보낸 유저 (연락 상대 수 많은 순)"""
    return _compare_state().users_payload(type, limit)


@app.get("/api/compare")
def compare(userId: int, method: str = "latest", offset: int = 0, limit: int = Query(20, le=100)):
    if method not in ("latest", "model", "rule"):
        raise HTTPException(400, "method는 latest/model/rule 중 하나")
    return _compare_state().page_payload(userId, method, offset, limit)


_live = {"state": None, "error": None, "loading": False}
_live_lock = threading.Lock()


def _load_live(refresh=False):
    try:
        from pipeline.recommender.live_compare import LiveState
        state = LiveState(refresh=refresh)
        KNOWN_URLS.update(state.urls)  # 새 피드 썸네일도 /thumb로 볼 수 있게
        _live.update(state=state, error=None)
    except Exception as e:
        _live["error"] = str(e)
    finally:
        _live["loading"] = False


def _live_state():
    """실서비스 피드탭 AI 추천 vs 최신순 (pipeline/recommender/live_compare.py). 처음 접속 때 백그라운드로 준비"""
    with _live_lock:
        if _live["state"] is None and not _live["loading"] and _live["error"] is None:
            _live["loading"] = True
            threading.Thread(target=_load_live, daemon=True).start()
    if _live["error"]:
        raise HTTPException(500, f"실서비스 비교 준비 실패: {_live['error']}")
    if _live["state"] is None:
        raise HTTPException(503, "라이브 데이터를 불러오는 중입니다 (1분쯤)")
    return _live["state"]


@app.get("/live")
def live_page():
    return FileResponse(os.path.join(VIEWER_DIR, "live.html"))


@app.get("/api/live/meta")
def live_meta():
    return {**_live_state().meta(), "refreshing": _live["loading"]}


@app.get("/api/live/users")
def live_users(type: str = "all", limit: int = Query(300, le=2000)):
    return _live_state().users_payload(type, limit)


@app.get("/api/live/user")
def live_user(userId: int):
    return _live_state().user_payload(userId)


@app.post("/api/live/refresh")
def live_refresh():
    """DB에서 다시 받아 새로 계산 (약 1분, 끝날 때까지 기존 결과를 계속 보여줌)"""
    with _live_lock:
        if _live["loading"]:
            return {"status": "already loading"}
        _live.update(loading=True, error=None)
    threading.Thread(target=_load_live, kwargs={"refresh": True}, daemon=True).start()
    return {"status": "started"}


LAB_DIR = os.path.join(OUTPUT, "recommender")


@app.get("/lab")
def lab_page():
    """실험 목록 (분석 페이지와 분리)"""
    return FileResponse(os.path.join(VIEWER_DIR, "lab.html"))


_lab_data = None


def lab_data():
    global _lab_data
    if _lab_data is None:
        from experiments.viewer.lab_data import LabData
        _lab_data = LabData(LAB_DIR)
    return _lab_data


@app.get("/api/lab/compare/meta")
def lab_compare_meta():
    """실험 비교 페이지: 평가·지표 목록"""
    from experiments.viewer.lab_data import meta
    return meta()


@app.get("/api/lab/compare/table")
def lab_compare_table(ev: str = "hourly", fam: str = "contact", ref: str = "k1000"):
    """평가(ev)·지표(fam)별 방식 점수표 + 기준(ref) 대비 차이 구간"""
    try:
        return lab_data().table(ev, fam, ref)
    except (KeyError, FileNotFoundError) as e:
        raise HTTPException(404, f"결과 없음: {e}")


@app.get("/api/lab/compare/pair")
def lab_compare_pair(ev: str, fam: str, a: str, b: str):
    """두 방식 a − b 깊이별 차이와 95% 구간 (같은 케이스끼리 짝지은 부트스트랩)"""
    try:
        return lab_data().pair(ev, fam, a, b)
    except (KeyError, FileNotFoundError) as e:
        raise HTTPException(404, f"결과 없음: {e}")


@app.get("/lab/k-search")
def lab_k_search_page():
    return FileResponse(os.path.join(VIEWER_DIR, "lab_k_search.html"))


@app.get("/api/lab/k-search")
def lab_k_search(period: str = "daily"):
    """K 탐색 실험: summary.json(K별 결과·구간) + runs.jsonl(실행마다 중간 수치). pipeline/recommender/search_k.py가 씀
    period: daily = 11월 날짜별 30케이스 (k_search/daily/), nov = 11/1 목록 → 11월 전체 (k_search/nov/), week = 11/1~11/7 (k_search/)"""
    if period not in ("week", "nov", "daily"):
        raise HTTPException(400, "period는 daily/nov/week 중 하나")
    base = os.path.join(LAB_DIR, "k_search", *([period] if period != "week" else []))
    path = os.path.join(base, "summary.json")
    if not os.path.exists(path):
        raise HTTPException(404, "결과 없음: pipeline/recommender/search_k.py를 먼저 실행하세요")
    with open(path, encoding="utf-8") as f:
        summary = json.load(f)
    runs = []
    log_path = os.path.join(base, "runs.jsonl")
    if os.path.exists(log_path):
        with open(log_path, encoding="utf-8") as f:
            runs = [json.loads(line) for line in f if line.strip()]
    return {"summary": summary, "runs": runs}


@app.get("/lab/reaction")
def lab_reaction_page():
    return FileResponse(os.path.join(VIEWER_DIR, "lab_reaction.html"))


@app.get("/api/lab/reaction")
def lab_reaction(mode: str = "daily", k: Optional[int] = None):
    """반응성 모델 실험: result.json + runs.jsonl (pipeline/recommender/train_reaction.py가 씀)
    mode: daily = 11월 날짜별 30케이스 (.../daily/), nov = 11/1 목록 → 11월 전체
    k: 클러스터 수. K=80은 reaction/, 그 외는 reaction/k{K}/ · 생략하면 가장 최근에 갱신된 K"""
    if mode not in ("daily", "nov"):
        raise HTTPException(400, "mode는 daily/nov 중 하나")
    root = os.path.join(LAB_DIR, "reaction")

    def base_of(kk):
        return os.path.join(root, *([] if kk == 80 else [f"k{kk}"]), *(["daily"] if mode == "daily" else []))

    cands = [80] + sorted(int(n[1:]) for n in os.listdir(root) if re.fullmatch(r"k\d+", n) and os.path.isdir(os.path.join(root, n))) if os.path.isdir(root) else []
    ks = [kk for kk in cands if os.path.exists(os.path.join(base_of(kk), "result.json"))]
    if not ks:
        raise HTTPException(404, "결과 없음: pipeline/recommender/train_reaction.py를 먼저 실행하세요")
    if k is None:
        k = max(ks, key=lambda kk: os.path.getmtime(os.path.join(base_of(kk), "result.json")))
    if k not in ks:
        raise HTTPException(404, f"K={k} 결과 없음 (있는 K: {ks})")
    base = base_of(k)
    with open(os.path.join(base, "result.json"), encoding="utf-8") as f:
        result = json.load(f)
    runs = []
    if os.path.exists(os.path.join(base, "runs.jsonl")):
        with open(os.path.join(base, "runs.jsonl"), encoding="utf-8") as f:
            runs = [json.loads(line) for line in f if line.strip()]
    return {"result": result, "runs": runs, "k": k, "ks": ks}


@app.get("/lab/hourly")
def lab_hourly_page():
    return RedirectResponse("/lab/hourly/contact")


@app.get("/lab/hourly/{kind}")
def lab_hourly_kind_page(kind: str):
    """1시간 단위 평가를 지표별 페이지로: contact = 연락, reaction = 반응"""
    if kind not in ("contact", "reaction"):
        raise HTTPException(404, "contact 또는 reaction")
    return FileResponse(os.path.join(VIEWER_DIR, "lab_hourly.html"))


@app.get("/api/lab/hourly")
def lab_hourly():
    """1시간 단위 평가: result.json + runs.jsonl (pipeline/recommender/hourly_eval.py가 씀)"""
    base = os.path.join(LAB_DIR, "hourly")
    path = os.path.join(base, "result.json")
    if not os.path.exists(path):
        raise HTTPException(404, "결과 없음: pipeline/recommender/hourly_eval.py 실행 중일 수 있음")
    with open(path, encoding="utf-8") as f:
        result = json.load(f)
    runs = []
    if os.path.exists(os.path.join(base, "runs.jsonl")):
        with open(os.path.join(base, "runs.jsonl"), encoding="utf-8") as f:
            runs = [json.loads(line) for line in f if line.strip()]
    k_result = None   # 1시간 단위 K 탐색 (pipeline/recommender/hourly_k.py), 진행 중이면 끝난 K까지
    if os.path.exists(os.path.join(base, "k", "result.json")):
        with open(os.path.join(base, "k", "result.json"), encoding="utf-8") as f:
            k_result = json.load(f)
    return {"result": result, "runs": runs, "k": k_result}


@app.get("/tendency")
def tendency_page():
    return FileResponse(os.path.join(VIEWER_DIR, "tendency.html"))


@app.get("/tendency/behavior")
def tendency_behavior_page():
    return FileResponse(os.path.join(VIEWER_DIR, "tendency.html"))


@app.get("/api/tendency/sim")
def tendency_sim(target: str = "contact"):
    """성향별 개인 선호 클러스터 수에 따른 예측률 (pipeline/recommender/eval_tendency_sim.py 결과)"""
    files = {"contact": "tendency_sim_k1000.json", "behavior": "tendency_sim_behavior_k1000.json"}
    if target not in files:
        raise HTTPException(400, "target은 contact/behavior 중 하나")
    path = os.path.join(OUTPUT, "recommender", files[target])
    if not os.path.exists(path):
        raise HTTPException(404, "eval_tendency_sim.py를 먼저 실행하세요")
    return FileResponse(path, media_type="application/json")


_weight_sim = {"instance": None, "lock": threading.Lock(), "cache": {}}


def _parse_weights(text, name):
    try:
        values = [float(v) for v in text.split(",")]
    except ValueError:
        raise HTTPException(400, f"{name}: 숫자 4개를 쉼표로 구분")
    if len(values) != 4 or min(values) < 0:
        raise HTTPException(400, f"{name}: 0 이상의 숫자 4개 (조회, 좋아요, 댓글, 스크랩)")
    return tuple(values)


@app.get("/api/tendency/behavior-sim")
def tendency_behavior_sim(input: str = "1,1,1,1", answer: str = "1,1,1,1"):
    """행동 가중치를 반영한 성향별 예측률. 처음 한 번 유저별 행동 수를 모으고, 이후 요청은 가중치만 곱해 계산"""
    key = (_parse_weights(input, "input"), _parse_weights(answer, "answer"))
    if sum(key[1]) == 0:
        raise HTTPException(400, "정답 가중치가 모두 0이면 계산할 수 없습니다")
    if key in _weight_sim["cache"]:
        return _weight_sim["cache"][key]
    _load_recommender()
    if _recommender["error"]:
        raise HTTPException(500, f"추천 모델 로드 실패: {_recommender['error']}")
    with _weight_sim["lock"]:
        if _weight_sim["instance"] is None:
            from pipeline.recommender.behavior_weight_sim import BehaviorWeightSim
            _weight_sim["instance"] = BehaviorWeightSim(_recommender["instance"].ds)
    result = _weight_sim["instance"].compute(*key)
    if len(_weight_sim["cache"]) >= 256:
        _weight_sim["cache"].clear()
    _weight_sim["cache"][key] = result
    return result


@app.get("/prediction")
def prediction_page():
    return FileResponse(os.path.join(VIEWER_DIR, "prediction.html"))


def _load_eval(name):
    path = os.path.join(OUTPUT, "recommender", "mix_k1000_v2", name)
    if not os.path.exists(path):
        raise HTTPException(404, f"평가 결과 없음: {name} (pipeline/recommender/eval_clusters.py, eval_metrics.py 실행)")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@app.get("/api/prediction/summary")
def prediction_summary():
    path = os.path.join(OUTPUT, "recommender", "mix_k1000_v4", "tendency_models.json")
    tendency = None
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            tendency = json.load(f)
    cf_path = os.path.join(OUTPUT, "recommender", "mix_k1000_v5", "cf_eval.json")
    cf = None
    if os.path.exists(cf_path):
        with open(cf_path, encoding="utf-8") as f:
            cf = json.load(f)
    return {"clusters": _load_eval("cluster_eval.json"), "metrics": _load_eval("metrics_all.json"), "tendencyModels": tendency, "cf": cf}


@app.get("/api/prediction/users")
def prediction_users(sort: str = "rate@20", order: str = "desc", type: str = "all", q: str = "", offset: int = 0, limit: int = Query(100, le=500)):
    if sort not in ("rate@3", "rate@7", "rate@20", "rate@50", "contactClusters", "userId"):
        raise HTTPException(400, "지원하지 않는 정렬")
    rows = [{k: v for k, v in u.items() if k not in ("actual", "predicted")} for u in _load_eval("user_eval.json").values()]
    rows = [r for r in rows if (type == "all" or r["type"] == type) and (not q or q in str(r["userId"]))]
    rows.sort(key=lambda r: (r[sort], r["userId"]), reverse=order == "desc")
    return {"count": len(rows), "items": rows[offset:offset + limit]}


@app.get("/api/prediction/user")
def prediction_user(userId: int):
    u = _load_eval("user_eval.json").get(str(userId))
    if u is None:
        raise HTTPException(404, "평가 대상이 아닌 유저입니다 (10/1~10/30 사이 피드 조회 직후 첫 연락이 있는 유저만 평가)")
    m = RESULTS.get("m3_k1000")
    def rep(c):
        if m and c in m.members:
            fid = m.members[c][0][1]
            return URL_BY_FEED.get(fid)
    for key in ("actual", "predicted"):
        for row in u[key]:
            row["url"] = rep(row["clusterId"])
    return u


@app.get("/nav.js")
def nav_js():
    # 메뉴가 바뀌면 바로 보이도록 브라우저 캐시를 쓰지 않음
    return FileResponse(os.path.join(VIEWER_DIR, "nav.js"), media_type="text/javascript", headers={"Cache-Control": "no-cache"})


@app.get("/charts.js")
def charts_js():
    return FileResponse(os.path.join(VIEWER_DIR, "charts.js"), media_type="text/javascript")


@app.get("/user")
def user_page():
    return FileResponse(os.path.join(os.path.dirname(os.path.abspath(__file__)), "user.html"))


def _require_users():
    if USER_STATE["error"]:
        raise HTTPException(500, f"유저 행동 로드 실패: {USER_STATE['error']}")
    if not USER_STATE["ready"]:
        raise HTTPException(503, "유저 행동 데이터를 불러오는 중입니다. 잠시 후 다시 시도하세요.")


@app.get("/api/users")
def users(sort: str = "total", minActions: int = 0, q: str = "", offset: int = 0, limit: int = Query(100, le=500)):
    """유저 목록 (행동 수 기준 정렬, userId 검색)"""
    _require_users()
    if sort not in ("total", *ACTIONS):
        raise HTTPException(400, f"sort는 total/{'/'.join(ACTIONS)} 중 하나")
    rows = [r for r in USER_COUNTS if r["total"] >= minActions and (not q or q in str(r["userId"]))]
    rows.sort(key=lambda r: (-r[sort], -r["total"], r["userId"]))
    return {"count": len(rows), "items": rows[offset:offset + limit]}


@app.get("/api/users/random")
def random_user(minActions: int = 30):
    _require_users()
    candidates = [u for u, acts in USER_ACTIONS.items() if len(acts) >= minActions]
    if not candidates:
        raise HTTPException(404, "조건에 맞는 유저 없음")
    return {"userId": random.choice(candidates), "candidates": len(candidates)}


@app.get("/api/user")
def user(userId: int, k: int = 500, top: int = Query(7, le=100), n: int = Query(8, le=24)):
    _require_users()
    acts = USER_ACTIONS.get(userId)
    if not acts:
        raise HTTPException(404, "행동 기록이 없는 유저입니다")

    totals = {a: 0 for a in ACTIONS}
    for _, a in acts:
        totals[a] += 1

    # 유저가 반응한 피드 (강한 행동 우선, 피드당 한 번)
    strength = {"scrap": 3, "comment": 2, "like": 1, "view": 0}
    best = {}
    for fid, a in acts:
        if fid not in best or strength[a] > strength[best[fid]]:
            best[fid] = a
    reacted = sorted(best.items(), key=lambda x: -strength[x[1]])

    models_out = []
    for m in list(RESULTS.values()):
        if m.k != k:
            continue
        counts = defaultdict(lambda: {a: 0 for a in ACTIONS})
        feeds_in = defaultdict(list)
        unmapped = 0
        for fid, a in acts:
            cid = m.cluster_of.get(fid)
            if cid is None:
                unmapped += 1
                continue
            counts[cid][a] += 1
        for fid, a in reacted:
            cid = m.cluster_of.get(fid)
            if cid is not None:
                feeds_in[cid].append({"feedId": fid, "action": a})
        mapped_total = sum(sum(c.values()) for c in counts.values())
        mapped_totals = {a: sum(c[a] for c in counts.values()) for a in ACTIONS}
        ranked = rank_clusters({cid: sum(c.values()) for cid, c in counts.items()})[:top]
        # 채팅연계: 클러스터별 연락 상대 수 (한 연락이 여러 클러스터의 피드와 연결되면 각각 1로 셈)
        chat_targets = defaultdict(set)
        for fid, target in USER_CHATS.get(userId, []):
            cid = m.cluster_of.get(fid)
            if cid is not None:
                chat_targets[cid].add(target)
        chat_total = len(set().union(*chat_targets.values())) if chat_targets else 0
        chat_in_top = len(set().union(*(chat_targets[c] for c in ranked if c in chat_targets), set()))
        clusters = []
        for cid in ranked:
            c = counts[cid]
            score = sum(c.values())
            clusters.append({
                "clusterId": cid, "size": len(m.members[cid]), "score": score,
                "chat": len(chat_targets.get(cid, ())),
                "share": round(score / mapped_total, 4) if mapped_total else 0, **c,
                "mine": _with_url(feeds_in[cid][:n]),
                "representative": _with_url(m.sample(cid, n, "nearest")),
            })
        models_out.append({"model": m.key, "group": m.group, "label": m.group_label, "k": m.k, "numPreferred": len(counts),
                           "chatTotal": chat_total, "chatInTop": chat_in_top,
                           "unmapped": unmapped, "mappedTotals": mapped_totals, "clusters": clusters})

    return {"userId": userId, "totals": totals, "numFeeds": len(best),
            "chatContacts": len({t for _, t in USER_CHATS.get(userId, [])}),
            "reacted": _with_url([{"feedId": f, "action": a} for f, a in reacted[:24]]),
            "models": models_out}


@app.get("/api/user/coverage")
def user_coverage(userId: int, action: str = "total", maxTop: int = Query(100, le=1000)):
    """K별·모델별 누적 점유율 곡선: 상위 n개 클러스터가 유저 반응(action)의 몇 %인지 (n = 1..maxTop)"""
    _require_users()
    if action not in ("total", *ACTIONS):
        raise HTTPException(400, f"action은 total/{'/'.join(ACTIONS)} 중 하나")
    acts = USER_ACTIONS.get(userId)
    if not acts:
        raise HTTPException(404, "행동 기록이 없는 유저입니다")
    by_k = defaultdict(list)
    for m in list(RESULTS.values()):
        counts = defaultdict(int)
        for fid, a in acts:
            cid = m.cluster_of.get(fid)
            if cid is not None and (action == "total" or a == action):
                counts[cid] += 1
        total = sum(counts.values())
        ranked = [counts[c] for c in rank_clusters(counts)]
        curve, run = [], 0
        for n in range(maxTop):
            run += ranked[n] if n < len(ranked) else 0
            curve.append(round(run / total, 4) if total else None)
        by_k[m.k].append({"model": m.key, "group": m.group, "label": m.group_label,
                          "total": total, "numClusters": len(counts), "curve": curve})
    return {"userId": userId, "action": action, "byK": [{"k": k, "models": by_k[k]} for k in sorted(by_k)]}


_avg_cache = {}


def _curve(ranked, max_top):
    """ranked: 순위대로 정렬된 클러스터별 횟수"""
    total = sum(ranked)
    out, run = [], 0
    for n in range(max_top):
        run += ranked[n] if n < len(ranked) else 0
        out.append(run / total)
    return out


@app.get("/api/coverage/avg")
def coverage_avg(action: str = "total", minActions: int = 10, maxTop: int = Query(100, le=300), label: str = "all"):
    """유저 평균 누적 점유율 곡선 (K별·모델별). 대상: 전체 행동 ≥ minActions 이고 해당 action이 1회 이상인 유저. label: 성향"""
    _require_users()
    if action not in ("total", *ACTIONS):
        raise HTTPException(400, f"action은 total/{'/'.join(ACTIONS)} 중 하나")
    cache_key = (action, minActions, maxTop, label, tuple(RESULTS))
    if cache_key in _avg_cache:
        return _avg_cache[cache_key]

    picked = None if label == "all" else {r["userId"] for r in _tendency_user_rows() if r["label"] == label}
    users = [acts for u, acts in USER_ACTIONS.items() if len(acts) >= minActions and (picked is None or u in picked)]
    by_k = defaultdict(list)
    for m in list(RESULTS.values()):
        cluster_of = m.cluster_of
        sums = np.zeros(maxTop)
        n_users = 0
        for acts in users:
            counts = defaultdict(int)
            for fid, a in acts:
                if action == "total" or a == action:
                    cid = cluster_of.get(fid)
                    if cid is not None:
                        counts[cid] += 1
            if counts:
                sums += _curve([counts[c] for c in rank_clusters(counts)], maxTop)
                n_users += 1
        curve = (sums / n_users).round(4).tolist() if n_users else [None] * maxTop
        by_k[m.k].append({"model": m.key, "group": m.group, "label": m.group_label,
                          "total": n_users, "numUsers": n_users, "curve": curve})
    result = {"action": action, "minActions": minActions,
              "byK": [{"k": k, "models": by_k[k]} for k in sorted(by_k)]}
    _avg_cache[cache_key] = result
    return result


@app.get("/api/user/db")
def user_db(userId: int):
    """DB userFeedCluster에 저장된 값 (모델별)"""
    from utils.Mysql import Mysql
    mysql = Mysql()
    try:
        mysql.cursor.execute(
            "SELECT feedAiModelId, clusterId FROM userFeedCluster WHERE userId = %s ORDER BY feedAiModelId, userFeedClusterId",
            (userId,),
        )
        out = defaultdict(list)
        for model_id, cid in mysql.cursor.fetchall():
            out[str(model_id)].append(cid)
        return out
    finally:
        mysql.conn.close()


@app.get("/contact")
def contact_page():
    return FileResponse(os.path.join(os.path.dirname(os.path.abspath(__file__)), "contact.html"))


@app.get("/api/contact")
def contact_result():
    """연락 분석 결과 (experiments/analysis/contact_insights.py)"""
    path = os.path.join(OUTPUT, "analysis", "contact_insights", "result.json")
    if not os.path.exists(path):
        raise HTTPException(404, "분석 결과 없음: experiments/analysis/contact_insights.py를 먼저 실행하세요")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@app.get("/api/models")
def models():
    return [{"key": m.key, "group": m.group, "groupLabel": m.group_label, "k": m.k, "label": m.label,
             "numClusters": len(m.members), "numFeeds": len(m.cluster_of)}
            for m in list(RESULTS.values())]


@app.post("/api/reload")
def reload_results():
    """새로 학습이 끝난 결과 불러오기"""
    return {"loaded": load_results()}


@app.get("/api/clusters")
def clusters(model: str):
    m = _get_model(model)
    out = []
    for cid, size in m.cluster_sizes():
        dist, fid = m.members[cid][0]  # 중심점에 가장 가까운 이미지 = 대표 이미지
        out.append({"clusterId": cid, "size": size, "rep": {"feedId": fid, "url": URL_BY_FEED.get(fid)}})
    return out


@app.get("/api/cluster")
def cluster(model: str, clusterId: int, n: int = Query(60, le=300), mode: str = "nearest", seed: int = 0):
    m = _get_model(model)
    if clusterId not in m.members:
        raise HTTPException(404, "클러스터 없음")
    return {"clusterId": clusterId, "size": len(m.members[clusterId]),
            "items": _with_url(m.sample(clusterId, n, mode, seed))}


@app.get("/api/feed")
def feed(feedId: int, k: int = 500, n: int = Query(12, le=60)):
    """한 피드가 모델별로 속한 클러스터와 그 대표 이미지 (같은 K끼리 비교)"""
    if feedId not in URL_BY_FEED:
        raise HTTPException(404, "피드 없음")
    out = []
    for m in list(RESULTS.values()):
        if m.k != k:
            continue
        cid = m.cluster_of.get(feedId)
        if cid is None:
            out.append({"model": m.key, "label": m.label, "clusterId": None})
            continue
        out.append({"model": m.key, "label": m.label, "clusterId": cid, "size": len(m.members[cid]),
                    "items": _with_url(m.sample(cid, n, "nearest"))})
    return {"feedId": feedId, "url": URL_BY_FEED[feedId], "models": out}


@app.get("/api/random-feed")
def random_feed():
    return {"feedId": random.choice(list(URL_BY_FEED))}


def _make_thumb(data, path):
    image = Image.open(BytesIO(data)).convert("RGB")
    image.thumbnail((THUMB_SIZE, THUMB_SIZE * 2))
    image.save(path, "JPEG", quality=82)


@app.get("/thumb")
async def thumb(url: str):
    global _session
    if url not in KNOWN_URLS:
        raise HTTPException(400, "피드 이미지 URL이 아닙니다")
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


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("VIEWER_PORT", "8501")), log_level="warning")

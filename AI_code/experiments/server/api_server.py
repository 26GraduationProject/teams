"""
클러스터 할당 API 서버

실행:
    conda run -n grade_project python api_server.py
    conda run -n grade_project python api_server.py --port 9000

POST /assign
    Body: {"image_url": "https://...", "feedAiModelId": 1}
    Response: {"clusterId": 42, "feedAiModelId": 1}

GET /health
    Response: {"status": "ok", "loadedModels": [1], "ready": true}
"""

import os

import aiohttp
import torch
import clip
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from cluster_inference import ClusterInference
from utils.clip_config import CLIP_MODEL_NAME
from utils import ImageHandler
from utils.image_url import cdn_url

load_dotenv()


# ── 전역 상태 ──────────────────────────────────────────────────────────────────
_model = None
_preprocess = None
_inferences: dict = {}
_device: str = None


def load_resources():
    global _model, _preprocess, _inferences, _device

    _device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[startup] device={_device}  clip={CLIP_MODEL_NAME}")

    _model, _preprocess = clip.load(CLIP_MODEL_NAME, device=_device)

    _inferences[1] = ClusterInference("models/1")
    # 새 모델 추가 시 여기에 등록

    print(f"[startup] ready — models={list(_inferences.keys())}")


# ── FastAPI ────────────────────────────────────────────────────────────────────
app = FastAPI(title="Cluster Assign API")


class AssignRequest(BaseModel):
    image_url: str
    feedAiModelId: int


class AssignResponse(BaseModel):
    clusterId: int
    feedAiModelId: int


@app.post("/assign", response_model=AssignResponse)
async def assign(req: AssignRequest):
    if _model is None:
        raise HTTPException(status_code=503, detail="모델이 로드되지 않았습니다")

    match req.feedAiModelId:
        case 1:
            inference = _inferences[1]
        case _:
            raise HTTPException(status_code=404, detail=f"feedAiModelId={req.feedAiModelId} 모델을 찾을 수 없습니다.")

    async with aiohttp.ClientSession() as session:
        image = await ImageHandler.getImage(cdn_url(req.image_url), session)

    if image is None:
        raise HTTPException(status_code=400, detail=f"이미지를 불러올 수 없습니다: {req.image_url}")

    tensor = _preprocess(image).unsqueeze(0).to(_device)
    with torch.no_grad():
        vector = _model.encode_image(tensor).cpu().numpy()[0]

    result = inference.assign(vector)
    return AssignResponse(clusterId=int(result["cluster_id"]), feedAiModelId=req.feedAiModelId)


@app.get("/health")
def health():
    return {"status": "ok", "loadedModels": list(_inferences.keys()), "ready": _model is not None}


# ── 진입점 ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    load_resources()

    uvicorn.run(app, host=args.host, port=args.port)

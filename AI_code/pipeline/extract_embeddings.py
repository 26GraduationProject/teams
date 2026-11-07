"""
DB의 전체 피드 이미지를 여러 임베딩 모델로 추출해 output/embeddings/{모델}/saved_features_all.npz 로 저장

- 이미지는 한 번만 다운로드해서 모든 모델에 넣음 (다운로드 대역폭이 병목)
- 다운로드는 동시에 여러 장(--concurrency), 임베딩은 모델별 GPU 배치로 처리
- 이미지 디코딩은 실시간 서버와 동일 (bytes → PIL RGB → 모델별 preprocess)
- 원본 이미지는 디스크에 캐시하지 않음 (평균 1.7MB × 40만 장)
- 기존 임베딩(saved_features_all.npz, incremental/*.npz)과 체크포인트에 있는 피드는 다시 받지 않음
- 받을 피드가 --max-download를 넘으면 받지 않고 멈춤 (대량 트래픽 방지)

실행:
    python pipeline/extract_embeddings.py --dry-run                        # 받을 양만 확인
    python pipeline/extract_embeddings.py                                  # 지원 모델 전체, 새 피드만
    python pipeline/extract_embeddings.py --models ViT-L/14,dinov2_vitl14
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import asyncio
import glob
import json
import time
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import aiohttp
import numpy as np
import torch
from dotenv import load_dotenv
from PIL import Image

from pipeline.embedders import EMBEDDING_MODELS, get_embedder, model_slug
from pipeline import paths
from utils.Mysql import Mysql
from utils.image_url import cdn_url

load_dotenv()

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_OUTPUT_ROOT = paths.EMBEDDINGS_DIR

BATCH_SIZE = 64
CHECKPOINT_EVERY = 30000
PROGRESS_EVERY = 2000
RETRIES = 2


def first_image_url(image_field):
    """feed.image(JSON 배열)에서 첫 번째 이미지 URL 추출 → CloudFront 주소로 변환해 반환 (pipeline/main.py와 동일 규칙)"""
    try:
        image_urls = json.loads(image_field) if isinstance(image_field, str) else image_field
    except (TypeError, ValueError):
        return None
    if not isinstance(image_urls, (list, tuple)) or not image_urls:
        return None
    url = image_urls[0]
    if isinstance(url, dict):
        url = url.get("image")
    return cdn_url(url) if isinstance(url, str) and url else None


async def fetch_feed_urls():
    mysql = Mysql()
    rows = await mysql.do(
        "SELECT feedId, image FROM feed WHERE image IS NOT NULL ORDER BY feedId DESC"
    )
    await mysql.close()
    feeds = [(int(feed_id), first_image_url(image)) for feed_id, image in rows]
    return [(feed_id, url) for feed_id, url in feeds if url]


def load_existing(path):
    """기존 npz → {feedId: vector}"""
    if not path or not os.path.exists(path):
        return {}
    data = np.load(path, allow_pickle=True)
    return {int(f.split("_")[1]): v for f, v in zip(data["filenames"], data["features"])}


class ModelState:
    """모델별 임베딩 결과 + 체크포인트 관리"""

    def __init__(self, name, output_root, feeds):
        self.name = name
        directory = os.path.join(output_root, model_slug(name))
        os.makedirs(directory, exist_ok=True)
        self.output = os.path.join(directory, "saved_features_all.npz")
        self.checkpoint = os.path.join(directory, "saved_features_all.partial.npz")
        current_ids = {fid for fid, _ in feeds}
        sources = [self.output, *sorted(glob.glob(os.path.join(directory, "incremental", "*.npz"))), self.checkpoint]
        self.vectors = {}
        for path in sources:
            self.vectors.update({fid: v for fid, v in load_existing(path).items() if fid in current_ids})
        self.embedder = None
        self.ready = []  # [(feedId, tensor)]

    def save_checkpoint(self, url_by_id):
        if not self.vectors:
            return
        ids = list(self.vectors)
        np.savez(
            self.checkpoint,
            filenames=np.array([f"feed_{fid}_0" for fid in ids]),
            features=np.stack([self.vectors[fid] for fid in ids]).astype(np.float16),
            urls=np.array([url_by_id[fid] for fid in ids]),
        )


class Extractor:
    def __init__(self, states, concurrency):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.states = states
        for state in states:
            print(f"  - 모델 로드: {state.name}", flush=True)
            state.embedder = get_embedder(state.name, self.device)
        self.concurrency = concurrency
        self.cpu_pool = ThreadPoolExecutor(max_workers=min(16, os.cpu_count() or 4))
        self.gpu_pool = ThreadPoolExecutor(max_workers=1)  # GPU 작업은 직렬로, 이벤트 루프는 계속 다운로드

    def _decode(self, data, needed):
        # 실시간 서버(ImageHandler.getImage)와 동일한 디코딩 후 모델별 전처리
        image = Image.open(BytesIO(data)).convert("RGB")
        return {state: state.embedder.preprocess(image) for state in needed}

    async def _download(self, session, url):
        for attempt in range(RETRIES + 1):
            try:
                async with session.get(url, timeout=aiohttp.ClientTimeout(total=60)) as response:
                    if response.status != 200:
                        return None
                    if "image" not in response.headers.get("Content-Type", ""):
                        return None
                    return await response.read()
            except Exception:
                if attempt == RETRIES:
                    return None
                await asyncio.sleep(1 + attempt)

    async def _load_tensors(self, session, url, needed):
        data = await self._download(session, url)
        if data is None:
            return None
        try:
            return await asyncio.get_running_loop().run_in_executor(self.cpu_pool, self._decode, data, needed)
        except Exception:
            return None

    async def _flush(self, state):
        batch, state.ready = state.ready, []
        if not batch:
            return
        vectors = await asyncio.get_running_loop().run_in_executor(
            self.gpu_pool, state.embedder.encode, torch.stack([t for _, t in batch])
        )
        for (fid, _), v in zip(batch, vectors):
            state.vectors[fid] = v.astype(np.float16)

    async def run(self, todo, on_progress):
        """todo: [(feedId, url, [필요한 ModelState])]"""
        connector = aiohttp.TCPConnector(limit=self.concurrency)
        items = iter(todo)

        async def worker(session):
            # 느린 이미지 하나가 다른 이미지를 막지 않도록, 각 워커가 끝나는 대로 다음 URL을 가져감
            for feed_id, url, needed in items:
                tensors = await self._load_tensors(session, url, needed)
                if tensors is not None:
                    for state, tensor in tensors.items():
                        state.ready.append((feed_id, tensor))
                for state in self.states:
                    if len(state.ready) >= BATCH_SIZE:
                        await self._flush(state)
                await on_progress(failed=tensors is None)

        async with aiohttp.ClientSession(connector=connector) as session:
            await asyncio.gather(*[worker(session) for _ in range(self.concurrency)])
        for state in self.states:
            await self._flush(state)


def save_npz(path, feeds, vectors_by_id):
    """feedId DESC 순서(feeds 순서)로 저장. 실패한 피드는 제외"""
    kept = [(fid, url) for fid, url in feeds if fid in vectors_by_id]
    tmp = path + ".tmp.npz"
    np.savez(
        tmp,
        filenames=np.array([f"feed_{fid}_0" for fid, _ in kept]),
        features=np.stack([vectors_by_id[fid] for fid, _ in kept]).astype(np.float16),
        urls=np.array([url for _, url in kept]),
    )
    if os.path.exists(path):  # 직전 버전 하나를 보관
        os.replace(path, path.replace(".npz", ".prev.npz"))
    os.replace(tmp, path)
    return len(kept)


async def main(args):
    model_names = [m.strip() for m in args.models.split(",") if m.strip()]
    if args.limit and args.output_root == DEFAULT_OUTPUT_ROOT:
        raise SystemExit("--limit은 전체 파일을 잘라 덮어쓰므로 --output-root를 따로 지정할 때만 쓸 수 있습니다")

    print(f"[1] DB에서 피드 목록 조회 중...")
    feeds = await fetch_feed_urls()
    if args.limit:
        feeds = feeds[:args.limit]
    url_by_id = dict(feeds)
    print(f"  - 이미지 URL 있는 피드: {len(feeds):,}개")

    states = [ModelState(name, args.output_root, feeds) for name in model_names]
    for state in states:
        print(f"  - [{state.name}] 기존 임베딩: {len(state.vectors):,}개")

    todo = []
    for fid, url in feeds:
        needed = [state for state in states if fid not in state.vectors]
        if needed:
            todo.append((fid, url, needed))
    print(f"  - 다운로드할 피드: {len(todo):,}개 (예상 약 {len(todo) * 1.7 / 1024:.1f}GB)")
    if args.dry_run:
        print("미리보기만 했습니다.")
        return
    if len(todo) > args.max_download:
        raise SystemExit(f"받을 피드({len(todo):,})가 --max-download({args.max_download:,})를 넘어 멈춥니다. "
                         "의도한 것이면 값을 올려 다시 실행하세요.")

    if todo:
        print(f"\n[2] 임베딩 추출 (동시 다운로드 {args.concurrency}, 배치 {BATCH_SIZE})")
        extractor = Extractor(states, args.concurrency)
        stats = {"done": 0, "failed": 0}
        start = time.time()

        async def on_progress(failed):
            stats["done"] += 1
            stats["failed"] += int(failed)
            if stats["done"] % PROGRESS_EVERY == 0:
                elapsed = time.time() - start
                rate = stats["done"] / elapsed
                eta = (len(todo) - stats["done"]) / rate if rate else 0
                print(f"  - [{stats['done']:,}/{len(todo):,}] 실패 {stats['failed']:,} | "
                      f"{rate:.1f} img/s | 남은 시간 약 {eta / 3600:.1f}h", flush=True)
            if stats["done"] % CHECKPOINT_EVERY == 0:
                for state in states:
                    state.save_checkpoint(url_by_id)
                print(f"  - 체크포인트 저장", flush=True)

        await extractor.run(todo, on_progress)
        print(f"  - 추출 완료: {stats['done']:,}개 중 실패 {stats['failed']:,} ({time.time() - start:.0f}s)")

    print(f"\n[3] 저장")
    for state in states:
        n = save_npz(state.output, feeds, state.vectors)
        print(f"  - [{state.name}] {n:,}개 → {state.output}")
        if os.path.exists(state.checkpoint):
            os.remove(state.checkpoint)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default=",".join(EMBEDDING_MODELS), help="쉼표로 구분한 모델 목록")
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--concurrency", type=int, default=48)
    parser.add_argument("--limit", type=int, default=None, help="테스트용: 최신 N개 피드만")
    parser.add_argument("--dry-run", action="store_true", help="받을 양만 확인")
    parser.add_argument("--max-download", type=int, default=20000, help="이보다 많이 받아야 하면 멈춤")
    asyncio.run(main(parser.parse_args()))

"""
신규 피드 클러스터 배치 할당 (cron 등으로 주기 실행)

DB feedCluster에 아직 행이 없는 (피드, 모델) 조합을 찾아:
  1. 피드 첫 이미지를 한 번만 다운로드해 필요한 임베딩 모델들로 임베딩
  2. 모델별 서비스 중인 중심점(paths.MODELS[id]["serving_k"])으로 ClusterInference.assign() — 운영 서버와 같은 코드
  3. feedCluster에 삽입 (같은 피드·모델 행이 그사이 생겼으면 건너뜀)
  4. 새 임베딩은 output/embeddings/{모델}/incremental/ 에 저장 (재학습 때 합칠 수 있도록)

- 대상 모델: paths.BATCH_MODELS 중 DB feedAiModel에 있는 모델 (--models 로 지정 가능, --models all = DB에 있는 전부)
- --retry-failed: clusterId=-999(이미지 로드 실패 표시) 행도 다시 시도해서 갱신
- 기본은 미리보기, --execute 를 붙여야 DB에 씀
- 동시에 두 번 실행되지 않도록 잠금 파일 사용

실행:
    python pipeline/batch_assign.py                       # 미리보기
    python pipeline/batch_assign.py --execute             # 실제 반영
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import asyncio
import contextlib
import fcntl
import io
import json
import time
from collections import defaultdict
from datetime import datetime

import numpy as np
from dotenv import load_dotenv

from inference.cluster_inference import ClusterInference
from pipeline import paths
from pipeline.extract_embeddings import Extractor, first_image_url
from utils.Mysql import Mysql

load_dotenv()

FAILED_CLUSTER_ID = -999
LOCK_FILE = os.path.join(paths.LOG_DIR, "batch_assign.lock")
# 이미지 로드 실패 피드는 DB에 표시하지 않고 로컬에 기록해, 실패 횟수만큼 늘어나는 간격(1·2·4·…시간, 최대 24시간)이 지난 뒤에만 다시 시도
# (cron으로 자주 돌릴 때 같은 깨진 이미지 때문에 매번 임베딩 모델을 올리지 않도록)
FAILED_FILE = os.path.join(paths.LOG_DIR, "batch_assign_failed.json")


def load_failed():
    try:
        with open(FAILED_FILE, encoding="utf-8") as f:
            return {int(k): v for k, v in json.load(f).items()}
    except (OSError, ValueError):
        return {}


def save_failed(failed):
    os.makedirs(os.path.dirname(FAILED_FILE), exist_ok=True)
    with open(FAILED_FILE, "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in failed.items()}, f)


def in_backoff(entry, now):
    """entry = {"count": 실패 횟수, "last": 마지막 실패 시각(초)}"""
    wait = min(3600 * 2 ** (entry["count"] - 1), 86400)
    return now - entry["last"] < wait


def log(msg):
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


class EmbeddingState:
    """Extractor가 요구하는 모양 (name, embedder, ready, vectors)"""

    def __init__(self, name):
        self.name = name
        self.embedder = None
        self.ready = []
        self.vectors = {}


def target_models(mysql, requested):
    mysql.cursor.execute("SELECT feedAiModelId, isActive, title FROM feedAiModel")
    in_db = {row[0]: row for row in mysql.cursor.fetchall()}
    ids = sorted(in_db) if requested == "all" else (requested or paths.BATCH_MODELS)
    models = []
    for model_id in ids:
        if model_id not in in_db:
            log(f"  - feedAiModelId={model_id}: DB feedAiModel에 없음 → 건너뜀")
        elif model_id not in paths.MODELS:
            log(f"  - feedAiModelId={model_id}: paths.MODELS에 등록 안 됨 → 건너뜀")
        elif not os.path.exists(os.path.join(paths.serving_dir(model_id), "centroids.npy")):
            log(f"  - feedAiModelId={model_id}: 중심점 없음 ({paths.serving_dir(model_id)}) → 건너뜀")
        else:
            models.append(model_id)
    return models


def find_missing(mysql, model_id, retry_failed, limit):
    """feedCluster에 행이 없는(또는 -999인) 피드 → [(feedId, url, is_retry)]"""
    query = """
        SELECT f.feedId, f.image, fc.feedClusterId IS NOT NULL AS is_retry
        FROM feed f
        LEFT JOIN feedCluster fc ON fc.feedId = f.feedId AND fc.feedAiModelId = %s
        WHERE f.image IS NOT NULL AND (fc.feedId IS NULL {retry})
        ORDER BY f.feedId DESC
        {limit}
    """.format(
        retry=f"OR fc.clusterId = {FAILED_CLUSTER_ID}" if retry_failed else "",
        limit=f"LIMIT {int(limit)}" if limit else "",
    )
    mysql.cursor.execute(query, (model_id,))
    out = []
    for feed_id, image, is_retry in mysql.cursor.fetchall():
        url = first_image_url(image)
        if url:
            out.append((int(feed_id), url, bool(is_retry)))
    return out


def save_incremental(state, url_by_id, stamp):
    if not state.vectors:
        return None
    directory = os.path.join(paths.embedding_dir(state.name), "incremental")
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, f"{stamp}.npz")
    ids = list(state.vectors)
    np.savez(
        path,
        filenames=np.array([f"feed_{fid}_0" for fid in ids]),
        features=np.stack([state.vectors[fid] for fid in ids]).astype(np.float16),
        urls=np.array([url_by_id[fid] for fid in ids]),
    )
    return path


def write_rows(mysql, model_id, assignments, retry_ids):
    """새 피드는 INSERT (그사이 다른 경로로 행이 생겼으면 건너뜀), -999 재시도는 UPDATE"""
    inserted = updated = 0
    for feed_id, cluster_id in assignments:
        if feed_id in retry_ids:
            mysql.cursor.execute(
                "UPDATE feedCluster SET clusterId = %s WHERE feedId = %s AND feedAiModelId = %s AND clusterId = %s",
                (cluster_id, feed_id, model_id, FAILED_CLUSTER_ID),
            )
            updated += mysql.cursor.rowcount
        else:
            mysql.cursor.execute(
                """INSERT INTO feedCluster (feedId, clusterId, feedAiModelId)
                   SELECT %s, %s, %s FROM DUAL
                   WHERE NOT EXISTS (SELECT 1 FROM feedCluster WHERE feedId = %s AND feedAiModelId = %s)""",
                (feed_id, cluster_id, model_id, feed_id, model_id),
            )
            inserted += mysql.cursor.rowcount
    return inserted, updated


async def run(args):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    mysql = Mysql()
    try:
        log("[1] 대상 모델 확인")
        models = target_models(mysql, args.models)
        if not models:
            log("  - 대상 모델 없음")
            return
        log(f"  - 대상: {[(m, paths.MODELS[m]['label'], 'k' + str(paths.MODELS[m]['serving_k'])) for m in models]}")

        log("[2] 클러스터 미할당 피드 조회")
        missing = {}       # model_id → [(feedId, url, is_retry)]
        url_by_id = {}
        for model_id in models:
            missing[model_id] = find_missing(mysql, model_id, args.retry_failed, args.limit)
            n_retry = sum(r for _, _, r in missing[model_id])
            log(f"  - feedAiModelId={model_id}: {len(missing[model_id]):,}개 (그중 -999 재시도 {n_retry:,})")
            url_by_id.update({fid: url for fid, url, _ in missing[model_id]})
        failed = load_failed()
        now = time.time()
        waiting = {fid for fid in url_by_id if fid in failed and in_backoff(failed[fid], now)}
        if waiting:
            log(f"  - 이미지 로드 실패로 재시도 대기 중인 피드 {len(waiting):,}개 건너뜀 ({os.path.relpath(FAILED_FILE, paths.ROOT)})")
            for model_id in models:
                missing[model_id] = [r for r in missing[model_id] if r[0] not in waiting]
            url_by_id = {fid: url for fid, url in url_by_id.items() if fid not in waiting}
        if not url_by_id:
            log("  - 할당할 피드 없음")
            return
        if not args.execute:
            log(f"미리보기: 피드 {len(url_by_id):,}개를 임베딩·할당할 예정입니다. 실제로 하려면 --execute")
            return

        # 임베딩 모델별로 필요한 피드 모으기 (같은 임베딩을 쓰는 모델은 한 번만 계산)
        states = {}
        needed_by_feed = defaultdict(list)
        for model_id in models:
            emb = paths.MODELS[model_id]["embedding"]
            state = states.setdefault(emb, EmbeddingState(emb))
            for fid, _, _ in missing[model_id]:
                if state not in needed_by_feed[fid]:
                    needed_by_feed[fid].append(state)
        todo = [(fid, url_by_id[fid], needed) for fid, needed in needed_by_feed.items()]

        log(f"[3] 임베딩 추출: 피드 {len(todo):,}개, 모델 {list(states)}")
        start = time.time()
        extractor = Extractor(list(states.values()), args.concurrency)
        stats = {"failed": 0}

        async def on_progress(failed):
            stats["failed"] += int(failed)

        await extractor.run(todo, on_progress)
        log(f"  - 완료 ({time.time() - start:.0f}s), 이미지 로드 실패 {stats['failed']:,}개 (점점 긴 간격으로 다시 시도)")
        done = set().union(*(set(st.vectors) for st in states.values()))
        for fid, _, _ in todo:
            if fid in done:
                failed.pop(fid, None)
            else:
                count = failed.get(fid, {}).get("count", 0) + 1
                failed[fid] = {"count": count, "last": now}
        save_failed(failed)
        for state in states.values():
            path = save_incremental(state, url_by_id, stamp)
            if path:
                log(f"  - 임베딩 저장: {path}")

        log("[4] 클러스터 할당 + DB 반영")
        for model_id in models:
            state = states[paths.MODELS[model_id]["embedding"]]
            rows = [(fid, is_retry) for fid, _, is_retry in missing[model_id] if fid in state.vectors]
            if not rows:
                log(f"  - feedAiModelId={model_id}: 반영할 피드 없음")
                continue
            with contextlib.redirect_stdout(io.StringIO()):  # 클러스터 ID 목록 출력 생략
                inference = ClusterInference(paths.serving_dir(model_id))
            vectors = np.stack([state.vectors[fid] for fid, _ in rows]).astype(np.float32)
            cluster_ids = inference.assign(vectors)["cluster_ids"]
            assignments = [(fid, int(cid)) for (fid, _), cid in zip(rows, cluster_ids)]
            retry_ids = {fid for fid, is_retry in rows if is_retry}
            mysql.conn.autocommit(False)
            try:
                inserted, updated = write_rows(mysql, model_id, assignments, retry_ids)
                mysql.conn.commit()
            except Exception:
                mysql.conn.rollback()
                raise
            finally:
                mysql.conn.autocommit(True)
            log(f"  - feedAiModelId={model_id}: 삽입 {inserted:,}, -999 갱신 {updated:,}, "
                f"건너뜀(이미 존재) {len(assignments) - inserted - updated:,}")
        log("완료")
    finally:
        mysql.conn.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=lambda s: s if s == "all" else [int(x) for x in s.split(",")], default=None,
                        help="대상 feedAiModelId (쉼표 구분, 기본: paths.BATCH_MODELS, all = DB에 있는 전부)")
    parser.add_argument("--retry-failed", action="store_true", help="clusterId=-999 행도 다시 할당")
    parser.add_argument("--limit", type=int, default=None, help="모델별 최대 처리 피드 수 (최신 순)")
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--execute", action="store_true", help="실제로 DB에 씀 (기본: 미리보기)")
    args = parser.parse_args()

    os.makedirs(paths.LOG_DIR, exist_ok=True)
    with open(LOCK_FILE, "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            log("이전 배치가 아직 실행 중이라 이번 실행은 건너뜁니다")
            return
        asyncio.run(run(args))


if __name__ == "__main__":
    main()

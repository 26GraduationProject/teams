"""
피드 이미지 벡터화 → 피드 유사 검색 FAISS 인덱스 (옛 studio-inpose_ai-server feedVectorize.py 대체)

옛 코드 버그 수정: feed.image 항목이 대부분 {"image": url, "ratio": ...} 객체인데 객체를 통째로
다운로드 함수에 넘겨 TypeError → 해당 피드가 'error' 처리되거나 벡터화가 멈춤.
또 userArea 테이블에 areaId 컬럼이 없어져(cityId로 변경) 메타데이터 조회도 실패 → city 테이블로 변환.
여기서는 항목이 문자열이든 객체든 주소를 꺼내 쓰고, 주소는 조회 직후 CloudFront로 변환.

처리 대상 (옛 코드와 같은 조건):
    feed.vectorizeStatus = 'false' (+ --retry-errors 시 'error'), feed.isDelete = 'false',
    user.accountState = 'normal', user.languageId = 2, 최근 6개월 피드
처리:
    피드의 모든 이미지를 CLIP(ViT-L/14, 운영과 같은 OpenAI CLIP)으로 임베딩 → 인덱스에 추가
    (이미 있는 이미지는 메타데이터만 갱신) → 배치마다 인덱스 저장 → DB vectorizeStatus 갱신
    ('true': 모든 이미지 성공 / 'error': 한 장이라도 실패)
결과 파일: output/vectorized/feed.index, feedMapping.json (기존 파일은 backup/ 으로 보관)

실행:
    python pipeline/feed_vectorize.py                          # 미리보기 (대상 수만 확인)
    python pipeline/feed_vectorize.py --execute                # 실제 실행
    python pipeline/feed_vectorize.py --execute --retry-errors # 'error' 피드도 다시 처리
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import asyncio
import fcntl
import json
import shutil
import time
from collections import defaultdict
from datetime import datetime

from dotenv import load_dotenv

from pipeline import paths
from pipeline.batch_assign import EmbeddingState
from pipeline.extract_embeddings import Extractor
from pipeline.feed_faiss import FeedFaissIndex
from utils.Mysql import Mysql
from utils.image_url import cdn_images

load_dotenv()

EMBEDDING_MODEL = "ViT-L/14"
DIMENSION = 768
LOCK_FILE = os.path.join(paths.LOG_DIR, "feed_vectorize.lock")

TARGET_WHERE = """
    feed.isDelete = 'false'
    AND user.accountState = 'normal'
    AND user.languageId = 2
    AND feed.createdAt >= DATE_SUB(NOW(), INTERVAL 6 MONTH)
"""


def log(msg):
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


def image_urls(image_field):
    """feed.image(JSON 배열) → CloudFront 주소 목록 (항목이 문자열이든 {"image": ...} 객체든 처리)"""
    try:
        items = json.loads(image_field) if isinstance(image_field, str) else image_field
    except (TypeError, ValueError):
        return None
    if not isinstance(items, list):
        return None
    urls = []
    for item in cdn_images(items):
        url = item.get("image") if isinstance(item, dict) else item
        urls.append(url if isinstance(url, str) and url else None)
    return urls


def fetch_batch(mysql, statuses, after_feed_id, batch_size):
    mysql.ensure_connection()  # 다운로드가 길어져도 연결 유지
    placeholders = ",".join(["%s"] * len(statuses))
    mysql.cursor.execute(f"""
        SELECT feed.feedId, feed.image, feed.userId, feed.isDelete, user.type, feed.workType,
               feedLocation.feedLocationId, userAuth.sex, profile.payType, profile.exposeType
        FROM feed
        JOIN user ON user.userId = feed.userId
        JOIN profile ON user.userId = profile.userId
        JOIN userAuth ON user.userId = userAuth.userId
        LEFT JOIN feedLocation ON feedLocation.feedId = feed.feedId
        WHERE feed.vectorizeStatus IN ({placeholders}) AND {TARGET_WHERE} AND feed.feedId > %s
        ORDER BY feed.feedId ASC
        LIMIT %s
    """, [*statuses, after_feed_id, batch_size])
    return mysql.cursor.fetchall()


def fetch_lists(mysql, query, ids):
    if not ids:
        return {}
    mysql.cursor.execute(query.format(",".join(["%s"] * len(ids))), list(ids))
    out = defaultdict(list)
    for key, value in mysql.cursor.fetchall():
        out[key].append(value)
    return out


def build_meta(rows, mysql):
    """옛 feedVectorize와 같은 메타데이터 (검색 필터용)"""
    user_ids = {r[2] for r in rows}
    feed_ids = {r[0] for r in rows}
    # userArea는 이제 cityId만 가짐 → city 테이블로 areaId(광역 지역) 변환 (옛 인덱스의 areaId와 같은 값)
    areas = fetch_lists(mysql, """
        SELECT DISTINCT userArea.userId, city.areaId
        FROM userArea JOIN city ON city.cityId = userArea.cityId
        WHERE userArea.userId IN ({}) AND userArea.isDelete = 'false'""", user_ids)
    categories = fetch_lists(mysql, "SELECT feedId, categoryId FROM feedCategory WHERE feedId IN ({})", feed_ids)
    fields = fetch_lists(mysql, "SELECT userId, fieldId FROM userField WHERE userId IN ({})", user_ids)
    metas = {}
    for feed_id, _, user_id, is_delete, utype, work_type, location_id, sex, pay_type, expose_type in rows:
        metas[feed_id] = {
            "userId": user_id,
            "isDelete": str(is_delete).strip().lower() == "true",
            "type": utype,
            "sex": sex,
            "payType": pay_type,
            "exposeType": expose_type or "all",
            "workType": work_type,
            "areaId": areas.get(user_id, []),
            "categoryId": categories.get(feed_id, []),
            "fieldId": fields.get(user_id, []),
            "isLocation": location_id not in (None, 0),
        }
    return metas


def count_targets(mysql, statuses):
    placeholders = ",".join(["%s"] * len(statuses))
    mysql.cursor.execute(f"""
        SELECT feed.vectorizeStatus, COUNT(*), COALESCE(SUM(JSON_LENGTH(feed.image)), 0)
        FROM feed
        JOIN user ON user.userId = feed.userId
        JOIN profile ON user.userId = profile.userId
        JOIN userAuth ON user.userId = userAuth.userId
        WHERE feed.vectorizeStatus IN ({placeholders}) AND {TARGET_WHERE}
        GROUP BY feed.vectorizeStatus
    """, statuses)
    return mysql.cursor.fetchall()


async def run(args):
    statuses = ["false", "error"] if args.retry_errors else ["false"]
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    index_path = os.path.join(out_dir, "feed.index")
    mapping_path = os.path.join(out_dir, "feedMapping.json")
    mysql = Mysql()
    try:
        log("[1] 대상 확인")
        for status, n_feeds, n_images in count_targets(mysql, statuses):
            log(f"  - vectorizeStatus='{status}': 피드 {n_feeds:,}개, 이미지 {int(n_images):,}장")

        index = FeedFaissIndex(index_path, mapping_path, DIMENSION)
        if not os.path.exists(index_path) and args.seed_from:
            log(f"  - 인덱스 없음 → 시작점으로 복사: {args.seed_from}")
            if args.execute:
                for name in ("feed.index", "feedMapping.json"):
                    shutil.copy2(os.path.join(args.seed_from, name), os.path.join(out_dir, name))
        if os.path.exists(index_path):
            index.load()
        log(f"  - 현재 인덱스: {index.index.ntotal:,}개 벡터")
        if not args.execute:
            log("미리보기만 했습니다. 실제로 하려면 --execute")
            return

        state = EmbeddingState(EMBEDDING_MODEL)
        extractor = Extractor([state], args.concurrency)
        cursor_id, done_feeds, start = 0, 0, time.time()
        totals = {"true": 0, "error": 0, "added": 0, "updated": 0}

        while True:
            rows = fetch_batch(mysql, statuses, cursor_id, args.batch_size)
            if args.limit:
                rows = rows[:max(0, args.limit - done_feeds)]
            if not rows:
                break
            cursor_id = rows[-1][0]
            metas = build_meta(rows, mysql)

            # 이미지 단위 작업 목록 (이미 인덱스에 있으면 메타데이터만 갱신)
            todo, plan = [], {}
            for row in rows:
                feed_id = row[0]
                urls = image_urls(row[1])
                plan[feed_id] = urls
                if urls is None:
                    continue
                for i, url in enumerate(urls):
                    if url is None or index.exists(feed_id, i):
                        continue
                    todo.append(((feed_id, i), url, [state]))
            state.vectors.clear()
            if todo:
                await extractor.run(todo, lambda failed: asyncio.sleep(0))

            status_updates = []
            for feed_id, urls in plan.items():
                meta = metas[feed_id]
                if urls is None:
                    status_updates.append(("error", feed_id))
                    continue
                ok = True
                if any(index.exists(feed_id, i) for i in range(len(urls))):
                    index.update_meta(feed_id, meta)  # 이미 있는 이미지는 메타데이터만 갱신 (피드당 한 번)
                    totals["updated"] += 1
                for i, url in enumerate(urls):
                    if index.exists(feed_id, i):
                        continue
                    if url is not None and (feed_id, i) in state.vectors:
                        index.add(state.vectors[(feed_id, i)], {"feedId": feed_id, "index": i, **meta})
                        totals["added"] += 1
                    else:
                        ok = False
                status = "true" if ok else "error"
                totals[status] += 1
                status_updates.append((status, feed_id))

            # 인덱스를 먼저 저장하고 나서 DB 상태 갱신 (DB가 'true'인데 인덱스에 없는 상황 방지)
            index.save()
            if not args.skip_db_update:
                mysql.ensure_connection()
                mysql.cursor.executemany("UPDATE feed SET vectorizeStatus = %s WHERE feedId = %s", status_updates)
                mysql.conn.commit()

            done_feeds += len(rows)
            rate = done_feeds / (time.time() - start)
            log(f"  - 피드 {done_feeds:,}개 처리 (~feedId {cursor_id}) | 완료 {totals['true']:,}, 오류 {totals['error']:,} | "
                f"벡터 추가 {totals['added']:,} | 인덱스 {index.index.ntotal:,} | {rate:.1f} 피드/s")
            if args.limit and done_feeds >= args.limit:
                break

        log(f"완료: 피드 {done_feeds:,}개 (완료 {totals['true']:,}, 오류 {totals['error']:,}), "
            f"벡터 추가 {totals['added']:,}, 인덱스 {index.index.ntotal:,}개 → {index_path}"
            + (" (DB 상태 갱신 안 함)" if args.skip_db_update else ""))
    finally:
        mysql.conn.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true", help="실제 실행 (기본: 미리보기)")
    parser.add_argument("--retry-errors", action="store_true", help="vectorizeStatus='error' 피드도 다시 처리")
    parser.add_argument("--batch-size", type=int, default=2000, help="한 번에 처리하고 저장할 피드 수")
    parser.add_argument("--concurrency", type=int, default=48)
    parser.add_argument("--limit", type=int, default=None, help="테스트용: 최대 처리 피드 수")
    parser.add_argument("--out-dir", default=paths.VECTORIZED_DIR, help="인덱스 저장 폴더 (기본: output/vectorized)")
    parser.add_argument("--skip-db-update", action="store_true", help="테스트용: DB vectorizeStatus를 갱신하지 않음")
    parser.add_argument("--seed-from", default=None,
                        help="output/vectorized에 인덱스가 없을 때 시작점으로 복사할 폴더 (feed.index, feedMapping.json)")
    args = parser.parse_args()

    os.makedirs(paths.LOG_DIR, exist_ok=True)
    with open(LOCK_FILE, "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            log("이전 실행이 아직 진행 중이라 건너뜁니다")
            return
        asyncio.run(run(args))


if __name__ == "__main__":
    main()

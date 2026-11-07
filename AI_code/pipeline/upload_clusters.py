"""
pipeline/main.py가 만든 result_*.json을 DB에 업로드 (feedAiModel + feedCluster)

두 가지 모드:
    --new         feedAiModel에 새 모델을 등록하고, 받은 feedAiModelId로 feedCluster에 추가
                  --id N: 번호를 지정해 등록 (DB를 비운 뒤 paths.MODELS 번호와 맞출 때), --active: isActive='true'로 등록
    --replace N   feedAiModelId=N의 feedCluster 행을 백업(CSV) 후 삭제하고 새 결과로 교체 (한 트랜잭션)

기본은 미리보기이며, --execute 를 붙여야 DB에 씁니다.

실행:
    python pipeline/upload_clusters.py --result <result.json> --new --title "SigLIP 2" --content "설명"
    python pipeline/upload_clusters.py --result <result.json> --new --title ... --execute
    python pipeline/upload_clusters.py --result <result.json> --replace 1 --execute
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import csv
import json
from datetime import datetime

from dotenv import load_dotenv
from utils.Mysql import Mysql
from pipeline import paths

load_dotenv()

BACKUP_DIR = paths.DB_BACKUP_DIR
BATCH_SIZE = 5000

INSERT_QUERY = "INSERT INTO feedCluster (feedId, clusterId, feedAiModelId) VALUES (%s, %s, %s)"


def load_rows(path: str) -> list[tuple[int, int]]:
    """result JSON → [(feedId, clusterId)] (피드당 첫 이미지 1개)"""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    rows, seen = [], set()
    for r in data["results"]:
        fid = r.get("feedId")
        if fid is None or fid in seen:
            continue
        seen.add(fid)
        rows.append((int(fid), int(r["clusterId"])))
    return rows


def backup_model_rows(mysql: Mysql, model_id: int) -> str:
    os.makedirs(BACKUP_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(BACKUP_DIR, f"feedCluster_model{model_id}_{stamp}.csv")
    mysql.cursor.execute(
        "SELECT feedClusterId, feedId, clusterId, feedAiModelId, createdAt FROM feedCluster WHERE feedAiModelId = %s",
        (model_id,),
    )
    rows = mysql.cursor.fetchall()
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["feedClusterId", "feedId", "clusterId", "feedAiModelId", "createdAt"])
        writer.writerows(rows)
    print(f"  - 백업: {len(rows):,}행 → {path}")
    return path


def insert_rows(mysql: Mysql, rows, model_id: int):
    for start in range(0, len(rows), BATCH_SIZE):
        batch = [(fid, cid, model_id) for fid, cid in rows[start:start + BATCH_SIZE]]
        mysql.cursor.executemany(INSERT_QUERY, batch)
        print(f"  - [{min(start + BATCH_SIZE, len(rows)):,}/{len(rows):,}] 삽입", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", required=True, help="result_*.json 경로")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--new", action="store_true", help="feedAiModel에 새 모델 등록 후 추가")
    mode.add_argument("--replace", type=int, metavar="MODEL_ID", help="기존 feedAiModelId의 결과를 교체")
    parser.add_argument("--title", help="--new: feedAiModel.title")
    parser.add_argument("--content", default="", help="--new: feedAiModel.content")
    parser.add_argument("--id", type=int, help="--new: 등록할 feedAiModelId (없으면 AUTO_INCREMENT)")
    parser.add_argument("--active", action="store_true", help="--new: isActive='true'로 등록")
    parser.add_argument("--execute", action="store_true", help="지정 시 실제로 DB에 씀 (기본: 미리보기)")
    args = parser.parse_args()
    if args.new and not args.title:
        parser.error("--new 에는 --title 이 필요합니다")

    rows = load_rows(args.result)
    print(f"[업로드 대상] {args.result}")
    print(f"  - 피드 {len(rows):,}개, 클러스터 {len({c for _, c in rows})}개")
    for r in rows[:3]:
        print(f"  - 예시 (feedId, clusterId): {r}")

    mysql = Mysql()
    try:
        if args.new:
            active = "true" if args.active else "false"
            if args.id is not None:
                mysql.cursor.execute("SELECT COUNT(*) FROM feedAiModel WHERE feedAiModelId = %s", (args.id,))
                if mysql.cursor.fetchone()[0]:
                    raise SystemExit(f"feedAiModelId={args.id} 가 이미 있습니다 (--replace를 쓰세요)")
                mysql.cursor.execute("SELECT COUNT(*) FROM feedCluster WHERE feedAiModelId = %s", (args.id,))
                left = mysql.cursor.fetchone()[0]
                if left:
                    raise SystemExit(f"feedCluster에 feedAiModelId={args.id} 행이 {left:,}개 남아 있습니다")
                print(f"\n[신규 모델] feedAiModel 등록 예정: id={args.id}, title='{args.title}', isActive='{active}'")
            else:
                mysql.cursor.execute("SELECT COALESCE(MAX(feedAiModelId), 0) FROM feedAiModel")
                print(f"\n[신규 모델] feedAiModel 등록 예정: title='{args.title}', isActive='{active}' "
                      f"(현재 최대 id={mysql.cursor.fetchone()[0]}, 실제 id는 AUTO_INCREMENT로 결정)")
        else:
            mysql.cursor.execute("SELECT COUNT(*) FROM feedCluster WHERE feedAiModelId = %s", (args.replace,))
            existing = mysql.cursor.fetchone()[0]
            mysql.cursor.execute("SELECT feedAiModelId, isActive, title FROM feedAiModel WHERE feedAiModelId = %s",
                                 (args.replace,))
            model = mysql.cursor.fetchone()
            if model is None:
                raise SystemExit(f"feedAiModelId={args.replace} 가 feedAiModel에 없습니다")
            print(f"\n[교체] feedAiModel {model}: 기존 feedCluster {existing:,}행 → 백업 후 삭제, 새 {len(rows):,}행 삽입")

        if not args.execute:
            print("\n미리보기만 했습니다. 실제로 쓰려면 --execute 를 붙이세요.")
            return

        mysql.conn.autocommit(False)
        try:
            if args.new:
                if args.id is not None:
                    mysql.cursor.execute("INSERT INTO feedAiModel (feedAiModelId, isActive, title, content) VALUES (%s, %s, %s, %s)",
                                         (args.id, active, args.title, args.content))
                    model_id = args.id
                else:
                    mysql.cursor.execute("INSERT INTO feedAiModel (isActive, title, content) VALUES (%s, %s, %s)",
                                         (active, args.title, args.content))
                    model_id = mysql.cursor.lastrowid
                print(f"  - feedAiModel 등록: feedAiModelId={model_id}")
            else:
                model_id = args.replace
                backup_model_rows(mysql, model_id)
                mysql.cursor.execute("DELETE FROM feedCluster WHERE feedAiModelId = %s", (model_id,))
                print(f"  - 기존 행 삭제: {mysql.cursor.rowcount:,}행")
            insert_rows(mysql, rows, model_id)
            mysql.conn.commit()
            print(f"완료: feedAiModelId={model_id}, {len(rows):,}행 커밋")
        except Exception:
            mysql.conn.rollback()
            print("오류 발생 → 롤백했습니다")
            raise
    finally:
        mysql.conn.close()


if __name__ == "__main__":
    main()

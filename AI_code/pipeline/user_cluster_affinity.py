"""
유저별 상호작용 기반 클러스터 선호도 분석
feedId → clusterId 매핑과 DB 상호작용 데이터를 결합해
유저별 top 5 클러스터를 행동 유형별 + 총합으로 추출합니다.

DB userFeedCluster 반영 (--upload-model-id): 해당 feedAiModelId 행을 CSV 백업 후 삭제하고
유저별 top N 클러스터를 순위 순서대로 삽입 (한 트랜잭션, 기본은 미리보기 / --execute 시 실제 반영)

실행:
    conda run -n grade_project python pipeline/user_cluster_affinity.py --result <result.json> --output <out.json>
    conda run -n grade_project python pipeline/user_cluster_affinity.py --result <result.json> --output <out.json> --upload-model-id 1 --execute
"""

import json
import argparse
import asyncio
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from collections import defaultdict

from dotenv import load_dotenv
from utils.Mysql import Mysql

load_dotenv()

from pipeline import paths

RESULT_JSON = paths.result_json(1, 500)  # 기본: 운영 1번 모델 K=500
TOP_N = 3

INTERACTION_QUERIES = {
    "view": "SELECT userId, feedId FROM userFeedLog",
    "like": "SELECT userId, feedId FROM feedRecommend",
    "comment": "SELECT userId, feedId FROM feedComment WHERE isDelete='false'",
    "scrap": """
        SELECT sb.userId, sbl.targetId AS feedId
        FROM scrapBookList sbl
        JOIN scrapBook sb ON sb.scrapBookId = sbl.scrapBookId
        WHERE sbl.type = 'feed'
    """,
}


def load_feed_cluster_map(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return {r["feedId"]: r["clusterId"] for r in data["results"] if r["feedId"] is not None}


async def fetch_all_interactions(mysql: Mysql) -> dict[str, list[tuple]]:
    """행동 유형별 (userId, feedId) 쌍 수집"""
    result = {}
    for action, query in INTERACTION_QUERIES.items():
        rows = await mysql.do(query)
        result[action] = rows
        print(f"  [{action}] {len(rows):,}건")
    return result


def compute_top_clusters(interactions_by_action: dict, feed_cluster_map: dict, top_n: int) -> dict:
    """
    user → cluster → {action: count, ..., total: count} 집계 후 top N 추출
    """
    # user_id → cluster_id → action → count
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))

    unmapped = 0
    for action, pairs in interactions_by_action.items():
        for user_id, feed_id in pairs:
            cluster_id = feed_cluster_map.get(feed_id)
            if cluster_id is None:
                unmapped += 1
                continue
            data[user_id][cluster_id][action] += 1

    total_mapped = sum(
        sum(sum(actions.values()) for actions in clusters.values())
        for clusters in data.values()
    )
    print(f"\n  매핑된 상호작용: {total_mapped:,}건")
    print(f"  매핑 실패 (클러스터 없는 feedId): {unmapped:,}건")
    print(f"  유저 수: {len(data):,}명")

    result = {}
    actions = list(INTERACTION_QUERIES.keys())

    for user_id, cluster_map in data.items():
        ranked = []
        for cluster_id, action_counts in cluster_map.items():
            entry = {"clusterId": cluster_id}
            for a in actions:
                entry[a] = action_counts.get(a, 0)
            ranked.append(entry)

        ranked.sort(key=lambda x: sum(x[a] for a in actions), reverse=True)
        top = ranked[:top_n]

        total = {a: sum(c[a] for c in top) for a in actions}
        result[user_id] = {"clusters": top, "total": total}

    return result


def upload_user_clusters(top_clusters: dict, model_id: int, execute: bool):
    """userFeedCluster의 feedAiModelId=model_id 행을 백업 후 교체"""
    import csv
    from datetime import datetime

    rows = [
        (int(user_id), model_id, int(c["clusterId"]))
        for user_id, data in top_clusters.items()
        for c in data["clusters"]
    ]
    mysql = Mysql()
    try:
        mysql.cursor.execute("SELECT COUNT(*), COUNT(DISTINCT userId) FROM userFeedCluster WHERE feedAiModelId = %s", (model_id,))
        existing_rows, existing_users = mysql.cursor.fetchone()
        print(f"\n[userFeedCluster] feedAiModelId={model_id}: 기존 {existing_rows:,}행({existing_users:,}명) → "
              f"새 {len(rows):,}행({len(top_clusters):,}명)")
        if not execute:
            print("  미리보기만 했습니다. 실제로 쓰려면 --execute 를 붙이세요.")
            return

        backup_dir = paths.DB_BACKUP_DIR
        os.makedirs(backup_dir, exist_ok=True)
        backup_path = os.path.join(backup_dir, f"userFeedCluster_model{model_id}_{datetime.now():%Y%m%d_%H%M%S}.csv")
        mysql.cursor.execute(
            "SELECT userFeedClusterId, userId, feedAiModelId, clusterId, createdAt FROM userFeedCluster WHERE feedAiModelId = %s",
            (model_id,),
        )
        with open(backup_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["userFeedClusterId", "userId", "feedAiModelId", "clusterId", "createdAt"])
            writer.writerows(mysql.cursor.fetchall())
        print(f"  - 백업: {backup_path}")

        mysql.conn.autocommit(False)
        try:
            mysql.cursor.execute("DELETE FROM userFeedCluster WHERE feedAiModelId = %s", (model_id,))
            print(f"  - 기존 행 삭제: {mysql.cursor.rowcount:,}행")
            for start in range(0, len(rows), 5000):
                mysql.cursor.executemany(
                    "INSERT INTO userFeedCluster (userId, feedAiModelId, clusterId) VALUES (%s, %s, %s)",
                    rows[start:start + 5000],
                )
            mysql.conn.commit()
            print(f"  - 완료: {len(rows):,}행 커밋")
        except Exception:
            mysql.conn.rollback()
            print("  - 오류 발생 → 롤백했습니다")
            raise
    finally:
        mysql.conn.close()


async def main(result_json: str, output_path: str, upload_model_id: int | None = None, execute: bool = False):
    print("[1] feedId → clusterId 매핑 로드 중...")
    feed_cluster_map = load_feed_cluster_map(result_json)
    print(f"  매핑 피드 수: {len(feed_cluster_map):,}개")

    print("\n[2] DB 상호작용 데이터 수집 중...")
    mysql = Mysql()
    interactions = await fetch_all_interactions(mysql)
    await mysql.close()

    total = sum(len(v) for v in interactions.values())
    print(f"  총 상호작용: {total:,}건")

    print(f"\n[3] 유저별 top {TOP_N} 클러스터 집계 중...")
    top_clusters = compute_top_clusters(interactions, feed_cluster_map, TOP_N)

    print(f"\n[4] 결과 저장: {output_path}")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(top_clusters, f, ensure_ascii=False, indent=2)

    # 총 상호작용 10개 이상 유저만 별도 추출
    filtered = {
        uid: data for uid, data in top_clusters.items()
        if sum(data["total"].values()) >= 10
    }
    filtered_path = output_path.replace(".json", "_active.json")
    print(f"\n[5] 활성 유저 필터 (총 상호작용 ≥ 10): {len(filtered):,}명 / 전체 {len(top_clusters):,}명")
    print(f"    저장: {filtered_path}")
    with open(filtered_path, "w", encoding="utf-8") as f:
        json.dump(filtered, f, ensure_ascii=False, indent=2)

    print("\n[샘플 결과 (상위 3명)]")
    for user_id, data in list(top_clusters.items())[:3]:
        print(f"  userId={user_id}:")
        for c in data["clusters"]:
            print(f"    cluster: {c}")
        print(f"    total:   {data['total']}")

    if upload_model_id is not None:
        upload_user_clusters(top_clusters, upload_model_id, execute)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", default=RESULT_JSON, help="pipeline/main.py가 만든 result_*.json")
    parser.add_argument("--output", default=os.path.join(paths.model_k_dir(1, 500), "user_cluster_affinity.json"))
    parser.add_argument("--upload-model-id", type=int, default=None, help="userFeedCluster에 반영할 feedAiModelId")
    parser.add_argument("--execute", action="store_true", help="--upload-model-id 지정 시 실제로 DB에 씀")
    args = parser.parse_args()

    asyncio.run(main(args.result, args.output, args.upload_model_id, args.execute))

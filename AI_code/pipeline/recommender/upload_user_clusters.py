"""
채택 모델(adopted_recommender)의 유저별 상위 클러스터를 DB userFeedCluster에 반영

    userFeedAiModel  유저 모델 등록 (--title, --content, 처음 한 번 또는 --new)
    userFeedCluster  유저마다 상위 ADOPTED_CLUSTERS(50)개: feedClusterId = 클러스터 번호(feedCluster.clusterId),
                     clusterRank = 1부터 순위, ratio = 피드 배분 비율 (유저당 합 1, 소수 5자리)
    클러스터 번호는 contact = feedAiModel 5번, react = 6번, v2·tendency = 3번(K=1000) 기준 → userFeedAiModel.content에 적어 둠
    contact·react를 --new로 등록하면 받은 userFeedAiModelId를 output/recommender/serving/user_models.json에 적어 두고,
    다음부터는 --model-id 없이 실행하면 그 번호의 행을 교체함 (매일 배치)

--kind
    contact   운영 연락 추천 (2026-12-05 채택, serving.py): 클러스터 = feedAiModel 5번 (K=100), 유저마다 50개
    react     운영 반응 추천 (2026-12-05 채택, serving.py): 클러스터 = feedAiModel 6번 (K=30), 유저마다 상위 50개 (K=30이라 실제 30개)
              contact·react는 운영용 데이터 캐시(output/recommender/serving/)를 씀. --refresh면 DB에서 새로 받음
    v2        (갱신 중단) 예전 채택 모델 (AI 모델, 연락 데이터 사용, mix_k1000_v2_oct): 유저마다 50개
    tendency  (갱신 중단) 성향별 AI 모델 (연락 데이터 사용, mix_k1000_v4_message, 9/15까지 학습): 입력 = v2 입력 + 성향,
              성향별 개수 = tendency_models.json의 평균 50개 배분 (분산 75, 집중 50, 보통 40, 소량 35, 탐색 35)
              성향은 데이터 끝 시점의 TendencyRecommender로 판단

대상 유저: 데이터 끝 기준 최근 --days일(기본 30) 안에 행동한 유저 (전체는 --days 0)
반영: 해당 userFeedAiModelId 행을 지우고 새로 넣음 (한 트랜잭션, 실패 시 롤백). 하루 한 번 데이터 갱신 뒤 다시 실행
기본은 미리보기, --execute 를 붙여야 DB에 씀. 쓰기 계정은 MYSQL_USER/MYSQL_PASSWORD 환경 변수로 지정

실행:
    python pipeline/recommender/upload_user_clusters.py --kind contact --new --title "..." --content "..."            # 미리보기
    python pipeline/recommender/upload_user_clusters.py --kind contact --new --title "..." --content "..." --execute  # 등록 + 반영
    python pipeline/recommender/upload_user_clusters.py --kind contact --refresh --execute                             # 매일 갱신
    python pipeline/recommender/upload_user_clusters.py --kind v2 --model-id 1 --execute                              # (예전) 갱신
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import argparse
import json
import time
from datetime import timedelta

from dotenv import load_dotenv

import lightgbm as lgb
import numpy as np

from pipeline.recommender.data import OUT_DIR, log
from pipeline.recommender.features import user_rows
from pipeline.recommender.recommend import ADOPTED_CLUSTERS, adopted_recommender
from pipeline.recommender.serving import SERVING, TOP_CLUSTERS
from utils.Mysql import Mysql

load_dotenv()

FEED_MODEL_ID = 3
BATCH_SIZE = 5000
INSERT_QUERY = "INSERT INTO userFeedCluster (userId, userFeedAiModelId, feedClusterId, clusterRank, ratio) VALUES (%s, %s, %s, %s, %s)"


class TendencyModelMix:
    """성향별 AI 모델의 유저별 상위 클러스터 (성향마다 개수가 다름)"""

    def __init__(self, rec):
        from pipeline.recommender.tendency import K, TendencyRecommender
        from pipeline.recommender.train_tendency_model import CODE, with_tendency
        self.rec, self.code, self.with_tendency = rec, CODE, with_tendency
        self.tendency = TendencyRecommender(K, as_of=rec.as_of, ds=rec.ds)
        self.model = lgb.Booster(model_file=os.path.join(OUT_DIR, "mix_k1000_v4_message", "model.txt"))
        with open(os.path.join(OUT_DIR, "mix_k1000_v4", "tendency_models.json"), encoding="utf-8") as f:
            self.counts = json.load(f)["counts"]["message"]["50"]

    def mix(self, user):
        label = self.tendency.tendency(user)["label"]
        r = user_rows(self.rec.ds, self.rec.table, self.rec.stats, user)
        s = self.model.predict(self.with_tendency(r, label))
        order = np.argsort(-s)[:self.counts[label]]
        p = np.exp(s[order] - s[order].max())
        return [{"clusterId": r.clusters[i], "ratio": float(v)} for i, v in zip(order, p / p.sum())]


def compute_rows(days, kind="v2", refresh=False):
    if kind in SERVING:
        from pipeline.recommender.serving import load_base, recommender
        rec = recommender(load_base(refresh), kind)
        top = TOP_CLUSTERS
    else:
        rec = adopted_recommender()
        top = ADOPTED_CLUSTERS
    ds = rec.ds
    mixer = TendencyModelMix(rec) if kind == "tendency" else None
    end = max(a[-1][0] for a in ds.actions.values() if a)
    users = [u for u, a in ds.actions.items() if a and u in ds.type_of and (not days or a[-1][0] >= end - timedelta(days=days))]
    log(f"대상 유저 {len(users):,}명 (데이터 끝 {end:%Y-%m-%d %H:%M}, 최근 {days or '전체'}일)")
    rows, start = [], time.time()
    for i, u in enumerate(users, 1):
        for rank, m in enumerate(mixer.mix(u) if mixer else rec.mix(u, top), 1):
            rows.append((int(u), int(m["clusterId"]), rank, round(float(m["ratio"]), 5)))
        if i % 2000 == 0:
            log(f"  - {i:,}/{len(users):,}명 ({time.time() - start:.0f}초)")
    log(f"계산 완료: {len(rows):,}행, {time.time() - start:.0f}초")
    return rows, end


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--new", action="store_true", help="userFeedAiModel에 새 유저 모델 등록 후 반영")
    mode.add_argument("--model-id", type=int, help="기존 userFeedAiModelId의 행을 교체")
    parser.add_argument("--title", help="--new: userFeedAiModel.title")
    parser.add_argument("--content", default="", help="--new: userFeedAiModel.content")
    parser.add_argument("--active", action="store_true", help="--new: isActive='true'로 등록")
    parser.add_argument("--days", type=int, default=30, help="최근 N일 행동 유저만 (0이면 전체)")
    parser.add_argument("--kind", choices=["contact", "react", "v2", "tendency"], required=True)
    parser.add_argument("--refresh", action="store_true", help="contact·react: DB 원본을 새로 받아 운영 캐시 갱신")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.new and not args.title:
        parser.error("--new 에는 --title 이 필요합니다")

    registry = os.path.join(OUT_DIR, "serving", "user_models.json")
    known = json.load(open(registry, encoding="utf-8")) if os.path.exists(registry) else {}
    if not args.new and args.model_id is None:
        if args.kind not in known:
            parser.error(f"--kind {args.kind}: 등록된 userFeedAiModelId가 없습니다 ({registry}). --new 또는 --model-id")
        args.model_id = known[args.kind]
    rows, end = compute_rows(args.days, args.kind, args.refresh)
    print(f"  - 예시 (userId, 클러스터, 순위, 비율): {rows[:3]}")
    mysql = Mysql()
    try:
        if args.model_id is not None:
            mysql.cursor.execute("SELECT userFeedAiModelId, isActive, title FROM userFeedAiModel WHERE userFeedAiModelId = %s", (args.model_id,))
            model = mysql.cursor.fetchone()
            if model is None:
                raise SystemExit(f"userFeedAiModelId={args.model_id} 가 없습니다")
            mysql.cursor.execute("SELECT COUNT(*) FROM userFeedCluster WHERE userFeedAiModelId = %s", (args.model_id,))
            print(f"[교체] {model}: 기존 {mysql.cursor.fetchone()[0]:,}행 → 새 {len(rows):,}행")
        else:
            print(f"[신규] userFeedAiModel 등록 예정: title='{args.title}', isActive='{'true' if args.active else 'false'}', 행 {len(rows):,}")
        if not args.execute:
            print("미리보기만 했습니다. 실제로 쓰려면 --execute")
            return
        mysql.conn.autocommit(False)
        try:
            if args.new:
                mysql.cursor.execute("INSERT INTO userFeedAiModel (isActive, title, content) VALUES (%s, %s, %s)",
                                     ("true" if args.active else "false", args.title, args.content))
                model_id = mysql.cursor.lastrowid
                log(f"userFeedAiModel 등록: userFeedAiModelId={model_id}")
            else:
                model_id = args.model_id
                mysql.cursor.execute("DELETE FROM userFeedCluster WHERE userFeedAiModelId = %s", (model_id,))
                log(f"기존 행 삭제: {mysql.cursor.rowcount:,}행")
            for s in range(0, len(rows), BATCH_SIZE):
                mysql.cursor.executemany(INSERT_QUERY, [(u, model_id, c, r, x) for u, c, r, x in rows[s:s + BATCH_SIZE]])
            mysql.conn.commit()
            if args.new and args.kind in SERVING:   # 커밋된 뒤에만 번호를 적어 둠
                os.makedirs(os.path.dirname(registry), exist_ok=True)
                with open(registry, "w", encoding="utf-8") as f:
                    json.dump({**known, args.kind: model_id}, f, indent=1)
            log(f"완료: userFeedAiModelId={model_id}, {len(rows):,}행 커밋 (데이터 기준 {end:%Y-%m-%d %H:%M})")
        except Exception:
            mysql.conn.rollback()
            log("오류 → 롤백")
            raise
    finally:
        mysql.conn.close()


if __name__ == "__main__":
    main()

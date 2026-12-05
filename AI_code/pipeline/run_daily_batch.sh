#!/bin/bash
# 매일 운영 배치 (2026-12-05~, 연락 추천 K=100 · 반응 추천 K=30 두 개만)
#   1. 새 피드 클러스터: feedCluster에 없는 피드를 임베딩해 feedAiModel 5·6번에 넣음 (batch_assign.py, paths.BATCH_MODELS)
#   2. DB 원본을 새로 받아 운영 캐시(output/recommender/serving/) 갱신 + 연락 추천 유저별 클러스터 교체 (userFeedCluster)
#   3. 반응 추천 유저별 클러스터 교체 (2에서 받은 캐시 사용)
# 로그: output/logs/daily_batch_YYYYMM.log (월별). 앞 단계가 실패하면 멈춤
# 처음 한 번은 serving.py export → upload_clusters.py --new --id 5|6 → upload_user_clusters.py --kind contact|react --new 가 끝나 있어야 함
cd /home/inpose/grade_project || exit 1
mkdir -p output/logs
LOG="output/logs/daily_batch_$(date +%Y%m).log"
PY="$HOME/miniconda3/envs/grade_project/bin/python"
export PYTHONPATH=.
{
  echo "===== $(date '+%Y-%m-%d %H:%M:%S') 시작"
  "$PY" pipeline/batch_assign.py --execute &&
  "$PY" pipeline/recommender/upload_user_clusters.py --kind contact --refresh --execute &&
  "$PY" pipeline/recommender/upload_user_clusters.py --kind react --execute
  echo "===== $(date '+%Y-%m-%d %H:%M:%S') 끝 (종료 코드 $?)"
} >> "$LOG" 2>&1

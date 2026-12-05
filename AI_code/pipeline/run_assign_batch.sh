#!/bin/bash
# 새 피드 클러스터 할당만 (cron으로 10분마다, 2026-12-05~)
#   feedCluster에 없는 피드를 임베딩해 feedAiModel 5·6번에 넣음 (batch_assign.py, paths.BATCH_MODELS)
#   유저별 클러스터(userFeedCluster)는 여기서 하지 않음 → run_daily_batch.sh
# 이전 실행이 안 끝났으면 건너뜀 (flock). 새 피드가 없으면 몇 초 만에 끝나고 로그도 남기지 않음
# 로그: output/logs/assign_batch_YYYYMM.log (월별)
cd /home/inpose/grade_project || exit 1
mkdir -p output/logs
LOG="output/logs/assign_batch_$(date +%Y%m).log"
PY="$HOME/miniconda3/envs/grade_project/bin/python"
export PYTHONPATH=.
exec 9>output/logs/assign_batch.cron.lock
flock -n 9 || exit 0

OUT=$("$PY" pipeline/batch_assign.py --execute 2>&1)
CODE=$?
# 할 일이 없던 실행은 로그에 남기지 않음 (10분마다 쌓이지 않게)
if [ $CODE -ne 0 ] || ! echo "$OUT" | grep -q "할당할 피드 없음"; then
  { echo "===== $(date '+%Y-%m-%d %H:%M:%S') (종료 코드 $CODE)"; echo "$OUT"; } >> "$LOG"
fi
exit $CODE

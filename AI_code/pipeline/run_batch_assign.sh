#!/bin/bash
# cron용 래퍼: 신규 피드 클러스터 배치 할당 (pipeline/batch_assign.py --execute)
#   로그: output/logs/batch_assign_YYYYMM.log (월별)
#   추가 인자는 batch_assign.py로 그대로 전달 (예: --retry-failed)
cd /home/inpose/grade_project || exit 1
mkdir -p output/logs
exec "$HOME/miniconda3/envs/grade_project/bin/python" pipeline/batch_assign.py --execute "$@" \
  >> "output/logs/batch_assign_$(date +%Y%m).log" 2>&1

#!/bin/bash
# 1차 트리 3종 × window 10~100 × 원값·요약 = 60판(1-1)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../_common.sh"
mlflow_check
C="$CODE"; cd "$C"
need s0/0-1/apply/samples.parquet
grep -qs '"stage": "0-10"' "$R/logs/experiment_log.jsonl" \
  || { echo "실험 로그에 0-10 기록 없음 — 먼저 bash 실행/09_기준선_기록.sh(MLflow 필요)"; exit 1; }
"$P" -I scripts/s1_1_trees.py $A --out "$R/s1/1-1" --config configs/s1_1_trees.json
echo ALL_DONE

#!/bin/bash
# 기준선(0-10)을 MLflow 와 실험 로그에 기록. 10 부터의 학습은 이 기록이 있어야 시작함(MLflow 필요)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../_common.sh"
"$P" -I -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5055/health', timeout=10)" \
  || { echo "MLflow(127.0.0.1:5055) 접속 안 됨 — 이 단계는 MLflow 가 꼭 있어야 함(USE_MLFLOW=0 이어도). 먼저 bash 실행/00_mlflow.sh"; exit 1; }
C="$CODE"; cd "$C"
need s0/0-1/apply/samples.parquet s0/0-10/te7a_selected.json s0/0-10/te7a_grid_cv.csv
if grep -qs '"stage": "0-10"' "$R/logs/experiment_log.jsonl"; then
  echo "실험 로그에 0-10 기록이 이미 있음(덮지 않음) — 멈춤: $R/logs/experiment_log.jsonl"; exit 1
fi
"$P" -I scripts/s0_10_log_mlflow.py $A --out "$R/s0/0-10_mlflow" --config configs/s0_10_log_mlflow.json
echo ALL_DONE

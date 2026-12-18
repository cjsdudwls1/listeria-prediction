#!/bin/bash
# MLflow 기록 서버(http://127.0.0.1:5055) 띄우기
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
health() { "$P" -I -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5055/health', timeout=5)" 2>/dev/null; }
if health; then echo "MLflow 가 이미 떠 있음"; echo MLFLOW_UP; exit 0; fi
mkdir -p "$WORK/mlflow/artifacts"
nohup "$WORK/venv/bin/mlflow" server --host 127.0.0.1 --port 5055 \
    --backend-store-uri "sqlite:///$WORK/mlflow/mlflow.db" --default-artifact-root "$WORK/mlflow/artifacts" \
    > "$L/mlflow_server.log" 2>&1 < /dev/null &
echo $! > "$L/mlflow_server.pid"
for _ in $(seq 1 30); do
  sleep 2
  if health; then echo "MLflow 뜸(pid $(cat "$L/mlflow_server.pid"))"; echo MLFLOW_UP; exit 0; fi
done
echo "MLflow 가 60초 안에 뜨지 않음 — logs/mlflow_server.log 확인"; exit 1

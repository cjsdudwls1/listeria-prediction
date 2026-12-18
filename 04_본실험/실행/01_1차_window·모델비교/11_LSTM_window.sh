#!/bin/bash
# 1차 LSTM × window 10~100 = 10판(1-2, GPU)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../_common.sh"
mlflow_check
C="$CODE"; cd "$C"
need s0/0-1/apply/samples.parquet
"$P" -I scripts/s1_2_lstm.py $A --out "$R/s1/1-2" --config configs/s1_2_lstm.json
echo ALL_DONE

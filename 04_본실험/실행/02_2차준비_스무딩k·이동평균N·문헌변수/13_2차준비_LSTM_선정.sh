#!/bin/bash
# 2차 준비 LSTM 판(2-1b-L, GPU) → 스무딩 k·이동평균 N 고르기
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../_common.sh"
mlflow_check
C="$CODE"; cd "$C"
"$P" -I scripts/s2_prep.py $A --out "$R/s2/2-1b-L" --config configs/s2_1b_lstm.json
echo S2_GPU_DONE
mark_ok 12_1차결정_2차준비_트리 ALL_DONE
"$P" -I scripts/s2_prep.py $A --out "$R/s2/2-select" --config configs/s2_select.json
need s2/2-select/2_prep_selection.json
echo ALL_DONE

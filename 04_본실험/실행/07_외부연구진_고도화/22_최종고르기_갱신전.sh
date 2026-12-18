#!/bin/bash
# 식품 특성 갱신 전 최종 고르기·중요도
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../_common.sh"
mlflow_check
C="$CODE"; cd "$C"
fresh final
"$P" -I scripts/s_final.py $A --out "$R/final" --config configs/s_final.json
echo FINAL_DECIDED
"$P" -I scripts/s_final.py $A --out "$R/final" --config configs/s_final.json --importance
echo ALL_DONE

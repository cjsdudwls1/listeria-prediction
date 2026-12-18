#!/bin/bash
# 다운사이징 트리 판(4-T·4-X1·4-C)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../_common.sh"
mlflow_check
C="$CODE"; cd "$C"
need logs/chain_state_3-0b.json
"$P" -I scripts/s4.py $A --out "$R/s4/4-T" --config configs/s4_T.json
"$P" -I scripts/s4.py $A --out "$R/s4/4-X1" --config configs/s4_X1.json
"$P" -I scripts/s4.py $A --out "$R/s4/4-C" --config configs/s4_C.json
echo MAIN_S4_CPU_DONE
echo ALL_DONE

#!/bin/bash
# 검출 이력(0-6) → 과거 검출률 기준선(0-10)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../_common.sh"
C="$CODE"; cd "$C"
"$P" -I scripts/s0_6_history.py $A --out "$R/s0/0-6_history"
echo HIST_DONE
"$P" -I scripts/s0_10_te.py $A --out "$R/s0/0-10"
echo ALL_DONE

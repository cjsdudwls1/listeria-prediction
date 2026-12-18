#!/bin/bash
# 식품·축사·토양·지하수·친환경 고정 변수 표(단계 0-6)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../_common.sh"
C="$CODE"; cd "$C"
"$P" -I scripts/s0_6_static.py $A --out "$R/s0/0-6_static"
echo ALL_DONE

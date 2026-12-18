#!/bin/bash
# 결측 표시 목록(0-6) → 변수 그룹(0-8)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../_common.sh"
C="$CODE"; cd "$C"
"$P" -I scripts/s0_6_missing.py $A --out "$R/s0/0-6_missing"
echo MISSING_DONE
"$P" -I scripts/s0_8_groups.py $A --out "$R/s0/0-8_groups"
echo ALL_DONE

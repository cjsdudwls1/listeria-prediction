#!/bin/bash
# 시료 표(단계 0-1·0-2)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../_common.sh"
C="$CODE"; cd "$C"
"$P" -I scripts/s0_1_samples.py --stage apply --config configs/s0_1_samples.json --root "$D" --out "$R/s0/0-1"
echo ALL_DONE

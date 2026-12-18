#!/bin/bash
# 표준강수지수 SPI(단계 0-4)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../_common.sh"
C="$CODE"; cd "$C"
"$P" -I scripts/s0_4_spi.py $A --out "$R/s0/0-4_spi"
echo ALL_DONE

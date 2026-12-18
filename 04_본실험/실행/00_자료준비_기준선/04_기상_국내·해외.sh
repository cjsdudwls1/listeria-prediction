#!/bin/bash
# 국내 시군구 일별 기상 → 해외 나라 일별 기상(단계 0-4)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../_common.sh"
C="$CODE"; cd "$C"
"$P" -I scripts/s0_4_weather_domestic.py --root "$D" --out "$R/s0/0-4_v2"
echo DOM_DONE
"$P" -I scripts/s0_4_weather_overseas.py --root "$D" --out "$R/s0/0-4_weather_overseas" --db-only
echo ALL_DONE

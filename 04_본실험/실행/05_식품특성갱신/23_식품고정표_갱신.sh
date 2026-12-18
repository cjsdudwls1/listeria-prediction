#!/bin/bash
# 갱신된 식품 특성(2026-11-12 추출)으로 식품 고정표 v2 만들기
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../_common.sh"
C="$CODE"; cd "$C"
echo "f45e7468aa70afda70cb8634338aacee  $D/추출_20261112/t_aw_cl.parquet" | md5sum -c -
need s0/0-6_static/식품_고정표.parquet s0/0-6_missing/missing_lists.json
fresh s0/0-6_static_v2
"$P" -I scripts/s0_6_static.py $A --out "$R/s0/0-6_static_v2" --config configs/s0_6_static_food2.json
echo STATIC_V2_DONE
echo ALL_DONE

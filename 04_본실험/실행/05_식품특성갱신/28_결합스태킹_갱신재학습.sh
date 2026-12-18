#!/bin/bash
# VAE 이상 점수(3-1)·결합 스태킹(3-2-CAT)을 갱신된 식품 특성으로 다시 학습
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../_common.sh"
C="$CODE"; cd "$C"
fresh s3/3-1-food2 s3/3-2-food2
need s0/0-6_static_v2/식품_고정표.parquet s3/x67-judge/x67_decision.json logs/chain_state_3-3.json
step "1 VAE 이상 점수"
"$P" -I scripts/s3_1.py $A --out "$R/s3/3-1-food2" --config configs/s3_1_food2x.json
step "2 결합 스태킹 3-2-CAT"
"$P" -I scripts/s3_2.py $A --out "$R/s3/3-2-food2" --config configs/s3_2_food2x.json --variant 3-2-CAT
echo ALL_DONE

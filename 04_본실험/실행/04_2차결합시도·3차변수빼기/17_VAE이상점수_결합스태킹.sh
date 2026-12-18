#!/bin/bash
# 시계열만 판정 → VAE 이상 점수(3-1) → 결합 스태킹(3-2) → 앙상블(3-3) → 정형만 비교(x8)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../_common.sh"
mlflow_check
C="$CODE"; cd "$C"
mark_ok 14_후보구조_트리·로지스틱 ALL_DONE; mark_ok 15_후보구조_딥러닝 ALL_DONE; mark_ok 16_시계열만_딥러닝 ALL_DONE
"$P" -I scripts/s3_extra.py $A --out "$R/s3/x67-judge" --config configs/s3_extra_judge.json
echo X67_DONE
"$P" -I scripts/s3_1.py $A --out "$R/s3/3-1" --config configs/s3_1.json
echo S3_1_DONE
"$P" -I scripts/s3_2.py $A --out "$R/s3/3-2" --config configs/s3_2.json
echo S3_2_DONE
"$P" -I scripts/s3_3.py $A --out "$R/s3/3-3" --config configs/s3_3.json
echo S3_3_DONE
"$P" -I scripts/s3_extra.py $A --out "$R/s3/x8" --config configs/s3_extra_E.json
echo ALL_DONE

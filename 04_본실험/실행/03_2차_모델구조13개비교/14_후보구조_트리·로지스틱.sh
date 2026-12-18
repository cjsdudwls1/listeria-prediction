#!/bin/bash
# x3(1차 CatBoost 비교) → 언더샘플링 준비(4-pre) → 후보 구조 트리·로지스틱 6종(3-0-T)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../_common.sh"
mlflow_check
C="$CODE"; cd "$C"
need s2/2-select/2_prep_selection.json
"$P" -I scripts/s_x3.py $A --out "$R/s1/x3" --config configs/s_x3.json
echo X3_DONE
"$P" -I scripts/s4.py $A --out "$R/s4/sel" --config configs/s4_prep.json
"$P" -I scripts/s4.py $A --out "$R/s4/4-pre" --config configs/s4_pre.json
echo PRE_DONE
"$P" -I scripts/s3_0.py $A --out "$R/s3/3-0-T" --config configs/s3_0_T.json
echo ALL_DONE

#!/bin/bash
# 1차 결정(1-3) → 2차 준비 트리 판(2-0·2-1·2-1b-T·2-R)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../_common.sh"
mlflow_check
C="$CODE"; cd "$C"
step "1-3 결정"
"$P" -I scripts/s1_3_decide.py $A --out "$R/s1/1-3" --config configs/s1_3_decide.json
need s1/1-3/1-3_decision.json
echo DECIDE_1_3_DONE
step "2-0·2-1·2-1b-T·2-R"
"$P" -I scripts/s2_prep.py $A --out "$R/s2/2-0" --config configs/s2_0_base.json
"$P" -I scripts/s2_prep.py $A --out "$R/s2/2-1" --config configs/s2_1_k.json
"$P" -I scripts/s2_prep.py $A --out "$R/s2/2-1b-T" --config configs/s2_1b_tree.json
"$P" -I scripts/s2_prep.py $A --out "$R/s2/2-R" --config configs/s2_R_research.json
echo ALL_DONE

#!/bin/bash
# 60칸 신경망(4-NN, GPU) → 4 판정 → 연도별 무작위 언더샘플링(5·6) → 트리 튜닝·Focal(8)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../_common.sh"
mlflow_check
C="$CODE"; cd "$C"
need logs/chain_state_3-0b.json
step "4-NN"
"$P" -I scripts/s4.py $A --out "$R/s4/4-NN" --config configs/s4_NN.json
echo MAIN_G_4_NN_DONE
step "4 판정"
mark_ok 19_다운사이징_트리 MAIN_S4_CPU_DONE
"$P" -I scripts/s4.py $A --out "$R/s4/4-judge" --config configs/s4_judge.json
need s4/4-judge/4_decision.json logs/chain_state_4.json
echo MAIN_S4_DONE
step "5·6"
"$P" -I scripts/s5_6.py $A --out "$R/s5_6/sel" --config configs/s5_6_prep.json
"$P" -I scripts/s5_6.py $A --out "$R/s5_6/5-6-T" --config configs/s5_6_T.json
"$P" -I scripts/s5_6.py $A --out "$R/s5_6/5-6-judge" --config configs/s5_6_judge.json
need s5_6/5-6-judge/5-6_decision.json logs/chain_state_5-6.json
echo MAIN_S56_DONE
step "8(Optuna → Focal) — 현재 최고 판에 트리 부분이 없으면 판 없이 사슬 상태 그대로"
"$P" -I scripts/s8.py $A --out "$R/s8/8-tune" --config configs/s8_tune.json
"$P" -I scripts/s8.py $A --out "$R/s8/8-T" --config configs/s8_T.json
"$P" -I scripts/s8.py $A --out "$R/s8/8-judge" --config configs/s8_judgeT.json
need s8/8-judge/8T_decision.json logs/chain_state_8T.json
"$P" -I scripts/s8.py $A --out "$R/s8/8-F" --config configs/s8_F.json
"$P" -I scripts/s8.py $A --out "$R/s8/8-judge" --config configs/s8_judgeF.json
need s8/8-judge/8_decision.json logs/chain_state_8.json
echo MAIN_S8_DONE
echo ALL_DONE

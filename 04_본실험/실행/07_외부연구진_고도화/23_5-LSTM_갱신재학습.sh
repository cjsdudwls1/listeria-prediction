#!/bin/bash
# 5-LSTM 을 갱신된 식품 특성으로 다시 학습(5-LSTM-food2)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../_common.sh"
mlflow_check
C="$CODE"; cd "$C"
need s0/0-6_static_v2/식품_고정표.parquet s5_6/5-6-T/5-LSTM/done.json s5_6/sel-hon5/kept_keys_refit.parquet s5_6/5-6-judge/5-6_decision.json logs/chain_state_8.json
fresh s5_6/5-6-T-food2
"$P" -I scripts/s5_6.py $A --out "$R/s5_6/5-6-T-food2" --config configs/s5_6_T_food2.json
echo TRAIN_FOOD2_DONE
echo ALL_DONE

#!/bin/bash
# 5-LSTM-KO 학습(생육 확률 식 6칼럼 추가) → 평가 채점 → 6칼럼 분포
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../_common.sh"
mlflow_check
C="$CODE"; cd "$C"
step "2 확인: 5-LSTM-food2 학습 끝"
need s5_6/5-6-T-food2/5-LSTM-food2/done.json
fresh s5_6/5-6-T-food2-KO s5_6/ko_dist
echo TRAIN_FOOD2_DONE

step "3 5-LSTM-KO 학습"
"$P" -I scripts/s5_6.py $A --out "$R/s5_6/5-6-T-food2-KO" --config configs/s5_6_T_food2_ko.json
echo TRAIN_KO_DONE

step "4 test 보고(두 판)"
"$P" -I scripts/s5_6.py $A --out "$R/s5_6/5-6-T-food2" --config configs/s5_6_T_food2.json   --report --reason "5-LSTM 식품 고정표 v2 다시 학습 보고"
"$P" -I scripts/s5_6.py $A --out "$R/s5_6/5-6-T-food2-KO" --config configs/s5_6_T_food2_ko.json   --report --reason "5-LSTM-KO(생육 확률 식 6칼럼) 보고 — 최종 후보"
echo REPORTS_DONE

step "5 생육 확률 식 6칼럼 분포"
"$P" -I scripts/s_ko_dist.py $A --out "$R/s5_6/ko_dist" --config configs/s_ko_dist.json
echo KO_DIST_DONE
echo A_DONE

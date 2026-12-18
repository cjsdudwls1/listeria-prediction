#!/bin/bash
# 비교 판: 결합 스태킹 + 언더샘플링 + 식품 갱신 + 생육 확률 식
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../_common.sh"
mlflow_check
C="$CODE"; cd "$C"
CFG="$C/configs/s5_6_T_x32_ko.json"
step "0 점검"
fresh s5_6/5-6-T-x32KO s5_6/x32_spec logs/chain_state_x32.json
need s0/0-6_static_v2/식품_고정표.parquet s5_6/sel-hon5/kept_keys_refit.parquet s5_6/5-6-judge/5-6_decision.json      s3/3-2/3-2-CAT/spec.json s3/3-2/3-2-CAT/pred_refit.parquet s3/3-1/3-1-VAEt/spec.json logs/chain_state_4.json

step "1 준비(사슬 상태·5-CAT 판 설정)"
"$P" -I "$PKG/실행/07_외부연구진_고도화/x32_prep.py" "$C" "$R" "$CFG"
echo PREP_DONE

step "2 학습(5-3-2-CAT-KO — VAE 이상 점수 다시 학습 + CatBoost, 검증·test 예측)"
"$P" -I scripts/s5_6.py $A --out "$R/s5_6/5-6-T-x32KO" --config "$CFG"
echo TRAIN_DONE

step "3 test 채점(보고 표)"
"$P" -I scripts/s5_6.py $A --out "$R/s5_6/5-6-T-x32KO" --config "$CFG"   --report --reason "추가 비교 판: 결합 스태킹 + 연도별 무작위 언더샘플링 + 식품 갱신 + 생육 확률 식"
echo X32_DONE
echo ALL_DONE

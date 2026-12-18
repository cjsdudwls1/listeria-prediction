#!/bin/bash
# 개별보고서 최종 모델(3-0-LSTM) 딥러닝 설정 튜닝 20회(t000 + Optuna 19) — 채택하지 않음(결과는 결과/06_튜닝)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../_common.sh"
cd "$(dirname "${BASH_SOURCE[0]}")"
OUT="${OUT:-$WORK/튜닝}"
A2="--code-root $CODE --inputs-root $R --data-root $D --out $OUT"
step "0 대조(설정·판 기록·입력 md5)"
"$P" -I -B tune_final.py check  $A2
step "1 시간·메모리 재보기(fold1 세 설정)"
"$P" -I -B tune_final.py probe  $A2
step "2 튜닝 20회"
"$P" -I -B tune_final.py tune   $A2
step "3 고른 설정으로 3 fold + refit 학습·평가 채점·판정"
"$P" -I -B tune_final.py final  $A2
step "4 요약"
"$P" -I -B tune_final.py summary $A2
echo ALL_DONE

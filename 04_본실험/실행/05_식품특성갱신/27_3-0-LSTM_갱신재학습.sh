#!/bin/bash
# 3-0-LSTM 을 갱신된 식품 특성으로 다시 학습(개별보고서 최종 모델) · 생육 확률 식을 더한 비교 판
set -uo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../_common.sh"
C="$CODE"; cd "$C"
step "0 점검"
for d in s3/3-0-D-food2 s3/3-0-D-food2KO; do test ! -e "$R/$d" || { echo "이미 있음(덮지 않음): $d"; exit 1; }; done
test -s "$R/s0/0-6_static_v2/식품_고정표.parquet" || { echo "식품 v2 없음(23 먼저)"; exit 1; }

step "1 학습 둘 나란히(① 식품 v2 · ② 식품 v2 + KO1) — 각 로그 logs/27_x30_food2.log·logs/27_x30_ko.log"
"$P" -I scripts/s3_0.py $A --out "$R/s3/3-0-D-food2" --config configs/s3_0_D_food2x.json --only 3-0-LSTM > "$L/27_x30_food2.log" 2>&1 &
P1=$!
sleep 20
"$P" -I scripts/s3_0.py $A --out "$R/s3/3-0-D-food2KO" --config configs/s3_0_D_food2ko.json --only 3-0-LSTM-KO1 > "$L/27_x30_ko.log" 2>&1 &
P2=$!
wait $P1; RC1=$?
wait $P2; RC2=$?
echo "학습 끝: ① rc=$RC1 · ② rc=$RC2"
[ $RC1 -eq 0 ] && [ $RC2 -eq 0 ] || { echo "학습 멈춤 — logs/27_x30_food2.log·logs/27_x30_ko.log 확인"; exit 1; }
echo TRAIN_DONE

step "2 test 채점"
set -e
"$P" -I scripts/s3_0.py $A --out "$R/s3/3-0-D-food2" --config configs/s3_0_D_food2x.json --only 3-0-LSTM \
  --report --reason "'2차: 13구조 1위' 식품 v2 다시 학습"
"$P" -I scripts/s3_0.py $A --out "$R/s3/3-0-D-food2KO" --config configs/s3_0_D_food2ko.json --only 3-0-LSTM-KO1 \
  --report --reason "'2차: 13구조 1위' 식품 v2 + 생육 확률 식 다시 학습"
echo X30_DONE
echo ALL_DONE

#!/usr/bin/env bash
# run_q3_final.sh — P-Q3-final: 최종 모델(results/s3/3-0-D-food2/3-0-LSTM model_refit)로 2026 3분기 검체 × h 1~60 재예측·채점.
# 큐(run_queue.sh run_q3)가 재시도 틀 안에서 부름(자원 대기·메모리 분류·재시도는 큐 쪽). 다시 불러도 안전:
#   - 끝난 단계는 표시 파일(q3/out/.ok_<단계>)로 건너뜀(check → q3 → score)
#   - 덜 끝난 단계 폴더는 q3/out/_failed/<단계>__<시각>/ 로 옮기고 새로(predict_q3_final.py 는 빈 폴더만 받음)
# 가짜 패키지 폴더 q3/pkgF = 심볼릭 링크만(읽기만):
#   01_소스코드 = 논문 코드 사본(lst·configs·scripts) + 패키지 검증용/(reproduce_metrics.py — 채점이 부름)
#   02_학습모델파일/3-0-LSTM → results/s3/3-0-D-food2/3-0-LSTM
#   03_…/data_root → data, inputs_root → paper_runs/root(s0·s1·s2 링크)
#   05_…/예측값/pred_refit.parquet = 로컬 report_1118_out/predict/pred_refit.parquet 올린 것(최종 모델 평가 연도 예측, check 대조용)
# 순서: check(평가 연도 쌍 3,000개 재예측 = 저장 예측과 대조, 통과해야 다음) → q3 예측 → 채점.
set -euo pipefail
B=${B:-$HOME/listeria}; P=$B/paper_runs_20261202; Q=$P/q3; F=$Q/pkgF; U=$Q/upload; O=$Q/out
PY=$B/venv/bin/python
GPU_FRAC=${GPU_FRAC:-0.4}
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8 TMPDIR=$P/tmp
mkdir -p $O/_failed $P/tmp

link() {  # link <대상> <링크> — 없거나 다른 곳을 가리키면 다시 만듦
  mkdir -p "$(dirname "$2")"
  [ "$(readlink "$2" 2>/dev/null || true)" = "$1" ] || ln -sfn "$1" "$2"
  [ -e "$2" ] || { echo "링크 대상 없음: $(basename "$2")"; exit 3; }
}
for d in lst configs scripts; do link $P/code/$d $F/01_소스코드/$d; done
link $U/검증용 $F/01_소스코드/검증용
link $B/results/s3/3-0-D-food2/3-0-LSTM $F/02_학습모델파일/3-0-LSTM
link $B/data $F/03_학습검증평가데이터_분할정보/data_root
link $P/root $F/03_학습검증평가데이터_분할정보/inputs_root
link $U/pred_refit_A1.parquet $F/05_성능검증_상세자료/예측값/pred_refit.parquet

( cd $U && md5sum -c --quiet MD5SUMS.txt )      # 올린 파일 대조

fresh() {  # fresh <단계 폴더 이름> — 덜 끝난 폴더는 옮김
  if [ -e "$O/$1" ]; then mv "$O/$1" "$O/_failed/$1__$(date +%Y%m%d-%H%M%S)"; fi
}
COMMON="--pkg $F --ov-weather $U/해외_나라_일별_기상_1차_q3.parquet --spi-ov $U/SPI_해외_q3.parquet --device cuda --gpu-mem-frac $GPU_FRAC"

if [ ! -e $O/.ok_check ]; then
  fresh predict_check
  echo "== $(date '+%F %T') check"
  nice -n 19 $PY -I $Q/predict_q3_final.py $COMMON --mode check --per-h 50 --out $O/predict_check
  $PY -I -c "import json,sys;r=json.load(open('$O/predict_check/predict_check_report.json'));print('check pass',r['pass']);sys.exit(0 if r['pass'] else 4)"
  touch $O/.ok_check
fi
if [ ! -e $O/.ok_q3 ]; then
  fresh predict_q3
  echo "== $(date '+%F %T') q3 예측"
  nice -n 19 $PY -I $Q/predict_q3_final.py $COMMON --mode q3 --samples $U/samples_q3.parquet --out $O/predict_q3
  test -s $O/predict_q3/pred_q3.parquet
  touch $O/.ok_q3
fi
if [ ! -e $O/.ok_score ]; then
  fresh score_q3
  echo "== $(date '+%F %T') 채점"
  nice -n 19 $PY -I $Q/score_q3.py --pkg $F --pred $O/predict_q3/pred_q3.parquet --samples $U/samples_q3.parquet \
    --check-report $O/predict_check/predict_check_report.json --q3-report $U/q3_report.json --out $O/score_q3
  test -s $O/score_q3/score_q3.json
  touch $O/.ok_score
fi
echo Q3_FINAL_DONE

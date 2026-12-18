# 실행/ 셸 공통 설정(각 셸이 맨 앞에서 source 함)
#   WORK       가상환경·로그·임시 파일 자리(기본 리스테리아/작업)
#   DATA       자료 뿌리(기본 리스테리아/데이터 — 결과는 그 아래 results/ 에 쌓임)
#   PY         파이썬(기본 $WORK/venv/bin/python)
#   USE_MLFLOW 0 이면 MLflow 접속 점검을 건너뜀(설정 파일의 "use_mlflow" 도 false 로)
PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"     # 04_본실험
ROOT="$(cd "$PKG/.." && pwd)"                              # 리스테리아
CODE="$PKG/코드"
WORK="${WORK:-$ROOT/작업}"; mkdir -p "$WORK/logs" "$WORK/tmp"; WORK="$(cd "$WORK" && pwd)"
P="${PY:-$WORK/venv/bin/python}"
D="$(cd "${DATA:-$ROOT/데이터}" && pwd)"                   # --root
R="$D/results"                                             # --inputs, 단계별 --out 은 이 아래
L="$WORK/logs"
A="--root $D --inputs $R"
export TMPDIR="$WORK/tmp" KERAS_BACKEND=torch
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8
LOG="$L/$(basename "$0" .sh).log"
exec > >(tee -a "$LOG") 2>&1

# 코드가 <자료 뿌리>/중간/02_시군구_배정.py 를 모듈로 불러 씀
S02="$D/중간/02_시군구_배정.py"
[ -e "$S02" ] || { mkdir -p "$(dirname "$S02")"; cp "$ROOT/02_전처리/02_시군구_배정.py" "$S02"; }

step() { echo "=== $(date '+%F %T') $1"; }
need() {       # 앞 단계 결과가 있어야 진행
  local f
  for f in "$@"; do [ -s "$R/$f" ] || { echo "앞 단계 결과 없음 — 멈춤: $f"; exit 1; }; done
}
fresh() {      # 새로 만드는 폴더가 이미 있으면 멈춤(덮지 않음)
  local d
  for d in "$@"; do [ ! -e "$R/$d" ] || { echo "이미 있음(덮지 않음) — 멈춤: $d"; exit 1; }; done
}
mark_ok() {    # 다른 셸의 로그에 끝 표시 줄이 있어야 진행
  grep -qx "$2" "$L/$1.log" 2>/dev/null || { echo "$1 가 끝나지 않음($2 표시 없음) — 먼저 실행"; exit 1; }
}
mlflow_check() {
  if [ "${USE_MLFLOW:-1}" = "0" ]; then echo "USE_MLFLOW=0 — MLflow 접속 점검 건너뜀"; return 0; fi
  "$P" -I -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5055/health', timeout=10)" \
    || { echo "MLflow(127.0.0.1:5055) 접속 안 됨 — 먼저 실행/00_mlflow.sh"; exit 1; }
}

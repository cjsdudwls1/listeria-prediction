#!/bin/bash
# 기상 시계열만 넣은 딥러닝 2종(x6·x7, GPU)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../_common.sh"
mlflow_check
C="$CODE"; cd "$C"
"$P" -I scripts/s3_extra.py $A --out "$R/s3/x678-G" --config configs/s3_extra_G.json
echo ALL_DONE

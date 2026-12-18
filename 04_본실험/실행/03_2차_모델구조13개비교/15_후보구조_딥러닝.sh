#!/bin/bash
# 후보 구조 딥러닝 5종·결합 2종(3-0-D, GPU)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../_common.sh"
mlflow_check
C="$CODE"; cd "$C"
need s2/2-select/2_prep_selection.json
"$P" -I scripts/s3_0.py $A --out "$R/s3/3-0-D" --config configs/s3_0_D.json
echo ALL_DONE

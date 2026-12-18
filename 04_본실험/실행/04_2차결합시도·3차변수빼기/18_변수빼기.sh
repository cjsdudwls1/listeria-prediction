#!/bin/bash
# 변수 빼기 시험(3-0b)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../_common.sh"
mlflow_check
C="$CODE"; cd "$C"
mark_ok 17_VAE이상점수_결합스태킹 ALL_DONE
"$P" -I scripts/s3_0b.py $A --out "$R/s3/3-0b-best" --config configs/s3_0b.json
echo S3_0B_DONE

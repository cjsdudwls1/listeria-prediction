#!/bin/bash
# 딥러닝 튜닝(8-D, 채택 안 함)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../_common.sh"
mlflow_check
C="$CODE"; cd "$C"
mark_ok 20_다운사이징_언더샘플링 ALL_DONE
"$P" -I scripts/s8_d.py $A --out "$R/s8/8-D-tune" --config configs/s8_D_tune.json
"$P" -I scripts/s8_d.py $A --out "$R/s8/8-D" --config configs/s8_D.json
"$P" -I scripts/s8_d.py $A --out "$R/s8/8-D-judge" --config configs/s8_D_judge.json
echo S8D_DONE
"$P" -I scripts/s8_d.py $A --out "$R/s8/8-D" --config configs/s8_D.json --report --reason "단계 8-D 보고(단계별 test 상승·하락)"
echo S8D_REPORT_DONE
echo ALL_DONE

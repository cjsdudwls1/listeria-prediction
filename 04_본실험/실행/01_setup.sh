#!/bin/bash
# 가상환경 만들기(Python 3.12, CUDA 12.6용 torch)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_CACHE_DIR=1
if [ ! -x "$WORK/venv/bin/python" ]; then "${PYTHON:-python3.12}" -m venv "$WORK/venv"; fi
"$WORK/venv/bin/python" -m pip install -r "$CODE/requirements.txt" --extra-index-url https://download.pytorch.org/whl/cu126
"$WORK/venv/bin/python" -m pip freeze > "$L/pip_freeze.txt"
KERAS_BACKEND=torch "$WORK/venv/bin/python" - <<"EOP"
import sys, torch, numpy, pandas, sklearn, xgboost, lightgbm, catboost, optuna, mlflow, keras, autokeras
print("python", sys.version.split()[0], "torch", torch.__version__, "cuda", torch.cuda.is_available())
for m in (numpy, pandas, sklearn, xgboost, lightgbm, catboost, optuna, mlflow, keras, autokeras):
    print(m.__name__, m.__version__)
EOP
echo SETUP_DONE

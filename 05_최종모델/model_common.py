# -*- coding: utf-8 -*-
"""최종 모델 2개를 불러 쓰는 공통 함수(재예측.py 와 06_사후분석 스크립트가 같이 씀).

    --model 3-0-LSTM     개별보고서 최종 모델
    --model 5-LSTM-KO    연구보고서 최종 모델

코드 = 04_본실험/코드, 자료 = 데이터(단계 결과는 데이터/results), 모델 = 이 폴더 아래.
numpy·torch 보다 먼저 스레드 환경변수를 정해야 해서 맨 위에서는 표준 라이브러리만 부름.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                     # 리스테리아
CODE = ROOT / "04_본실험" / "코드"
DATA = ROOT / "데이터"
THREADS = 8
COMPONENTS = ("weather", "spi", "food", "livestock", "soil", "eco", "gw", "missing")

MODELS = {
    "3-0-LSTM": {
        "dir": "개별보고서_3-0-LSTM", "config": "s3_0_D_food2x.json", "permit": "3-0",
        "model_md5": {"fold1": "a6b3c2fb72df3ba23a524d0f798117f3", "fold2": "38a36c33f9a15fcc02c368e0843fda8c",
                      "fold3": "1679c70fd15fd09222bfbbddd60d3d1b", "refit": "c6052b0f89258659a830093e6740b04f"},
        "prep_md5": {"fold1": "e187215a5717caeebac974ce6a3c6a87", "fold2": "0afdbe2743c14b99b2b8a3918a548eb0",
                     "fold3": "597f3a82b3a3bd9d527884c1259fd2cf", "refit": "50351a3a7e9f26ffe6c8181496edf79c"},
        "cv": 0.03192125898879967, "test": 0.01807816562068324, "threshold": 0.0018081426114138946},
    "5-LSTM-KO": {
        "dir": "연구보고서_5-LSTM-KO", "config": "s5_6_T_food2_ko.json", "permit": "5-6-food2-KO",
        "model_md5": {"fold1": "c8ca3ff2dd0aa3fe32d6647dd5f4a761", "fold2": "2843a6f7f3ad1917ff558df578a584ac",
                      "fold3": "7604a21b9c1ebcedfcde67fc539967da", "refit": "b74523027330d78869f8e9b82059f577"},
        "prep_md5": {"fold1": "33fd2f24cf08b630a1f98999b68726cc", "fold2": "1eea3e7490dfd007228e061d422d97bb",
                     "fold3": "9003142673e332155e85be21154d2544", "refit": "9c8aa735e7f9d527bd62eedb07a885ed"},
        "cv": 0.03466073550603418, "test": 0.0203771554817208, "threshold": 0.12130972467591292},
}


class Stop(RuntimeError):
    """점검 실패로 멈춤."""


# ================================================================ 기록
def tilde(x) -> str:
    """리스테리아 폴더 안 경로는 상대 경로로 적음."""
    return str(x).replace(str(ROOT) + os.sep, "").replace(str(ROOT), "리스테리아")


def now() -> str:
    return _dt.datetime.now().isoformat(timespec="seconds")


def log(*parts) -> None:
    print(f"[{_dt.datetime.now():%Y-%m-%d %H:%M:%S}] " + tilde(" ".join(str(p) for p in parts)), flush=True)


def die(msg: str):
    raise Stop(msg)


def permit_info(permit) -> dict:
    return {"stage": permit.stage, "reason": permit.reason, "at": now()}


def run_main(fn) -> None:
    try:
        rc = fn()
    except Stop as e:
        log(f"멈춤: {e}")
        sys.exit(2)
    sys.exit(int(rc or 0))


def jsonable(obj):
    """JSON 값: numpy → 파이썬 값, NaN → None, ±inf → 'inf'·'-inf', Path → 문자열, tuple·set → list."""
    import numpy as np

    if isinstance(obj, np.ndarray):
        return [jsonable(v) for v in obj.tolist()]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float):
        if math.isnan(obj):
            return None
        return ("inf" if obj > 0 else "-inf") if math.isinf(obj) else obj
    if isinstance(obj, Path):
        return tilde(obj)
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return [jsonable(v) for v in sorted(obj, key=str)]
    return obj


# ================================================================ 인자·경로
def add_common_args(ap: argparse.ArgumentParser, default: str | None = None) -> None:
    ap.add_argument("--model", choices=tuple(MODELS), default=default, required=default is None, help="최종 모델")
    ap.add_argument("--out", required=True, help="출력 폴더")
    ap.add_argument("--data-root", default=str(DATA), help="자료 뿌리(기본: 데이터)")
    ap.add_argument("--overwrite", action="store_true", help="--out 의 같은 이름 파일을 바꿔 씀(기본: 있으면 멈춤)")


def resolve_paths(args) -> argparse.Namespace:
    m = MODELS[args.model]
    data = Path(args.data_root).expanduser().resolve()
    P = argparse.Namespace(model=args.model, vdir=HERE / m["dir"], code_root=CODE, config=CODE / "configs" / m["config"],
                           inputs_root=data / "results", data_root=data, out=Path(args.out).expanduser().resolve())
    for p in (P.vdir, P.code_root, P.inputs_root, P.data_root):
        if not p.is_dir():
            die(f"폴더 없음: {p}")
    return P


def paths_info(P) -> dict:
    return {k: tilde(v) for k, v in vars(P).items()}


def bootstrap(code_root: Path = CODE, threads: int = THREADS) -> None:
    """lst 를 04_본실험/코드 에서 부르게 하고, numpy·torch 보다 먼저 스레드 환경변수를 정함."""
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(code_root))
    os.environ.setdefault("KERAS_BACKEND", "torch")
    from lst import paths as lpaths

    lpaths.unset_path_env()
    from lst.resources import set_thread_env

    set_thread_env(threads)
    import lst.models_dl  # noqa: F401 — CUBLAS_WORKSPACE_CONFIG 설정(CUDA 문맥 전)


# ================================================================ 모델 폴더 확인
def check_run(P):
    """저장 모델·전처리기 md5 와 기록 점수가 보고한 값과 같은지. 돌려줌 = (VariantSpec, run_meta, 기록 dict)."""
    from lst import runner as rn

    v, m = P.vdir, MODELS[P.model]
    run_meta = rn.read_json(v / "run_meta.json")
    spec = rn.VariantSpec(**rn.read_json(v / "spec.json"))
    cv, ts = rn._load_scores(v / "cv_scores.json"), rn._load_scores(v / "test_scores.json")
    got = {"model_md5": {s: file_md5(v / f"model_{s}") for s in m["model_md5"]},
           "prep_md5": {s: file_md5(v / f"inputs_{s}" / "dl_preprocessor.json") for s in m["prep_md5"]},
           "cv": cv["cv_band_weighted"], "test": ts["report"]["pr_auc_band_weighted"],
           "threshold": cv["threshold"]["threshold"]}
    bad = [k for k in got if got[k] != m[k]]
    if bad:
        die(f"보고한 모델과 다름: {bad}")
    return spec, run_meta, {"name": spec.name, "stage": spec.stage, **got}


def load_cfg(P, spec=None) -> dict:
    from lst import config as cf

    return cf.load_json_strict(P.config)


def check_input_md5(P, cfg: dict, run_meta: dict) -> dict:
    """입력 파일 md5 = 학습 때 기록(run_meta.inputs_md5)."""
    from lst import config as cf
    from lst import wiring as wr

    now_ = {**cf.inputs_md5(P.inputs_root, [cfg["samples"], cfg["incomplete_months"]]),
            **wr.input_md5s(cfg["context"], P.data_root, P.inputs_root)}
    saved = dict(run_meta.get("inputs_md5") or {})
    diff = sorted(k for k in set(now_) | set(saved) if now_.get(k) != saved.get(k))
    if diff:
        die(f"입력 파일이 학습 때와 다름 {len(diff)}개: {diff[:5]}")
    return {"n_files": len(now_), "files": dict(sorted(now_.items()))}


# ================================================================ 자료·입력 조립·모델
def load_context(P, cfg: dict):
    from lst import scope as scope_
    from lst import speed as speed_
    from lst import wiring as wr

    scope_.apply(cfg, P.inputs_root, None)
    speed_.configure(cfg.get("speed"))
    return wr.load(cfg["context"], P.data_root, P.inputs_root, COMPONENTS)


def make_asm(w, vs, vdir: Path, split: str):
    """split 의 입력 조립 객체 = DLInputs + 저장 전처리기(다시 맞추지 않음)."""
    from lst import inputs as ip
    from lst import runner as rn

    asm = ip.DLInputs(w.ctx, vs, split)
    asm.prep = ip.DLPreprocessor.load(vdir / f"inputs_{split}" / "dl_preprocessor.json")
    if asm.prep.spec.to_dict() != vs.to_dict():
        die(f"{split}: 저장 전처리기의 입력 설정이 지금 설정과 다름")
    if list(asm.columns) != list(rn.read_json(vdir / f"columns_{split}.json")["columns"]):
        die(f"{split}: 저장 칼럼과 지금 칼럼이 다름")
    return asm


def load_model(vdir: Path, split: str, device, asm=None, spec=None):
    from lst import models_dl as md

    return md.DLClassifier.load(vdir / f"model_{split}", device=device)


def env_info() -> dict:
    import platform

    import numpy
    import pandas
    import torch

    return {"python": sys.version.split()[0], "platform": platform.platform(), "numpy": numpy.__version__,
            "pandas": pandas.__version__, "torch": str(torch.__version__), "torch_cuda": torch.version.cuda}


def gpu_setup(fraction: float, min_free_gib: float) -> dict:
    """GPU 메모리 상한과 여유 메모리 확인(여럿이 쓰는 GPU)."""
    import torch

    from lst import models_dl as md
    from lst import resources as rs

    if not torch.cuda.is_available():
        die("CUDA 를 쓸 수 없음")
    md.set_gpu_fraction(fraction)
    rs.limit_gpu_memory(fraction)
    free, total = torch.cuda.mem_get_info()
    if free < min_free_gib * 2 ** 30:
        die(f"GPU 여유 메모리 {free / 2 ** 30:.1f} GiB < {min_free_gib} GiB")
    return {"gpu": torch.cuda.get_device_name(0), "free_gib": round(free / 2 ** 30, 2),
            "total_gib": round(total / 2 ** 30, 2), "fraction": fraction}


# ================================================================ 쓰기
def _ready(p, overwrite: bool) -> Path:
    p = Path(p)
    if p.exists() and not overwrite:
        die(f"이미 있음(바꿔 쓰려면 --overwrite): {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p.with_name(p.name + ".tmp")


def write_json(p, obj, overwrite: bool = False) -> Path:
    tmp = _ready(p, overwrite)
    tmp.write_text(json.dumps(jsonable(obj), ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
    os.replace(tmp, p)
    return Path(p)


def write_parquet(df, p, overwrite: bool = False) -> Path:
    tmp = _ready(p, overwrite)
    df.to_parquet(tmp, index=False)
    os.replace(tmp, p)
    return Path(p)


def write_csv(df, p, overwrite: bool = False, float_format: str | None = None) -> Path:
    tmp = _ready(p, overwrite)
    df.to_csv(tmp, index=False, float_format=float_format, encoding="utf-8-sig")
    os.replace(tmp, p)
    return Path(p)


def write_npz(p, overwrite: bool = False, **arrays) -> Path:
    import numpy as np

    tmp = _ready(p, overwrite)
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, p)
    return Path(p)


def write_npy(p, arr, overwrite: bool = False) -> Path:
    import numpy as np

    tmp = _ready(p, overwrite)
    with open(tmp, "wb") as f:
        np.save(f, arr, allow_pickle=False)
    os.replace(tmp, p)
    return Path(p)


def file_md5(p, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()

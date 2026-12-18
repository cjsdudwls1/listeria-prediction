# -*- coding: utf-8 -*-
"""report_1118 공통 준비 코드 — predict_run.py(재예측·재채점 대조)와 shap_run.py(SHAP)가 같이 씀.

지키는 것
- 학습 당시 코드 사본(기본: 판 폴더 옆 _code)을 import 경로 맨 앞에 넣고 그 코드를 그대로 씀(재학습 없음).
  code_md5(lst/config.py:139-157)·판 설정 md5(lst/runner.py:144-145)를 started·done·run_meta 기록과 대조.
  단계 실행 설정(_code/configs/s3_0_D_food2x.json)은 md5 를 CONFIG_MD5 와 대조(code_md5 는 configs 를 덮지 않음) —
  그 md5 는 verify_report.json·shap_meta.json 의 run.config_md5 에 남김.
- 대조 기준(판 폴더 cv_scores.json·test_scores.json·h_metrics.csv)·저장 모델(model_<split>)·전처리기·run_meta.json(입력 md5
  기준·split 별 쌍 수) md5 와 보고 수치(CV 0.0319…·test 0.0180…·판정 기준값 0.00180…)를 보고한 판 값(REF_MD5·MODEL_MD5·
  PREP_MD5·RUN_META_MD5·REPORT_NUMBERS)과 대조(check_run — 다르면 멈춤, run.ref_md5·model_md5·prep_md5·run_meta_md5·
  report_numbers 에 남김. pred_dir_problems 도 이 기록을 봄).
- 이 모듈은 스크립트가 파일 경로로 부름(importlib — 스크립트 폴더를 import 경로에 넣지 않아 그 폴더의 다른 파일이
  json·hashlib 같은 표준 모듈 이름을 가리지 못함).
- 판 폴더·results·data·코드 사본은 읽기만 함. 이 모듈의 write_* 는 --out 아래에만 쓰고(--out 은 <작업 폴더>/
  report_1118 아래 폴더만 — scripts·pylib·marks·logs·old 와 읽기 전용 뿌리 안이면 멈춤), 이미 있는 파일은 --overwrite
  없이는 덮지 않음(임시 파일에 쓴 뒤 os.replace).
- 어떤 판 스크립트로 돌렸는지: scripts_md5 로 스크립트 파일 md5 를 출력 json 에 넣음(predict_run.py 는 split 끝 표시 서명에도).
- SHAP 앞 확인: pred_dir_problems 가 (a) 대조 통과 기록(verify_report.json — pass·허용 차이 상한·세 대조·네 split·
  이 판의 기록인지(run.spec_md5·code_md5·config_md5·ref_md5·model_md5·prep_md5·run_meta_md5·report_numbers, paths.vdir))과 pred_refit md5
  를 봄(run_all.sh pred_ready·shap_run.py 가 같은 함수를 씀).
- numpy·torch 보다 먼저 스레드 환경변수를 정해야 해서(lst/resources.py:31-40, scripts/s3_0.py:34-36) 이 모듈 맨 위에서는
  표준 라이브러리만 부름. 무거운 모듈은 함수 안에서 부름.
- 화면·기록 파일에 홈 절대 경로가 남지 않게 경로는 '~' 로 바꿔 적음(tilde). 라이브러리 경고 문구(앞에 원본 파일 경로가
  붙음)도 run_main 이 경고 출력 함수를 바꿔 '~' 로 적음(tilde_warnings). run_all.sh 는 파이썬·pip 출력 전체를 sed 로 한 번 더 가림.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import os
import re
import sys
import traceback
from pathlib import Path

HOME = str(Path.home())
ROOT = Path(__file__).resolve().parents[2]              # 리스테리아 폴더
COMPONENTS = ("weather", "spi", "food", "livestock", "soil", "eco", "gw", "missing")   # scripts/s3_0.py:49
PERMIT_STAGE = "5-6-food2-KO"                                   # 원래 보고 허가 단계(test_scores.json 의 permit_stage)
SPEC_MD5 = "81d64fa0e560972dde56357052c8d1f7"          # '2차: 13구조 1위 + 식품 갱신' 판 설정 md5
CODE_MD5 = "0a76245c1293a11affe5268cbdba4d2d"          # 그 판을 학습한 코드(lst·scripts) md5
CONFIG_NAME = "s5_6_T_food2_ko.json"                     # 그 판 실행 설정(코드 사본 configs/ 안)
CONFIG_MD5 = "616e3523445c020eb1709a03728c9b6d"        # 그 설정 파일 md5(04_본실험/코드 의 설정 — 주석 정리 뒤 값)
THREADS = 8                                            # lst/resources.py:18(OMP·MKL·OPENBLAS·NUMEXPR)
OUT_ROOT = Path(__file__).resolve().parent / "결과"   # --out 은 이 폴더 아래
OUT_FORBIDDEN = ()
SCRIPT_FILES = ("predict_run.py", "shap_run.py", "r1118_common.py", "theil_run.py")   # 이 작업 스크립트(md5 기록용)
PRED_SPLITS = ("fold1", "fold2", "fold3", "refit")     # (a) 가 다시 예측·대조하는 split(runner.SPLIT_ORDER 와 같은 순서)
PRED_CHECKS = ("cv_scores", "test_scores", "h_metrics")   # verify_report.json checks — 셋 다 true 여야 (b) 를 돌림
PRED_TOL_MAX = 1e-6                                    # 점수 대조 허용 차이 상한(기본 1e-9 — run_all.sh PRED_TOL 상한과 같음)
# 보고한 판의 파일 md5(11-18 서버에서 잼 — 판 폴더 파일은 11-13 뒤 수정 없음). 다르면 check_run 이 멈춤(대조 기준·모델이 보고한
# 판의 것인지 — 읽기 전용 기준 marks/ro_base.txt 는 첫 start 때 만들어지므로 그 전의 변경은 이 값으로 잡음)
REF_MD5 = {"cv_scores.json": "d9099e31fb0c9610826eb5960d91a506",          # (a) 대조 기준(판 폴더) — 5-LSTM-KO, 11-25 서버에서 잼
           "test_scores.json": "ea6b8f142b3b1c13b27481f3da3556bd",
           "h_metrics.csv": "5bb4bc3a07537c74dae708a7faff7149"}
MODEL_MD5 = {"fold1": "c8ca3ff2dd0aa3fe32d6647dd5f4a761", "fold2": "2843a6f7f3ad1917ff558df578a584ac",   # model_<split>
             "fold3": "7604a21b9c1ebcedfcde67fc539967da", "refit": "b74523027330d78869f8e9b82059f577"}
PREP_MD5 = {"fold1": "33fd2f24cf08b630a1f98999b68726cc", "fold2": "1eea3e7490dfd007228e061d422d97bb",    # inputs_<split>/
            "fold3": "9003142673e332155e85be21154d2544", "refit": "9c8aa735e7f9d527bd62eedb07a885ed"}    # dl_preprocessor.json
RUN_META_MD5 = "bc5b385666b4b42de3f1b1bd26b6f8db"     # 판 폴더 run_meta.json(입력 md5 기준 inputs_md5·split 별 쌍 수 timings —
                                                       # 경로 표기를 새 폴더에 맞춘 뒤 값)
REPORT_NUMBERS = {"cv_band_weighted": 0.03466073550603418,             # 보고 수치(done.json·cv_scores.json — 같아야 함)
                  "test_pr_auc_band_weighted": 0.0203771554817208,     # test_scores.json report.pr_auc_band_weighted
                  "threshold": 0.12130972467591292}                  # cv_scores.json threshold.threshold(판정 기준값)


class Stop(RuntimeError):
    """점검 실패 등으로 멈춤 — 이유는 '~' 경로로 로그에 남김."""


# ================================================================ 기록
def tilde(x) -> str:
    s = str(x).replace(str(ROOT), "리스테리아")
    if HOME and HOME != "/":
        s = s.replace(HOME, "~")
    return s


def now() -> str:
    return _dt.datetime.now().isoformat(timespec="seconds")


def log(*parts) -> None:
    ts = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] " + tilde(" ".join(str(p) for p in parts)), flush=True)


def die(msg: str):
    raise Stop(msg)


def tilde_warnings() -> None:
    """warnings 출력(문구 앞에 경고가 난 파일의 절대 경로가 붙음)을 '~' 경로로 stderr 에 씀."""
    import warnings

    def _show(message, category, filename, lineno, file=None, line=None):
        f = sys.stderr if file is None else file
        try:
            f.write(tilde(warnings.formatwarning(message, category, filename, lineno, line)))
        except (OSError, ValueError, AttributeError):   # 출력 대상이 닫힘 등 — 경고는 버림(원래 동작과 같음)
            pass

    warnings.showwarning = _show


def drop_from_syspath(folder: Path) -> None:
    """import 경로에서 folder(= 이 스크립트 폴더 report_1118/scripts)를 뺌. r1118_common 을 부른 바로 뒤에 부름 —
    스크립트 폴더의 파일·폴더 이름이 lst·shap 등 모듈 이름을 가리지 않게(출력 폴더 shap/ 와 같은 폴더에 두어도 안전)."""
    folder = Path(folder).resolve()
    keep = []
    for p in sys.path:
        try:
            same = Path(p or ".").resolve() == folder
        except OSError:
            same = False
        if not same:
            keep.append(p)
    sys.path[:] = keep


def permit_info(permit) -> dict:
    """test 정답 열람 기록(보고 허가 단계·이유·시각). 원래는 실험 로그에 permit_reason 을 남김(lst/runner.py:1814-1815)
    — results/logs 에는 쓰지 않으므로 이 작업의 json(verify_report.json·shap_meta.json)에 남김."""
    return {"stage": permit.stage, "reason": permit.reason, "at": now()}


def run_main(fn) -> None:
    """main() 을 돌리고 그 값을 종료 코드로. 멈춤(Stop) = 2, 그 밖 예외 = 1(추적 기록의 홈 경로는 '~')."""
    tilde_warnings()
    try:
        rc = fn()
    except SystemExit:
        raise
    except Stop as e:
        log(f"멈춤: {e}")
        sys.exit(2)
    except BaseException:  # noqa: BLE001 — 추적을 '~' 경로로 남기고 1 로 끝냄
        sys.stderr.write(tilde(traceback.format_exc()))
        sys.stderr.flush()
        sys.exit(1)
    sys.exit(int(rc or 0))


def jsonable(obj):
    """기록용 JSON 값: numpy → 파이썬 값, NaN → None, ±inf → 'inf'·'-inf', Path → '~' 문자열, tuple·set → list."""
    try:
        import numpy as np
    except ImportError:  # pragma: no cover
        np = None
    if np is not None:
        if isinstance(obj, np.ndarray):
            return [jsonable(v) for v in obj.tolist()]
        if isinstance(obj, np.generic):
            obj = obj.item()
    if isinstance(obj, float):
        if math.isnan(obj):
            return None
        if math.isinf(obj):
            return "inf" if obj > 0 else "-inf"
        return obj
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
def add_common_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--vdir", default=str(ROOT / "05_최종모델" / "연구보고서_5-LSTM-KO"), help="판 폴더(…/results/s3/3-0-D-food2/3-0-LSTM) — 읽기만")
    ap.add_argument("--out", required=True, help="출력 폴더(report_1118 아래)")
    ap.add_argument("--code-root", help="학습 당시 코드 사본(기본: 판 폴더 옆 _code)")
    ap.add_argument("--config", help=f"단계 실행 설정 json(기본: <code-root>/configs/{CONFIG_NAME})")
    ap.add_argument("--inputs-root", help="결과 뿌리(기본: 판 폴더 세 단계 위 = results)")
    ap.add_argument("--data-root", help="자료 뿌리(기본: 결과 뿌리 옆 data)")
    ap.add_argument("--expect-spec-md5", default=SPEC_MD5, help="판 설정 md5(다른 판 폴더를 가리키면 멈춤)")
    ap.add_argument("--expect-code-md5", default=CODE_MD5, help="학습 당시 code_md5(다른 코드면 멈춤)")
    ap.add_argument("--expect-config-md5", default=CONFIG_MD5, help="단계 실행 설정 파일 md5(다른 설정이면 멈춤)")
    ap.add_argument("--overwrite", action="store_true", help="--out 의 같은 이름 파일을 바꿔 씀(기본: 있으면 멈춤)")


def _p(x) -> Path:
    return Path(x).expanduser().resolve()


def resolve_paths(args) -> argparse.Namespace:
    vdir = _p(args.vdir)
    code_root = _p(args.code_root) if args.code_root else ROOT / "04_본실험" / "코드"
    config = _p(args.config) if args.config else code_root / "configs" / CONFIG_NAME
    inputs_root = _p(args.inputs_root) if args.inputs_root else ROOT / "데이터" / "results"
    data_root = _p(args.data_root) if args.data_root else ROOT / "데이터"
    out = _p(args.out)
    for p, what in ((vdir, "판 폴더"), (code_root, "코드 사본"), (inputs_root, "결과 뿌리"), (data_root, "자료 뿌리")):
        if not p.is_dir():
            die(f"{what} 없음: {tilde(p)}")
    if not config.is_file():
        die(f"설정 파일 없음: {tilde(config)}")
    for ro in (vdir, code_root, inputs_root, data_root):
        if out == ro or ro in out.parents:
            die(f"--out({tilde(out)})이 읽기 전용 폴더({tilde(ro)}) 안 — report_1118 아래로 둘 것")
    root = OUT_ROOT.resolve()
    if root != out and root not in out.parents:                    # 상위 폴더(예: <작업 폴더>)를 주면 그 아래에 쓰고 묶음을 지울 수 있음
        die(f"--out({tilde(out)})은 {tilde(root)} 아래 폴더여야 함")
    if out != root and out.relative_to(root).parts[0] in OUT_FORBIDDEN:
        die(f"--out 이 report_1118/{out.relative_to(root).parts[0]} 안 — 출력 폴더로 쓰지 않는 자리")
    return argparse.Namespace(vdir=vdir, code_root=code_root, config=config, inputs_root=inputs_root,
                              data_root=data_root, out=out)


def paths_info(P) -> dict:
    return {k: tilde(v) for k, v in vars(P).items()}


# ================================================================ 준비(스레드·import 경로)
def bootstrap(code_root: Path, threads: int = THREADS) -> None:
    """lst 를 code_root 에서 부르게 하고(sys.path 맨 앞), numpy·torch 보다 먼저 스레드 환경변수를 정함.
    순서 = 원래 실행과 같음: set_thread_env(scripts/s3_0.py:34-36) → lst.models_dl import
    (CUBLAS_WORKSPACE_CONFIG ':4096:8' — lst/models_dl.py:83, CUDA 문맥보다 먼저)."""
    sys.dont_write_bytecode = True                     # 코드 사본에 __pycache__ 를 만들지 않음(python -B 와 같이)
    heavy = [m for m in ("numpy", "torch", "pandas", "sklearn") if m in sys.modules]
    if heavy:
        die(f"스레드 설정 전에 이미 불러온 모듈: {heavy}")
    code_root = Path(code_root)
    if not (code_root / "lst" / "__init__.py").is_file():
        die(f"코드 사본에 lst 없음: {tilde(code_root)}")
    sys.path.insert(0, str(code_root))
    os.environ.setdefault("KERAS_BACKEND", "torch")    # 원래 실행 환경과 같게(모델 코드는 순수 torch — models_dl.py:87-89)
    from lst import paths as lpaths

    lpaths.unset_path_env()                            # 원래 실행의 parse_paths 와 같게(lst/paths.py:23-33, 82-83)
    from lst.resources import set_thread_env

    set_thread_env(threads)
    import lst

    if Path(lst.__file__).resolve().parent != (code_root / "lst").resolve():
        die(f"lst 를 코드 사본이 아닌 곳에서 불러옴: {tilde(lst.__file__)}")
    import lst.models_dl  # noqa: F401 — CUBLAS_WORKSPACE_CONFIG 설정(CUDA 문맥 전)


# ================================================================ 판 기록 대조
def report_files_check(v: Path, done: dict, cv: dict, ts: dict) -> tuple:
    """판 폴더의 대조 기준 파일·저장 모델·전처리기·run_meta.json md5 와 보고 수치가 보고한 판 값(REF_MD5·MODEL_MD5·PREP_MD5·
    RUN_META_MD5·REPORT_NUMBERS)과 같은지. 돌려줌 = (문제 목록, 기록 dict — verify_report.json·shap_meta.json 의 run 에 남김).
    run_meta.json 은 입력 md5 기준(inputs_md5 — check_input_md5)과 split 별 쌍 수(timings)를 줌 — 입력 파일과 함께 바뀌면
    입력 대조가 그대로 통과하므로 이 md5 로 묶음(읽기 전용 기준 marks/ro_base.txt 는 첫 start 때 만들어짐)."""
    v = Path(v)
    got = {"ref_md5": {n: file_md5(v / n) for n in REF_MD5},
           "model_md5": {s: file_md5(v / f"model_{s}") for s in MODEL_MD5},
           "prep_md5": {s: file_md5(v / f"inputs_{s}" / "dl_preprocessor.json") for s in PREP_MD5},
           "run_meta_md5": file_md5(v / "run_meta.json"),
           "report_numbers": {"cv_band_weighted": done.get("cv_band_weighted"),
                              "cv_band_weighted_cv_scores": cv.get("cv_band_weighted"),
                              "test_pr_auc_band_weighted": (ts.get("report") or {}).get("pr_auc_band_weighted"),
                              "threshold": (cv.get("threshold") or {}).get("threshold")}}
    want_nums = {**REPORT_NUMBERS, "cv_band_weighted_cv_scores": REPORT_NUMBERS["cv_band_weighted"]}
    bad = []
    for key, what, want in (("ref_md5", "대조 기준 파일(판 폴더)", REF_MD5), ("model_md5", "저장 모델 model_<split>", MODEL_MD5),
                            ("prep_md5", "저장 전처리기 inputs_<split>/dl_preprocessor.json", PREP_MD5)):
        diff = [k for k in want if got[key].get(k) != want[k]]
        if diff:
            bad.append(f"{what} md5 가 보고한 판 값과 다름 {diff}")
    if got["run_meta_md5"] != RUN_META_MD5:
        bad.append(f"run_meta.json md5 {got['run_meta_md5']} 가 보고한 판 값 {RUN_META_MD5} 와 다름(입력 md5 기준·쌍 수)")
    diff = {k: [got["report_numbers"].get(k), want_nums[k]] for k in want_nums if got["report_numbers"].get(k) != want_nums[k]}
    if diff:
        bad.append(f"보고 수치가 다름 {{칸: [판 폴더 값, 보고 값]}} {diff}")
    return bad, got


def check_run(P, expect_spec_md5: str, expect_code_md5: str):
    """판 폴더 기록 ↔ 지금 코드·판 설정. 돌려줌 = (VariantSpec, run_meta, 기록 dict). 하나라도 다르면 멈춤.
    대조 기준 파일·저장 모델·전처리기 md5 와 보고 수치도 보고한 판 값과 대조(report_files_check)."""
    from lst import config as cf
    from lst import runner as rn

    v = P.vdir
    run_meta = rn.read_json(v / "run_meta.json")
    done = rn.read_json(v / "done.json")
    started = rn.read_json(v / "started.json")
    spec = rn.VariantSpec(**rn.read_json(v / "spec.json"))
    smd5 = spec.md5()
    cmd5 = cf.code_md5(P.code_root)   # 04_본실험/코드 는 주석을 정리해 학습 당시 값과 다름(기록만)
    snap = P.code_root / "code_md5.txt"
    specs = {"계산": smd5, "started": started.get("spec_md5"), "done": done.get("spec_md5"),
             "run_meta": run_meta.get("spec_md5"), "기대": expect_spec_md5}
    codes = {"계산": cmd5, "started": started.get("code_md5"), "done": done.get("code_md5"),
             "run_meta": run_meta.get("code_md5"), "기대": expect_code_md5}
    if snap.is_file():
        codes["_code/code_md5.txt"] = snap.read_text(encoding="utf-8").strip()
    bad = []
    if len(set(specs.values())) != 1:
        bad.append(f"판 설정 md5 가 다름 {specs}")
    if len({v for k, v in codes.items() if k in ("started", "done", "run_meta")}) != 1:
        bad.append(f"판 기록의 code_md5 가 서로 다름 {codes}")
    if spec.kind != "dl" or spec.algorithm != "LSTM" or spec.W is None:
        bad.append(f"딥러닝 LSTM 판이 아님({spec.kind}·{spec.algorithm}·W {spec.W})")
    if done.get("smoke") is not None or run_meta.get("smoke") is not None:
        bad.append("연기 시험 판")
    bad_r, rec = report_files_check(v, done, rn._load_scores(v / "cv_scores.json"),
                                    rn._load_scores(v / "test_scores.json"))
    bad += bad_r
    if bad:
        die("; ".join(bad))
    info = {"name": spec.name, "stage": spec.stage, "spec_md5": smd5, "code_md5": cmd5,
            "cv_band_weighted_done_json": done.get("cv_band_weighted"), **rec}
    return spec, run_meta, info


def load_cfg(P, spec, expect_md5: str = CONFIG_MD5) -> dict:
    """그 판 실행 설정(_code/configs/s3_0_D_food2x.json — 실행에 쓴 logs 사본과 줄바꿈만 다름). 파일 md5 가 expect_md5 와
    다르거나(code_md5 는 configs 를 덮지 않아 여기서 봄) 원래 실행에 없던 칸이 있으면 멈춤."""
    from lst import config as cf
    from lst.paths import resolve

    got = file_md5(P.config)
    if got != expect_md5:
        die(f"설정 파일 md5 {got} ≠ 기대 {expect_md5}({tilde(P.config)}) — 학습에 쓴 설정과 다를 수 있음")
    cfg = cf.load_json_strict(P.config)
    extra = [k for k in ("scope", "smoke", "accept_previous_code", "add_ids") if k in cfg]   # speed 는 원래 실행 설정에 있음
    if extra:
        die(f"설정에 원래 실행에 없던 칸: {extra}")
    if cfg.get("sub") != "T" or cfg.get("stage") != spec.stage or cfg.get("seed") != 42:
        die(f"설정의 sub·stage·seed 가 이 판과 다름: {cfg.get('sub')}·{cfg.get('stage')}·{cfg.get('seed')}")
    _ = (resolve(P.inputs_root, cfg["dirs"]["5-6-T"]) / spec.name).resolve()
    if spec.name not in P.vdir.name:
        die(f"판 폴더 이름({P.vdir.name})에 판 이름({spec.name})이 없음")
    return cfg


def check_input_md5(P, cfg: dict, run_meta: dict) -> dict:
    """입력 파일 md5 = run_meta.inputs_md5(시료·덜 찬 달 + context 13개 — lst/stage_cli.py:159, lst/wiring.py:125-129)."""
    from lst import config as cf
    from lst import wiring as wr

    now_ = {**cf.inputs_md5(P.inputs_root, [cfg["samples"], cfg["incomplete_months"]]),
            **wr.input_md5s(cfg["context"], P.data_root, P.inputs_root)}
    saved = dict(run_meta.get("inputs_md5") or {})
    diff = sorted(k for k in set(now_) | set(saved) if now_.get(k) != saved.get(k))
    if diff:
        die(f"입력 md5 가 run_meta 와 다름 {len(diff)}개: {diff[:5]}")
    return {"n_files": len(now_), "equal_to_run_meta": True,
            "files": {tilde(k): v for k, v in sorted(now_.items())}}   # 파일별 md5(run_meta.inputs_md5 와 같은 키)


def scripts_md5(folder, names=SCRIPT_FILES) -> dict:
    """이 작업 스크립트 파일 md5(폴더에 있는 것만) — 어떤 판 스크립트로 돌렸는지 기록하고 이어하기 서명에 넣음."""
    folder = Path(folder)
    return {n: file_md5(folder / n) for n in names if (folder / n).is_file()}


def pred_dir_problems(pred_dir, scripts_dir=None, vdir=None, spec_md5: str = SPEC_MD5, code_md5: str = CODE_MD5,
                      config_md5: str = CONFIG_MD5) -> tuple:
    """(b) SHAP·고른 쌍 SHAP 앞에 (a) 재예측 대조 통과 기록(predict_run.py 출력 폴더)을 봄 → (문제 목록, 주의 목록).
    문제가 하나라도 있으면 SHAP 을 돌리지 않음(run_all.sh pred_ready 와 shap_run.py 예측값 대조가 같이 씀):
      verify_report.json 이 없거나 pass 가 true 가 아님 · args.tol 이 0 초과 PRED_TOL_MAX 이하가 아님 · checks 가
      cv_scores·test_scores·h_metrics 셋이 아니거나 하나라도 true 가 아님 · scores.pred_files 가 fold1~3·refit 이 아님 ·
      이 판의 기록이 아님(run.spec_md5·run.code_md5·run.config_md5 가 spec_md5·code_md5·config_md5 와 다르거나, vdir 를 주면
      paths.vdir 가 그 판 폴더('~' 경로)가 아님 — 다른 --vdir·--pred-dir 로 손으로 부를 때 남의 통과 기록을 쓰지 않게) ·
      run.ref_md5·model_md5·prep_md5·run_meta_md5·report_numbers 가 보고한 판 값(REF_MD5·MODEL_MD5·PREP_MD5·RUN_META_MD5·
      REPORT_NUMBERS)이 아님 ·
      pred_refit.parquet 이 MD5SUMS.txt 의 md5 와 다름(또는 없음).
    주의(멈추지 않음): 기록을 만든 predict_run.py·r1118_common.py md5 가 scripts_dir 의 지금 파일과 다름 — 대조는 pred 파일에
      대한 것(md5 로 확인)이라 그대로 유효. 표준 라이브러리만 씀."""
    pred_dir = Path(pred_dir)
    bad, notes = [], []
    try:
        vr = json.loads((pred_dir / "verify_report.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        vr = None
    if not isinstance(vr, dict):
        bad.append("predict/verify_report.json 없음(또는 못 읽음)")
    else:
        if vr.get("pass") is not True:
            bad.append("verify_report.json 의 pass 가 true 가 아님")
        tol = (vr.get("args") or {}).get("tol")
        if isinstance(tol, bool) or not isinstance(tol, (int, float)) or not 0 < tol <= PRED_TOL_MAX:
            bad.append(f"verify_report.json 의 args.tol {tol} 이 0 초과 {PRED_TOL_MAX} 이하가 아님")
        checks = vr.get("checks") or {}
        if sorted(checks) != sorted(PRED_CHECKS) or not all(v is True for v in checks.values()):
            bad.append(f"verify_report.json 의 checks {checks} 가 {'·'.join(PRED_CHECKS)} 셋 다 true 가 아님")
        pf = (vr.get("scores") or {}).get("pred_files")
        if list(pf or []) != list(PRED_SPLITS):
            bad.append(f"verify_report.json 의 scores.pred_files {pf} 가 {'·'.join(PRED_SPLITS)} 가 아님")
        run = vr.get("run") if isinstance(vr.get("run"), dict) else {}
        for k, want_k in (("spec_md5", spec_md5), ("code_md5", code_md5), ("config_md5", config_md5)):
            if run.get(k) != want_k:
                bad.append(f"verify_report.json 의 run.{k} {run.get(k)} 가 이 판 값 {want_k} 이 아님")
        nums_want = {**REPORT_NUMBERS, "cv_band_weighted_cv_scores": REPORT_NUMBERS["cv_band_weighted"]}
        for k, want_k in (("ref_md5", REF_MD5), ("model_md5", MODEL_MD5), ("prep_md5", PREP_MD5),
                          ("run_meta_md5", RUN_META_MD5), ("report_numbers", nums_want)):
            if run.get(k) != want_k:          # 대조 기준·모델·전처리기·run_meta·보고 수치가 보고한 판의 것이었는지(check_run 기록)
                bad.append(f"verify_report.json 의 run.{k} 가 보고한 판 값과 다름(또는 없음): {run.get(k)}")
        if vdir is not None:
            want_v = tilde(Path(vdir).expanduser().resolve())
            got_v = (vr.get("paths") or {}).get("vdir")
            if got_v != want_v:
                bad.append(f"verify_report.json 의 paths.vdir {got_v} 가 지금 판 폴더 {want_v} 가 아님")
        if scripts_dir is not None:
            old = (vr.get("scripts") or {}).get("md5") or {}
            now_ = scripts_md5(scripts_dir, ("predict_run.py", "r1118_common.py"))
            diff = [n for n in now_ if old.get(n) != now_[n]]
            if diff:
                notes.append(f"대조 통과 기록(verify_report.json)을 만든 스크립트와 지금 스크립트가 다름 {diff} — 대조는 "
                             "pred 파일(md5 확인)에 대한 것이라 그대로 씀. (a) 를 지금 스크립트로 다시 하려면 "
                             "marks/DONE_predict 를 지우고 start")
    pr = pred_dir / "pred_refit.parquet"
    ms = pred_dir / "MD5SUMS.txt"
    want = []
    if ms.is_file():
        want = [ln.split("  ", 1)[0] for ln in ms.read_text(encoding="utf-8").splitlines() if ln.endswith("  " + pr.name)]
    if not (pr.is_file() and len(want) == 1 and want[0] == file_md5(pr)):
        bad.append("predict/pred_refit.parquet 이 predict/MD5SUMS.txt 의 md5 와 다름(또는 없음)")
    return bad, notes


# ================================================================ 자료·입력 조립·모델
def load_context(P, cfg: dict):
    """원래 실행과 같은 자료 묶음(scripts/s3_0.py:117-125). scope·speed 는 설정에 없음 = 기본(원래 실행과 같음)."""
    from lst import scope as scope_
    from lst import speed as speed_
    from lst import wiring as wr

    scope_.apply(cfg, P.inputs_root, None)
    speed_.configure(cfg.get("speed"))
    return wr.load(cfg["context"], P.data_root, P.inputs_root, COMPONENTS)


def make_asm(w, vs, vdir: Path, split: str):
    """split 의 입력 조립 객체 = DLInputs(ctx, version_spec, split) + 저장 전처리기(재fit 없음 — lst/stage3.py:404-408)."""
    from lst import inputs as ip
    from lst import runner as rn

    asm = ip.DLInputs(w.ctx, vs, split)            # split 을 꼭 넘김(이력 칼럼 모집단 = split train 끝 — inputs.py:560)
    asm.prep = ip.DLPreprocessor.load(vdir / f"inputs_{split}" / "dl_preprocessor.json")
    if asm.prep.spec.to_dict() != vs.to_dict():
        die(f"{split}: 저장 전처리기의 판 설정이 지금 판 설정과 다름")
    saved = rn.read_json(vdir / f"columns_{split}.json")["columns"]
    if list(asm.columns) != list(saved):
        die(f"{split}: 저장 칼럼(columns_{split}.json)과 지금 전처리기 칼럼이 다름")
    return asm


def load_model(vdir: Path, split: str, device, asm, spec):
    """저장 모델(model_<split>) — DLClassifier.load(models_dl.py:1064-1074). 구조·범주 크기·입력 모양·파라미터 수 대조."""
    from lst import models_dl as md
    from lst import runner as rn

    ap = rn.read_json(vdir / f"applied_params_{split}.json")
    model = md.DLClassifier.load(vdir / f"model_{split}", device=device)
    dims = {"W": int(spec.W), "C": len(asm.prep.seq_channel_names), "S": len(asm.prep.static_names)}
    n_params = int(sum(p.numel() for p in model.net.parameters()))
    cat = list(asm.cat_sizes or [])
    bad = []
    if model.arch != spec.algorithm or ap.get("arch") != spec.algorithm:
        bad.append(f"구조 {model.arch}·{ap.get('arch')}")
    if list(model.cat_sizes or []) != cat or list(ap.get("cat_sizes") or []) != cat:
        bad.append(f"범주 크기 {model.cat_sizes}·{ap.get('cat_sizes')}·{cat}")
    if dict(model.dims) != dims or dict(ap.get("dims") or {}) != dims:
        bad.append(f"입력 모양 {model.dims}·{ap.get('dims')}·{dims}")
    if model.hparams is not None or "hparams" in ap:
        bad.append("hparams 있음(기본 설정 판이 아님)")
    if n_params != ap.get("n_params"):
        bad.append(f"파라미터 수 {n_params} ≠ {ap.get('n_params')}")
    if bad:
        die(f"{split} 모델 점검 실패: " + "; ".join(bad))
    return model


def nvidia_driver():
    """NVIDIA 드라이버 판 — /proc/driver/nvidia/version 첫 줄('NVRM version: … Kernel Module  580.159.03  …')의 첫 판 번호
    (파일만 읽음, GPU 를 잡지 않음). 없거나 꼴이 다르면 None."""
    try:
        first = Path("/proc/driver/nvidia/version").read_text(encoding="utf-8", errors="replace").splitlines()[0]
    except (OSError, IndexError):
        return None
    if not first.startswith("NVRM version"):
        return None
    m = re.search(r"\s(\d{2,4}\.\d+(?:\.\d+)?)\s", first + " ")
    return m.group(1) if m else None


def env_info() -> dict:
    import platform

    import numpy
    import pandas
    import torch

    pre = Path(sys.prefix).resolve()
    return {
        "python": sys.version.split()[0], "platform": platform.platform(),
        "numpy": numpy.__version__, "pandas": pandas.__version__, "torch": str(torch.__version__),
        "torch_cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "nvidia_driver": nvidia_driver(),                 # 다음 재현 때 비교 근거(원래 실행 때 판은 기록 없음)
        "numpy_from_venv": Path(numpy.__file__).resolve().is_relative_to(pre),
        "torch_from_venv": Path(torch.__file__).resolve().is_relative_to(pre),
        "threads_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                                       "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }


def gpu_setup(fraction: float, min_free_gib: float) -> dict:
    """GPU 메모리 상한(models_dl.set_gpu_fraction + resources.limit_gpu_memory, 0.4 이하)과 여유 메모리 확인(공용 GPU)."""
    import torch

    from lst import models_dl as md
    from lst import resources as rs

    if not 0 < fraction <= rs.GPU_MEMORY_FRACTION:
        die(f"GPU 메모리 비율은 0 초과 {rs.GPU_MEMORY_FRACTION} 이하: {fraction}")
    if not torch.cuda.is_available():
        die("CUDA 를 쓸 수 없음")
    md.set_gpu_fraction(fraction)
    rs.limit_gpu_memory(fraction)
    free, total = torch.cuda.mem_get_info()
    info = {"gpu": torch.cuda.get_device_name(0), "capability": list(torch.cuda.get_device_capability(0)),
            "free_gib": round(free / 2 ** 30, 2), "total_gib": round(total / 2 ** 30, 2), "fraction": fraction,
            "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32}
    log(f"GPU {info['gpu']}: 여유 {info['free_gib']} GiB / {info['total_gib']} GiB, 이 프로세스 상한 {fraction}")
    if free < min_free_gib * 2 ** 30:
        die(f"GPU 여유 메모리 {info['free_gib']} GiB < {min_free_gib} GiB — 다른 작업이 쓰는 중(나중에 다시)")
    return info


# ================================================================ 쓰기(--out 아래만)
def _ready(p, overwrite: bool) -> Path:
    p = Path(p)
    if p.exists() and not overwrite:
        die(f"이미 있음(바꿔 쓰려면 --overwrite): {tilde(p)}")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p.with_name(p.name + ".tmp")


def write_json(p, obj, overwrite: bool = False, scores: bool = False) -> Path:
    """scores=True = 점수 dict(원래 저장과 같은 꼴: config.nan_to_null → indent 1, ensure_ascii False — config.py:170-210)."""
    tmp = _ready(p, overwrite)
    if scores:
        from lst import config as cf

        obj = cf.nan_to_null(obj)
    else:
        obj = jsonable(obj)
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, allow_nan=False)
    os.replace(tmp, p)
    return Path(p)


def write_parquet(df, p, overwrite: bool = False) -> Path:
    tmp = _ready(p, overwrite)
    df.to_parquet(tmp, index=False)
    os.replace(tmp, p)
    return Path(p)


def write_csv(df, p, overwrite: bool = False, float_format: str | None = None) -> Path:
    tmp = _ready(p, overwrite)
    with open(tmp, "w", newline="", encoding="utf-8-sig") as fh:
        df.to_csv(fh, index=False, float_format=float_format)
    os.replace(tmp, p)
    return Path(p)


def write_npz(p, overwrite: bool = False, **arrays) -> Path:
    import numpy as np

    tmp = _ready(p, overwrite)
    with open(tmp, "wb") as f:                     # 파일 객체로 넘김(이름에 .npz 가 붙지 않게)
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


def write_md5sums(folder: Path, names, overwrite: bool = False) -> Path:
    """내려받은 뒤 대조용 MD5SUMS.txt('md5  이름' — md5sum -c 꼴)."""
    folder = Path(folder)
    lines = [f"{file_md5(folder / n)}  {n}" for n in names]
    tmp = _ready(folder / "MD5SUMS.txt", overwrite)
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, folder / "MD5SUMS.txt")
    return folder / "MD5SUMS.txt"


# ================================================================ 대조
def _cmp_json(a, b, path: str, tol: float, st: dict) -> None:
    def miss(why):
        st["over"].append({"path": path or "/", "old": a if not isinstance(a, (dict, list)) else why,
                           "new": b if not isinstance(b, (dict, list)) else why})

    if isinstance(a, dict) and isinstance(b, dict):
        if list(a) != list(b):
            st["over"].append({"path": path or "/", "old_keys": list(a)[:20], "new_keys": list(b)[:20]})
        for k in a:
            if k in b:
                _cmp_json(a[k], b[k], f"{path}/{k}", tol, st)
        return
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            miss(f"길이 {len(a)}≠{len(b)}")
            return
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            _cmp_json(x, y, f"{path}[{i}]", tol, st)
        return
    if isinstance(a, bool) or isinstance(b, bool):
        if a != b or type(a) is not type(b):
            miss("bool")
        return
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        st["n"] += 1
        d = abs(float(a) - float(b))
        st["max"] = max(st["max"], d)
        ok = (a == b) if (isinstance(a, int) and isinstance(b, int)) else (d <= tol)
        if not ok:
            miss("수")
        return
    if a != b:
        miss("값")


def compare_scores(new_obj, old_path: Path, tol: float) -> dict:
    """다시 채점한 점수 dict ↔ 판 폴더 json. 텍스트 같음(원래 저장과 같은 꼴로 직렬화) 또는 모든 숫자 칸 차이 ≤ tol 이면 통과."""
    from lst import config as cf

    new_text = json.dumps(cf.nan_to_null(new_obj), ensure_ascii=False, indent=1, allow_nan=False)
    old_text = Path(old_path).read_text(encoding="utf-8")
    st = {"max": 0.0, "n": 0, "over": []}
    _cmp_json(json.loads(old_text), json.loads(new_text), "", tol, st)
    text_equal = new_text == old_text
    return {"text_equal": text_equal, "max_abs_diff": st["max"], "n_numbers": st["n"],
            "n_over_tol": len(st["over"]), "over_tol_head": st["over"][:20],
            "pass": bool(text_equal or not st["over"])}


def compare_h_metrics(new_df, old_path: Path, tol: float, full_text: bool) -> dict:
    """다시 만든 h 별 표 ↔ 판 폴더 h_metrics.csv(같은 split 행만). 숫자 칸 최대 차이·NaN 자리, 네 split 이 다 있으면 텍스트도
    (원래 쓰기와 같은 꼴: utf-8-sig, float_format '%.17g' — lst/runner.py:592-611)."""
    import io

    import numpy as np

    from lst import runner as rn

    old_all = rn.read_h_metrics(old_path)
    splits = list(dict.fromkeys(str(s) for s in new_df["split"]))
    old = old_all[old_all["split"].astype(str).isin(splits)].reset_index(drop=True)
    new = new_df.reset_index(drop=True)
    res = {"splits": splits, "rows_old": int(len(old)), "rows_new": int(len(new)), "rows_old_file": int(len(old_all))}
    if list(old.columns) != list(new.columns) or len(old) != len(new):
        res.update({"pass": False, "problem": "칼럼·행 수가 다름"})
        return res
    if (old["split"].astype(str).tolist() != new["split"].astype(str).tolist()
            or old["h"].astype(int).tolist() != new["h"].astype(int).tolist()):
        res.update({"pass": False, "problem": "split·h 순서가 다름"})
        return res
    max_abs, nan_mis, over = 0.0, 0, []
    for c in new.columns:
        if c == "split":
            continue
        a = old[c].to_numpy(dtype=np.float64)
        b = new[c].to_numpy(dtype=np.float64)
        na, nb = np.isnan(a), np.isnan(b)
        nm = int((na != nb).sum())
        both = ~(na | nb)
        d = float(np.abs(a[both] - b[both]).max()) if both.any() else 0.0
        nan_mis += nm
        max_abs = max(max_abs, d)
        if nm or d > tol:
            over.append({"column": c, "max_abs_diff": d, "nan_mismatch": nm})
    res.update({"max_abs_diff": max_abs, "nan_mismatch": nan_mis, "over_tol": over})
    if full_text:
        buf = io.StringIO()
        new.to_csv(buf, index=False, float_format="%.17g")
        with open(old_path, "r", encoding="utf-8-sig", newline="") as fh:
            res["text_equal"] = buf.getvalue() == fh.read()
    res["pass"] = bool(res.get("text_equal") or not over)
    return res

# -*- coding: utf-8 -*-
"""repredict.py — 저장 모델로 검증 fold1~3 평가 쌍 예측을 다시 만들고(재학습 없음), 그 판 코드의 채점 함수로 다시 채점해
판 폴더 cv_scores.json(·h_metrics.csv 의 CV 행)과 대조한다. 판 하나 = 실행 하나.

재현 길(학습 때와 같게):
  - 코드 = 판의 학습 당시 코드 사본(_code — cf.code_md5 를 판 기록 started/done/run_meta·_code/code_md5.txt 와 대조).
  - 단계 실행 스크립트(scripts/s1_1_trees.py·s3_0.py·s4.py·s5_6.py)를 그 사본에서 불러와 그 factories(cfg, rp, inputs_root)
    로 입력 조립 객체를 만듦(자료 묶음 = 설정 context, 입력 md5 를 run_meta.inputs_md5 와 대조 — 다르면 멈춤).
    설정은 stage_cli.load_cfg(스키마 검사 + scope·speed 스위치 적용 — 원래 실행과 같음).
  - 입력 상태: 딥러닝 = 저장 전처리기(inputs_<split>/dl_preprocessor.json), ② 60칸 신경망 = 저장 표준화 통계
    (nn60_inputs.json), 로지스틱 = 저장 표준화 통계(tree_inputs.json), 그 밖 트리 = 상태 없음. 칼럼 목록을
    columns_<split>.json 과 대조.
  - 모델 = model_<split>(트리 = TreeModel.load pickle — 라이브러리 판이 저장 때와 같아야 불러옴, 딥러닝 = DLClassifier.load /
    NN60Model.load). 딥러닝은 set_determinism(42)·torch 스레드 = 설정 n_jobs(학습 때와 같음).
  - 예측 = runner.predict_pairs(같은 행 한 번 예측 = 학습 묶음이 ROW_DEDUPE_ALGS 뿐일 때 — 학습 때와 같게),
    2차 사슬 부스팅 판(params.iter_select)은 runner.eval_pairs_chain 'iters'(교차 N·공통 N — n_iter.json) →
    pred_<fold>(교차 N)·pred_thr_<fold>(공통 N, threshold 용).
  - 채점 = evaluate.score_cv(preds, samples, thr_preds=…) → cv_scores.json 과 텍스트·숫자 대조,
    evaluate.h_metrics_cv → h_metrics.csv 의 CV 행과 숫자 대조(참고).
판정: 텍스트 같음 또는 모든 숫자 차이 ≤ --tol(트리 1e-9) → 통과. 딥러닝: 점수 칸 절대 차이 ≤ --tol-dl(1e-4)이고
  배수(lift) 칸 상대 차이 ≤ --tol-dl 이면 '통과(허용 차이)'(그대로 기록), 넘으면 '실패'(종료 코드 3 — 그 판은 멈춤). 판 폴더·코드·자료는 읽기만, 쓰기는 --out 아래만. 후보 판 가중치는 이 묶음에 없음(성능표·대조표만 남김).
안전: 디스크 여유 < --min-disk-gib(3) 또는 가용 RAM < --min-ram-gib 이면 h 마다 점검해 멈춤(종료 코드 5).
종료 코드: 0 통과/차이 · 3 실패(차이 초과) · 2 점검 실패로 멈춤 · 5 자원 바닥 · 1 예외.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

HOME = str(Path.home())
WORK = Path(os.environ.get("WORK") or Path(__file__).resolve().parent / "작업").resolve()   # 중간 파일 자리
FOLDS = ("fold1", "fold2", "fold3")


class Stop(RuntimeError):
    def __init__(self, msg, code=2):
        super().__init__(msg)
        self.code = code


def tilde(x) -> str:
    return str(x).replace(HOME, "~")


def log(*a):
    print(time.strftime("%m-%d %H:%M:%S"), *[tilde(x) for x in a], flush=True)


def die(msg, code=2):
    raise Stop(msg, code)


def file_md5(p, chunk=1 << 20) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def read_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def write_json(p, obj):
    p = Path(p)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1, allow_nan=False, default=str), encoding="utf-8")
    os.replace(tmp, p)


def avail_ram_gib() -> float:
    with open("/proc/meminfo") as f:
        for ln in f:
            if ln.startswith("MemAvailable:"):
                return int(ln.split()[1]) / 2 ** 20
    return float("inf")


def free_disk_gib(p) -> float:
    return shutil.disk_usage(p).free / 2 ** 30


def parse(argv):
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--run", required=True, help="판 이름(출력 폴더 이름)")
    ap.add_argument("--vdir", required=True, help="판 폴더(읽기만)")
    ap.add_argument("--code-root", required=True, help="학습 당시 코드 사본(_code)")
    ap.add_argument("--script", required=True, help="코드 사본 안 단계 스크립트(예: scripts/s3_0.py)")
    ap.add_argument("--config", required=True, help="단계 실행 설정 json")
    ap.add_argument("--inputs-root", required=True, help="결과 뿌리(설정의 상대 경로 기준)")
    ap.add_argument("--data-root", required=True, help="자료 뿌리")
    ap.add_argument("--pylib", required=True, help="학습 때와 같은 판 패키지 폴더(sys.path 앞)")
    ap.add_argument("--out", required=True, help="출력 폴더(작업 폴더 out/ 아래)")
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--gpu-fraction", type=float, default=0.4)
    ap.add_argument("--min-free-gpu-gib", type=float, default=17.0)
    ap.add_argument("--min-disk-gib", type=float, default=3.0)
    ap.add_argument("--min-ram-gib", type=float, default=10.0)
    ap.add_argument("--tol", type=float, default=1e-9)
    ap.add_argument("--tol-dl", type=float, default=1e-4)
    ap.add_argument("--score-only", action="store_true", help="예측은 건너뛰고 --out 의 예측 파일로 채점만")
    ap.add_argument("--check-only", action="store_true", help="판 기록·설정·입력 md5 대조와 예측 경로 확인까지만(예측·채점 없음)")
    return ap.parse_args(argv)


# ---------------------------------------------------------------- 대조 도우미
def cmp_json(a, b, path, tol, st):
    def miss(why):
        st["over"].append({"path": path or "/", "kind": why, "old": a if not isinstance(a, (dict, list)) else why,
                           "new": b if not isinstance(b, (dict, list)) else why})

    if isinstance(a, dict) and isinstance(b, dict):
        if list(a) != list(b):
            st["over"].append({"path": path or "/", "kind": "키", "old_keys": list(a)[:30], "new_keys": list(b)[:30]})
        for k in a:
            if k in b:
                cmp_json(a[k], b[k], f"{path}/{k}", tol, st)
        return
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            miss(f"길이 {len(a)}≠{len(b)}")
            return
        for i, (x, y) in enumerate(zip(a, b)):
            cmp_json(x, y, f"{path}[{i}]", tol, st)
        return
    if isinstance(a, bool) or isinstance(b, bool):
        if a != b or type(a) is not type(b):
            miss("bool")
        return
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        st["n"] += 1
        d = abs(float(a) - float(b))
        if isinstance(a, int) and isinstance(b, int):
            st["max_int"] = max(st["max_int"], d)
            if a != b:
                miss("정수")
        else:
            st["max"] = max(st["max"], d)
            if d > tol:
                miss("수")
        return
    if a != b:
        miss("값")


def getp(o, path):
    for k in path:
        if o is None:
            return None
        o = o.get(k) if isinstance(o, dict) else None
    return o


KEY_ITEMS = ([("cv_band_weighted",), ("cv_pooled",)] + [("fold_band_weighted", f) for f in FOLDS]
             + [("cv_h_bands", b) for b in ("h01_20", "h21_40", "h41_60")]
             + [("threshold", k) for k in ("threshold", "tp", "fp", "recall", "precision")]
             + [("fold_recall_at_threshold", f) for f in FOLDS] + [("n_pairs",), ("n_pos",)])


# ---------------------------------------------------------------- 입력 상태 되살리기
def restore_scaler(ip, cols, missing, order, st, np):
    """TabularScaler.state() 로 저장한 표준화 통계를 되살림(fit 결과와 같은 속성). 저장 때 비유한 값 → None 이었음."""
    sc_ = ip.TabularScaler(cols, missing, order)
    sc_.num, sc_.cat, sc_.ind, sc_.struct = list(st["num"]), list(st["cat"]), list(st["ind"]), bool(st["struct"])
    arr = lambda a: np.array([np.nan if v is None else float(v) for v in a], dtype=np.float64)  # noqa: E731
    sc_.mean, sc_.std = arr(st["mean"]), arr(st["std"])
    sc_.zero = np.array(st["zero"], dtype=bool)
    sc_.columns_in = list(st["columns_in"])
    sc_.fitted = True
    import pandas as pd

    plan = sc_._plan(pd.DataFrame(columns=sc_.columns_in))      # 칼럼 목록으로 다시 정한 숫자·범주·표시 = 저장값이어야
    if (list(plan[0]), list(plan[1]), list(plan[2]), bool(plan[3])) != (sc_.num, sc_.cat, sc_.ind, sc_.struct):
        die("저장 표준화 통계의 칼럼 구분(num·cat·ind·struct)이 지금 등록부와 다름")
    n = len(sc_.num)
    if not (len(sc_.mean) == len(sc_.std) == len(sc_.zero) == n):
        die("저장 표준화 통계 길이가 숫자 칼럼 수와 다름")
    if sc_.state() != st:
        die("되살린 표준화 통계의 state() 가 저장값과 다름")
    return sc_


# ---------------------------------------------------------------- 본체
def main(argv=None) -> int:
    a = parse(argv)
    t_all = time.time()
    vdir, code_root = Path(a.vdir).resolve(), Path(a.code_root).resolve()
    inputs_root, data_root = Path(a.inputs_root).resolve(), Path(a.data_root).resolve()
    config, out, pylib = Path(a.config).resolve(), Path(a.out).resolve(), Path(a.pylib).resolve()
    script = (code_root / a.script).resolve()
    out_root = (WORK / "out").resolve()
    if out_root not in out.parents:
        die(f"--out 은 {tilde(out_root)} 아래여야 함: {out}")
    for p in (vdir, code_root, inputs_root, data_root):
        if out == p or p in out.parents:
            die(f"--out 이 읽기 전용 폴더 안: {p}")
    for p, what in ((vdir, "판 폴더"), (code_root / "lst", "코드 사본"), (inputs_root, "결과 뿌리"),
                    (data_root, "자료 뿌리"), (pylib, "패키지 폴더")):
        if not p.is_dir():
            die(f"{what} 없음: {p}")
    for p in (config, script):
        if not p.is_file():
            die(f"파일 없음: {p}")
    if not 0 < a.gpu_fraction <= 0.4:
        die("--gpu-fraction 은 0 초과 0.4 이하")
    if not 0 < a.tol <= 1e-6:
        die("--tol 은 0 초과 1e-6 이하")
    if not 0 < a.tol_dl <= 1e-4:
        die("--tol-dl 은 0 초과 1e-4 이하")
    out.mkdir(parents=True, exist_ok=True)

    # ---- import 경로: 코드 사본(단계 스크립트가 맨 앞에 넣음) → 패키지 폴더 → 시스템
    heavy = [m for m in ("numpy", "torch", "pandas", "sklearn") if m in sys.modules]
    if heavy:
        die(f"스레드 설정 전에 이미 불러온 모듈: {heavy}")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(pylib))
    os.environ.setdefault("KERAS_BACKEND", "torch")
    sys.path.insert(0, str(code_root))
    try:
        from lst import paths as lpaths

        if hasattr(lpaths, "unset_path_env"):
            lpaths.unset_path_env()
    except ImportError:
        pass
    spec_mod = importlib.util.spec_from_file_location("stage_script", script)
    mod = importlib.util.module_from_spec(spec_mod)
    sys.modules["stage_script"] = mod
    spec_mod.loader.exec_module(mod)                       # 스레드 환경변수(set_thread_env) → lst 불러오기(원래 순서)
    import lst

    if Path(lst.__file__).resolve().parent != (code_root / "lst").resolve():
        die(f"lst 를 코드 사본이 아닌 곳에서 불러옴: {lst.__file__}")

    import numpy as np
    import pandas as pd

    for m in ("numpy", "pandas", "pyarrow", "sklearn", "scipy"):
        __import__(m)
        if not str(Path(sys.modules[m].__file__).resolve()).startswith(str(pylib)):
            die(f"{m} 를 패키지 폴더 밖에서 불러옴: {sys.modules[m].__file__}")

    from lst import config as cf
    from lst import evaluate as ev
    from lst import inputs as ip
    from lst import runner as rn
    from lst import stage_cli as sc
    from lst import wiring as wr
    from lst.paths import resolve

    rep = {"run": a.run, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
           "paths": {k: tilde(v) for k, v in (("vdir", vdir), ("code_root", code_root), ("script", script),
                                              ("config", config), ("inputs_root", inputs_root),
                                              ("data_root", data_root), ("out", out))},
           "env": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__,
                   "thread_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                                                 "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")}}}

    # ---- 판 기록 대조(판 설정 md5·code_md5)
    spec_d = read_json(vdir / "spec.json")
    spec = rn.VariantSpec(**spec_d)
    done, run_meta, started = read_json(vdir / "done.json"), read_json(vdir / "run_meta.json"), read_json(vdir / "started.json")
    smd5, cmd5 = spec.md5(), cf.code_md5(code_root)
    specs = {"계산": smd5, "started": started.get("spec_md5"), "done": done.get("spec_md5"), "run_meta": run_meta.get("spec_md5")}
    codes = {"계산": cmd5, "started": started.get("code_md5"), "done": done.get("code_md5"), "run_meta": run_meta.get("code_md5")}
    if (code_root / "code_md5.txt").is_file():
        codes["_code/code_md5.txt"] = (code_root / "code_md5.txt").read_text(encoding="utf-8").strip()
    if len(set(specs.values())) != 1:
        die(f"판 설정 md5 가 다름 {specs}")
    if len(set(codes.values())) != 1:
        die(f"code_md5 가 다름 {codes}")
    if done.get("smoke") is not None or run_meta.get("smoke") is not None:
        die("연기 시험 판")
    if spec.name != a.run:
        die(f"판 이름 {spec.name} ≠ --run {a.run}")
    rep["record"] = {"spec_md5": smd5, "code_md5": cmd5, "kind": spec.kind, "algorithm": spec.algorithm, "W": spec.W,
                     "mode": spec.mode, "cv_band_weighted_done": done.get("cv_band_weighted"),
                     "cv_scores_md5": file_md5(vdir / "cv_scores.json"),
                     "model_md5": {f: file_md5(vdir / f"model_{f}") for f in FOLDS if (vdir / f"model_{f}").is_file()}}

    # ---- 설정·입력 md5
    schema = next(getattr(mod, n) for n in ("TRAIN_SCHEMA", "SCHEMA", "SCHEMA_EXTRA") if hasattr(mod, n))
    cfg = sc.load_cfg(config, schema)
    now_md5 = {**cf.inputs_md5(inputs_root, [cfg["samples"], cfg["incomplete_months"]]),
               **wr.input_md5s(cfg["context"], data_root, inputs_root)}
    saved = dict(run_meta.get("inputs_md5") or {})
    if a.score_only:       # 채점만: 예측에 쓰는 입력이 없음 — 계산한 것만 대조, run_meta 에만 있는 것(VAE 중간 산출 등)은 기록만
        diff = sorted(k for k in now_md5 if now_md5.get(k) != saved.get(k))
        not_checked = sorted(set(saved) - set(now_md5))
    else:
        diff = sorted(k for k in set(now_md5) | set(saved) if now_md5.get(k) != saved.get(k))
        not_checked = []
    if diff:
        die(f"입력 md5 가 run_meta 와 다름 {len(diff)}개: {diff[:5]}")
    rep["config"] = {"md5": file_md5(config), "n_jobs": cfg["n_jobs"], "seed": cfg["seed"],
                     "gpu_memory_fraction": cfg.get("gpu_memory_fraction"), "speed": cfg.get("speed"),
                     "inputs_md5_equal_run_meta": len(now_md5), "inputs_md5_not_checked_score_only": not_checked}
    log(f"{a.run}: 판 설정·code_md5·입력 md5 {len(now_md5)}개 대조 통과 ({spec.kind} {spec.algorithm} W{spec.W} {spec.mode})")

    # ---- 단계 4~6 평가 쌍 거르기(있으면 멈춤 — 이 작업 대상 판은 모두 전체 쌍)
    s4 = sys.modules.get("lst.stage4")
    samples_path = resolve(inputs_root, cfg["samples"])
    samples = ev.SampleTable.read(samples_path)
    if s4 is not None and "s4" in spec.extra:
        plan = s4.RowPlan.from_dict(s4.s4_of(spec).get("row_plan"))
        if s4.pair_filter_for(plan, inputs_root, samples) is not None:
            die("평가 쌍 거르기가 있는 판(①·4-c) — 대상 밖")

    # ---- 학습 묶음(같은 행 한 번 예측 여부 — 학습 때와 같게)
    grp_names = done.get("group") or [spec.name]
    grp = []
    for n in grp_names:
        p = vdir.parent / n / "spec.json"
        grp.append(rn.VariantSpec(**read_json(p)) if p.is_file() else None)
    if hasattr(rn, "row_dedupe_ok"):
        if any(g is None for g in grp):
            die(f"묶음 판 설정을 못 읽음 {grp_names}")
        dedupe = bool(rn.row_dedupe_ok(grp))
    else:
        dedupe = None                                   # 옛 코드(같은 행 묶기 없음)
    chain = bool(rn.is_chain_boost(spec)) if hasattr(rn, "is_chain_boost") else False
    sel = None
    if chain:
        nit = read_json(vdir / "n_iter.json")
        s_ = nit["summary"]
        if s_ != done.get("n_iter"):
            die("n_iter.json summary ≠ done.json n_iter")
        sel = {"cross_n": {f: int(s_["cross_n"][f]) for f in FOLDS}, "common_n": int(s_["common_n"])}
    rep["predict_path"] = {"group": grp_names, "dedupe_rows": dedupe, "chain_boost": chain, "n_iter": sel}
    is_dl = spec.kind == "dl"
    if a.check_only:
        log(f"{a.run}: 점검만 끝 — 예측 경로 {rep['predict_path']}")
        return 0

    # ---- 자원 점검(예측 중 h 마다)
    def check(tag=""):
        d, r = free_disk_gib(out), avail_ram_gib()
        if d < a.min_disk_gib:
            die(f"디스크 여유 {d:.2f} GiB < {a.min_disk_gib} {tag}", 5)
        if r < a.min_ram_gib:
            die(f"가용 RAM {r:.1f} GiB < {a.min_ram_gib} {tag}", 5)

    check("시작")
    rep["predict"] = {}
    if not a.score_only:
        torch = None
        dev = "cpu"
        if is_dl:
            import torch

            from lst import models_dl as md
            from lst import resources as rs

            if a.device == "cuda":
                if not torch.cuda.is_available():
                    die("CUDA 없음")
                frac = min(a.gpu_fraction, float(cfg.get("gpu_memory_fraction") or a.gpu_fraction))
                if hasattr(md, "set_gpu_fraction"):
                    md.set_gpu_fraction(frac)
                rs.limit_gpu_memory(frac)
                free, total = torch.cuda.mem_get_info()
                rep["gpu"] = {"name": torch.cuda.get_device_name(0), "free_gib": round(free / 2 ** 30, 2),
                              "total_gib": round(total / 2 ** 30, 2), "fraction": frac,
                              "torch": torch.__version__, "cuda": torch.version.cuda,
                              "cudnn": torch.backends.cudnn.version()}
                log(f"GPU 여유 {free / 2 ** 30:.1f}/{total / 2 ** 30:.1f} GiB, 이 프로세스 상한 {frac}")
                if free < a.min_free_gpu_gib * 2 ** 30:
                    die(f"GPU 여유 {free / 2 ** 30:.1f} GiB < {a.min_free_gpu_gib} — 다른 사람이 쓰는 중", 5)
                dev = "cuda"
            rep["env"].update({"torch": torch.__version__, "torch_cuda": torch.version.cuda})
        log("자료 묶음·입력 조립 준비(factories) …")
        t0 = time.time()
        if hasattr(mod, "before_variant") and is_dl and dev == "cuda":
            pass                                        # GPU 상한은 위에서(같은 값 또는 더 작게)
        rp = argparse.Namespace(root=data_root, out=out)
        fac = mod.factories(cfg, rp, inputs_root)
        rep["context_seconds"] = round(time.time() - t0, 1)

        for split in FOLDS:
            t0 = time.time()
            asm = fac.make_inputs(spec, split)
            idir = vdir / f"inputs_{split}"
            kind_in = type(asm).__name__
            info = {"inputs": kind_in}
            if hasattr(asm, "prep"):                          # 딥러닝 = 저장 전처리기
                asm.prep = ip.DLPreprocessor.load(idir / "dl_preprocessor.json")
                # 딥러닝 묶음(3-0-D 7판)은 묶음 첫 판의 전처리기를 같이 씀(runner._asm_for) → 판 이름만 다를 수 있음
                d_saved = {k: v for k, v in asm.prep.spec.to_dict().items() if k != "name"}
                d_now = {k: v for k, v in asm.spec.to_dict().items() if k != "name"}
                if d_saved != d_now:
                    die(f"{split}: 저장 전처리기의 판 설정이 지금 판 설정과 다름")
                info["prep_spec_name"] = asm.prep.spec.to_dict().get("name")
            elif kind_in == "NN60Inputs":
                st = read_json(idir / "nn60_inputs.json")
                asm.scaler = restore_scaler(ip, asm.num, asm.w.ctx.missing, asm.vs.order, st["scaler"], np)
                if list(asm.columns) != list(st["columns"]):
                    die(f"{split}: nn60_inputs.json 칼럼과 다름")
            elif kind_in == "TreeInputs":
                st = read_json(idir / "tree_inputs.json")
                if st["spec"] != asm.spec.to_dict() or bool(st["scale"]) != bool(asm.scale):
                    die(f"{split}: tree_inputs.json 판 설정·scale 이 지금과 다름")
                if asm.scale:
                    asm.scaler = restore_scaler(ip, asm.cols, ip._need(asm.ctx.missing, "결측 표시 목록"),
                                                asm.spec.order, st["scaler"], np)
                elif st.get("scaler") is not None:
                    die(f"{split}: scale 아닌데 저장 표준화 통계가 있음")
            else:
                die(f"모르는 입력 조립 객체 {kind_in}")
            saved_cols = read_json(vdir / f"columns_{split}.json")["columns"]
            if list(asm.columns) != list(saved_cols):
                die(f"{split}: 저장 칼럼(columns_{split}.json)과 지금 입력 칼럼이 다름")
            ap_ = read_json(vdir / f"applied_params_{split}.json")
            if is_dl:
                if spec.algorithm == "NN60":
                    model = s4._nn60_model_cls().load(vdir / f"model_{split}", device=dev)
                else:
                    model = md.DLClassifier.load(vdir / f"model_{split}", device=dev)
                n_params = int(sum(p.numel() for p in model.net.parameters()))
                bad = []
                if ap_.get("arch") != spec.algorithm:
                    bad.append(f"구조 {ap_.get('arch')}")
                if list(ap_.get("cat_sizes") or []) != list(asm.cat_sizes or []) or \
                        list(model.cat_sizes or []) != list(asm.cat_sizes or []):
                    bad.append(f"범주 크기 {model.cat_sizes}·{ap_.get('cat_sizes')}·{asm.cat_sizes}")
                if dict(ap_.get("dims") or {}) != dict(model.dims):
                    bad.append(f"입력 모양 {model.dims}·{ap_.get('dims')}")
                if "n_params" in ap_ and n_params != ap_["n_params"]:
                    bad.append(f"파라미터 수 {n_params} ≠ {ap_['n_params']}")
                if (ap_.get("hparams") or None) != (getattr(model, "hparams", None) or None):
                    bad.append(f"hparams {getattr(model, 'hparams', None)} ≠ {ap_.get('hparams')}")
                if bad:
                    die(f"{split} 모델 점검 실패: " + "; ".join(bad))
                det = md.set_determinism(int(cfg["seed"]))
                torch.set_num_threads(int(cfg["n_jobs"]))
                fi = model.fit_info or {}
                fit_det = dict(fi.get("determinism") or {})
                det_diff = {k: [fit_det.get(k), det.get(k)] for k in sorted(set(fit_det) | set(det))
                            if fit_det.get(k) != det.get(k)}
                info.update({"fit_torch": fit_det.get("torch") or fit_det.get("torch_version"),
                             "n_params": n_params, "fit_device": fi.get("device"), "fit_n_jobs": fi.get("n_jobs"),
                             "best_epoch": fi.get("best_epoch"), "epochs_run": fi.get("epochs_run"),
                             "best_es_loss": fi.get("best_es_loss"),
                             "es_loss_min_epoch": (int(np.argmin(fi["es_loss"])) + 1) if fi.get("es_loss") else None,
                             "restore_best": ap_.get("restore_best"), "determinism_diff_vs_fit": det_diff})
                if fi.get("es_loss") and info["es_loss_min_epoch"] != fi.get("best_epoch"):
                    log(f"[주의] {split}: best_epoch {fi.get('best_epoch')} ≠ 조기 종료 손실 최저 에폭 {info['es_loss_min_epoch']}")
                if det_diff:
                    log(f"[주의] {split}: 결정적 설정이 학습 때와 다름 {det_diff}")
            else:
                from lst import models_tree as mtr

                model = mtr.TreeModel.load(vdir / f"model_{split}")      # 라이브러리 판 대조 포함
                if list(model.columns_) != list(saved_cols):
                    die(f"{split}: 모델 칼럼이 저장 칼럼과 다름")
                if model.algo != wr.TREE_ALGO[spec.algorithm]:
                    die(f"{split}: 모델 알고리즘 {model.algo} ≠ {spec.algorithm}")
                info.update({"algo": model.algo, "n_jobs": model.n_jobs_, "seed": model.seed_,
                             "library_versions": model.versions_, "fit_info": model.fit_info_})
            t1 = time.time()
            nh = [0]

            def on_h(split=split, t1=t1, nh=nh):
                check(split)
                nh[0] += 1
                if nh[0] > 1 and (nh[0] - 1) % 10 == 0:
                    log(f"{split}: h {nh[0] - 1}개 끝, {time.time() - t1:.0f}초")

            log(f"{split}: 예측 시작({'딥러닝 ' + dev if is_dl else '트리 cpu'}, 같은 행 묶기 {dedupe}, 사슬 {chain})")
            files = {}
            if chain:
                ks = sorted({sel["cross_n"][split], sel["common_n"]})
                res = rn.eval_pairs_chain({spec.name: (model, "iters", ks)}, asm, samples, split, spec.W, check=on_h,
                                          seed=int(cfg["seed"]), dedupe_rows=bool(dedupe), copy_inputs=False)
                files[f"pred_{split}.parquet"] = res["iters"][spec.name][sel["cross_n"][split]]
                files[f"pred_thr_{split}.parquet"] = res["iters"][spec.name][sel["common_n"]]
            else:
                kw = {}
                if dedupe is not None and "dedupe_rows" in inspect.signature(rn.predict_pairs).parameters:
                    kw["dedupe_rows"] = dedupe
                files[f"pred_{split}.parquet"] = rn.predict_pairs(model, asm, samples, split, spec.W, check=on_h, **kw)
            t2 = time.time()
            n_meta = int(run_meta["timings"][split]["n_pairs"])
            n_exp = samples.expected_pairs(split) if hasattr(samples, "expected_pairs") else n_meta
            for fn, df in files.items():
                if not len(df) == n_meta == n_exp:
                    die(f"{split}: 예측 쌍 {len(df)} ≠ run_meta {n_meta} · 기대 {n_exp}")
                tmp = out / (fn + ".tmp")
                df.to_parquet(tmp, index=False)
                os.replace(tmp, out / fn)
            pv = files[f"pred_{split}.parquet"]["pred"].to_numpy(dtype=np.float64)
            info.update({"n_pairs": int(len(pv)), "pred_min": float(pv.min()), "pred_max": float(pv.max()),
                         "pred_mean": float(pv.mean()), "n_unique_pred": int(np.unique(pv).size),
                         "seconds_load": round(t1 - t0, 1), "seconds_predict_incl_inputs": round(t2 - t1, 1),
                         "files": {fn: file_md5(out / fn) for fn in files}})
            if is_dl and dev == "cuda":
                info["cuda_max_memory_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2 ** 30, 3)
                info["cuda_num_ooms"] = int(torch.cuda.memory_stats().get("num_ooms", 0))
            rep["predict"][split] = info
            log(f"{split}: 쌍 {len(pv):,} 예측 끝 {t2 - t1:.0f}초")
            del asm, model, files, pv
            import gc

            gc.collect()
            if is_dl and dev == "cuda":
                torch.cuda.empty_cache()
        del fac

    # ---- 다시 채점·대조
    for f in FOLDS:
        if not (out / f"pred_{f}.parquet").is_file():
            die(f"pred_{f}.parquet 없음")
    preds = rn.load_preds(out, FOLDS)
    thr_preds = rn.load_thr_preds(out) if chain else None
    if chain and thr_preds is None:
        die("사슬 판인데 pred_thr_ 파일 없음")
    kw = {"thr_preds": thr_preds} if thr_preds is not None else {}
    cv = ev.score_cv(preds, samples, **kw)
    new_text = json.dumps(cf.nan_to_null(cv), ensure_ascii=False, indent=1, allow_nan=False)
    (out / "check_cv_scores.json").write_text(new_text, encoding="utf-8")
    old_text = (vdir / "cv_scores.json").read_text(encoding="utf-8")
    old = json.loads(old_text)
    new = json.loads(new_text)
    st = {"max": 0.0, "max_int": 0.0, "n": 0, "over": []}
    cmp_json(old, new, "", a.tol, st)
    text_equal = new_text == old_text
    items = []
    for path in KEY_ITEMS:
        o, n_ = getp(old, path), getp(new, path)
        d = (abs(float(o) - float(n_)) if isinstance(o, (int, float)) and isinstance(n_, (int, float)) else None)
        items.append({"항목": ".".join(path), "cv_scores": o, "재채점": n_, "차이": d})
    max_float = st["max"]
    # '차이'(딥러닝만): 넘은 곳이 모두 '실수끼리 차이 ≤ tol-dl' 또는 '정수 개수 차이'(threshold tp·fp·ties 등 — 예측이 조금
    # 달라 생기는 개수 변화, 그대로 기록)일 때만. 키·길이·null·bool·문자 어긋남은 '실패'.
    kinds = {}
    for o in st["over"]:
        kinds[o["kind"]] = kinds.get(o["kind"], 0) + 1
    numeric_only = all(o["kind"] in ("수", "정수") for o in st["over"])
    # 딥러닝 허용 규칙: 점수 칸(0~1 사이 확률·PR-AUC 등)은 절대 차이 ≤ tol-dl, 배수 칸(경로에 'lift' — 검출 비율 대비 배수,
    # 값이 수~수십)은 상대 차이 |새−기록|/|기록| ≤ tol-dl.
    score_abs, lift_rel = 0.0, 0.0
    for o in st["over"]:
        if o["kind"] != "수":
            continue
        d = abs(float(o["new"]) - float(o["old"]))
        if "lift" in o["path"]:
            lift_rel = max(lift_rel, d / abs(float(o["old"])) if float(o["old"]) != 0 else float("inf"))
        else:
            score_abs = max(score_abs, d)
    if text_equal:
        status, rule = "통과", "텍스트 같음"
    elif not st["over"]:
        status, rule = "통과", f"모든 숫자 차이 ≤{a.tol:g}"
    elif is_dl and numeric_only and score_abs <= a.tol_dl and lift_rel <= a.tol_dl:
        status, rule = "통과(허용 차이)", f"딥러닝: 점수 칸 절대 차이 ≤{a.tol_dl:g}, 배수(lift) 칸 상대 차이 ≤{a.tol_dl:g}"
    else:
        status, rule = "실패", (f"딥러닝 허용 규칙 초과(점수 절대 {score_abs:.3g}, lift 상대 {lift_rel:.3g})" if is_dl
                                else f"차이 > {a.tol:g}")
    hm = {}
    try:
        thr = float(old["threshold"]["threshold"])
        hnew = ev.h_metrics_cv(preds, samples, thr).reset_index(drop=True)
        hold = rn.read_h_metrics(vdir / "h_metrics.csv")
        hold = hold[hold["split"].astype(str) != "test"].reset_index(drop=True)
        if list(hold.columns) != list(hnew.columns) or len(hold) != len(hnew):
            hm = {"problem": "칼럼·행 수 다름"}
        else:
            mx, nanm = 0.0, 0
            for c in hnew.columns:
                if c == "split":
                    continue
                x, y = hold[c].to_numpy(dtype=np.float64), hnew[c].to_numpy(dtype=np.float64)
                nx, ny = np.isnan(x), np.isnan(y)
                nanm += int((nx != ny).sum())
                both = ~(nx | ny)
                if both.any():
                    mx = max(mx, float(np.abs(x[both] - y[both]).max()))
            hm = {"rows": int(len(hnew)), "max_abs_diff": mx, "nan_mismatch": nanm}
    except Exception as e:  # noqa: BLE001 — 참고 대조(판정에는 안 씀)
        hm = {"problem": f"{type(e).__name__}: {e}"}
    fit_torch = {f: ((rep.get("predict", {}).get(f) or {}).get("fit_torch")) for f in FOLDS}
    rep["verify"] = {"status": status, "rule": rule, "max_score_abs_diff": score_abs, "max_lift_rel_diff": lift_rel,
                     "text_equal": text_equal, "over_kinds": kinds,
                     "torch_now": rep["env"].get("torch"), "torch_fit": fit_torch, "max_abs_diff_float": max_float,
                     "max_abs_diff_int": st["max_int"], "n_numbers": st["n"], "n_over_tol": len(st["over"]),
                     "over_tol_head": st["over"][:30], "tol": a.tol, "tol_dl": a.tol_dl, "items": items,
                     "h_metrics_cv": hm}
    rep["seconds_total"] = round(time.time() - t_all, 1)
    rep["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    write_json(out / "verify.json", rep)
    (out / "STATUS.txt").write_text(f"{status} max_float={max_float:.6g} score_abs={score_abs:.3g} "
                                    f"lift_rel={lift_rel:.3g} max_int={st['max_int']:.0f} "
                                    f"over={len(st['over'])}" + chr(10), encoding="utf-8")
    names = sorted(p.name for p in out.glob("pred_*.parquet")) + ["check_cv_scores.json", "verify.json", "STATUS.txt"]
    (out / "MD5SUMS.txt").write_text("".join(f"{file_md5(out / n)}  {n}\n" for n in names), encoding="utf-8")
    log(f"{a.run}: 대조 {status} — 텍스트 같음 {text_equal}, 실수 최대 차이 {max_float:.3g}, 정수 최대 차이 "
        f"{st['max_int']:.0f}, 넘은 곳 {len(st['over'])}, h 표 {hm}")
    for it in items[:6]:
        log(f"   {it['항목']}: 기록 {it['cv_scores']} / 다시 {it['재채점']}")
    if status == "실패":
        log(f"   넘은 곳(앞 10): {st['over'][:10]}")
        return 3
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Stop as e:
        log(f"[멈춤] {e}")
        sys.exit(e.code)
    except Exception:  # noqa: BLE001
        print(tilde(traceback.format_exc()), flush=True)
        sys.exit(1)

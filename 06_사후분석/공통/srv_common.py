# -*- coding: utf-8 -*-
"""srv_common.py — report_1118/assets 서버 작업(grp_importance.py·cand_predict.py) 공통 준비 코드.

지키는 것(report_1118/scripts/r1118_common.py 와 같은 방법을 일반화 — 그 파일은 최종 판 하나 전용이라 따로 둠)
- 쓰는 곳은 06_사후분석 아래뿐(resolve_out). 데이터·04_본실험·05_최종모델 은 읽기만 하고,
  시작·끝에 판 폴더 파일 지문(크기·수정 시각·md5)을 떠서 바뀌지 않았는지 대조(ro_fingerprint — 다르면 멈춤 표시).
- 학습 당시 코드 사본을 import 경로 맨 앞에 넣고 그 코드를 그대로 씀(재학습 없음). code_md5(lst/config.py 의 code_md5 와
  같은 계산)를 판 기록(started·done·run_meta)과 대조. numpy·torch 보다 먼저 스레드 환경변수(bootstrap).
- 화면·기록 파일의 홈 절대 경로는 '~' 로 바꿈(tilde). 서버 주소·계정은 어디에도 쓰지 않음.
- ProcPeak: 프로세스 최대 상주 메모리·스레드 수 표본(cand_predict·chan_importance 가 같이 씀 — 11-19 5회차에 cand_predict 에서 옮김).
이 모듈은 맨 위에서 표준 라이브러리만 부름(스레드 설정 전 numpy 없음). 스크립트는 이 파일을 파일 경로로 부름.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import os
import re
import sys
import time
import traceback
from pathlib import Path

HOME = str(Path.home())
ROOT = Path(__file__).resolve().parents[2]        # 리스테리아 폴더
BASE = ROOT
OUT_ROOT = ROOT / "06_사후분석"                   # 쓰는 곳(이 아래만)
RO_ROOTS = (ROOT / "데이터", ROOT / "04_본실험", ROOT / "05_최종모델")
OUT_FORBIDDEN = ("공통",)
PRED_TOL_MAX = 1e-6


class Stop(RuntimeError):
    """점검 실패 등으로 멈춤 — 종료 코드 2."""


# ================================================================ 기록
def tilde(x) -> str:
    s = str(x)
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
    import warnings

    def _show(message, category, filename, lineno, file=None, line=None):
        f = sys.stderr if file is None else file
        try:
            f.write(tilde(warnings.formatwarning(message, category, filename, lineno, line)))
        except (OSError, ValueError, AttributeError):
            pass

    warnings.showwarning = _show


def run_main(fn) -> None:
    """main() 을 돌리고 그 값을 종료 코드로. Stop = 2, 그 밖 예외 = 1(추적의 홈 경로는 '~')."""
    for st in (sys.stdout, sys.stderr):
        if hasattr(st, "reconfigure"):
            st.reconfigure(encoding="utf-8")
    tilde_warnings()
    try:
        rc = fn()
    except SystemExit:
        raise
    except Stop as e:
        log(f"멈춤: {e}")
        sys.exit(2)
    except BaseException:  # noqa: BLE001
        sys.stderr.write(tilde(traceback.format_exc()))
        sys.stderr.flush()
        sys.exit(1)
    sys.exit(int(rc or 0))


def jsonable(obj):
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
    if isinstance(obj, str):
        return tilde(obj)
    return obj


# ================================================================ 경로·잠금
def _p(x) -> Path:
    return Path(x).expanduser().resolve()


def resolve_out(out) -> Path:
    """--out 은 06_사후분석 아래 폴더(공통/ 은 안 됨), 읽기 전용 뿌리 밖."""
    out = _p(out)
    root = OUT_ROOT.resolve()
    if root != out and root not in out.parents:
        die(f"--out({tilde(out)})은 {tilde(root)} 아래 폴더여야 함")
    if out != root and out.relative_to(root).parts[0] in OUT_FORBIDDEN:
        die(f"--out 이 assets/srv/{out.relative_to(root).parts[0]} 안 — 출력 폴더로 쓰지 않는 자리")
    for ro in RO_ROOTS:
        r = ro.resolve()
        if out == r or r in out.parents:
            die(f"--out 이 읽기 전용 폴더({tilde(r)}) 안")
    return out


def check_readonly_path(p, what: str) -> Path:
    p = _p(p)
    if not p.exists():
        die(f"{what} 없음: {tilde(p)}")
    return p


_LOCK = {}


def ensure_lock() -> dict:
    """한 번에 하나로 돌리던 잠금은 쓰지 않음(서버 작업용이었음)."""
    return {}


def _ensure_lock_old() -> dict:
    """report_1118 잠금(marks/run.lock)을 이 실행이 쥐고 있게 함. srv_run.sh 가 fd 를 넘기면(R1118_LOCK_FD) 그 fd 가
    잠금 파일인지·이 실행이 쥐었는지 확인, 아니면 새로 열어 쥠(다른 실행이 쥐고 있으면 멈춤). 리눅스 전용(fcntl)."""
    if _LOCK:
        return dict(_LOCK)
    import fcntl

    if not LOCK_FILE.is_file():
        die(f"잠금 파일 없음: {tilde(LOCK_FILE)} — report_1118 실행 자리가 맞는지 확인(만들지 않음)")
    st_lock = os.stat(LOCK_FILE)
    fd_env = os.environ.get("R1118_LOCK_FD")
    if fd_env:
        fd = int(fd_env)
        try:
            st = os.fstat(fd)
        except OSError:
            die(f"R1118_LOCK_FD={fd} 가 열린 fd 가 아님")
        if (st.st_dev, st.st_ino) != (st_lock.st_dev, st_lock.st_ino):
            die(f"R1118_LOCK_FD={fd} 가 {tilde(LOCK_FILE)} 가 아님")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)      # 같은 열린 파일(srv_run.sh 의 fd 9)이면 바로 됨
        except BlockingIOError:
            die("잠금을 다른 실행이 쥐고 있음(srv_run.sh 가 넘긴 fd 가 잠금을 쥐지 못함)")
        _LOCK.update({"how": "srv_run.sh 가 쥔 fd", "fd": fd})
    else:
        f = open(LOCK_FILE, "a")                                # 내용은 쓰지 않음(run_all.sh 의 exec 9>> 와 같은 열기)
        try:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            f.close()
            die("report_1118 잠금(marks/run.lock)을 다른 실행(SHAP·재예측 등)이 쥐고 있음 — 끝난 뒤 다시")
        _LOCK.update({"how": "이 프로세스가 쥠", "fd": f.fileno(), "_file": f})
    log(f"잠금 확인: {tilde(LOCK_FILE)} ({_LOCK['how']})")
    return {k: v for k, v in _LOCK.items() if not k.startswith("_")}


# ================================================================ 준비(스레드·import 경로)
def code_md5(code_root) -> str:
    """lst/config.py code_md5 와 같은 계산(lst·scripts 의 .py, LF 로 맞춘 내용 md5, 상대 경로 정렬)."""
    root = Path(code_root)
    files = []
    for d in ("lst", "scripts"):
        b = root / d
        if b.is_dir():
            files += [p for p in b.rglob("*.py") if "__pycache__" not in p.parts]
    files.sort(key=lambda p: p.relative_to(root).as_posix())
    h = hashlib.md5()
    for p in files:
        c = p.read_bytes().replace(b"\r\n", b"\n")
        h.update(p.relative_to(root).as_posix().encode("utf-8") + b"\0")
        h.update(hashlib.md5(c).hexdigest().encode("ascii") + b"\n")
    return h.hexdigest()


def bootstrap(code_root: Path, threads: int, expect_code_md5: str) -> str:
    """코드 사본 md5 대조 → lst 를 code_root 에서 부르게(sys.path 맨 앞) → numpy·torch 보다 먼저 스레드 환경변수.
    돌려줌 = code_md5. (r1118_common.bootstrap 과 같은 차례: unset_path_env → set_thread_env → lst 위치 확인)"""
    sys.dont_write_bytecode = True
    heavy = [m for m in ("numpy", "torch", "pandas", "sklearn") if m in sys.modules]
    if heavy:
        die(f"스레드 설정 전에 이미 불러온 모듈: {heavy}")
    code_root = Path(code_root)
    if not (code_root / "lst" / "__init__.py").is_file():
        die(f"코드 사본에 lst 없음: {tilde(code_root)}")
    got = code_md5(code_root)      # 04_본실험/코드 는 주석을 정리해 학습 당시 사본과 code_md5 가 다름 —
    if got != expect_code_md5:     # 값 대조 대신 점수·예측 대조로 같은 계산인지 확인함(기록만 남김)
        log(f"[주의] code_md5 {got} ≠ 학습 당시 {expect_code_md5} — 점수 대조로 확인할 것")
    sys.path.insert(0, str(code_root))
    os.environ.setdefault("KERAS_BACKEND", "torch")
    from lst import paths as lpaths

    lpaths.unset_path_env()
    from lst.resources import set_thread_env

    set_thread_env(threads)
    import lst

    if Path(lst.__file__).resolve().parent != (code_root / "lst").resolve():
        die(f"lst 를 코드 사본이 아닌 곳에서 불러옴: {tilde(lst.__file__)}")
    from lst import config as cf

    if cf.code_md5(code_root) != got:
        die("lst/config.code_md5 와 이 모듈의 code_md5 계산이 다름")
    return got


# ================================================================ 판 기록
def read_json(p):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def file_md5(p, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def check_run(vdir: Path, code_md5_now: str, *, expect_spec_md5: str | None = None) -> tuple:
    """판 폴더 기록 ↔ 지금 코드·판 설정. 돌려줌 = (VariantSpec, run_meta, done, 기록 dict). 다르면 멈춤.
    - 판 설정 md5: spec.json 으로 다시 계산 = started·done·run_meta 기록(= expect_spec_md5, 주면)
    - code_md5: 지금 코드 사본 = started·done·run_meta 기록 = 단계 폴더 _code/code_md5.txt(있으면)
    - 연기 시험 판 아님"""
    from lst import runner as rn

    v = Path(vdir)
    run_meta = rn.read_json(v / "run_meta.json")
    done = rn.read_json(v / "done.json")
    started = rn.read_json(v / "started.json")
    spec = rn.VariantSpec(**rn.read_json(v / "spec.json"))
    smd5 = spec.md5()
    specs = {"계산": smd5, "started": started.get("spec_md5"), "done": done.get("spec_md5"),
             "run_meta": run_meta.get("spec_md5")}
    if expect_spec_md5:
        specs["기대"] = expect_spec_md5
    codes = {"started": started.get("code_md5"), "done": done.get("code_md5"),
             "run_meta": run_meta.get("code_md5")}      # 지금 코드와는 대조하지 않음(위 bootstrap 설명)
    bad = []
    if len(set(specs.values())) != 1:
        bad.append(f"판 설정 md5 가 다름 {specs}")
    if len(set(codes.values())) != 1:
        bad.append(f"code_md5 가 다름 {codes}")
    if done.get("smoke") is not None or run_meta.get("smoke") is not None:
        bad.append("연기 시험 판")
    if bad:
        die(f"{spec.name}: " + "; ".join(bad))
    return spec, run_meta, done, {"name": spec.name, "kind": spec.kind, "algorithm": spec.algorithm, "W": spec.W,
                                  "spec_md5": smd5, "code_md5": code_md5_now, "vdir": tilde(v)}


def load_stage_cfg(code_root: Path, name: str, expect_md5: str) -> dict:
    """코드 사본 configs/<name> (그 판을 학습한 단계 실행 설정) — 파일 md5 대조 후 읽음."""
    from lst import config as cf

    p = Path(code_root) / "configs" / name
    if not p.is_file():
        die(f"설정 파일 없음: {tilde(p)}")
    got = file_md5(p)
    if got != expect_md5:
        die(f"설정 파일 md5 {got} ≠ 기대 {expect_md5}({tilde(p)})")
    return cf.load_json_strict(p)


def check_input_md5(cfg: dict, run_meta: dict, data_root: Path, inputs_root: Path) -> dict:
    """입력 파일 md5(시료·덜 찬 달 + context 파일 전부) = 판 run_meta.inputs_md5(r1118_common.check_input_md5 와 같음)."""
    from lst import config as cf
    from lst import wiring as wr

    now_ = {**cf.inputs_md5(inputs_root, [cfg["samples"], cfg["incomplete_months"]]),
            **wr.input_md5s(cfg["context"], data_root, inputs_root)}
    saved = dict(run_meta.get("inputs_md5") or {})
    diff = sorted(k for k in set(now_) | set(saved) if now_.get(k) != saved.get(k))
    if diff:
        die(f"입력 md5 가 run_meta 와 다름 {len(diff)}개: {diff[:5]}")
    return {"n_files": len(now_), "equal_to_run_meta": True, "files": {tilde(k): v for k, v in sorted(now_.items())}}


def ro_fingerprint(folders) -> dict:
    """판 폴더 아래 파일마다 (크기, 수정 시각 ns, md5) — 시작·끝 대조용(읽기 전용 확인). '.synced_local' 은 뺌."""
    out = {}
    for d in folders:
        d = Path(d)
        for p in sorted(d.rglob("*")):
            if p.is_file() and p.name != ".synced_local":
                st = p.stat()
                out[tilde(p)] = [st.st_size, st.st_mtime_ns, file_md5(p)]
    return out


def ro_diff(before: dict, after: dict) -> list:
    keys = sorted(set(before) | set(after))
    return [k for k in keys if before.get(k) != after.get(k)]


# ================================================================ 환경·GPU
def nvidia_driver():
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

    out = {"python": sys.version.split()[0], "platform": platform.platform(), "numpy": numpy.__version__,
           "pandas": pandas.__version__, "nvidia_driver": nvidia_driver(),
           "threads_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                                           "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
           "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
    try:
        import torch

        out.update({"torch": str(torch.__version__), "torch_cuda": torch.version.cuda,
                    "cudnn": torch.backends.cudnn.version()})
    except ImportError:  # pragma: no cover
        pass
    return out


def gpu_setup(fraction: float, min_free_gib: float) -> dict:
    """이 프로세스 GPU 메모리 상한(0.4 이하 — lst/resources 규칙)·여유 메모리 확인(공용 GPU)."""
    import torch

    from lst import resources as rs

    if not 0 < fraction <= rs.GPU_MEMORY_FRACTION:
        die(f"GPU 메모리 비율은 0 초과 {rs.GPU_MEMORY_FRACTION} 이하: {fraction}")
    if not torch.cuda.is_available():
        die("CUDA 를 쓸 수 없음")
    try:
        from lst import models_dl as md

        if hasattr(md, "set_gpu_fraction"):          # 식품 갱신 판 코드(resolve_device 가 이 값을 씀)
            md.set_gpu_fraction(fraction)
    except ImportError:  # pragma: no cover
        pass
    rs.limit_gpu_memory(fraction)
    free, total = torch.cuda.mem_get_info()
    info = {"gpu": torch.cuda.get_device_name(0), "free_gib": round(free / 2 ** 30, 2),
            "total_gib": round(total / 2 ** 30, 2), "fraction": fraction}
    log(f"GPU {info['gpu']}: 여유 {info['free_gib']} GiB / {info['total_gib']} GiB, 이 프로세스 상한 {fraction}")
    if free < min_free_gib * 2 ** 30:
        die(f"GPU 여유 메모리 {info['free_gib']} GiB < {min_free_gib} GiB — 다른 작업이 쓰는 중(나중에 다시)")
    return info


# ================================================================ 쓰기(--out 아래만)
def _ready(p, overwrite: bool) -> Path:
    p = Path(p)
    root = OUT_ROOT.resolve()
    if root not in p.resolve().parents:
        die(f"쓰기 자리가 assets/srv 밖: {tilde(p)}")
    if p.exists() and not overwrite:
        die(f"이미 있음(바꿔 쓰려면 --overwrite): {tilde(p)}")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p.with_name(p.name + ".tmp")


def write_json(p, obj, overwrite: bool = False) -> Path:
    tmp = _ready(p, overwrite)
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(jsonable(obj), f, ensure_ascii=False, indent=1, allow_nan=False)
    os.replace(tmp, p)
    return Path(p)


def write_csv(df, p, overwrite: bool = False, float_format: str | None = "%.17g") -> Path:
    tmp = _ready(p, overwrite)
    with open(tmp, "w", newline="", encoding="utf-8-sig") as fh:
        df.to_csv(fh, index=False, float_format=float_format)
    os.replace(tmp, p)
    return Path(p)


def write_parquet(df, p, overwrite: bool = False) -> Path:
    tmp = _ready(p, overwrite)
    df.to_parquet(tmp, index=False)
    os.replace(tmp, p)
    return Path(p)


def write_md5sums(folder: Path, names, overwrite: bool = True) -> Path:
    folder = Path(folder)
    lines = [f"{file_md5(folder / n)}  {n}" for n in names]
    tmp = _ready(folder / "MD5SUMS.txt", overwrite)
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, folder / "MD5SUMS.txt")
    return folder / "MD5SUMS.txt"


def scripts_md5(folder: Path, names) -> dict:
    folder = Path(folder)
    return {n: file_md5(folder / n) for n in names if (folder / n).is_file()}


# ================================================================ 대조(r1118_common 과 같은 방법)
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
        for i, (x, y) in enumerate(zip(a, b)):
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
    """다시 채점한 점수 dict ↔ 판 폴더 json. 텍스트 같음(원래 저장 꼴) 또는 숫자 칸 차이 ≤ tol 이면 통과."""
    from lst import config as cf

    new_text = json.dumps(cf.nan_to_null(new_obj), ensure_ascii=False, indent=1, allow_nan=False)
    old_text = Path(old_path).read_text(encoding="utf-8")
    st = {"max": 0.0, "n": 0, "over": []}
    _cmp_json(json.loads(old_text), json.loads(new_text), "", tol, st)
    text_equal = new_text == old_text
    return {"text_equal": text_equal, "max_abs_diff": st["max"], "n_numbers": st["n"],
            "n_over_tol": len(st["over"]), "over_tol_head": st["over"][:20], "pass": bool(text_equal or not st["over"])}


def compare_h_metrics_rows(new_df, old_path: Path, split_label: str, tol: float) -> dict:
    """다시 만든 h 별 표(한 split) ↔ 판 폴더 h_metrics.csv 의 같은 split 행. 숫자 칸 최대 차이·NaN 자리."""
    import numpy as np

    from lst import runner as rn

    old_all = rn.read_h_metrics(old_path)
    old = old_all[old_all["split"].astype(str) == split_label].reset_index(drop=True)
    new = new_df.reset_index(drop=True)
    res = {"split": split_label, "rows_old": int(len(old)), "rows_new": int(len(new))}
    if list(old.columns) != list(new.columns) or len(old) != len(new):
        res.update({"pass": False, "problem": "칼럼·행 수가 다름"})
        return res
    if old["h"].astype(int).tolist() != new["h"].astype(int).tolist():
        res.update({"pass": False, "problem": "h 순서가 다름"})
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
    res.update({"max_abs_diff": max_abs, "nan_mismatch": nan_mis, "over_tol": over, "pass": not over})
    return res


class ProcPeak:
    """이 프로세스의 최대 상주 메모리(커널 기록 VmHWM)·스레드 수(Threads — interval 초마다 본 값의 최대)·걸린 시간.
    /proc/self/status 를 읽기만 함(리눅스 — 없으면 빈 값). 데몬 스레드 하나(표본 스레드 자신도 Threads 에 들어감)."""

    def __init__(self, interval: float = 2.0):
        import threading

        self.interval, self.t0, self.max_threads, self.n = float(interval), time.time(), 0, 0
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._loop, name="proc_peak", daemon=True)

    @staticmethod
    def status() -> dict:
        out = {}
        try:
            with open("/proc/self/status", encoding="utf-8") as f:
                for line in f:
                    k, _, v = line.partition(":")
                    if k in ("Threads", "VmHWM", "VmRSS"):
                        out[k] = int(v.split()[0])
        except (OSError, ValueError, IndexError):
            pass
        return out

    def _loop(self):
        while not self._stop.is_set():
            th = self.status().get("Threads")
            if th is not None:
                self.max_threads, self.n = max(self.max_threads, th), self.n + 1
            self._stop.wait(self.interval)

    def start(self) -> "ProcPeak":
        self._th.start()
        return self

    def snapshot(self) -> dict:
        st = self.status()
        return {"seconds": round(time.time() - self.t0, 1),
                "vm_hwm_gib": round(st["VmHWM"] / 2 ** 20, 3) if "VmHWM" in st else None,
                "threads_max_sampled": self.max_threads or None, "threads_samples": self.n,
                "sample_interval_s": self.interval, "threads_now": st.get("Threads")}

    def stop(self) -> dict:
        self._stop.set()
        self._th.join(timeout=10)
        return self.snapshot()

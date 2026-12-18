# -*- coding: utf-8 -*-
"""sec6_calc.py — 제6절(모델 검증 및 성능평가) 표·그림을 예측 파일에서 계산(로컬, 학습·추론 없음).

[A](아플라톡신 개별 보고서 v20) 제6절의 표·그림 종류를 리스테리아 예측으로 만든다(부트스트랩 90% 범위는 넣지 않음):
  t6_eval_data.csv          평가 데이터 구성: 평가 기간 시료(lst/folds refit test 기간) = 채점 쌍 없는 시료 + 채점 쌍 있는 시료
                            (model·eda 묶음의 '평가 시료'), 채점 쌍 있는 시료 = 덜 찬 달로 뺀 시료 + 채점 시료 → 쌍·검출
                                                                                          ← [A] 6절 1.(1)
  t6_metric_defs.csv        평가지표 정의([A] 표 문구 + 바꾼 곳은 MAP [확인 필요] 15)       ← [A] 6절 1.(2) 표
  t6_final_by_route.csv     최종 모델 test 성능(전체·국내·해외)                           ← [A] 6절 2.(1) 표
  f6_pr_reduction.png       정밀도-재현율 곡선과 재현율별 검사축소율(+ 곡선 점 CSV 2개)    ← [A] 6절 2.(2) 그림
                            (재현율 0.02 미만에서 튀는 정밀도는 축 밖으로 자름 — 자르지 않은 판 f6_pr_reduction_full.png)
  t6_confusion_by_route.csv 혼동행렬(전체·국내·해외)                                      ← [A] 6절 2.(3) 표
  t6_recall090.csv          검증 재현율 목표 0.90 으로 올렸을 때(판정 기준 0.80 과 나란히)  ← [A] 6절 2.(3) 본문
  t6_calibration.csv        예측 확률 구간별 실제 검출률(경계 = model 묶음 M24 와 같음)    ← [A] 5절 (6) 표
  t6_candidates.csv         후보 모델 test 성능 — 역할 final·candidate 판만(단계 판은 t6_runs_val_test.csv), '이 판 − 최종'
                            차이 칸([A] '단독 모델과 최종 모델의 차이' 표와 같은 부호), '자료'(예측 파일에서 다시 셈 / 판 기록),
                            '판정 기준값 출처'(cv_scores.json threshold_source), '주석'(판정 기준값 0·Recall 0.85 지점 전부 검사 등)
                                                                                          ← [A] 6절 3.(1) 표
  t6_by_h.csv · f6_by_h.png (· f6_by_h_candidates.png)  선행일수별 성능(후보 그림의 검사축소율(Recall 0.85) 칸에서는
                            Recall 0.85 지점에서 전부 검사가 되는 판을 뺌 — run_info.json figure_notes)  ← [A] 6절 3.(2) 그림
  t6_candidates_11.csv · f6_by_h_candidates_11.png  같은 표·그림에서 결합 구조 2개(설정 "combined": true 판)를 뺀 판 —
                            결정(2차 후보 표 13구조/11구조) 전이라 두 판 다 만듦(설정에 combined 판이 있을 때만)
  t6_monthly_d.csv · f6_monthly.png  평가 기간 월별 성능(시료 기준일(d) 달 — [A] 제조월 자리, '시료당 쌍 수' 칸, '주석' =
                            국내만·h 일부·시료마다 h 일부(시료당 쌍 < 60)·그 달 일부 날짜만인 달 — 그림에서는 그 달 눈금에 '*',
                            시료당 쌍 < 60 인 달은 빈 점)                                    ← [A] 6절 4.(1) 표·그림
  t6_monthly_T.csv          같은 표를 예측기준일(T) 달로(참고)
  t6_cv_folds.csv           시간순 교차검증 fold 1~3 — t6_runs_val_test 와 같은 판(모델 선정·판정 기준값을 정할 때 쓴 검증 자료 — 따로 떼어 둔 자료 아님)
                                                                                          ← [A] 6절 4.(2) 자리
  t6_runs_val_test.csv      단계 판마다 val·test 지표(5절 단계별 표용) — 역할 final·stage 판과 stage_label 이 있는 판(2차 1위
                            3-0-LSTM)만(나머지 후보 줄은 t6_candidates.csv 에만 — 그래서 Q1 13구조/11구조와 무관). val 줄: 순위 지표(PR-AUC 구간 가중·60일 통·AUC·
                            검사축소율(Recall 0.85)) = fold 1~3 값의 평균(판 기록 cv_band_weighted·cv_pooled 와 같은 방법),
                            판정 지표(Recall·Precision·TP… ) = fold 1~3 쌍 합침(판정 기준값을 정한 쌍) — '…집계' 칸에 적음
  t6_runs_val_test_nobase.csv · t6_cv_folds_nobase.csv  같은 표에서 '과거 검출률만'(설정 "baseline": true 판) 줄을 뺀 판 —
                            결정(그 표를 보고서에 넣을지) 전이라 두 판 다 만듦(설정에 baseline 판이 있을 때만)
  checks.json               다시 계산한 점수 ↔ 판 기록(cv_scores.json·test_scores.json·te7a_selected.json·
                            test_recorded_csv(기준 줄 test — 3-0b-best/stage_table_report.csv 의 그 판 줄)) 대조
                            (val 구간 가중·val 60일 통 fold 평균·판정 기준값·test 점수·혼동행렬·쌍 수)
  run_info.json             입력 파일(시료·덜 찬 달·판마다 읽은 예측·점수 파일) md5·크기·인자·환경(python·numpy·pandas·
                            scikit-learn·matplotlib·pyarrow)·시간·코드 사본 code_md5(설정 code_md5_expected 와 대조)와
                            lst/metrics.py·hassign.py·folds.py md5(LF — 기대값과 대조)·그림 주석(figure_notes)
지표 정의·구현 세부 = sec6_lib.py 머리말.

쓰는 법(로컬 py -3):
  python -P -E sec6_calc.py --config runs_final.json --out 결과 [--overwrite]
  계산 전에 설정이 가리키는 파일·폴더를 모두 확인 — 없는 것이 하나라도 있으면 목록을 보이고 멈춤(Sec6Error).
runs.json:
  {"code_root": "<코드 폴더(lst/metrics.py·hassign.py·folds.py)>",
   "samples": "<s0/0-1/apply/samples.parquet 사본>", "incomplete": "<12_incomplete_months.json 사본>", "final": "<최종 판 name>",
   "cal_edges": [0, 0.0005, …](선택),
   "runs": [{"name": "…", "label": "보고 이름(후보 표·선행일수 표·그림)", "stage_label": "단계 표 이름(선택 — t6_runs_val_test·
             t6_cv_folds 에서 label 대신 씀: 후보 표에서는 알고리즘 이름, 단계 표에서는 model 묶음 M19 단계 이름인 판)",
             "role": "final|candidate|stage", "format": "pred|pq|te7a|record",
             "val":  {"fold1": "…pred_fold1.parquet", …}  (pred) | "…_val_3fold.parquet" (pq) | "te7a_cv_pred….parquet",
             "test": "…pred_refit.parquet" (pred) | "…_test.parquet" (pq) | "te7a_test_pred….parquet",
             "cv_scores": "…/cv_scores.json"(선택 — 판정 기준값·val 점수 대조), "test_scores": "…/test_scores.json"(선택),
             "h_metrics": "…/h_metrics.csv"(record 만 — test 행),
             "te7a_selected": "…/te7a_selected.json"(선택 — 기준 줄 val 점수·판정 기준값 대조),
             "test_recorded_csv": {"path": "…/stage_table_report.csv", "key": "7-a-5y-ku010-kp010"}(선택 — test 점수
                                  기록 파일이 없는 판(기준 줄)의 test 구간 가중·60일 통·판정 기준값·TP·FN·FP·TN 대조. 칼럼 이름
                                  기본 = '단계·판'·'test 구간 가중'·'test 60일 통'·'threshold'·'TP'·'FN'·'FP'·'TN'),
             "threshold": 0.0018…(선택 — cv_scores 가 없을 때),
             "val_threshold_metrics": false(선택 — 판정 기준값을 공통 N 예측으로 정한 2차 사슬 부스팅 판: val 의 판정 기준값
                                      지표를 비움),
             "combined": true(선택 — 역할 candidate 만: 13구조 중 결합 구조 → *_11 표·그림에서 뺌),
             "baseline": true(선택 — 역할 stage 만: 학습 없는 비교 기준 '과거 검출률만' → *_nobase 표에서 뺌)}]}
  format: pred = lims_data_key·h·fold·pred(판 폴더·report_1118/predict 와 같은 꼴), pq = 산출물_20261116 예측 확률 표
  (y·scored 등 칸 포함 — 시료 표와 대조), te7a = 시료 단위 예측(p_hat — 기준 줄 '과거 검출률만', 쌍으로 펼침),
  record = 예측 파일 없이 판 기록만(역할 candidate·test 만 — 서버 후보 다시 예측을 하지 않은 판): test_scores.json report 의
  pr_auc_band_weighted·pr_auc_pooled·threshold_metrics(TP·FN·FP·TN·recall_band_weighted)와 h_metrics.csv test 행
  (h 별 쌍·검출·PR-AUC(pr_auc 칸 — 사다리꼴)·Recall·Precision·TN)으로 줄을 만들고, 예측값이 있어야 나오는 AUC·
  검사축소율(Recall 0.85)·Recall 0.85 지점 값은 비움. MCC·검사축소율·오탐률은 TP·FN·FP·TN 으로 셈. 쌍 수·검출 쌍 수·
  판정 기준값·h 별 합·구간 가중 다시 셈을 대조(checks.json — 다른 판과 같은 평가 쌍 모집단인지).
판정 기준값: cv_scores.json threshold.threshold(판 기록) → 없으면 te7a_selected.json cv_threshold_pooled_validation.threshold
(기준 줄 기록) → 없으면 'threshold' 칸 → 없으면 val 예측으로 프로젝트 규칙(Recall ≥ 0.8 중 Precision 최대)으로 계산.
val 예측과 기록이 둘 다 있으면 다시 계산해 같은지 대조(checks.json).
test 쌍: 덜 찬 달(12_incomplete_months.json — 해외 2026-06) 쌍은 모든 표에서 뺌(판 test 점수와 같은 모집단).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import importlib.util
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _st in (sys.stdout, sys.stderr):
    if hasattr(_st, "reconfigure"):
        _st.reconfigure(encoding="utf-8")


def _lib_path(name: str) -> Path:
    """같은 폴더 → 위로 올라가며 06_사후분석/공통 에서 찾음(공통 모듈은 한 벌만 둠)."""
    p = HERE / f"{name}.py"
    if p.is_file():
        return p
    for up in HERE.parents:
        q = up / "공통" / f"{name}.py"
        if q.is_file():
            return q
    raise FileNotFoundError(f"{name}.py 를 못 찾음(06_사후분석/공통 확인)")


def _load_lib():
    sp = importlib.util.spec_from_file_location("sec6_lib", _lib_path("sec6_lib"))
    mod = importlib.util.module_from_spec(sp)
    sys.modules["sec6_lib"] = mod
    sp.loader.exec_module(mod)
    return mod


L = _load_lib()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

NAVY, ORANGE, GRAY, LIGHT = "#1F3B63", "#D2691E", "#7F7F7F", "#C9CED6"
SAMPLE_COLS = ("lims_data_key", "y", "src_route", "d", "sgg", "sido", "p2", "p3", "nation_a3")
FORMATS = ("pred", "pq", "te7a", "record")
ROLES = ("final", "candidate", "stage")
# 코드 사본 파일 기대 md5(줄바꿈 LF 로 맞춘 뒤) — 지표(metrics)·동점 풀기(hassign)·분할(folds). 로컬 코드 사본 셋(food2c_20261113·
# s3_20261109·s3d_20261110)과 서버 1차 베이스라인 판 _code(code_md5 407b7490…)가 모두 같은 값(11-19 확인). 다르면 멈춤.
EXPECT_CODE_FILES_MD5_LF = {"lst/metrics.py": "33a7bc0dc1ad15dc49e5fa44e978825d",
                            "lst/hassign.py": "24d37c536f0c3c180645c7596b143ce9",
                            "lst/folds.py": "2e467fcea876d7cc517e726440fe4b90"}


def log(*a):
    print(f"[{_dt.datetime.now():%H:%M:%S}] " + " ".join(str(x) for x in a), flush=True)


def code_md5(code_root) -> str:
    """코드 사본 code_md5 — lst/config.code_md5·srv_common.code_md5 와 같은 계산(lst·scripts 의 .py, LF 로 맞춘 내용 md5,
    상대 경로 정렬). 판 기록(run_meta·started·done 의 code_md5)과 같은 값이면 그 판을 학습한 코드 사본."""
    import hashlib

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


def abs_paths(cfg: dict, base) -> dict:
    """설정의 상대 경로를 설정 파일 폴더 기준 절대 경로로(어느 폴더에서 불러도 같게)."""
    base = Path(base).resolve().parent

    def f(v):
        return v if not isinstance(v, str) or not v else str((base / v).resolve())

    cfg = dict(cfg)
    for k in ("code_root", "samples", "incomplete"):
        cfg[k] = f(cfg[k])
    runs = []
    for r in cfg["runs"]:
        r = dict(r)
        for k in ("val", "test", "cv_scores", "test_scores", "h_metrics", "te7a_selected"):
            v = r.get(k)
            if isinstance(v, dict):
                r[k] = {kk: f(vv) for kk, vv in v.items()}
            elif v:
                r[k] = f(v)
        if r.get("test_recorded_csv"):
            r["test_recorded_csv"] = {**r["test_recorded_csv"], "path": f(r["test_recorded_csv"]["path"])}
        runs.append(r)
    cfg["runs"] = runs
    return cfg


def config_paths(cfg: dict) -> list[tuple[str, str]]:
    """설정이 가리키는 파일·폴더 전부((무엇, 경로)) — 계산 전에 없는 것을 한꺼번에 알리려고."""
    out = [("code_root", cfg["code_root"]), ("samples", cfg["samples"]), ("incomplete", cfg["incomplete"])]
    for r in cfg["runs"]:
        for k in ("val", "test", "cv_scores", "test_scores", "h_metrics", "te7a_selected"):
            v = r.get(k)
            if isinstance(v, dict):
                out += [(f"{r.get('name')}.{k}.{f}", v[f]) for f in sorted(v)]
            elif v:
                out.append((f"{r.get('name')}.{k}", v))
        if r.get("test_recorded_csv"):
            out.append((f"{r.get('name')}.test_recorded_csv", r["test_recorded_csv"]["path"]))
    return out


def check_config(cfg: dict) -> None:
    """설정 점검(계산 전 — 몇 초): 판 이름·역할·format 칸, record 판의 필수 칸, 가리키는 파일이 모두 있는지.
    없는 파일이 하나라도 있으면 목록을 보이고 멈춤(예: 서버 후보 다시 예측을 하지 않았는데 그 예측 파일을 가리킴)."""
    bad = []
    for r in cfg["runs"]:
        nm = r.get("name")
        if not nm:
            bad.append("이름 없는 판")
            continue
        if r.get("role") not in ROLES:
            bad.append(f"{nm}: role {r.get('role')!r} 은 {ROLES} 중 하나")
        fmt = r.get("format", "pred")
        if fmt not in FORMATS:
            bad.append(f"{nm}: format {fmt!r} 은 {FORMATS} 중 하나")
        for k, role in (("combined", "candidate"), ("baseline", "stage")):
            if k in r and (not isinstance(r[k], bool) or (r[k] and r.get("role") != role)):
                bad.append(f"{nm}: {k} 는 true/false 이고 true 는 역할 {role} 만")
        if isinstance(r.get("val"), dict) and sorted(r["val"]) != sorted(L.CV_FOLDS):
            bad.append(f"{nm}: val 은 fold1~3 세 칸(지금 {sorted(r['val'])})")
        if fmt == "record":
            if r.get("role") != "candidate":
                bad.append(f"{nm}: record 는 역할 candidate 만")
            if r.get("val") or r.get("test"):
                bad.append(f"{nm}: record 판에는 val·test 예측 칸을 두지 않음(예측 파일이 있으면 format pred)")
            miss = [k for k in ("cv_scores", "test_scores", "h_metrics") if not r.get(k)]
            if miss:
                bad.append(f"{nm}: record 판에 필요한 칸 없음 {miss}")
    if bad:
        raise L.Sec6Error("설정 점검 실패:\n  " + "\n  ".join(bad))
    missing = [f"{k}: {p}" for k, p in config_paths(cfg) if not Path(p).exists()]
    if missing:
        raise L.Sec6Error(f"설정이 가리키는 파일·폴더 중 없는 것 {len(missing)}개 — 계산하지 않음(내려받기 "
                          "fetch_preds.sh get …·설정 파일을 확인할 것):\n  " + "\n  ".join(missing))


def env_versions() -> dict:
    """표·그림을 다시 만들 조건 — AUC(scikit-learn)·그림(matplotlib)·parquet 읽기(pyarrow) 판까지."""
    import matplotlib
    import pyarrow
    import sklearn

    return {"python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__,
            "pandas": pd.__version__, "scikit-learn": sklearn.__version__, "matplotlib": matplotlib.__version__,
            "pyarrow": pyarrow.__version__}


# ================================================================ 쓰기
class Out:
    def __init__(self, folder: Path, overwrite: bool):
        self.dir = Path(folder)
        self.overwrite = overwrite
        self.dir.mkdir(parents=True, exist_ok=True)
        self.written = []

    def path(self, name: str) -> Path:
        p = self.dir / name
        if p.exists() and not self.overwrite:
            raise L.Sec6Error(f"이미 있음(바꿔 쓰려면 --overwrite): {p}")
        return p

    def csv(self, df: pd.DataFrame, name: str):
        p = self.path(name)
        tmp = p.with_name(p.name + ".tmp")
        with open(tmp, "w", newline="", encoding="utf-8-sig") as fh:
            df.to_csv(fh, index=False, float_format="%.10g")
        os.replace(tmp, p)
        self.written.append(name)

    def json(self, obj, name: str):
        p = self.path(name)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps(_jsonable(obj), ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
        os.replace(tmp, p)
        self.written.append(name)

    def fig(self, fig, name: str):
        p = self.path(name)
        tmp = p.with_name(p.stem + ".tmp.png")
        fig.savefig(tmp, dpi=200, bbox_inches="tight", facecolor="white")
        os.replace(tmp, p)
        self.written.append(name)


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float):
        if math.isnan(o):
            return None
        if math.isinf(o):
            return "inf" if o > 0 else "-inf"
    if isinstance(o, Path):
        return str(o)
    return o


# ================================================================ 자료
def read_samples(path) -> pd.DataFrame:
    import pyarrow.parquet as pq

    t = pq.read_table(path, columns=list(SAMPLE_COLS)).to_pandas()
    t["lims_data_key"] = t["lims_data_key"].astype(str)
    t["d"] = pd.to_datetime(t["d"]).to_numpy().astype("datetime64[D]")
    if t["lims_data_key"].duplicated().any():
        raise L.Sec6Error("시료 표 lims_data_key 중복")
    if t["y"].isna().any() or not t["y"].isin([0, 1]).all():
        raise L.Sec6Error("시료 표 y 가 0/1 이 아님(test 정답이 가려진 표일 수 있음 — 정답이 든 사본을 줄 것)")
    return t


class Frame:
    """채점 쌍 기준표의 열(배열 dict — 판 사이 공유, 복사하지 않음) + 판 예측(pred, 기준표 행 순서) + 고른 행(idx).
    판마다 기준표를 복사해 붙이면 val 1,200만 쌍 × 판 수만큼 메모리를 써서, 판은 예측 배열 하나만 들고 열은 나눠 씀.
    df[열 이름] = 복사 없는 pandas Series, df[불·위치 배열] = 행을 고른 Frame, len(df) = 행 수."""

    def __init__(self, cols: dict, pred=None, idx=None):
        self.cols, self.pred, self.idx = cols, pred, idx

    def _arr(self, k):
        a = self.pred if k == "pred" else self.cols[k]
        if a is None:
            raise KeyError(k)
        return a if self.idx is None else a[self.idx]

    def __getitem__(self, k):
        if isinstance(k, str):
            return pd.Series(self._arr(k), copy=False)
        m = np.asarray(k)
        sel = np.flatnonzero(m) if m.dtype == bool else m.astype(np.int64)
        if m.dtype == bool and m.shape[0] != len(self):
            raise L.Sec6Error("행 고르기 배열 길이가 다름")
        return Frame(self.cols, self.pred, sel if self.idx is None else self.idx[sel])

    def __len__(self):
        n = len(next(iter(self.cols.values())))
        return n if self.idx is None else int(self.idx.shape[0])

    def with_pred(self, pred):
        if self.idx is not None or len(pred) != len(self):
            raise L.Sec6Error("예측은 기준표 전체 행에 붙임")
        return Frame(self.cols, np.asarray(pred, dtype=np.float64), None)

    @staticmethod
    def concat(frames):
        keys = list(frames[0].cols)
        cols = {k: np.concatenate([f._arr(k) for f in frames]) for k in keys}
        pred = np.concatenate([f._arr("pred") for f in frames])
        return Frame(cols, pred, None)


def canonical_pairs(samples: pd.DataFrame, split: str, ha) -> tuple[Frame, pd.DataFrame]:
    """그 split 의 채점 쌍 전부(h 1~60 마다 T = d − h ∈ 채점 범위) + u_tie — 판마다 예측을 여기에 붙임(빠진·남는 쌍 점검).
    돌려줌 = (기준표 Frame, 붙이기용 (lims_data_key, h) 표)."""
    tr_end, s0, s1 = L.split_bounds(split)
    d = samples["d"].to_numpy().astype("datetime64[D]").astype(np.int64)
    rows, hs = [], []
    for h in range(1, L.H_MAX + 1):
        idx = np.flatnonzero((d - h >= s0) & (d - h <= s1))
        if idx.size:
            if (d[idx] <= tr_end).any():
                raise L.Sec6Error(f"{split}: 채점 쌍이 train 기간과 겹침")
            rows.append(idx)
            hs.append(np.full(idx.size, h, np.int64))
    row = np.concatenate(rows)
    h = np.concatenate(hs)
    keys = samples["lims_data_key"].to_numpy(dtype=object)[row]
    cols = {"lims_data_key": keys, "h": h, "y": samples["y"].to_numpy(dtype=np.int64)[row],
            "src_route": samples["src_route"].astype(str).to_numpy(dtype=object)[row],
            "d": samples["d"].to_numpy().astype("datetime64[D]")[row], "d_days": d[row], "T_days": d[row] - h}
    t0 = time.time()
    cols["u"] = L.u_tie(ha, keys, h)
    log(f"{split}: 채점 쌍 {len(h):,} · u_tie {time.time() - t0:.0f}초")
    return Frame(cols), pd.DataFrame({"lims_data_key": keys, "h": h})


def attach(kh: pd.DataFrame, pred: pd.DataFrame, split: str, what: str) -> np.ndarray:
    """예측 표 → 기준표 행 순서의 예측 배열(쌍 전부·중복 없음·NaN 없음 점검)."""
    need = ("lims_data_key", "h", "pred")
    miss = [c for c in need if c not in pred.columns]
    if miss:
        raise L.Sec6Error(f"{what}: 예측 칼럼 없음 {miss}")
    if "fold" in pred.columns and (pred["fold"].astype(str) != split).any():
        raise L.Sec6Error(f"{what}: fold 칼럼이 {split} 가 아닌 행")
    p = pred[list(need)].copy()
    p["lims_data_key"] = p["lims_data_key"].astype(str)
    p["h"] = p["h"].astype(np.int64)
    if p.duplicated(["lims_data_key", "h"]).any():
        raise L.Sec6Error(f"{what}: (lims_data_key, h) 중복")
    if len(p) != len(kh):
        raise L.Sec6Error(f"{what}: 예측 쌍 {len(p):,} ≠ 채점 쌍 {len(kh):,}(쌍 전부여야 함)")
    m = kh.merge(p, on=["lims_data_key", "h"], how="left", validate="one_to_one")
    v = m["pred"].to_numpy(dtype=np.float64)
    if np.isnan(v).any():
        raise L.Sec6Error(f"{what}: 채점 쌍 중 예측 없는 쌍 {int(np.isnan(v).sum()):,}")
    if not np.isfinite(v).all():
        raise L.Sec6Error(f"{what}: 예측에 inf")
    return v


_PQ_CACHE: dict = {}


def read_parquet(path, columns=None, cache: bool = False) -> pd.DataFrame:
    """parquet 읽기. cache=True 면 같은 파일을 한 번만 읽음(예측 확률 표 val 파일을 fold 마다 다시 읽지 않게)."""
    import pyarrow.parquet as pq

    key = (str(Path(path).resolve()), tuple(columns) if columns else None)
    if cache and key in _PQ_CACHE:
        return _PQ_CACHE[key]
    df = pq.read_table(path, columns=columns).to_pandas()
    if cache:
        _PQ_CACHE.clear()                      # 한 파일만 들고 있음(메모리)
        _PQ_CACHE[key] = df
    return df


def load_run_split(run: dict, split: str, canon: Frame, kh: pd.DataFrame) -> np.ndarray | None:
    """판·split 하나의 예측 → 기준표 행 순서 배열(없으면 None). format 마다 점검(위 머리말)."""
    fmt = run.get("format", "pred")
    name = run["name"]
    src = run.get("val") if split in L.CV_FOLDS else run.get("test")
    if src is None:
        return None
    if fmt == "pred":
        if split in L.CV_FOLDS:
            if not isinstance(src, dict) or split not in src:
                return None
            pred = read_parquet(src[split])
        else:
            pred = read_parquet(src)
        return attach(kh, pred, split, f"{name} {split}")
    if fmt == "pq":
        df = read_parquet(src, cache=True)
        df = df[df["fold"].astype(str) == split]
        if df.empty:
            return None
        v = attach(kh, df[["lims_data_key", "h", "pred"]], split, f"{name} {split}")
        chk = df[["lims_data_key", "h", "y", "d", "src_route"]].copy()
        chk["lims_data_key"] = chk["lims_data_key"].astype(str)
        chk["h"] = chk["h"].astype(np.int64)
        j = kh.merge(chk, on=["lims_data_key", "h"], how="left", validate="one_to_one")
        bad = {"y": int((canon["y"].to_numpy() != j["y"].to_numpy(dtype=np.int64)).sum()),
               "d": int((canon["d"].to_numpy() != pd.to_datetime(j["d"]).to_numpy().astype("datetime64[D]")).sum()),
               "src_route": int((canon["src_route"].to_numpy() != j["src_route"].astype(str).to_numpy()).sum())}
        if any(bad.values()):
            raise L.Sec6Error(f"{name} {split}: 예측 확률 표의 y·d·src_route 가 시료 표와 다름 {bad}")
        if "scored" in df.columns and split == L.TEST_FOLD:
            sc = df[["lims_data_key", "h", "scored"]].copy()
            sc["lims_data_key"] = sc["lims_data_key"].astype(str)
            sc["h"] = sc["h"].astype(np.int64)
            run.setdefault("_pq_scored", {})[split] = kh.merge(sc, on=["lims_data_key", "h"], how="left",
                                                               validate="one_to_one")["scored"].to_numpy(dtype=bool)
        return v
    if fmt == "te7a":
        sp = read_parquet(src)
        if split in L.CV_FOLDS:
            if "fold" not in sp.columns:
                raise L.Sec6Error(f"{name}: val 시료 예측에 fold 칼럼 없음")
            sp = sp[sp["fold"].astype(str) == split]
        col = run.get("value_col", "p_hat")
        lut = pd.Series(sp[col].to_numpy(dtype=np.float64), index=sp["lims_data_key"].astype(str))
        if lut.index.duplicated().any():
            raise L.Sec6Error(f"{name} {split}: 시료 예측 키 중복")
        keys = canon["lims_data_key"].to_numpy()
        v = lut.reindex(keys).to_numpy()
        if np.isnan(v).any():
            raise L.Sec6Error(f"{name} {split}: 시료 예측 없는 채점 쌍 {int(np.isnan(v).sum()):,}")
        extra = set(lut.index) - set(pd.unique(keys))
        if extra:
            raise L.Sec6Error(f"{name} {split}: 채점 쌍에 없는 시료 예측 {len(extra)}개")
        return v
    raise L.Sec6Error(f"{name}: 모르는 format {fmt!r}")


# ================================================================ 판 하나
def read_json(p):
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def run_files_md5(run: dict) -> dict:
    """판 설정이 가리키는 파일(val·test 예측, 점수 기록)마다 md5·크기 — 표·그림이 어느 예측 파일에서 나왔는지
    sec6 폴더(run_info.json)만으로 대조하려고(내려받기 기록 dl/<묶음>/MD5_fetched.txt 와 같은 md5)."""
    paths = []
    for k in ("val", "test", "cv_scores", "test_scores", "h_metrics", "te7a_selected"):
        v = run.get(k)
        if isinstance(v, dict):
            paths += [v[f] for f in L.CV_FOLDS if f in v]
        elif v:
            paths.append(v)
    if run.get("test_recorded_csv"):
        paths.append(run["test_recorded_csv"]["path"])
    return {str(p): {"md5": L.file_md5(p), "bytes": os.path.getsize(p)} for p in dict.fromkeys(paths)}


STAGE_ROW_COLS = {"key": "단계·판", "band": "test 구간 가중", "pooled": "test 60일 통", "threshold": "threshold",
                  "tp": "TP", "fn": "FN", "fp": "FP", "tn": "TN"}


def read_stage_row(spec: dict) -> dict:
    """test_recorded_csv(단계 표 CSV — 예: results/s3/3-0b-best/stage_table_report.csv) 에서 그 판 줄 하나의 test 기록 값.
    칼럼 이름은 STAGE_ROW_COLS(설정 'cols' 로 바꿀 수 있음). 줄이 하나가 아니면 멈춤."""
    import csv

    cols = {**STAGE_ROW_COLS, **(spec.get("cols") or {})}
    with open(spec["path"], "r", encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get(cols["key"]) == spec["key"]]
    if len(rows) != 1:
        raise L.Sec6Error(f"{spec['path']}: '{spec['key']}' 줄이 {len(rows)}개(하나여야 함)")
    r = rows[0]
    out = {k: float(r[cols[k]]) for k in ("band", "pooled", "threshold")}
    out.update({k: int(r[cols[k]]) for k in ("tp", "fn", "fp", "tn")})
    return out


def run_threshold(run: dict, val: dict, mt, checks: dict) -> float:
    """판정 기준값 기록: cv_scores.json threshold.threshold(학습 판) → te7a_selected.json
    cv_threshold_pooled_validation.threshold(기준 줄) → 'threshold' 칸. val 예측이 있으면 다시 정해 대조."""
    rec = None
    if run.get("cv_scores"):
        rec = float(read_json(run["cv_scores"])["threshold"]["threshold"])
    elif run.get("te7a_selected"):
        rec = float(read_json(run["te7a_selected"])["cv_threshold_pooled_validation"]["threshold"])
    elif run.get("threshold") is not None:
        rec = float(run["threshold"])
    calc = None
    if len(val) == 3:
        y = np.concatenate([val[f]["y"].to_numpy() for f in L.CV_FOLDS])
        s = np.concatenate([val[f]["pred"].to_numpy() for f in L.CV_FOLDS])
        calc = float(mt.select_threshold(y, s)["threshold"])
    c = checks.setdefault(run["name"], {})
    c["threshold_recorded"] = rec
    c["threshold_recalc_from_val"] = calc
    if rec is not None and calc is not None:
        c["threshold_equal"] = bool(rec == calc)
        if rec != calc:
            log(f"[주의] {run['name']}: 기록 판정 기준값 {rec} ≠ val 로 다시 정한 값 {calc} — 기록값을 씀")
    if rec is None and calc is None:
        raise L.Sec6Error(f"{run['name']}: 판정 기준값을 정할 수 없음(cv_scores·threshold·val 예측 모두 없음)")
    return rec if rec is not None else calc


def recorded_val(run: dict) -> dict | None:
    """판 기록의 fold 별·평균 구간 가중 PR-AUC — cv_scores.json(학습 판) 또는 te7a_selected.json(기준 줄)."""
    if run.get("cv_scores"):
        cv = read_json(run["cv_scores"])
        return {**{f: float(cv["fold_band_weighted"][f]) for f in L.CV_FOLDS}, "cv": float(cv["cv_band_weighted"])}
    if run.get("te7a_selected"):
        sel = read_json(run["te7a_selected"])
        return {**{f: float(sel["fold_reports"][f]["pr_auc_band_weighted"]) for f in L.CV_FOLDS},
                "cv": float(sel["cv_mean_band_weighted"])}
    return None


def recorded_val_pooled(run: dict) -> dict | None:
    """판 기록의 fold 별 60일 통 PR-AUC 와 그 fold 평균(cv_scores.json folds.*.pr_auc_pooled·cv_pooled — lst/evaluate.score_cv
    의 cv_pooled = fold 별 60일 통 값의 평균, 기준 줄은 te7a_selected.json fold_reports.*.pr_auc_pooled 의 평균)."""
    if run.get("cv_scores"):
        cv = read_json(run["cv_scores"])
        return {**{f: float(cv["folds"][f]["pr_auc_pooled"]) for f in L.CV_FOLDS}, "cv": float(cv["cv_pooled"])}
    if run.get("te7a_selected"):
        sel = read_json(run["te7a_selected"])
        fb = {f: float(sel["fold_reports"][f]["pr_auc_pooled"]) for f in L.CV_FOLDS}
        return {**fb, "cv": float(np.mean([fb[f] for f in L.CV_FOLDS]))}
    return None


def compare_recorded(run: dict, val: dict, test: pd.DataFrame | None, thr: float, mt, checks: dict, tol: float):
    c = checks.setdefault(run["name"], {})
    rec = recorded_val(run)
    if rec is not None and len(val) == 3:
        fb = {f: mt.pr_auc_band_weighted(val[f]["y"].to_numpy(), val[f]["pred"].to_numpy(),
                                         val[f]["h"].to_numpy(), val[f]["u"].to_numpy()) for f in L.CV_FOLDS}
        cvm = float(np.mean([fb[f] for f in L.CV_FOLDS]))
        d = {k: abs(({**fb, "cv": cvm})[k] - rec[k]) for k in rec}
        c["val_band_weighted"] = {"recalc": {**fb, "cv": cvm}, "recorded": rec,
                                  "max_abs_diff": max(d.values()), "pass": max(d.values()) <= tol}
    recp = recorded_val_pooled(run)
    if recp is not None and len(val) == 3:
        fp = {f: float(mt.pr_auc(val[f]["y"].to_numpy(), val[f]["pred"].to_numpy(), val[f]["u"].to_numpy()))
              for f in L.CV_FOLDS}
        cvp = float(np.mean([fp[f] for f in L.CV_FOLDS]))
        d = {k: abs(({**fp, "cv": cvp})[k] - recp[k]) for k in recp}
        c["val_pooled_fold_mean"] = {"recalc": {**fp, "cv": cvp}, "recorded": recp,
                                     "max_abs_diff": max(d.values()), "pass": max(d.values()) <= tol}
    if run.get("test_scores") and test is not None:
        ts = read_json(run["test_scores"])
        rep = ts["report"]
        y, s, h, u = (test[k].to_numpy() for k in ("y", "pred", "h", "u"))
        bw = mt.pr_auc_band_weighted(y, s, h, u)
        tm = mt.threshold_metrics(y, s, h, thr)
        rtm = rep.get("threshold_metrics") or {}
        cm_diff = {k: int(tm[k]) - int(rtm[k]) for k in ("tp", "fn", "fp", "tn") if k in rtm}
        c["test_band_weighted"] = {"recalc": bw, "recorded": rep["pr_auc_band_weighted"],
                                   "abs_diff": abs(bw - float(rep["pr_auc_band_weighted"])),
                                   "pass": abs(bw - float(rep["pr_auc_band_weighted"])) <= tol}
        c["test_confusion"] = {"recalc": {k: tm[k] for k in ("tp", "fn", "fp", "tn")},
                               "recorded": {k: rtm.get(k) for k in ("tp", "fn", "fp", "tn")},
                               "pass": bool(cm_diff) and not any(cm_diff.values())}
        c["test_n_pairs"] = {"recalc": int(len(test)), "recorded": rep.get("n_pairs"),
                             "pass": int(len(test)) == rep.get("n_pairs")}
    if run.get("test_recorded_csv") and test is not None:
        rec_t = read_stage_row(run["test_recorded_csv"])
        y, s, h, u = (test[k].to_numpy() for k in ("y", "pred", "h", "u"))
        tm = mt.threshold_metrics(y, s, h, thr)
        now = {"band": float(mt.pr_auc_band_weighted(y, s, h, u)), "pooled": float(mt.pr_auc(y, s, u)),
               "threshold": float(thr), **{k: int(tm[k]) for k in ("tp", "fn", "fp", "tn")}}
        dmax = max(abs(now[k] - rec_t[k]) for k in ("band", "pooled", "threshold"))
        cm_eq = all(now[k] == rec_t[k] for k in ("tp", "fn", "fp", "tn"))
        c["test_recorded_csv"] = {"source": str(run["test_recorded_csv"]["path"]), "row": run["test_recorded_csv"]["key"],
                                  "recalc": now, "recorded": rec_t, "max_abs_diff": dmax, "confusion_equal": cm_eq,
                                  "pass": bool(dmax <= tol and cm_eq)}


def threshold_source(run: dict) -> str | None:
    """판정 기준값을 정한 예측 — cv_scores.json threshold_source 그대로(cv_preds = fold 교차 N 예측, thr_preds = 공통 N 으로
    따로 뽑은 예측 — 2차 사슬 부스팅 판). 기준 줄은 te7a_selected.json 기록."""
    if run.get("cv_scores"):
        return read_json(run["cv_scores"]).get("threshold_source")
    if run.get("te7a_selected"):
        return "te7a_selected.json(cv_threshold_pooled_validation)"
    return None


H_REC_COLS = ("h", "n_pairs", "n_pos", "pr_auc", "recall", "precision", "tp", "fn", "fp", "tn")


def load_record(run: dict, mt, thr: float, n_pairs: int, n_pos: int, tol: float, checks: dict) -> dict:
    """format record — 판 기록(test_scores.json report·h_metrics.csv test 행)으로 후보 표 한 줄과 선행일수별 줄.
    AUC·검사축소율(Recall 0.85)·Recall 0.85 지점 값은 예측값이 있어야 나오므로 비움(NaN). h_metrics.csv 의
    pr_auc_sklearn_default(AP) 칸은 쓰지 않음. 대조(checks.json 의 그 판 'record'): 쌍 수·검출 쌍 수 = 이번 계산의 test 평가 쌍
    (다른 판과 같은 모집단), TP+FN+FP+TN = 쌍 수, 기록 판정 기준값 = cv_scores.json 판정 기준값, h 행 = h 1~60, h 별
    쌍·검출·TP·FN·FP·TN 합 = 전체, h 별 PR-AUC = report pr_auc_by_h, 구간 가중 다시 셈(lst/metrics.band_weighted) = 기록,
    Recall·Precision·F1·F2 다시 셈(TP·FN·FP·TN) = 기록."""
    nm = run["name"]
    rep = read_json(run["test_scores"])["report"]
    tm = rep["threshold_metrics"]
    hm = pd.read_csv(run["h_metrics"], encoding="utf-8-sig")
    if "split" not in hm.columns:
        raise L.Sec6Error(f"{nm}: h_metrics.csv 에 split 칼럼 없음")
    hm = hm[hm["split"].astype(str) == "test"].sort_values("h").reset_index(drop=True)
    miss = [c for c in H_REC_COLS if c not in hm.columns]
    if miss:
        raise L.Sec6Error(f"{nm}: h_metrics.csv 칼럼 없음 {miss}")
    tp, fn, fp, tn = (int(tm[k]) for k in ("tp", "fn", "fp", "tn"))
    n_rec, p_rec = int(rep["n_pairs"]), int(rep["n_pos"])
    pm = L.point_metrics(tp, fn, fp, tn)
    by_h = np.asarray(rep["pr_auc_by_h"], dtype=np.float64)
    c = {"n_pairs": {"recorded": n_rec, "this_run_test_pairs": n_pairs, "tp_fn_fp_tn": tp + fn + fp + tn,
                     "pass": n_rec == n_pairs == tp + fn + fp + tn},
         "n_pos": {"recorded": p_rec, "this_run_test_pos": n_pos, "tp_fn": tp + fn, "pass": p_rec == n_pos == tp + fn},
         "threshold": {"test_scores": float(tm["threshold"]), "cv_scores": float(thr),
                       "pass": float(tm["threshold"]) == float(thr)},
         "h_rows": {"n": int(len(hm)), "pass": hm["h"].astype(int).tolist() == list(range(1, L.H_MAX + 1))}}
    if c["h_rows"]["pass"]:
        sums = {k: int(hm[k].sum()) for k in ("n_pairs", "n_pos", "tp", "fn", "fp", "tn")}
        want = {"n_pairs": n_rec, "n_pos": p_rec, "tp": tp, "fn": fn, "fp": fp, "tn": tn}
        c["h_sums"] = {"h_sum": sums, "total": want, "pass": sums == want}
        a = hm["pr_auc"].to_numpy(dtype=np.float64)
        if a.shape == by_h.shape and bool((np.isnan(a) == np.isnan(by_h)).all()):
            ok = ~np.isnan(a)
            d_h = float(np.abs(a[ok] - by_h[ok]).max()) if ok.any() else 0.0
            c["h_pr_auc_vs_report"] = {"max_abs_diff": d_h, "nan_same": True, "pass": d_h <= tol}
        else:
            c["h_pr_auc_vs_report"] = {"max_abs_diff": None, "nan_same": False, "pass": False}
    bw = float(mt.band_weighted(by_h))
    c["band_weighted_recalc"] = {"recalc": bw, "recorded": float(rep["pr_auc_band_weighted"]),
                                 "abs_diff": abs(bw - float(rep["pr_auc_band_weighted"])),
                                 "pass": abs(bw - float(rep["pr_auc_band_weighted"])) <= tol}
    dm = max(abs(float(pm[k]) - float(tm[k])) for k in ("recall", "precision", "f1", "f2"))
    c["prf_recalc"] = {"max_abs_diff": dm, "pass": dm <= tol}
    c["pass"] = all(v["pass"] for v in c.values() if isinstance(v, dict))
    checks.setdefault(nm, {})["record"] = c
    row = {**pm, "n_pairs": n_rec, "n_pos_pairs": p_rec, "pos_rate": p_rec / n_rec if n_rec else math.nan,
           "threshold": float(tm["threshold"]), "pr_auc_band": float(rep["pr_auc_band_weighted"]),
           "pr_auc_pooled": float(rep["pr_auc_pooled"]), "recall_band": float(tm["recall_band_weighted"]),
           "auc": math.nan, "r_threshold": math.nan, "r_recall": math.nan, "r_precision": math.nan,
           "r_reduction": math.nan, "r_inspect_ratio": math.nan}
    byh = pd.DataFrame({"h": hm["h"].astype(int), "쌍 수": hm["n_pairs"].astype(int), "검출 쌍 수": hm["n_pos"].astype(int),
                        "PR-AUC": hm["pr_auc"].astype(float), "AUC": math.nan, "검사축소율(Recall 0.85)": math.nan,
                        "Recall": hm["recall"].astype(float), "Precision": hm["precision"].astype(float),
                        "검사축소율": hm["tn"].astype(float) / hm["n_pairs"].astype(float)})
    return {"row": row, "byh": byh, "pass": c["pass"]}


def cand_note(r: dict) -> str:
    """후보 표 '주석' — 다른 판과 같은 기준으로 견줄 수 없는 칸을 알림(MAP [확인 필요] 7·12)."""
    out = []
    thr = r.get("threshold")
    if thr is not None and float(thr) == 0.0:
        out.append("판정 기준값 0 — 모든 쌍이 검사 대상(검사축소율 0, MCC 정의 안 됨)")
    ri, rr = r.get("r_inspect_ratio"), r.get("r_recall")
    if ri is not None and not math.isnan(ri) and ri >= 1.0:
        out.append("같은 확률 묶음 때문에 Recall 0.85 지점에서 전부 검사(검사축소율(Recall 0.85) 0)")
    elif rr is not None and not math.isnan(rr) and rr >= 0.855:
        out.append(f"같은 확률 묶음 때문에 Recall 0.85 지점 실제 Recall {rr:.3f}")
    return "; ".join(out)


# ================================================================ 표 만들기
def keys_count(df: pd.DataFrame) -> tuple[int, int]:
    k = df["lims_data_key"]
    return int(k.nunique()), int(k[df["y"] == 1].nunique())


def row_ko(r: dict) -> dict:
    """scope_row 결과 → 보고 칸 이름(한글·[A] 표 머리)."""
    names = {"recall": "Recall", "precision": "Precision", "f1": "F1 Score", "f2": "F2 Score", "mcc": "MCC",
             "pr_auc_band": "PR-AUC(구간 가중)", "pr_auc_pooled": "PR-AUC(60일 통)", "auc": "AUC",
             "reduction": "검사축소율", "fpr": "오탐률", "r_reduction": "검사축소율(Recall 0.85)",
             "r_threshold": "Recall 0.85 임계값", "r_recall": "Recall 0.85 지점 실제 Recall",
             "r_precision": "Recall 0.85 지점 Precision", "inspect_ratio": "검사 대상 비율",
             "pos_rate_in_excluded": "검사 제외 중 검출 비율", "recall_band": "Recall(구간 가중)",
             "tp": "TP", "fn": "FN", "fp": "FP", "tn": "TN", "n_pairs": "쌍 수", "n_pos_pairs": "검출 쌍 수",
             "pos_rate": "쌍 검출률", "threshold": "판정 기준값"}
    return {names.get(k, k): v for k, v in r.items() if k in names}


def by_scope(mt, df: pd.DataFrame, thr: float, scopes) -> list[dict]:
    out = []
    for label, mask in scopes:
        sub = df[mask] if mask is not None else df
        r = L.scope_row(mt, sub["y"], sub["pred"], sub["h"], sub["u"].to_numpy(), thr)
        nk, npk = keys_count(sub)
        out.append({"범위": label, **row_ko(r), "시료 수": nk, "검출 시료 수": npk})
    return out


def route_scopes(df):
    r = df["src_route"].astype(str)
    return [("전체", None), ("국내", (r == "domestic").to_numpy()), ("해외", (r == "overseas").to_numpy())]


# ================================================================ 그림
def setup_mpl(font: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    names = {f.name for f in font_manager.fontManager.ttflist}
    if font not in names:
        log(f"[주의] 글꼴 '{font}' 없음 — 기본 글꼴로 그림(한글이 깨질 수 있음)")
    else:
        plt.rcParams["font.family"] = font
    plt.rcParams.update({"axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#444444", "axes.linewidth": 0.8, "axes.titlesize": 10,
                         "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
                         "grid.color": "#E3E3E3", "grid.linewidth": 0.6, "legend.frameon": False})
    return plt


def fig_pr_reduction(plt, prc: pd.DataFrame, rdc: pd.DataFrame, pos_rate: float, pr_pooled: float, label: str,
                     clip: bool = True):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.2))
    a1.plot(prc["recall"], prc["precision"], color=NAVY, lw=1.4, label=label)
    a1.axhline(pos_rate, color=GRAY, ls="--", lw=0.9, label=f"무작위 검사 (Precision {pos_rate:.4f})")
    a1.set_xlim(0, 1)
    if clip:
        # 재현율 0 근처의 몇 쌍에서 정밀도가 1 까지 튀어 축을 차지하므로, 재현율 0.02 이상 구간의 최댓값으로 축을 정함
        # (튀는 끝부분은 그림 위로 잘림 — 곡선 점 CSV 에는 그대로 있음. 자르지 않은 판 = clip=False, [A] 그림처럼)
        body = prc.loc[prc["recall"] >= 0.02, "precision"]
        top = float(body.max()) if len(body) else float(prc["precision"].max())
    else:
        top = float(prc["precision"].max())
    top = max(top, 3 * pos_rate)
    a1.set_ylim(0, min(1.0, top * 1.15) if top > 0 else 1)
    a1.set_xlabel("Recall")
    a1.set_ylabel("Precision")
    a1.set_title(f"정밀도-재현율 곡선 (60일 통 PR-AUC {pr_pooled:.4f})")
    a1.grid(True)
    a1.legend(loc="upper right")
    m = rdc["recall"] >= 0.5
    a2.plot(rdc.loc[m, "recall"], rdc.loc[m, "reduction"], color=NAVY, lw=1.4)
    a2.axvline(0.85, color=ORANGE, ls="--", lw=1.0)
    ymax = float(rdc.loc[m, "reduction"].max()) if m.any() else 1.0
    a2.text(0.852, ymax * 0.93, "Recall 0.85", color=ORANGE, fontsize=8)
    a2.set_xlim(0.5, 1.0)
    a2.set_ylim(0, min(1.0, ymax * 1.05 + 0.02))
    a2.set_xlabel("Recall")
    a2.set_ylabel("검사축소율")
    a2.set_title("재현율별 검사축소율")
    a2.grid(True)
    fig.tight_layout()
    return fig


def _pad(lo, hi, frac=0.25, floor0=True):
    span = (hi - lo) if hi > lo else max(abs(hi), 1e-6)
    a, b = lo - span * frac, hi + span * frac
    return (max(0.0, a) if floor0 else a), b


CAND_LEGEND = {"13": "13구조 후보", "11": "13구조 후보(결합 2개 제외)"}


def fig_by_h(plt, byh: pd.DataFrame, final: str, cands: list[str] | None = None, labels: dict | None = None,
             skip_r085: tuple | list | set = (), legend: str = CAND_LEGEND["13"]):
    """선행일수별 PR-AUC·검사축소율(Recall 0.85). skip_r085 = 검사축소율(Recall 0.85) 칸에서 뺄 후보(Recall 0.85 지점에서 전부
    검사가 되어 값이 0 인 판 — 축을 0 까지 끌어내려 최종 곡선이 눌림). 값이 없는 판(판 기록만 — NaN)은 그 칸에 그리지 않음."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 3.0))
    for ax, col, ylab in ((a1, "PR-AUC", "PR-AUC"), (a2, "검사축소율(Recall 0.85)", "검사축소율 (Recall 0.85)")):
        vals, drew = [], False
        for c in cands or []:
            if col == "검사축소율(Recall 0.85)" and c in skip_r085:
                continue
            d = byh[byh["판"] == c]
            v = d[col].to_numpy(dtype=np.float64)
            if not np.isfinite(v).any():
                continue
            ax.plot(d["h"], v, color=LIGHT, lw=0.8, label=None if drew else legend, zorder=1)
            drew = True
            vals.append(v)
        d = byh[byh["판"] == final]
        ax.plot(d["h"], d[col], color=NAVY, lw=1.5, label=(labels or {}).get(final, "최종 모델"), zorder=3)
        vals.append(d[col].to_numpy(dtype=np.float64))
        v = np.concatenate(vals)
        v = v[np.isfinite(v)]
        if v.size:
            ax.set_ylim(*_pad(float(v.min()), float(v.max())))
        ax.set_xlim(1, 60)
        ax.set_xlabel("예측 선행일수 (일)")
        ax.set_ylabel(ylab)
        ax.grid(True)
        if drew:
            ax.legend(loc="best")
    fig.tight_layout()
    return fig


def fig_monthly(plt, mon: pd.DataFrame, month_col: str):
    """월별 AUC·Recall. '주석'이 있는 달(국내만·h 일부·그 달 일부 날짜만 등 — 다른 달과 조건이 다름)은 눈금에 '*',
    시료당 쌍 < 60(시료마다 선행일수 일부만 채점)인 달은 빈 점으로 — 그림 아래 주석 문장은 MAP 에."""
    from matplotlib.lines import Line2D

    fig, ax = plt.subplots(figsize=(9.6, 3.0))
    x = np.arange(len(mon))
    part = ((mon["시료당 쌍 수"].to_numpy(dtype=float) < L.H_MAX) if "시료당 쌍 수" in mon.columns
            else np.zeros(len(mon), dtype=bool))
    # 두 값이 거의 같은 달(예: 작은 시험 2 의 2026-06 AUC 0.8254·Recall 0.8230)에도 둘 다 보이게: Recall 네모를 크게 먼저(아래),
    # AUC 동그라미를 작게 나중(위 — zorder)에 그림
    for col, color, ls, mk, ms, z, lab in (("Recall", ORANGE, "--", "s", 6.5, 3, "Recall (판정 기준 적용)"),
                                           ("AUC", NAVY, "-", "o", 4.0, 4, "AUC")):
        v = mon[col].to_numpy(dtype=float)
        ax.plot(x, v, color=color, lw=1.4, ls=ls, label=lab, zorder=z - 1)
        ax.plot(x[~part], v[~part], ls="none", marker=mk, ms=ms, color=color, zorder=z)
        ax.plot(x[part], v[part], ls="none", marker=mk, ms=ms, mfc="white", mec=color, mew=1.1, zorder=z)
    ax.set_xticks(x)
    notes = mon["주석"].fillna("").astype(str).to_numpy() if "주석" in mon.columns else np.full(len(mon), "")
    ax.set_xticklabels([f"{m}*" if n else str(m) for m, n in zip(mon[month_col], notes)], fontsize=8)
    v = np.r_[mon["AUC"].to_numpy(dtype=float), mon["Recall"].to_numpy(dtype=float)]
    v = v[np.isfinite(v)]
    lo = min(0.5, float(v.min()) - 0.05) if v.size else 0.5
    ax.set_ylim(max(0.0, lo), 1.0)
    ax.grid(True)
    handles, labels = ax.get_legend_handles_labels()
    order = sorted(range(len(labels)), key=lambda i: labels[i] != "AUC")      # 범례는 AUC 먼저(그리는 차례와 무관)
    handles, labels = [handles[i] for i in order], [labels[i] for i in order]
    if part.any():
        handles.append(Line2D([], [], ls="none", marker="o", ms=4.5, mfc="white", mec=GRAY, mew=1.1))
        labels.append("빈 점: 시료마다 선행일수 일부만 채점된 달")
    ax.legend(handles, labels, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3)   # 그림 위 — 점과 겹치지 않게
    fig.tight_layout()
    return fig


# ================================================================ 본체
# [A] 6절 1.(2) 평가지표 표 문구를 따름. 바꾼 곳(MAP [확인 필요] 15): '건' → '쌍'(채점 단위 = (시료, 선행일수) 쌍),
# PR-AUC(Average Precision) 한 행 → 사다리꼴 두 행(AP 지표를 쓰지 않음), F1·F2 의미의 'F2는 미탐 억제를 우선하는 본 과제의
# 목적에 맞음' 뺌(리스테리아 출처에 그 목적 문장이 없음), 검사축소율(Recall 0.85) 의미의 '고정 민감도에서의 특이도에 해당' 뺌
# (식 TN ÷ 전체 ≠ 특이도 TN ÷ (FP+TN)), [A] 에 없는 보조 3행(Recall(구간 가중)·검사 대상 비율·검사 제외 중 검출 비율) 더함.
# '{pi}' 는 최종 판 평가 쌍 검출률로 채움.
METRIC_DEFS = [
    ("Recall(TPR)", "TP ÷ (TP+FN)", "실제 검출 쌍 가운데 검사 대상으로 판정된 비율"),
    ("Precision", "TP ÷ (TP+FP)", "검사 대상으로 판정된 쌍 가운데 실제 검출의 비율"),
    ("검사축소율", "TN ÷ (TP+FP+FN+TN) = 1 − (검사 대상 + 미탐) ÷ 전체",
     "검사 제외로 판정된 쌍의 비율. 전수검사 대비 절감되는 검사량을 나타내는 운영 지표"),
    ("오탐률(FPR)", "FP ÷ (FP+TN)", "실제 불검출 쌍 가운데 검사 대상으로 판정된 비율"),
    ("F1·F2", "Fβ = (1+β²)·Precision·Recall ÷ (β²·Precision+Recall)",
     "Precision과 Recall의 단일 요약. β는 Recall을 Precision보다 β배 중시하는 가중치"),
    ("MCC", "(TP·TN − FP·FN) ÷ √[(TP+FP)(TP+FN)(TN+FP)(TN+FN)]",
     "실제 판정과 예측 판정 사이의 피어슨 상관계수. −1~1 사이의 값이며 0은 무작위. 네 항목을 모두 반영하여 불균형 자료에서 "
     "Accuracy·F1보다 편향이 적음"),
    ("PR-AUC(구간 가중)", "선행일수 h 마다 정밀도-재현율 곡선 아래 면적(사다리꼴, 같은 확률은 고정 순서로 풀어 쌍마다 한 점) → "
                       "h 1~20·21~40·41~60 구간 평균을 0.5·0.3·0.2 로 가중한 합",
     "모든 작동점에 걸친 검출 쌍 순위 품질. 소수 클래스의 순위에 민감하여 불균형 자료의 주 지표(모델 선정·보고에 씀)"),
    ("PR-AUC(60일 통)", "선행일수 1~60 의 모든 쌍을 한 번에 넣은 정밀도-재현율 곡선 아래 면적(사다리꼴)",
     "모든 작동점에 걸친 검출 쌍 순위 품질을 선행일수 구분 없이 본 값. 무작위 모델의 기댓값은 쌍 검출률 π={pi}"),
    ("AUC(ROC-AUC)", "TPR-FPR(ROC) 곡선 아래 면적",
     "무작위로 뽑은 검출 쌍이 불검출 쌍보다 높은 점수를 받을 확률. 0.5가 무작위, 1이 완전 분리"),
    ("검사축소율(Recall 0.85)", "Recall ≥ 0.85를 만족하는 가장 높은 임계값에서의 검사축소율",
     "판정 기준 선택과 무관하게 모델을 같은 작동점에서 비교"),
    ("Recall(구간 가중)", "선행일수 h 마다 판정 기준값에서의 Recall → h 1~20·21~40·41~60 구간 평균을 0.5·0.3·0.2 로 가중한 합",
     "구간 가중 PR-AUC 와 같은 가중으로 본 Recall"),
    ("검사 대상 비율", "(TP+FP) ÷ (TP+FP+FN+TN)", "검사 대상으로 판정된 쌍의 비율"),
    ("검사 제외 중 검출 비율", "FN ÷ (FN+TN)", "검사 제외로 판정된 쌍 가운데 실제 검출의 비율"),
]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="제6절 표·그림 계산(로컬)")
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--font", default="Malgun Gothic")
    ap.add_argument("--tol", type=float, default=1e-12, help="판 기록 점수 대조 허용 차이")
    args = ap.parse_args(argv)
    t_all = time.time()
    cfg = abs_paths(read_json(args.config), args.config)
    runs = cfg["runs"]
    names = [r.get("name") for r in runs]
    if len(set(names)) != len(names):
        raise L.Sec6Error("판 이름 중복")
    final = cfg["final"]
    if final not in names:
        raise L.Sec6Error(f"final {final!r} 가 runs 에 없음")
    check_config(cfg)                    # 계산 전 — 없는 파일이 있으면 여기서 목록과 함께 멈춤
    if next(r for r in runs if r["name"] == final).get("format", "pred") == "record":
        raise L.Sec6Error("최종 판은 예측 파일이 있어야 함(format record 불가)")
    # 코드 사본: 지표·동점 풀기·분할 파일 md5(LF)와 code_md5 를 기대값과 대조(run_info.json 에 남김)
    code_files_md5 = {rel: L.md5_lf(Path(cfg["code_root"]) / rel) for rel in EXPECT_CODE_FILES_MD5_LF}
    diff = {rel: got for rel, got in code_files_md5.items() if got != EXPECT_CODE_FILES_MD5_LF[rel]}
    if diff:
        raise L.Sec6Error(f"코드 사본 파일 md5(LF)가 기대와 다름: {diff}")
    code_md5_now = code_md5(cfg["code_root"])
    if cfg.get("code_md5_expected") and code_md5_now != cfg["code_md5_expected"]:
        raise L.Sec6Error(f"코드 사본 code_md5 {code_md5_now} ≠ 설정 code_md5_expected {cfg['code_md5_expected']}")
    out = Out(Path(args.out), args.overwrite)
    mt, ha = L.load_project_metrics(cfg["code_root"])
    samples = read_samples(cfg["samples"])
    inc_obj = read_json(cfg["incomplete"])
    incomplete = [(str(r), str(m)) for r, m in inc_obj["incomplete"]]
    edges = cfg.get("cal_edges") or list(L.CAL_EDGES_DEFAULT)
    labels = {r["name"]: r.get("label", r["name"]) for r in runs}
    slabels = {r["name"]: r.get("stage_label") or r.get("label", r["name"]) for r in runs}   # 단계 표 이름
    roles = {r["name"]: r.get("role", "") for r in runs}
    combined = {r["name"] for r in runs if r.get("combined") is True}       # Q1: 11구조 판에서 뺄 결합 구조 2개
    baseline = {r["name"] for r in runs if r.get("baseline") is True}       # Q2: _nobase 판에서 뺄 과거 검출률만
    need_val = any(r.get("val") for r in runs)
    canon, kh = {}, {}
    for sp in (list(L.CV_FOLDS) if need_val else []) + [L.TEST_FOLD]:
        canon[sp], kh[sp] = canonical_pairs(samples, sp, ha)
    # test 덜 찬 달 쌍(모든 판 같음)
    tc = canon[L.TEST_FOLD]
    inc_m = L.incomplete_mask(pd.DataFrame({"d_days": tc["d_days"].to_numpy(), "src_route": tc["src_route"].to_numpy()}),
                              incomplete)
    log(f"test 덜 찬 달 쌍 {int(inc_m.sum()):,}(검출 {int(tc['y'].to_numpy()[inc_m].sum())}) — 표에서 뺌")
    n_test_pairs = int((~inc_m).sum())
    n_test_pos = int(tc["y"].to_numpy()[~inc_m].sum())
    checks, info_runs = {}, {}
    data, tsrc = {}, {}
    for run in runs:
        nm = run["name"]
        t0 = time.time()
        val, tst, rec = {}, None, None
        if run.get("format", "pred") == "record":
            # 예측 파일 없이 판 기록만(load_record — AUC·검사축소율(Recall 0.85) 비움)
            thr = run_threshold(run, val, mt, checks)
            rec = load_record(run, mt, thr, n_test_pairs, n_test_pos, args.tol, checks)
        else:
            for f in L.CV_FOLDS:
                if f in canon:
                    v = load_run_split(run, f, canon[f], kh[f])
                    if v is not None:
                        val[f] = canon[f].with_pred(v)
            if val and len(val) != 3:
                raise L.Sec6Error(f"{nm}: val 예측은 fold1~3 전부여야 함(지금 {sorted(val)})")
            tv = load_run_split(run, L.TEST_FOLD, tc, kh[L.TEST_FOLD])
            if tv is not None:
                if "_pq_scored" in run:
                    if (run["_pq_scored"][L.TEST_FOLD] != ~inc_m).any():
                        raise L.Sec6Error(f"{nm}: 예측 확률 표의 scored 가 덜 찬 달 규칙과 다름")
                tst = tc.with_pred(tv)[~inc_m]
            thr = run_threshold(run, val, mt, checks)
            compare_recorded(run, val, tst, thr, mt, checks, args.tol)
        data[nm] = {"val": val, "test": tst, "thr": thr, "record": rec}
        tsrc[nm] = threshold_source(run)
        info_runs[nm] = {k: run.get(k) for k in ("label", "stage_label", "role", "format", "val", "test", "cv_scores",
                                                 "test_scores", "h_metrics", "te7a_selected", "threshold")}
        info_runs[nm]["threshold_used"] = thr
        info_runs[nm]["threshold_source"] = tsrc[nm]
        info_runs[nm]["files_md5"] = run_files_md5(run)
        log(f"{nm}: 읽기·대조 {time.time() - t0:.0f}초 (val {'있음' if val else '없음'}, "
            f"test {'있음' if tst is not None else ('판 기록만' if rec is not None else '없음')}, 판정 기준값 {thr})")
    out.json(checks, "checks.json")
    bad = [f"{n}.{k}" for n, c in checks.items() for k, v in c.items() if isinstance(v, dict) and v.get("pass") is False]
    if bad:
        log(f"[주의] 판 기록과 다른 점수: {bad} — checks.json 확인")
    F = data[final]
    if F["test"] is None:
        raise L.Sec6Error("최종 판 test 예측이 없음")
    ft, fthr = F["test"], F["thr"]

    # ---- 평가 데이터 구성: 평가 기간 시료(기준일 d ∈ lst/folds refit test_start ~ test_end) = 채점 쌍 없는 시료(T = d − h 가
    #      채점 범위에 하나도 안 듦 — 기준일 2025-07-01) + 덜 찬 달로 뺀 시료 + 채점 시료(쌍에서 센 값과 대조)
    allt = canon[L.TEST_FOLD]
    tp_lo, tp_hi = L.test_d_range()
    _, sc0, sc1 = L.split_bounds(L.TEST_FOLD)
    s_days = samples["d"].to_numpy().astype("datetime64[D]").astype(np.int64)
    s_route = samples["src_route"].astype(str).to_numpy()
    s_y = samples["y"].to_numpy(dtype=np.int64)
    in_period = (s_days >= tp_lo) & (s_days <= tp_hi)
    has_pair = (s_days >= sc0 + 1) & (s_days <= sc1 + L.H_MAX)      # lst/folds.scoring_sample_mask 와 같은 식
    if (has_pair & ~in_period).any():
        raise L.Sec6Error("채점 쌍이 있는 시료가 평가 기간 밖에 있음")
    no_pair = in_period & ~has_pair
    s_inc = has_pair & L.incomplete_mask(pd.DataFrame({"d_days": s_days, "src_route": s_route}), incomplete)

    def _dr(days):
        if not days.size:
            return "없음"
        a, b = np.datetime64(int(days.min()), "D"), np.datetime64(int(days.max()), "D")
        return f"{a}" if a == b else f"{a} ~ {b}"

    col_period = f"평가 기간 시료 수(기준일 {L.TEST_D_RANGE[0]} ~ {L.TEST_D_RANGE[1]})"
    col_nopair = f"채점 쌍 없는 시료 수(기준일 {_dr(s_days[no_pair])})"
    col_haspair = f"채점 쌍 있는 시료 수(기준일 {_dr(s_days[has_pair])})"     # model·eda 묶음의 '평가 시료'(90,740) 자리
    rows = []
    for lab, m, ms in [("전체", None, None),
                       ("국내", allt["src_route"].eq("domestic").to_numpy(), s_route == "domestic"),
                       ("해외", allt["src_route"].eq("overseas").to_numpy(), s_route == "overseas")]:
        mm = np.ones(len(allt), bool) if m is None else m
        ms = np.ones(len(samples), bool) if ms is None else ms
        sc = mm & ~inc_m
        sub, subx = allt[sc], allt[mm & inc_m]
        nk, npk = keys_count(sub)
        scored = ms & has_pair & ~s_inc
        if int(scored.sum()) != nk or int(s_y[scored].sum()) != npk:
            raise L.Sec6Error(f"평가 데이터 {lab}: 시료 표로 센 채점 시료 {int(scored.sum())}·검출 {int(s_y[scored].sum())} ≠ "
                              f"쌍에서 센 {nk}·{npk}")
        n_per, n_np, n_inc = int((ms & in_period).sum()), int((ms & no_pair).sum()), int((ms & s_inc).sum())
        if n_per != n_np + n_inc + nk:
            raise L.Sec6Error(f"평가 데이터 {lab}: 평가 기간 시료 {n_per} ≠ 채점 쌍 없는 {n_np} + 덜 찬 달 {n_inc} + 채점 {nk}")
        rows.append({"범위": lab, col_period: n_per, "평가 기간 검출 시료 수": int(s_y[ms & in_period].sum()),
                     col_nopair: n_np, "채점 쌍 없는 검출 시료 수": int(s_y[ms & no_pair].sum()),
                     col_haspair: int((ms & has_pair).sum()), "채점 쌍 있는 검출 시료 수": int(s_y[ms & has_pair].sum()),
                     "덜 찬 달로 뺀 시료 수": n_inc, "덜 찬 달로 뺀 검출 시료 수": int(s_y[ms & s_inc].sum()),
                     "채점 시료 수": nk, "채점 검출 시료 수": npk, "평가 쌍 수": int(sc.sum()),
                     "검출 쌍 수": int(sub["y"].sum()), "쌍 검출률": float(sub["y"].mean()) if len(sub) else math.nan,
                     "덜 찬 달로 뺀 쌍 수": int(len(subx)), "덜 찬 달로 뺀 검출 쌍 수": int(subx["y"].sum()),
                     "채점 시료 기준일 d 범위": f"{str(sub['d'].min())[:10]} ~ {str(sub['d'].max())[:10]}" if len(sub) else "",
                     "예측기준일 범위": (f"{np.datetime64(int(sub['T_days'].min()), 'D')} ~ "
                                    f"{np.datetime64(int(sub['T_days'].max()), 'D')}") if len(sub) else ""})
    out.csv(pd.DataFrame(rows), "t6_eval_data.csv")
    pi_txt = f"{float(ft['y'].mean()) * 100:.2f}%(평가 쌍)"
    defs = [(a, b, c.replace("{pi}", pi_txt)) for a, b, c in METRIC_DEFS]
    out.csv(pd.DataFrame(defs, columns=["지표", "정의", "의미"]), "t6_metric_defs.csv")

    # ---- 최종 모델 전체·국내·해외 / 혼동행렬
    rows = by_scope(mt, ft, fthr, route_scopes(ft))
    keep = ["범위", "Recall", "Precision", "F1 Score", "F2 Score", "MCC", "PR-AUC(구간 가중)", "PR-AUC(60일 통)", "AUC",
            "검사축소율", "오탐률", "검사축소율(Recall 0.85)", "Recall(구간 가중)", "쌍 수", "검출 쌍 수", "시료 수",
            "검출 시료 수", "판정 기준값"]
    out.csv(pd.DataFrame(rows)[keep], "t6_final_by_route.csv")
    cm = pd.DataFrame(rows)[["범위", "TP", "FN", "FP", "TN", "쌍 수", "검사 대상 비율", "검사 제외 중 검출 비율"]]
    cm = cm.rename(columns={"TP": "검출·검사 대상(TP)", "FN": "검출·검사 제외(미탐, FN)", "FP": "불검출·검사 대상(오탐, FP)",
                            "TN": "불검출·검사 제외(TN)", "쌍 수": "합계"})
    out.csv(cm, "t6_confusion_by_route.csv")

    # ---- 곡선 그림
    plt = setup_mpl(args.font)
    y, s, u = ft["y"].to_numpy(), ft["pred"].to_numpy(), ft["u"].to_numpy()
    prc = L.pr_curve_points(mt, y, s, u)
    rdc = L.reduction_curve_points(y, s)
    out.csv(prc, "f6_pr_curve_points.csv")
    out.csv(rdc, "f6_reduction_curve_points.csv")
    pr_pooled_final = float(mt.pr_auc(y, s, u))
    for clip, fname in ((True, "f6_pr_reduction.png"), (False, "f6_pr_reduction_full.png")):
        fig = fig_pr_reduction(plt, prc, rdc, float(y.mean()), pr_pooled_final, "최종 모델", clip=clip)
        out.fig(fig, fname)
        plt.close(fig)

    # ---- 재현율 0.90 시험(val 이 있을 때)
    if len(F["val"]) == 3:
        vy = np.concatenate([F["val"][f]["y"].to_numpy() for f in L.CV_FOLDS])
        vs = np.concatenate([F["val"][f]["pred"].to_numpy() for f in L.CV_FOLDS])
        rows = []
        for (num, den), lab in (((4, 5), "검증 Recall ≥ 0.80 중 Precision 최대(판정 기준)"),
                                ((9, 10), "검증 Recall ≥ 0.90 중 Precision 최대")):
            st = L.select_threshold_at(mt, vy, vs, num, den)
            tp, fn, fp, tn = L.confusion(y, s, st["threshold"])
            pm = L.point_metrics(tp, fn, fp, tn)
            rows.append({"판정 기준 규칙": lab, "판정 기준값": st["threshold"], "검증 Recall": st["recall"],
                         "검증 Precision": st["precision"], "평가 Recall": pm["recall"], "평가 Precision": pm["precision"],
                         "평가 F2 Score": pm["f2"], "평가 검사축소율": pm["reduction"], "평가 검사 대상 비율": pm["inspect_ratio"],
                         "평가 TP": tp, "평가 FN": fn, "평가 FP": fp, "평가 TN": tn})
        if abs(rows[0]["판정 기준값"] - fthr) > 0:
            log(f"[주의] 0.80 규칙으로 다시 정한 값 {rows[0]['판정 기준값']} ≠ 쓰는 판정 기준값 {fthr}")
        out.csv(pd.DataFrame(rows), "t6_recall090.csv")
    else:
        log("최종 판 val 예측이 없어 재현율 0.90 시험 표를 건너뜀")

    # ---- 보정 표
    cal = L.calibration_table(y, s, edges)
    cal = cal.rename(columns={"bin": "예측 확률 구간", "n_pairs": "쌍 수", "n_pos_pairs": "검출 쌍 수",
                              "mean_pred": "평균 예측", "actual_rate": "실제 검출률", "lower": "하한", "upper": "상한"})
    out.csv(cal, "t6_calibration.csv")

    # ---- 후보 비교(역할 final·candidate 판만 — 단계 판은 t6_runs_val_test.csv) + 선행일수별
    #      예측 파일이 있는 판 = 다시 셈, format record 판 = 판 기록(AUC·검사축소율(Recall 0.85) 없음 — load_record)
    cand = [r["name"] for r in runs if r.get("role") == "candidate"
            and (data[r["name"]]["test"] is not None or data[r["name"]]["record"] is not None)]
    src_pred = "예측 파일에서 다시 셈"
    src_rec = "판 기록(test_scores.json·h_metrics.csv — 예측 파일 없음: AUC·검사축소율(Recall 0.85) 없음)"
    rows, byh_rows, overall = [], [], {}
    for nm in [final] + cand:
        D = data[nm]
        t = D["test"]
        if t is not None:
            r = L.scope_row(mt, t["y"], t["pred"], t["h"], t["u"].to_numpy(), D["thr"])
        else:
            r = D["record"]["row"]
        overall[nm] = r
        rows.append({"판": nm, "보고 이름": labels[nm], "역할": roles[nm], "자료": src_pred if t is not None else src_rec,
                     **row_ko(r), "판정 기준값 출처": tsrc[nm], "주석": cand_note(r)})
        if t is not None:
            for h in range(1, L.H_MAX + 1):
                m = (t["h"] == h).to_numpy()
                yy, ss = t["y"].to_numpy()[m], t["pred"].to_numpy()[m]
                uu = t["u"].to_numpy()[m]
                rr = L.reduction_at_recall(yy, ss)
                tp, fn, fp, tn = L.confusion(yy, ss, D["thr"])
                pm = L.point_metrics(tp, fn, fp, tn)
                byh_rows.append({"판": nm, "보고 이름": labels[nm], "자료": src_pred, "h": h, "쌍 수": int(m.sum()),
                                 "검출 쌍 수": int(yy.sum()), "PR-AUC": mt.pr_auc(yy, ss, uu), "AUC": L.roc_auc(yy, ss),
                                 "검사축소율(Recall 0.85)": rr["r_reduction"], "Recall": pm["recall"],
                                 "Precision": pm["precision"], "검사축소율": pm["reduction"]})
        else:
            for x in D["record"]["byh"].to_dict("records"):
                byh_rows.append({"판": nm, "보고 이름": labels[nm], "자료": "판 기록(h_metrics.csv test 행)", **x})
    comp = pd.DataFrame(rows)
    fr = comp[comp["판"] == final].iloc[0]
    for c in ("PR-AUC(구간 가중)", "PR-AUC(60일 통)", "AUC", "검사축소율(Recall 0.85)"):
        comp[f"이 판 − 최종 {c}"] = comp[c].astype(float) - float(fr[c])     # [A] '단독 − 최종' 과 같은 부호
    keep = ["판", "보고 이름", "역할", "자료", "Recall", "Precision", "F1 Score", "F2 Score", "MCC", "PR-AUC(구간 가중)",
            "PR-AUC(60일 통)", "AUC", "검사축소율", "오탐률", "검사축소율(Recall 0.85)", "Recall 0.85 지점 실제 Recall",
            "판정 기준값", "판정 기준값 출처", "TP", "FN", "FP", "TN", "쌍 수", "검출 쌍 수", "주석"]
    keep += [c for c in comp.columns if c.startswith("이 판 − 최종")]
    out.csv(comp[keep], "t6_candidates.csv")
    if combined:
        out.csv(comp.loc[~comp["판"].isin(combined), keep], "t6_candidates_11.csv")
    byh = pd.DataFrame(byh_rows)
    out.csv(byh, "t6_by_h.csv")
    fig = fig_by_h(plt, byh, final, None, {final: "최종 모델"})
    out.fig(fig, "f6_by_h.png")
    plt.close(fig)
    fig_notes = {}
    variants = [("13", cand, "f6_by_h_candidates.png")]
    if combined:
        variants.append(("11", [c for c in cand if c not in combined], "f6_by_h_candidates_11.png"))
    for vkey, vc, fname in variants:
        if not vc:
            continue
        # 검사축소율(Recall 0.85) 칸: Recall 0.85 지점에서 전부 검사가 되는 판(값 0 — 같은 확률 묶음)은 뺌, 판 기록만인 판은 값 없음
        skip = [c for c in vc if (overall[c].get("r_inspect_ratio") or 0) >= 1.0]
        norec = [c for c in vc if data[c]["record"] is not None]
        fig = fig_by_h(plt, byh, final, vc, {final: "최종 모델"}, skip_r085=skip, legend=CAND_LEGEND[vkey])
        out.fig(fig, fname)
        plt.close(fig)
        fig_notes[fname] = {
            "후보 선": [labels[c] for c in vc],
            "범례": CAND_LEGEND[vkey],
            "검사축소율(Recall 0.85) 칸에서 뺀 판(Recall 0.85 지점에서 전부 검사 — 값 0)": [labels[c] for c in skip],
            "검사축소율(Recall 0.85) 값이 없는 판(판 기록만 — PR-AUC 칸에만 그림)": [labels[c] for c in norec]}
        if skip or norec:
            log(f"{fname} — 검사축소율(Recall 0.85) 칸에서 뺀 판 {[labels[c] for c in skip]}, "
                f"값 없는 판(판 기록만) {[labels[c] for c in norec]}")

    # ---- 월별(d 의 달 = [A] 제조월 자리, 참고로 T 의 달). d 는 시료 기준일(mnfctur_de 그대로 — 기준일 유형이 의뢰일·제조일·
    #      선적일로 섞임, MAP [확인 필요]) 이라 표 머리는 '시료 기준일(d) 달'. '주석' = 그 달이 국내·해외 중 하나만이거나, h 1~60 중
    #      일부만이거나, (d 표만) 시료마다 h 일부만 채점되거나(시료당 쌍 수 < 60 — 채점 범위 처음·끝 근처 달), 그 달의 일부 날짜만인
    #      경우(덜 찬 달 제외·채점 범위 끝 때문 — 값에서 계산). [A] 제조월 표는 모든 달이 시료마다 선행일수 60개라 이런 달이 없음
    inc_set = set(incomplete)
    for key, fname, col in (("d_days", "t6_monthly_d.csv", "시료 기준일(d) 달"),
                            ("T_days", "t6_monthly_T.csv", "예측기준일(T) 달")):
        kd = ft[key].to_numpy()
        mon = L.month_str(kd)
        rows = []
        for mth in sorted(set(mon)):
            m = mon == mth
            sub = ft[m]
            r = L.scope_row(mt, sub["y"], sub["pred"], sub["h"], sub["u"].to_numpy(), fthr, band=True)
            nk, npk = keys_count(sub)
            days = kd[m].astype(np.int64)
            dmin, dmax = np.datetime64(int(days.min()), "D"), np.datetime64(int(days.max()), "D")
            first = np.datetime64(mth, "M").astype("datetime64[D]")
            last = (np.datetime64(mth, "M") + np.timedelta64(1, "M")).astype("datetime64[D]") - np.timedelta64(1, "D")
            hmin, hmax = int(sub["h"].min()), int(sub["h"].max())
            routes = set(sub["src_route"].astype(str))
            pps = r["n_pairs"] / nk if nk else math.nan            # 시료당 쌍 수(d 표에서만 뜻이 있음 — 60 이면 모든 시료가 h 1~60)
            note = []
            if routes == {"domestic"}:
                note.append("국내만" + ("(해외는 덜 찬 달이라 뺌)" if ("overseas", mth) in inc_set and key == "d_days" else ""))
            elif routes == {"overseas"}:
                note.append("해외만")
            if (hmin, hmax) != (1, L.H_MAX):
                note.append(f"h {hmin}~{hmax}")
            if key == "d_days" and nk and r["n_pairs"] < L.H_MAX * nk:
                note.append(f"시료마다 h 일부(시료당 쌍 {pps:.1f})")
            if dmin > first or dmax < last:
                note.append(f"그 달 {dmin} ~ {dmax} 만")
            row = {col: mth, "쌍 수": r["n_pairs"], "검출 쌍 수": r["n_pos_pairs"],
                   "쌍 검출률": r["pos_rate"], "AUC": r.get("auc"), "PR-AUC(60일 통)": r.get("pr_auc_pooled"),
                   "PR-AUC(구간 가중)": r.get("pr_auc_band"), "Recall": r.get("recall"),
                   "Precision": r.get("precision"), "검사축소율": r.get("reduction"),
                   "검사축소율(Recall 0.85)": r.get("r_reduction"), "시료 수": nk, "검출 시료 수": npk}
            if key == "d_days":
                row["시료당 쌍 수"] = pps
            row.update({"h 수": int(sub["h"].nunique()), "h 범위": f"{hmin}~{hmax}",
                        "그 달 안 날짜 범위": f"{dmin} ~ {dmax}", "주석": ", ".join(note)})
            rows.append(row)
        mdf = pd.DataFrame(rows)
        out.csv(mdf, fname)
        if key == "d_days":
            fig = fig_monthly(plt, mdf, col)
            out.fig(fig, "f6_monthly.png")
            plt.close(fig)

    # ---- 연도별 후향 검증(fold 1~3) · 판별 val/test 요약
    # 'val_threshold_metrics': false 인 판(2차 사슬 부스팅 — 판정 기준값을 교차 N 이 아닌 공통 N 예측(pred_thr_*)으로 정한 판)은
    # val 의 판정 기준값 지표(Recall·Precision·검사축소율 등)를 비움 — CV 예측(교차 N)에 공통 N 기준값을 대면 판 기록과 다른 값이 됨.
    thr_cols = ("TP", "FN", "FP", "TN", "Recall", "Precision", "F1 Score", "F2 Score", "MCC", "검사축소율", "오탐률",
                "검사 대상 비율", "검사 제외 중 검출 비율", "Recall(구간 가중)", "판정 기준값")

    def blank_thr(d: dict, run: dict) -> dict:
        if run.get("val_threshold_metrics", True) is False:
            for c in thr_cols:
                if c in d:
                    d[c] = math.nan
        return d

    # t6_runs_val_test.csv 의 val 줄(엑셀 단계별_val_test_지표 '읽는 법'과 같은 집계):
    #   순위 지표(PR-AUC 구간 가중·60일 통·AUC·검사축소율(Recall 0.85)) = fold 1~3 각각 계산한 값의 평균 — 판 기록
    #     cv_band_weighted·cv_pooled(lst/evaluate.score_cv: fold 별 값의 평균)와 같은 방법·같은 값(checks.json 대조)
    #   판정 지표(Recall·Precision·F1·F2·MCC·검사축소율·오탐률·TP·FN·FP·TN 등) = fold 1~3 쌍을 합쳐 판정 기준값에서 셈
    #     (판정 기준값을 정한 쌍과 같음 — 판 기록 threshold 와 같은 방법)
    rank_cols = ("PR-AUC(구간 가중)", "PR-AUC(60일 통)", "AUC", "검사축소율(Recall 0.85)")
    rank_keys = ("pr_auc_band", "pr_auc_pooled", "auc", "r_reduction")
    rank_note_val = "fold 1~3 각각 계산한 값의 평균(판 기록 cv_band_weighted·cv_pooled 와 같은 방법)"
    thr_note_val = "fold 1~3 쌍을 합쳐 판정 기준값에서 셈(판정 기준값을 정한 쌍과 같음)"
    note_test = "평가 쌍 전체(덜 찬 달 쌍 뺌)"
    rows, rows_vt = [], []
    # 단계 표 대상 = 역할 final·stage 판 + stage_label 이 있는 판(후보 중 2차 1위 3-0-LSTM). 그 밖 후보(결합 2개 포함)의 줄은
    # 후보 표(t6_candidates*)에만 — 단계 표는 Q1(13구조/11구조)과 무관하게 같음
    stage_runs = [r for r in runs if r.get("role") in ("final", "stage") or r.get("stage_label")]
    for run in stage_runs:
        nm = run["name"]
        D = data[nm]
        if len(D["val"]) == 3:
            fold_r = {}
            for f in L.CV_FOLDS:
                v = D["val"][f]
                r = L.scope_row(mt, v["y"], v["pred"], v["h"], v["u"].to_numpy(), D["thr"])
                fold_r[f] = r
                tr_end, s0, s1 = L.SPLIT_DATES[f]
                nk, npk = keys_count(v)
                rows.append(blank_thr({"판": nm, "보고 이름": slabels[nm], "fold": f, "학습 시료 기준일": f"~ {tr_end}",
                                       "검증 예측기준일 범위": f"{s0} ~ {s1}", **row_ko(r), "시료 수": nk,
                                       "검출 시료 수": npk}, run))
            rank = {c: float(np.mean([fold_r[f][k] for f in L.CV_FOLDS])) for c, k in zip(rank_cols, rank_keys)}
            yv = np.concatenate([D["val"][f]["y"].to_numpy() for f in L.CV_FOLDS])
            sv = np.concatenate([D["val"][f]["pred"].to_numpy() for f in L.CV_FOLDS])
            tp, fn, fp, tn = L.confusion(yv, sv, D["thr"])
            pooled = {**L.point_metrics(tp, fn, fp, tn), "n_pairs": int(yv.size), "n_pos_pairs": int(yv.sum()),
                      "pos_rate": float(yv.mean()), "threshold": float(D["thr"])}
            del yv, sv
            rows_vt.append(blank_thr({"판": nm, "보고 이름": slabels[nm], "자료": "val", "순위 지표 집계": rank_note_val,
                                      **rank, "판정 지표 집계": thr_note_val, **row_ko(pooled)}, run))
        if D["test"] is not None or D["record"] is not None:
            if D["test"] is not None:
                t = D["test"]
                rk = row_ko(L.scope_row(mt, t["y"], t["pred"], t["h"], t["u"].to_numpy(), D["thr"]))
                nt = note_test
            else:
                rk = row_ko(D["record"]["row"])
                nt = "판 기록(test_scores.json — 예측 파일 없음: AUC·검사축소율(Recall 0.85) 없음)"
            rows_vt.append({"판": nm, "보고 이름": slabels[nm], "자료": "test", "순위 지표 집계": nt,
                            **{c: rk[c] for c in rank_cols}, "판정 지표 집계": nt,
                            **{k: v for k, v in rk.items() if k not in rank_cols}})
    if rows:
        out.csv(pd.DataFrame(rows), "t6_cv_folds.csv")
    out.csv(pd.DataFrame(rows_vt), "t6_runs_val_test.csv")
    if baseline:            # Q2 — '과거 검출률만' 줄을 뺀 판(결정 전이라 둘 다)
        if rows:
            cvf = pd.DataFrame(rows)
            out.csv(cvf[~cvf["판"].isin(baseline)], "t6_cv_folds_nobase.csv")
        rvt = pd.DataFrame(rows_vt)
        out.csv(rvt[~rvt["판"].isin(baseline)], "t6_runs_val_test_nobase.csv")

    info = {"what": "제6절 표·그림 계산(로컬, 학습·추론 없음)", "finished": _dt.datetime.now().isoformat(timespec="seconds"),
            "seconds": round(time.time() - t_all, 1), "config": str(Path(args.config).resolve()),
            "config_md5": L.file_md5(args.config), "final": final, "runs": info_runs,
            "inputs_md5": {k: L.file_md5(cfg[k]) for k in ("samples", "incomplete")},
            "code_root": cfg["code_root"], "code_md5": code_md5_now, "code_md5_expected": cfg.get("code_md5_expected"),
            "code_files_md5_lf": code_files_md5, "metrics_py_md5_lf": code_files_md5["lst/metrics.py"],
            "figure_notes": fig_notes, "combined": sorted(combined), "baseline": sorted(baseline),
            "stage_table_runs": [r["name"] for r in stage_runs],
            "cal_edges": edges, "incomplete": incomplete, "tol": args.tol,
            "env": env_versions(),
            "scripts_md5": {n: L.file_md5(HERE / n) for n in ("sec6_calc.py", "sec6_lib.py")},
            "written": out.written + ["run_info.json"]}
    out.json(info, "run_info.json")
    log(f"끝 — {len(out.written)}개 파일, {time.time() - t_all:.0f}초 → {out.dir}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

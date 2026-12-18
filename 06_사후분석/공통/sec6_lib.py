# -*- coding: utf-8 -*-
"""sec6_lib.py — 제6절(모델 검증 및 성능평가) 표·그림 계산 공통 함수.

쓰는 곳
- 로컬 sec6_calc.py: 최종 판·후보 판·단계 판 예측 파일 → 표(CSV)·그림(PNG).
- 서버 cand_predict.py: 13구조 후보 판 test 다시 예측 뒤 [A] 후보 비교표 지표.
표준 라이브러리 + numpy·pandas·scikit-learn 만 씀(서버 venv 파이썬 3.12·로컬 py -3 3.14 둘 다). 이 파일은 읽기만 하고
어디에도 쓰지 않음(쓰기는 부르는 스크립트가 함).

지표 정의(이 파일이 정하는 것)
- PR-AUC: 프로젝트 코드 lst/metrics.py 를 파일 경로로 불러 그대로 씀(load_project_metrics) — 사다리꼴(trapz),
  같은 확률은 u_tie(lst/hassign.py u_tie_many)로 풀어 쌍마다 한 점. '구간 가중' = h 1~20·21~40·41~60 구간 평균을
  0.5·0.3·0.2 로 가중(보고 주 지표), '60일 통' = 범위 안 모든 (시료, h) 쌍을 한 번에. AP(평균 정밀도)는 쓰지 않음.
- 그 밖은 [A](아플라톡신 개별 보고서 v20) 제6절 '평가지표' 표 정의 그대로:
    Recall = TP ÷ (TP+FN), Precision = TP ÷ (TP+FP), 검사축소율 = TN ÷ (TP+FP+FN+TN), 오탐률 = FP ÷ (FP+TN),
    F1·F2 = Fβ = (1+β²)·Precision·Recall ÷ (β²·Precision + Recall),
    MCC = (TP·TN − FP·FN) ÷ √[(TP+FP)(TP+FN)(TN+FP)(TN+FN)] (곱이 0 이면 정의 안 됨 → 빈칸),
    AUC(ROC-AUC) = ROC 곡선 아래 면적(sklearn roc_auc_score — 같은 확률 쌍은 반으로 셈, u_tie 풀기 없음),
    검사축소율(Recall 0.85) = Recall ≥ 0.85 를 만족하는 가장 높은 임계값에서의 검사축소율.
- [A] 표에 없는 보조 칸(정의는 sec6_calc METRIC_DEFS 에도 적음): 검사 대상 비율 = (TP+FP) ÷ 전체, 검사 제외 중 검출 비율 =
  FN ÷ (FN+TN), Recall(구간 가중) = 선행일수 h 마다 판정 기준값에서의 Recall → h 1~20·21~40·41~60 구간 평균을 0.5·0.3·0.2
  로 가중(lst/metrics recall_by_h·band_weighted).
- 판정 방향: 예측 확률 ≥ 판정 기준값이면 검사 대상(양성 판정) — lst/metrics.threshold_metrics 와 같음.

구현 세부(정한 것 — 보고서·MAP 에 적음)
 (a) 검사축소율(Recall 0.85)의 '임계값'은 예측 확률 값 묶음 단위(같은 확률은 함께 검사 대상)로 봄: 확률 큰 묶음부터
     누적해 처음으로 TP × 100 ≥ 85 × 검출 수(정수 비교)가 되는 묶음의 값이 그 임계값. 그때 TN = 불검출 − 누적 FP.
 (b) 다른 목표 재현율의 판정 기준값(재현율 0.90 시험 등)은 프로젝트 규칙(lst/metrics.select_threshold —
     Recall ≥ 목표인 값 중 Precision(4자리) 최대 → Recall(4자리) 최대 → 큰 값)을 목표만 바꿔 같은 방법으로 정함.
     목표 0.8 이면 프로젝트 함수를 그대로 부름.
 (c) 그림용 곡선: 정밀도-재현율 곡선 = PR-AUC 와 같은 점(동점 풀기 점수로 precision_recall_curve), 재현율별
     검사축소율 곡선 = (a) 의 값 묶음마다 (재현율, 검사축소율). 그림 점은 많으면 균등 간격으로 줄임(값은 그대로).
 (d) 예측 확률 구간(보정 표) 경계 기본값 = 0·0.001·0.002·0.005·0.01·0.02·0.05·0.10(그 이상 한 구간) — model 묶음 M24
     (같은 자리 [A] 5절 (6) 표, 같은 최종 판 평가 예측)와 같은 경계로 맞춤(11-19). [A] 의 경계(0.02~0.40)는 검출률 6.1%
     자료용이라 리스테리아(쌍 검출률 약 0.3%)에 맞지 않아 바꾼 값 — 출처 없음(MAP [확인 필요] 2). 인자로 바꿀 수 있음.
     구간 이름은 소수 둘째 자리까지는 채워 씀(0.1 → '0.10', M24 표기와 같음).
"""
from __future__ import annotations

import hashlib
import importlib.util
import math
import sys
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

H_MAX = 60
CV_FOLDS = ("fold1", "fold2", "fold3")
TEST_FOLD = "refit"
ROUTES = ("domestic", "overseas")
ROUTE_KO = {"all": "전체", "domestic": "국내", "overseas": "해외"}

# lst/folds.py SPLITS 와 같은 값(1970-01-01 기준 일수로 바꿔 씀) — check_split_table 이 프로젝트 파일과 대조
SPLIT_DATES = {
    "fold1": ("2022-06-30", "2022-07-01", "2023-05-01"),
    "fold2": ("2023-06-30", "2023-07-01", "2024-05-01"),
    "fold3": ("2024-06-30", "2024-07-01", "2025-05-01"),
    "refit": ("2025-06-30", "2025-07-01", "2026-05-01"),
}
TEST_D_RANGE = ("2025-07-01", "2026-06-30")            # lst/folds.py refit test_start·test_end(평가 기간 — 시료 기준일 d)
TEST_TAIL_MONTHS = ("2026-04", "2026-05", "2026-06")   # lst/folds.py 덜 찬 달 대상
CAL_EDGES_DEFAULT = (0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.10)   # model 묶음 M24 와 같은 경계(구현 세부 d)

# 프로젝트 파일 기대 md5(줄바꿈 LF 로 맞춘 뒤 — lst/config.code_md5 와 같은 방법). 다르면 멈춤.
EXPECT_MD5_LF = {
    "lst/metrics.py": "33a7bc0dc1ad15dc49e5fa44e978825d",
}


class Sec6Error(RuntimeError):
    pass


def day(s: str) -> int:
    return int(np.datetime64(s, "D").astype(np.int64))


def split_bounds(split: str) -> tuple[int, int, int]:
    """(train 끝, 채점 T 시작, 채점 T 끝) — 1970-01-01 기준 일수."""
    a, b, c = SPLIT_DATES[split]
    return day(a), day(b), day(c)


def test_d_range() -> tuple[int, int]:
    """평가 기간(시료 기준일 d, 처음·끝 포함) — lst/folds.py refit test_start·test_end(check_split_table 이 대조)."""
    return day(TEST_D_RANGE[0]), day(TEST_D_RANGE[1])


def md5_lf(path) -> str:
    return hashlib.md5(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def file_md5(path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


# ================================================================ 프로젝트 지표 코드 불러오기
def _load_file_module(name: str, path: Path):
    sp = importlib.util.spec_from_file_location(name, str(path))
    if sp is None or sp.loader is None:
        raise Sec6Error(f"모듈을 못 부름: {path}")
    mod = importlib.util.module_from_spec(sp)
    sys.modules[name] = mod
    sp.loader.exec_module(mod)
    return mod


def load_project_metrics(code_root) -> tuple:
    """코드 사본의 lst/metrics.py·lst/hassign.py 를 파일 경로로 불러 (metrics, hassign) 를 돌려줌.
    lst 패키지 전체를 import 하지 않음(무거운 모듈을 부르지 않게). metrics.py 는 기대 md5 와 대조, folds.py 의
    SPLITS 날짜는 SPLIT_DATES 와 대조(글자 그대로 찾음)."""
    root = Path(code_root)
    mp, hp, fp = root / "lst" / "metrics.py", root / "lst" / "hassign.py", root / "lst" / "folds.py"
    for p in (mp, hp, fp):
        if not p.is_file():
            raise Sec6Error(f"코드 사본에 파일 없음: {p}")
    for rel, want in EXPECT_MD5_LF.items():
        got = md5_lf(root / rel)
        if got != want:
            raise Sec6Error(f"{rel} md5 {got} ≠ 기대 {want} — 지표 정의가 다른 코드일 수 있음")
    check_split_table(fp)
    mt = _load_file_module("sec6_lst_metrics", mp)
    ha = _load_file_module("sec6_lst_hassign", hp)
    if getattr(mt, "BANDS", None) != ((1, 20, 0.5), (21, 40, 0.3), (41, 60, 0.2)):
        raise Sec6Error("lst/metrics.py BANDS 가 0.5·0.3·0.2 구간이 아님")
    return mt, ha


def check_split_table(folds_py: Path) -> None:
    """lst/folds.py 의 SPLITS 줄에 SPLIT_DATES 날짜가 그대로 있는지(분할 정의를 따로 적어 둔 것이 같은지)."""
    txt = Path(folds_py).read_text(encoding="utf-8")
    for sp, (a, b, c) in SPLIT_DATES.items():
        want = f'"{sp}": Split("{sp}", day("{a}"), day("{b}"), day("{c}")'
        if want not in txt:
            raise Sec6Error(f"lst/folds.py SPLITS 에 '{want}' 가 없음 — 분할 날짜가 다름")
    want = f'test_start=day("{TEST_D_RANGE[0]}"), test_end=day("{TEST_D_RANGE[1]}")'
    if want not in txt:
        raise Sec6Error(f"lst/folds.py refit 에 '{want}' 가 없음 — 평가 기간이 다름")
    if 'TEST_TAIL_MONTHS = ("2026-04", "2026-05", "2026-06")' not in txt:
        raise Sec6Error("lst/folds.py 덜 찬 달 대상 달이 다름")


# ================================================================ 기본 계산
def as_y(y) -> np.ndarray:
    a = np.asarray(y)
    if a.size and not np.isin(a, (0, 1)).all():
        raise Sec6Error("y 는 0/1 만")
    return a.astype(np.int64)


def as_s(s) -> np.ndarray:
    a = np.asarray(s, dtype=np.float64)
    if not np.isfinite(a).all():
        raise Sec6Error("예측값에 NaN·inf")
    return a


def confusion(y, s, thr: float) -> tuple[int, int, int, int]:
    y = as_y(y)
    s = as_s(s)
    pred = s >= float(thr)
    tp = int(((y == 1) & pred).sum())
    fn = int(((y == 1) & ~pred).sum())
    fp = int(((y == 0) & pred).sum())
    tn = int(((y == 0) & ~pred).sum())
    return tp, fn, fp, tn


def _div(a, b) -> float:
    return float(a) / float(b) if b else math.nan


def point_metrics(tp: int, fn: int, fp: int, tn: int) -> dict:
    """[A] 정의의 판정 지표. 분모 0 → NaN. F 값은 P·R 중 NaN 이면 NaN, P = R = 0 이면 0(lst/metrics._prf 와 같음)."""
    n = tp + fn + fp + tn
    recall = _div(tp, tp + fn)
    precision = _div(tp, tp + fp)

    def fbeta(b2):
        if math.isnan(recall) or math.isnan(precision):
            return math.nan
        if precision + recall == 0:
            return 0.0
        return (1 + b2) * precision * recall / (b2 * precision + recall)

    den = float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn)
    mcc = (float(tp) * tn - float(fp) * fn) / math.sqrt(den) if den > 0 else math.nan
    return {"tp": tp, "fn": fn, "fp": fp, "tn": tn, "n": n,
            "recall": recall, "precision": precision, "f1": fbeta(1.0), "f2": fbeta(4.0), "mcc": mcc,
            "reduction": _div(tn, n),                      # 검사축소율
            "fpr": _div(fp, fp + tn),                      # 오탐률
            "inspect_ratio": _div(tp + fp, n),             # 검사 대상 비율
            "pos_rate_in_excluded": _div(fn, fn + tn)}     # 검사 제외로 판정된 쌍 중 실제 검출 비율


def roc_auc(y, s) -> float:
    from sklearn.metrics import roc_auc_score

    y = as_y(y)
    if y.size == 0 or y.sum() == 0 or y.sum() == y.size:
        return math.nan
    return float(roc_auc_score(y, as_s(s)))


def value_groups(y, s) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """같은 확률 묶음(큰 값부터)의 (값, 누적 TP, 누적 FP) — lst/metrics.threshold_candidates 와 같은 방법."""
    y = as_y(y)
    s = as_s(s)
    order = np.argsort(-s, kind="stable")
    ss, ys = s[order], y[order]
    last = np.flatnonzero(np.r_[ss[1:] != ss[:-1], True])
    tp = np.cumsum(ys)[last]
    fp = (last + 1) - tp
    return ss[last], tp, fp


def reduction_at_recall(y, s, num: int = 85, den: int = 100) -> dict:
    """구현 세부 (a): Recall ≥ num/den 을 만족하는 가장 높은 임계값에서의 검사축소율 등."""
    y = as_y(y)
    P = int(y.sum())
    N = int(y.size)
    neg = N - P
    if P == 0 or neg == 0:
        return {"r_target": num / den, "r_threshold": math.nan, "r_recall": math.nan, "r_precision": math.nan,
                "r_reduction": math.nan, "r_inspect_ratio": math.nan}
    vals, tp, fp = value_groups(y, s)
    ok = np.flatnonzero(tp * den >= num * P)
    i = int(ok[0])
    TP, FP = int(tp[i]), int(fp[i])
    return {"r_target": num / den, "r_threshold": float(vals[i]), "r_recall": TP / P, "r_precision": TP / (TP + FP),
            "r_reduction": (neg - FP) / N, "r_inspect_ratio": (TP + FP) / N}


def _round4_units(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """num/den 을 소수 4자리 사사오입한 값 × 10^4(정수) — lst/metrics._ratio_round4_units 와 같은 식."""
    num = num.astype(np.int64)
    den = den.astype(np.int64)
    scale = 10 ** 4
    return (2 * scale * num + den) // (2 * den)


def select_threshold_at(mt, y, s, num: int, den: int) -> dict:
    """구현 세부 (b): Recall ≥ num/den(정수 비교) 중 Precision(4자리) 최대 → Recall(4자리) 최대 → 큰 값.
    num/den = 4/5 면 프로젝트 함수(mt.select_threshold) 그대로."""
    y = as_y(y)
    if (num, den) == (4, 5):
        return dict(mt.select_threshold(y, s))
    n_pos = int(y.sum())
    if n_pos == 0:
        raise Sec6Error("검출 0건 — 판정 기준값을 정할 수 없음")
    thr, tp, fp = mt.threshold_candidates(y, s)
    idx = np.flatnonzero(den * tp >= num * n_pos)
    p4 = _round4_units(tp[idx], tp[idx] + fp[idx])
    r4 = _round4_units(tp[idx], np.full(idx.shape, n_pos))
    best = np.lexsort((thr[idx], r4, p4))[-1]
    i = idx[best]
    return {"threshold": float(thr[i]), "tp": int(tp[i]), "fp": int(fp[i]),
            "recall": float(tp[i] / n_pos), "precision": float(tp[i] / (tp[i] + fp[i]))}


def u_tie(ha, keys, h) -> np.ndarray:
    return ha.u_tie_many(list(map(str, keys)), [int(x) for x in np.asarray(h)])


# ================================================================ 범위(scope) 지표 한 줄
def scope_row(mt, y, s, h, u, thr: float, *, r085: bool = True, band: bool = True) -> dict:
    """한 범위(전체·국내·해외·달·h·fold 등)의 지표 한 줄. y·s·h·u 는 같은 길이."""
    y = as_y(y)
    s = as_s(s)
    out = {"n_pairs": int(y.size), "n_pos_pairs": int(y.sum()),
           "pos_rate": _div(int(y.sum()), int(y.size))}
    if y.size == 0:
        return out
    tp, fn, fp, tn = confusion(y, s, thr)
    out.update(point_metrics(tp, fn, fp, tn))
    out["threshold"] = float(thr)
    out["auc"] = roc_auc(y, s)
    out["pr_auc_pooled"] = mt.pr_auc(y, s, u) if 0 < y.sum() < y.size else math.nan
    if band:
        hh = np.asarray(h, dtype=np.int64)
        out["pr_auc_band"] = mt.pr_auc_band_weighted(y, s, hh, u)
        out["recall_band"] = mt.band_weighted(mt.recall_by_h(y, s, hh, thr))
    if r085:
        out.update(reduction_at_recall(y, s, 85, 100))
    return out


# ================================================================ 곡선·보정·묶음
def downsample_idx(n: int, k: int = 4000) -> np.ndarray:
    if n <= k:
        return np.arange(n)
    return np.unique(np.r_[np.linspace(0, n - 1, k).round().astype(np.int64), 0, n - 1])


def pr_curve_points(mt, y, s, u) -> pd.DataFrame:
    """구현 세부 (c): PR-AUC 와 같은 점(동점 풀기 점수)으로 정밀도-재현율 곡선."""
    from sklearn.metrics import precision_recall_curve

    sc = mt.tie_broken_scores(as_s(s), u)
    p, r, _ = precision_recall_curve(as_y(y), sc, drop_intermediate=False)
    idx = downsample_idx(p.size)
    return pd.DataFrame({"recall": r[idx], "precision": p[idx]})


def reduction_curve_points(y, s) -> pd.DataFrame:
    """구현 세부 (c): 값 묶음마다 (임계값, 재현율, 검사축소율)."""
    y = as_y(y)
    P = int(y.sum())
    N = int(y.size)
    vals, tp, fp = value_groups(y, s)
    rec = tp / P
    red = ((N - P) - fp) / N
    idx = downsample_idx(vals.size)
    return pd.DataFrame({"threshold": vals[idx], "recall": rec[idx], "reduction": red[idx]})


def edge_label(x: float) -> str:
    """구간 경계 표기 — 소수 둘째 자리까지는 채움(0.1 → '0.10', 0.005 → '0.005'; model 묶음 M24 표기와 같음)."""
    s = f"{float(x):g}"
    if "e" not in s and len(s.partition(".")[2]) < 2:
        s = f"{float(x):.2f}"
    return s


def calibration_table(y, s, edges: Sequence[float] = CAL_EDGES_DEFAULT) -> pd.DataFrame:
    """예측 확률 구간별 쌍 수·평균 예측·실제 검출률(구간 = [하한, 상한), 마지막 = 하한 이상)."""
    y = as_y(y)
    s = as_s(s)
    e = list(map(float, edges))
    if e[0] != 0.0 or any(b <= a for a, b in zip(e, e[1:])):
        raise Sec6Error(f"구간 경계는 0 에서 시작해 커져야 함: {e}")
    rows = []
    for i, lo in enumerate(e):
        hi = e[i + 1] if i + 1 < len(e) else None
        m = (s >= lo) & ((s < hi) if hi is not None else True)
        if i == 0:
            label = f"{edge_label(hi)} 미만"
        elif hi is None:
            label = f"{edge_label(lo)} 이상"
        else:
            label = f"{edge_label(lo)}~{edge_label(hi)}"
        n = int(m.sum())
        rows.append({"bin": label, "lower": lo, "upper": hi, "n_pairs": n, "n_pos_pairs": int(y[m].sum()),
                     "mean_pred": float(s[m].mean()) if n else math.nan,
                     "actual_rate": float(y[m].mean()) if n else math.nan})
    out = pd.DataFrame(rows)
    if int(out["n_pairs"].sum()) != int(y.size):
        raise Sec6Error("보정 표 구간 합 ≠ 쌍 수")
    return out


# ================================================================ 예측 표 → 쌍 표
def pairs_from_pred(pred: pd.DataFrame, samples: pd.DataFrame, split: str) -> pd.DataFrame:
    """예측 표(lims_data_key·h·fold·pred) + 시료 표(lims_data_key·y·d·src_route·…) → 쌍 표.
    점검: 칼럼·fold·h 범위·키 중복·시료 표에 없는 키·T 가 채점 범위 안·d 가 train 끝 뒤."""
    need = ("lims_data_key", "h", "fold", "pred")
    miss = [c for c in need if c not in pred.columns]
    if miss:
        raise Sec6Error(f"예측 칼럼 없음: {miss}")
    if (pred["fold"].astype(str) != split).any():
        raise Sec6Error(f"예측 fold 칼럼이 {split} 아님")
    df = pred[list(need)].copy()
    df["lims_data_key"] = df["lims_data_key"].astype(str)
    df["h"] = df["h"].astype(np.int64)
    if df["h"].min() < 1 or df["h"].max() > H_MAX:
        raise Sec6Error("h 는 1~60")
    if df.duplicated(["lims_data_key", "h"]).any():
        raise Sec6Error(f"{split}: (lims_data_key, h) 중복")
    m = df.merge(samples, on="lims_data_key", how="left", validate="many_to_one")
    if m["y"].isna().any():
        raise Sec6Error(f"{split}: 시료 표에 없는 키 {int(m['y'].isna().sum())}쌍")
    return _finish_pairs(m, split)


def _finish_pairs(m: pd.DataFrame, split: str) -> pd.DataFrame:
    tr_end, s0, s1 = split_bounds(split)
    d = m["d"].to_numpy().astype("datetime64[D]").astype(np.int64)
    T = d - m["h"].to_numpy(dtype=np.int64)
    if ((T < s0) | (T > s1)).any():
        raise Sec6Error(f"{split}: 채점 범위 밖 T 쌍")
    if (d <= tr_end).any():
        raise Sec6Error(f"{split}: 채점 쌍이 train 기간 시료")
    m = m.copy()
    m["d_days"] = d
    m["T_days"] = T
    m["y"] = m["y"].astype(np.int64)
    m["pred"] = m["pred"].astype(np.float64)
    m["fold"] = split
    if not np.isfinite(m["pred"].to_numpy()).all():
        raise Sec6Error(f"{split}: 예측에 NaN·inf")
    return m.reset_index(drop=True)


def expand_sample_level(sp: pd.DataFrame, samples: pd.DataFrame, split: str, value_col: str = "p_hat") -> pd.DataFrame:
    """시료 단위 예측(모든 h 같은 값 — 기준 줄 '과거 검출률만')을 그 split 채점 쌍으로 펼침
    (lst/evaluate.expand_sample_preds 와 같은 쌍: T = d − h ∈ 채점 범위)."""
    if sp["lims_data_key"].duplicated().any():
        raise Sec6Error(f"{split}: 시료 예측 키 중복")
    lut = pd.Series(sp[value_col].to_numpy(dtype=np.float64), index=sp["lims_data_key"].astype(str))
    tr_end, s0, s1 = split_bounds(split)
    keys = samples["lims_data_key"].astype(str).to_numpy()
    d = samples["d"].to_numpy().astype("datetime64[D]").astype(np.int64)
    parts = []
    for h in range(1, H_MAX + 1):
        idx = np.flatnonzero((d - h >= s0) & (d - h <= s1))
        if idx.size == 0:
            continue
        v = lut.reindex(keys[idx]).to_numpy()
        if np.isnan(v).any():
            raise Sec6Error(f"{split} h{h}: 시료 예측 없는 채점 시료 {int(np.isnan(v).sum())}개")
        parts.append(pd.DataFrame({"lims_data_key": keys[idx], "h": np.full(idx.size, h, np.int64),
                                   "fold": split, "pred": v}))
    pred = pd.concat(parts, ignore_index=True)
    return pairs_from_pred(pred, samples, split)


def incomplete_mask(pairs: pd.DataFrame, incomplete: Iterable[tuple[str, str]]) -> np.ndarray:
    """덜 찬 달((src_route, 'YYYY-MM' — d 의 달)) 쌍 = True — test 채점에서 빼는 쌍(lst/folds.incomplete_pair_mask)."""
    ym = pd.Series(pairs["d_days"].to_numpy().astype("datetime64[D]")).dt.strftime("%Y-%m").to_numpy()
    route = pairs["src_route"].astype(str).to_numpy()
    bad = np.zeros(len(pairs), dtype=bool)
    for r, mth in incomplete:
        if mth not in TEST_TAIL_MONTHS:
            raise Sec6Error(f"덜 찬 달 대상은 test 끝 3개월만: {mth}")
        bad |= (route == r) & (ym == mth)
    return bad


def month_str(days: np.ndarray) -> np.ndarray:
    return pd.Series(np.asarray(days).astype("datetime64[D]")).dt.strftime("%Y-%m").to_numpy()

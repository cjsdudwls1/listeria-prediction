# -*- coding: utf-8 -*-
"""SHAP 그림 해석용 확인(Word 자료 'SHAP 그림 해석'의 순위 상관 숫자, 로컬, 계산만).

SHAP 그림 상위 20개 변수마다, 그림 점 색과 같은 컬럼의 원래 단위 값과 그 변수의 SHAP(확률 단위, 컬럼 합)의 관계를
계산한 평가 쌍 중 그 변수 값이 있는 쌍에서 불검출 가중치를 반영해 잼.
- 가중 Spearman: 값과 SHAP 을 각각 가중 순위(값 순 누적 가중치의 가운데, 동점은 묶음 가중치의 가운데)로 바꾼 뒤
  그 두 순위의 가중 상관(불검출 가중치를 반영한 Spearman 순위 상관)
- 값 하위 25%·상위 25%(가중 분위수) 쌍의 가중 평균 SHAP
값은 반올림하지 않고 저장(Word 자료가 찍을 때 한 번만 반올림).

입력: --server (draw_compare.py 와 같은 서버 결과 폴더, shap/ 사용), --word (draw_compare.py 의 --out 폴더, compare_stats.json 사용)
출력: --word 폴더의 shap_direction_check.json
사용: python check_shap_dir.py --server out/server --word out/word
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ap = argparse.ArgumentParser()
ap.add_argument("--server", default=None, help="서버 결과 폴더(shap/ 가 있는 곳)")
ap.add_argument("--word", required=True, help="draw_compare.py 출력 폴더(compare_stats.json 이 있는 곳)")
args = ap.parse_args()
R6 = Path(__file__).resolve().parents[1]
SH = (Path(args.server).resolve() / "shap") if args.server else R6 / "02_재예측대조_SHAP_연구보고서" / "결과" / "shap"
OUT = Path(args.word).resolve()

st = json.loads((OUT / "compare_stats.json").read_text(encoding="utf-8"))
z = np.load(SH / "shap_arrays.npz", allow_pickle=False)
cols = [str(c) for c in z["columns"]]
w, y, fx, b = z["weight"].astype(float), z["y"].astype(int), z["fx"].astype(float), float(z["base_value"])
sc = pq.read_table(SH / "shap_columns.parquet", columns=["row"] + cols).to_pandas()
PHI = sc[cols].to_numpy(np.float64)
meta = pd.read_csv(SH / "summary_columns.csv").set_index("column").loc[cols]
idv, grp, var = meta["id"].astype(str), meta["group"].astype(str), meta["variable"].astype(str)
# 변수 묶음(draw_compare.py 와 같음): 범주 입력(CAT5)·시차(TIME)는 변수 하나씩, 그 밖은 등록부 그룹
gkey = np.where(idv.isin(["CAT5", "TIME"]).to_numpy(), var.to_numpy(), grp.to_numpy())
sig = lambda x: 0.5 * (1.0 + np.tanh(np.asarray(x) / 2.0))
# 확률 단위 환산(draw_compare.py 와 같음): 쌍마다 φ × (σ(f) − σ(기준값)) ÷ (f − 기준값)
gap = fx - b
s = np.where(np.abs(gap) > 1e-9, (sig(fx) - sig(b)) / np.where(np.abs(gap) > 1e-9, gap, 1.0), sig(b) * (1 - sig(b)))
PP = PHI * s[:, None]
vr = pq.read_table(SH / "values_raw.parquet").to_pandas()
assert (vr["row"].to_numpy() == sc["row"].to_numpy()).all()


def wrank(x, ww):
    """가중 순위: 값 순으로 정렬해 누적 가중치의 중간 값(동점은 묶음 가중치의 가운데)을 순위로 씀."""
    x = np.asarray(x, np.float64); ww = np.asarray(ww, np.float64)
    o = np.argsort(x, kind="mergesort"); xs, ws = x[o], ww[o]
    cut = np.r_[0, np.flatnonzero(np.diff(xs) != 0) + 1, len(xs)]
    cwb = np.r_[0.0, np.cumsum(ws)]
    rk = np.empty(len(xs))
    for a, e in zip(cut[:-1], cut[1:]):
        rk[a:e] = cwb[a] + (cwb[e] - cwb[a]) / 2.0
    out = np.empty(len(xs)); out[o] = rk
    return out


def wcorr(a, c, ww):
    ma, mc = np.average(a, weights=ww), np.average(c, weights=ww)
    return float(np.sum(ww * (a - ma) * (c - mc)) / np.sqrt(np.sum(ww * (a - ma) ** 2) * np.sum(ww * (c - mc) ** 2)))


res = []
for r in st["SHAP 그림 방법"]["변수별"]:
    if r["점 색 컬럼"] is None:
        continue
    col = [c for c in cols if c.endswith(":" + r["점 색 컬럼"])]
    k = gkey[cols.index(col[0])]          # 점 색 컬럼이 속한 변수 묶음
    g = PP[:, gkey == k].sum(1)
    v = vr[col[0]].to_numpy(np.float64)
    ok = np.isfinite(v)
    rho = wcorr(wrank(v[ok], w[ok]), wrank(g[ok], w[ok]), w[ok])
    # 가중 분위수: 아래 25% vs 위 25% 의 가중 평균 SHAP
    o = np.argsort(v[ok]); cw = np.cumsum(w[ok][o]) / w[ok].sum()
    lo, hi = o[cw <= 0.25], o[cw >= 0.75]
    gv, ww = g[ok], w[ok]
    res.append({"순위": r["순위"], "변수": r["변수"], "컬럼": r["점 색 컬럼"], "가중 Spearman(값,SHAP)": rho,
                "값 하위25% 평균 SHAP": float(np.average(gv[lo], weights=ww[lo])),
                "값 상위25% 평균 SHAP": float(np.average(gv[hi], weights=ww[hi])),
                "상위25% 값 하한": float(v[ok][o][np.searchsorted(cw, 0.75)]),
                "하위25% 값 상한": float(v[ok][o][np.searchsorted(cw, 0.25)])})
for x in res:
    print(x)
(OUT / "shap_direction_check.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

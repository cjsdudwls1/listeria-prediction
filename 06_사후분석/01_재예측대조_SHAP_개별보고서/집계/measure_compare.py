"""SHAP 크기 지표 세 가지 비교 — 같은 SHAP 출력에서 다시 계산만(재실행 없음).

A = 아플라톡신 v20 방식: 변수마다 쌍별 SHAP 합 → 확률 단위로 환산 → |·| 가중 평균, 채널 = 변수 값의 합,
    비중 = 채널 합 ÷ 전체 합. 확률 환산: 쌍마다 φ × (σ(f(x)) − σ(기준값)) ÷ (f(x) − 기준값) — 쌍 안 변수 비율은 그대로,
    합이 '예측 확률 − 기준 확률'(덧셈 잔차만큼 차이)이 되게(아플라톡신 원문: "한 건 안에서 변수 사이의 비율은 그대로 두고
    합이 '예측 확률 − 기준 확률'이 되도록 확률 단위로 환산함"). 원문은 Σφ 로 나누는지 f−기준값으로 나누는지 밝히지 않음 —
    여기서는 f(x) − 기준값(시그모이드 할선 기울기, 0 근처에서도 안정).
B = A 와 같되 로짓 단위(10-14 '행마다 더한 뒤 절댓값 평균'과 같은 꼴).
C = 지금 쓴 값: 로짓, 채널마다 쌍별 합의 RMS(표집 오차 보정).
표집 오차 바닥(평균 |SHAP| 이 오차로 부푸는 최대 크기) = 0.798 × √(가중 평균 e²) — 변수·채널마다 같이 적음.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

SHAP, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
z = np.load(SHAP / "shap_arrays.npz", allow_pickle=False)
cols = [str(c) for c in z["columns"]]
w, y, fx, b = z["weight"].astype(float), z["y"].astype(int), z["fx"].astype(float), float(z["base_value"])
E = z["noise_cols"].astype(float)
PHI = pq.read_table(SHAP / "shap_columns.parquet", columns=cols).to_pandas().to_numpy(np.float64)
pairs = pq.read_table(SHAP / "shap_pairs.parquet", columns=["src_route"]).to_pandas()
ov = pairs["src_route"].astype(str).eq("overseas").to_numpy()
meta = pd.read_csv(SHAP / "summary_columns.csv").set_index("column").loc[cols]
var = meta["variable"].astype(str).to_numpy()
ch = pd.read_csv(OUT.parent / "out" / "channel_map.csv", index_col=0)["channel"].reindex(cols).to_numpy()


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


gap = fx - b
s = np.where(np.abs(gap) > 1e-9, (sig(fx) - sig(b)) / np.where(np.abs(gap) > 1e-9, gap, 1.0), sig(b) * (1 - sig(b)))
vars_ = list(dict.fromkeys(var))
VP = np.stack([PHI[:, var == v].sum(1) for v in vars_], 1)          # 쌍 × 변수 (로짓)
VE = np.stack([E[:, var == v].sum(1) for v in vars_], 1)
vch = np.array([ch[var == v][0] for v in vars_])


def wmean(x, ww):
    return (ww[:, None] * x).sum(0) / ww.sum()


rows = []
subs = {"전체": (np.ones(len(y), bool), w), "국내": (~ov, w), "해외": (ov, w), "검출 쌍": (y == 1, np.ones(len(y)))}
res = {}
for name, (m, ww) in subs.items():
    wm = ww[m]
    for unit, scale in (("확률", s[m][:, None]), ("로짓", 1.0)):
        a = wmean(np.abs(VP[m] * scale), wm)
        fl = 0.798 * np.sqrt(wmean((VE[m] * scale) ** 2, wm))
        res[(name, unit)] = (a, fl)
V = pd.DataFrame({"variable": vars_, "channel": vch})
for (name, unit), (a, fl) in res.items():
    V[f"{name}_{unit}_mean_abs"] = a
    V[f"{name}_{unit}_floor"] = fl
for name in subs:
    for unit in ("확률", "로짓"):
        V[f"{name}_{unit}_share"] = V[f"{name}_{unit}_mean_abs"] / V[f"{name}_{unit}_mean_abs"].sum()
        V[f"{name}_{unit}_rank"] = V[f"{name}_{unit}_mean_abs"].rank(ascending=False, method="min").astype(int)
sv = pd.read_csv(SHAP / "summary_variables.csv").set_index("variable")
V["C_rank"] = V["variable"].map(sv["rank_denoised"])
V["C_share"] = V["variable"].map(sv["share_rms_denoised"])
V = V.sort_values("전체_확률_rank")
V.to_csv(OUT / "measure_compare_variables.csv", index=False, encoding="utf-8-sig")

C = V.groupby("channel").agg(**{f"{n}_{u}": (f"{n}_{u}_mean_abs", "sum") for n in subs for u in ("확률", "로짓")},
                             **{f"{n}_{u}_floor": (f"{n}_{u}_floor", "sum") for n in subs for u in ("확률", "로짓")},
                             n_var=("variable", "size"))
for n in subs:
    for u in ("확률", "로짓"):
        C[f"{n}_{u}_share"] = C[f"{n}_{u}"] / C[f"{n}_{u}"].sum()
        C[f"{n}_{u}_floor_ratio"] = C[f"{n}_{u}_floor"] / C[f"{n}_{u}"]
ct = pd.read_csv(OUT.parent / "out" / "channel_table.csv").set_index("채널")
C["C_전체_share"] = ct["전체_비중"]
C = C.sort_values("전체_확률_share", ascending=False)
C.to_csv(OUT / "measure_compare_channels.csv", encoding="utf-8-sig")

pd.set_option("display.width", 250)
pct = lambda x: f"{100 * x:.1f}"
print("== 채널 비중(%) — A 확률(아플라톡신 방식) / B 로짓 평균|SHAP| / C 지금(로짓 RMS 오차 보정), 그리고 A·B 의 오차 바닥 비율(채널 바닥 합 ÷ 채널 값)")
show = C[["n_var", "전체_확률_share", "전체_로짓_share", "C_전체_share", "전체_확률_floor_ratio", "전체_로짓_floor_ratio",
          "국내_확률_share", "해외_확률_share", "검출 쌍_확률_share"]]
print(show.to_string(float_format=pct))
print("== 변수 상위 15 — A 순위 기준")
print(V[["variable", "channel", "전체_확률_rank", "전체_확률_share", "전체_로짓_rank", "C_rank", "검출 쌍_확률_rank"]].head(15)
      .to_string(index=False, float_format=pct))
tot_floor = {k: float(fl.sum() / a.sum()) for k, (a, fl) in res.items()}
print("== 전체 오차 바닥 비율(Σ바닥 ÷ Σ평균|SHAP|):", {f"{k[0]}·{k[1]}": round(v, 3) for k, v in tot_floor.items()})

"""요약 보강 수치(검수 지적 반영) — 같은 SHAP 출력에서 계산만.

1) 입력 묶음 셋(x_seq 기상 시계열 · x_static 정적 · x_cat 범주 임베딩)별 RMS SHAP(로짓, 오차 보정)과 그 표 안 비중.
2) h 마다 예보 칸(T~E) 비중: 시점별(자리별) 오차 보정 RMS 를 그 h 의 쌍만으로 잼 → 예보 칸 자리 합 ÷ 60자리 합.
3) 자리 E−4~E−10 비중 합: h 1~3 대 h 10 이상(같은 자리, 앞은 관측 칸·뒤는 예보 칸).
4) test 채점 쌍 중 해외 쌍·시료·검출 시료 수(덜 찬 달 제외 — 판 폴더 test 채점과 같은 모집단).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

SHAP, PRED, SAMPLES, OUT = map(Path, sys.argv[1:5])
z = np.load(SHAP / "shap_arrays.npz", allow_pickle=False)
cols = [str(c) for c in z["columns"]]
w, y, h = z["weight"].astype(float), z["y"].astype(int), z["h"].astype(int)
E, PT, ET = z["noise_cols"].astype(float), z["phi_time"].astype(float), z["noise_time"].astype(float)
PHI = pq.read_table(SHAP / "shap_columns.parquet", columns=cols).to_pandas().to_numpy(np.float64)
res = {}


def den(p, e, ww):
    sw = ww.sum()
    return float(np.sqrt(max(0.0, (ww * p * p).sum() / sw - (ww * e * e).sum() / sw)))


# 1) 입력 묶음 셋
blk = np.array([c.split(":")[0] for c in cols])
one = np.ones(len(y))
r1 = {}
for b in ("x_seq", "x_static", "x_cat"):
    j = blk == b
    r1[b] = {"n_cols": int(j.sum()), "all": den(PHI[:, j].sum(1), E[:, j].sum(1), w),
             "pos": den(PHI[y == 1][:, j].sum(1), E[y == 1][:, j].sum(1), one[y == 1])}
for k in ("all", "pos"):
    s = sum(r1[b][k] for b in r1)
    for b in r1:
        r1[b][f"{k}_share"] = r1[b][k] / s
res["input_blocks"] = r1

# 2) h 마다 자리별 RMS → 예보 칸 비중. 자리 t(0 = S … 59 = E). E = min(d, T+10), T = d − h → 예보 칸 = T~E 인 자리
#    = 마지막 (E − T + 1)자리 = min(h, 10) + 1 자리.
def pos_profile(mask, ww):
    return np.array([den(PT[mask, t], ET[mask, t], ww[mask]) for t in range(PT.shape[1])])


r2 = {}
for hh in (1, 2, 3, 10, 30, 60):
    m = h == hh
    prof = pos_profile(m, w)
    nfc = min(hh, 10) + 1
    r2[f"h{hh}"] = {"n_pairs": int(m.sum()), "forecast_slots": nfc, "share_forecast": float(prof[-nfc:].sum() / prof.sum())}
for name, m in (("h01_03", h <= 3), ("h10_60", h >= 10)):
    prof = pos_profile(m, w)
    r2[name] = {"n_pairs": int(m.sum()), "share_E": float(prof[-1] / prof.sum()),
                "share_E-4..E-10": float(prof[-11:-4].sum() / prof.sum()),
                "share_last3": float(prof[-3:].sum() / prof.sum()), "share_last7": float(prof[-7:].sum() / prof.sum())}
# h 1~3 묶음의 예보 칸 비중 = h 마다 비중의 가중 평균(가중 = 그 h 쌍 가중치 합)
ws = {hh: float(w[h == hh].sum()) for hh in (1, 2, 3)}
r2["h01_03_forecast_weighted_mean"] = sum(r2[f"h{hh}"]["share_forecast"] * ws[hh] for hh in (1, 2, 3)) / sum(ws.values())
res["time"] = r2

# 4) test 채점 쌍 중 해외
pr = pq.read_table(PRED).to_pandas()
sm = pq.read_table(SAMPLES, columns=["lims_data_key", "src_route", "d", "y"]).to_pandas()
df = pr.merge(sm, on="lims_data_key", how="left", validate="many_to_one")
assert df["src_route"].notna().all()
d = pd.to_datetime(df["d"])
incomplete = df["src_route"].eq("overseas") & (d.dt.to_period("M") == pd.Period("2026-06", "M"))
sc = df[~incomplete]
ov = sc["src_route"].eq("overseas")
res["test_population"] = {"n_pairs_scored": int(len(sc)), "n_incomplete_excluded": int(incomplete.sum()),
                          "overseas_pairs": int(ov.sum()), "overseas_share": float(ov.mean()),
                          "overseas_keys": int(sc.loc[ov, "lims_data_key"].nunique()),
                          "overseas_pos_keys": int(sc.loc[ov & sc["y"].eq(1), "lims_data_key"].nunique()),
                          "domestic_keys": int(sc.loc[~ov, "lims_data_key"].nunique()),
                          "domestic_pos_keys": int(sc.loc[~ov & sc["y"].eq(1), "lims_data_key"].nunique())}
OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(res, ensure_ascii=False, indent=1))

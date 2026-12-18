"""SHAP 채널(아플라톡신 v20 6절 '채널별 기여 비중' 꼴) 표 — 최종 판 SHAP 출력(report_1118/shap)에서 계산.

채널 = 194칸을 성격이 비슷한 11묶음으로(아래 CHANNELS — 등록부 ID·그룹으로만 정함).
값 = 쌍마다 채널 안 칸 SHAP 합 φ_c, 표집 오차 e_c = 칸 오차 합(오차는 칸마다 선형) →
  RMS SHAP(로짓, 오차 보정) = √max(0, 가중 평균 φ_c² − 가중 평균 e_c²)  (shap_run.py 의 묶음 표와 같은 식)
  비중 = 그 값 ÷ 같은 열 채널 합(그 표 안에서만 씀).
열: 전체 쌍(가중) · 국내(가중) · 해외(가중) · 검출 쌍만(가중치 1).
점검: 같은 식으로 등록부 그룹을 다시 계산해 summary_groups.csv 의 w_rms_shap_denoised·pos_rms_shap_denoised 와 대조.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

SHAP = Path(sys.argv[1])            # report_1118_out/shap
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)

z = np.load(SHAP / "shap_arrays.npz", allow_pickle=False)
cols = [str(c) for c in z["columns"]]
w_all = z["weight"].astype(np.float64)
y = z["y"].astype(np.int64)
E = z["noise_cols"].astype(np.float64)                      # 쌍 × 194
pairs = pq.read_table(SHAP / "shap_pairs.parquet", columns=["row", "lims_data_key", "h", "y", "src_route"]).to_pandas()
sc = pq.read_table(SHAP / "shap_columns.parquet").to_pandas()
assert list(sc.columns[3:]) == cols, "shap_columns 칸 순서가 npz columns 와 다름"
assert (sc["row"].to_numpy() == pairs["row"].to_numpy()).all() and (pairs["y"].to_numpy() == y).all()
PHI = sc[cols].to_numpy(np.float64)
meta = pd.read_csv(SHAP / "summary_columns.csv").set_index("column").loc[cols]

ov = pairs["src_route"].astype(str).eq("overseas").to_numpy()
idv, grp, var = meta["id"].astype(str), meta["group"].astype(str), meta["variable"].astype(str)


def chan(c: str) -> str:
    i, g, v = idv[c], grp[c], var[c]
    if i in ("HIS1", "HIS2", "HIS3", "HIS4"):
        return "검사·검출 이력"
    if v in ("p2", "p3") or i == "FD1":
        return "식품 분류·품목"
    if v in ("sido", "sgg", "src_route"):
        return "생산 지역·원산국"
    if i in ("WX7", "TIME"):
        return "계절·예측 시차"
    if i in ("WX3", "WX4"):
        return "리스테리아 생장 조건"
    if i in ("L1", "X1", "X2"):
        return "지역 외부 지표"
    if i == "SO1" or g == "지중온도":
        return "토양환경"
    if g == "대기질":
        return "대기질"
    if g == "바람":
        return "바람"
    if g in ("기온", "햇빛"):
        return "기온·열환경"
    if g in ("강수", "토양수분", "습도"):
        return "습도·수분환경"
    raise ValueError(f"채널 없음: {c} ({i}, {g}, {v})")


ch = pd.Series({c: chan(c) for c in cols})
ORDER = ["검사·검출 이력", "식품 분류·품목", "생산 지역·원산국", "계절·예측 시차", "기온·열환경", "습도·수분환경",
         "바람", "대기질", "토양환경", "리스테리아 생장 조건", "지역 외부 지표"]
assert set(ch) == set(ORDER)


def den_rms(phi_g: np.ndarray, e_g: np.ndarray, w: np.ndarray) -> float:
    sw = w.sum()
    return float(np.sqrt(max(0.0, (w * phi_g ** 2).sum() / sw - (w * e_g ** 2).sum() / sw)))


subsets = {"전체": np.ones(len(y), bool), "국내": ~ov, "해외": ov, "검출 쌍": y == 1}
rows = []
for name in ORDER:
    idx = [j for j, c in enumerate(cols) if ch[c] == name]
    pg, eg = PHI[:, idx].sum(1), E[:, idx].sum(1)
    r = {"채널": name, "칸 수": len(idx), "변수 수": int(var.iloc[idx].nunique())}
    for sn, m in subsets.items():
        w = np.ones(m.sum()) if sn == "검출 쌍" else w_all[m]
        r[f"{sn}_rms"] = den_rms(pg[m], eg[m], w)
        r[f"{sn}_mean_shap"] = float((w * pg[m]).sum() / w.sum())
    rows.append(r)
T = pd.DataFrame(rows)
for sn in subsets:
    T[f"{sn}_비중"] = T[f"{sn}_rms"] / T[f"{sn}_rms"].sum()
T.to_csv(OUT / "channel_table.csv", index=False, encoding="utf-8-sig")
ch.rename("channel").rename_axis("column").to_csv(OUT / "channel_map.csv", encoding="utf-8-sig")

n = {sn: {"pairs": int(m.sum()), "pos_pairs": int((m & (y == 1)).sum()),
          "keys": int(pairs.loc[m, "lims_data_key"].nunique()),
          "pos_keys": int(pairs.loc[m & (y == 1), "lims_data_key"].nunique()),
          "w_sum": float(w_all[m].sum())} for sn, m in subsets.items()}

# 점검: 등록부 그룹을 같은 식으로 → summary_groups 와 대조
G = pd.read_csv(SHAP / "summary_groups.csv")
chk = []
for g in G["group"]:
    idx = [j for j, c in enumerate(cols) if grp[c] == g]
    if not idx:
        continue
    pg, eg = PHI[:, idx].sum(1), E[:, idx].sum(1)
    a = den_rms(pg, eg, w_all)
    p = den_rms(pg[y == 1], eg[y == 1], np.ones((y == 1).sum()))
    ref = G.loc[G["group"] == g].iloc[0]
    chk.append({"group": g, "n_cols": len(idx), "mine": a, "ref": float(ref["w_rms_shap_denoised"]),
                "mine_pos": p, "ref_pos": float(ref["pos_rms_shap_denoised"])})
C = pd.DataFrame(chk)
C["diff"] = (C["mine"] - C["ref"]).abs()
C["diff_pos"] = (C["mine_pos"] - C["ref_pos"]).abs()
C.to_csv(OUT / "check_groups.csv", index=False, encoding="utf-8-sig")
res = {"n": n, "check_groups_max_diff": float(C["diff"].max()), "check_groups_max_diff_pos": float(C["diff_pos"].max()),
       "n_groups_checked": int(len(C)), "n_groups_in_summary": int(len(G))}
(OUT / "channel_meta.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
pd.set_option("display.width", 250)
show = T[["채널", "칸 수", "변수 수"] + [f"{s}_비중" for s in subsets] + [f"{s}_rms" for s in subsets]]
print(show.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
print(json.dumps(res, ensure_ascii=False))

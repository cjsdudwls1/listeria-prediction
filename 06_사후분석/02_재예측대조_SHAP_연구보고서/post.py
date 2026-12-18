# -*- coding: utf-8 -*-
"""post.py — 최종 모델(5-LSTM-KO) SHAP·Theil's U·permutation importance 비교(로컬, 계산만).

입력(서버에서 받은 것, out/server/ 아래): shap/(shap_arrays.npz·shap_columns.parquet·shap_pairs.parquet·summary_columns.csv·
  shap_meta.json), theil/(theil_groups.csv·theil_columns.csv·theil_meta.json), importance/importance_summary.csv,
  predict/verify_report.json.
SHAP 집계 = 우리 개별 보고서와 같은 확률 단위 방식(b_SHAP_후처리/measure_compare.py 'A'):
  쌍마다 φ × (σ(f) − σ(기준값)) ÷ (f − 기준값) → 묶음(변수·채널) 안 컬럼 합 → |·| 가중 평균 → 비중 = 묶음 값 ÷ 합.
  채널 11개 = 변수(등록부 단위) 값의 합(channel_table.py chan() 규칙 + KO1 = 리스테리아 생장 조건).
  45개 변수 = permutation importance 그룹(등록부 그룹, importance_summary.csv target_kind = group).
출력: out/ 아래 표·그림·엑셀·json.
"""
from __future__ import annotations

import json
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from matplotlib import font_manager
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                      # 06_사후분석
SV = ROOT / "08_순열중요도" / "연구보고서_변수45" / "결과"
SH = HERE / "결과" / "shap"
TH = ROOT / "09_TheilU_중요도비교" / "결과" / "theil"
OUT = HERE / "결과" / "보고서_8.4"


def r1(x: float, nd: str = "0.1") -> str:
    return str(Decimal(repr(float(x))).quantize(Decimal(nd), rounding=ROUND_HALF_UP))


# ---------------------------------------------------------------- 이름표(보고서 그림 5 이름 + 그 밖은 변수 정의 문구에서)
LABEL = {
    "기온": "기온", "강수": "강수", "바람": "바람", "햇빛": "햇빛", "지중온도": "지중온도", "토양수분": "토양수분",
    "습도": "습도", "대기질": "대기질", "계절": "계절",
    "hist_rate5y_p3": "5년 검출률(품목)", "hist_rate5y_sgg": "5년 검출률(지역)", "hist_rate5y_u": "5년 검출률(단위)",
    "hist_rate1y_p3": "1년 검출률(품목)", "hist_rate1y_sgg": "1년 검출률(지역)", "hist_rate1y_u": "1년 검출률(단위)",
    "hist_logn5y_p3": "5년 로그 검사 수(품목)", "hist_logn5y_sgg": "5년 로그 검사 수(지역)",
    "hist_logn5y_u": "5년 로그 검사 수(단위)", "hist_logn1y_p3": "1년 로그 검사 수(품목)",
    "hist_logn1y_sgg": "1년 로그 검사 수(지역)", "hist_logn1y_u": "1년 로그 검사 수(단위)",
    "woe_sido": "WOE(시도)", "woe_sgg": "WOE(지역)", "woe_p2": "WOE(품목 2단계)", "woe_p3": "WOE(품목 3단계)",
    "hist_unc1y_p3": "1년 검출률 불확실성(품목)", "hist_unc1y_sgg": "1년 검출률 불확실성(지역)",
    "hist_unc1y_u": "1년 검출률 불확실성(단위)",
    "food_aw": "식품 수분활성도", "food_ph": "식품 pH", "food_na": "식품 염도",
    "rg_aw_lim": "수분활성도 생장 한계 범위 안", "rg_aw_opt_dist": "수분활성도 최적값까지 거리",
    "rg_ph_lim": "식품 pH 생장 한계 범위 안", "rg_ph_opt_dist": "식품 pH 최적값까지 거리",
    "soil_ph": "토양 pH", "soil_om": "토양 유기물", "soil_vldpha": "토양 유효인산",
    "rg_soilph_opt": "토양 pH 최적 범위 안", "rg_soilph_lim": "토양 pH 한계 범위 안",
    "rg_soilph_opt_dist": "토양 pH 최적 범위까지 거리",
    "eco_ratio": "친환경 인증 면적 비율", "gw_pass_rate": "지하수 수질검사 적합률", "L1": "축사 밀도",
    "생육확률(Koutsoumanis)": "Koutsoumanis 생장식",
}
OTHER_LABEL = {"sgg": "시군구(해외는 나라)", "sido": "시도", "p2": "품목 2단계", "p3": "품목 3단계",
               "src_route": "국내·해외 구분", "g": "기준일과 window 끝 간격"}
WEATHER9 = ("기온", "강수", "바람", "햇빛", "지중온도", "토양수분", "습도", "대기질", "계절")


def kind_of(g: str) -> str:
    if g in WEATHER9:
        return "기상"
    if g.startswith(("hist_", "woe_")):
        return "검출 이력"
    if g.startswith(("food_", "rg_aw", "rg_ph", "soil_", "rg_soilph")):
        return "식품·토양"
    if g in ("eco_ratio", "gw_pass_rate", "L1"):
        return "지역 지표·축사"
    if g == "생육확률(Koutsoumanis)":
        return "Koutsoumanis 생장식"
    raise ValueError(g)


# ---------------------------------------------------------------- 1. SHAP
z = np.load(SH / "shap_arrays.npz", allow_pickle=False)
cols = [str(c) for c in z["columns"]]
w, y, fx, b = z["weight"].astype(float), z["y"].astype(int), z["fx"].astype(float), float(z["base_value"])
PHI = pq.read_table(SH / "shap_columns.parquet", columns=cols).to_pandas().to_numpy(np.float64)
pairs = pq.read_table(SH / "shap_pairs.parquet", columns=["lims_data_key", "y", "src_route"]).to_pandas()
assert (pairs["y"].to_numpy() == y).all()
ov = pairs["src_route"].astype(str).eq("overseas").to_numpy()
meta = pd.read_csv(SH / "summary_columns.csv").set_index("column").loc[cols]
smeta = json.loads((SH / "shap_meta.json").read_text(encoding="utf-8"))
idv, grp, var = meta["id"].astype(str), meta["group"].astype(str), meta["variable"].astype(str)


def chan(c: str) -> str:   # b_SHAP_후처리/channel_table.py 규칙 그대로 + KO1
    i, g, v = idv[c], grp[c], var[c]
    if i in ("HIS1", "HIS2", "HIS3", "HIS4"):
        return "검사·검출 이력"
    if v in ("p2", "p3") or i == "FD1":
        return "식품 분류·품목"
    if v in ("sido", "sgg", "src_route"):
        return "생산 지역·원산국"
    if i in ("WX7", "TIME"):
        return "계절·예측 시차"
    if i in ("WX3", "WX4", "KO1"):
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


ch = np.array([chan(c) for c in cols])
ORDER = ["검사·검출 이력", "식품 분류·품목", "생산 지역·원산국", "계절·예측 시차", "기온·열환경", "습도·수분환경",
         "바람", "대기질", "토양환경", "리스테리아 생장 조건", "지역 외부 지표"]
assert set(ch) == set(ORDER), set(ch) ^ set(ORDER)


def sig(x):
    return 0.5 * (1.0 + np.tanh(np.asarray(x) / 2.0))   # 넘침 없는 같은 식


gap = fx - b
s = np.where(np.abs(gap) > 1e-9, (sig(fx) - sig(b)) / np.where(np.abs(gap) > 1e-9, gap, 1.0), sig(b) * (1 - sig(b)))
PP = PHI * s[:, None]                                  # 확률 단위 컬럼 기여
subs = {"전체": (np.ones(len(y), bool), w), "국내": (~ov, w), "해외": (ov, w), "검출 쌍": (y == 1, np.ones(len(y)))}


def mean_abs(keys: np.ndarray):
    names = list(dict.fromkeys(keys))
    M = np.stack([PP[:, keys == k].sum(1) for k in names], 1)
    res = pd.DataFrame({"key": names})
    for sn, (m, ww) in subs.items():
        a = (ww[m][:, None] * np.abs(M[m])).sum(0) / ww[m].sum()
        res[f"{sn}_mean_abs_prob"] = a
    return res


# (가) 변수(등록부 단위) → 채널 비중(우리 보고서와 같은 단위)
V = mean_abs(var.to_numpy())
vch = {v: ch[var.to_numpy() == v] for v in V["key"]}
for v, cc in vch.items():
    assert len(set(cc)) == 1, v
V["channel"] = [vch[v][0] for v in V["key"]]
C = V.groupby("channel")[[f"{sn}_mean_abs_prob" for sn in subs]].sum()
for sn in subs:
    C[f"{sn}_share"] = C[f"{sn}_mean_abs_prob"] / C[f"{sn}_mean_abs_prob"].sum()
C["n_units"] = V.groupby("channel").size()
C["n_cols"] = pd.Series(ch).value_counts()
C = C.loc[ORDER]

# (나) 45개 변수(permutation importance 묶음) + 그 밖 입력 6개
is_cat = idv.isin(["CAT5", "TIME"]).to_numpy()
gkey = np.where(is_cat, var.to_numpy(), grp.to_numpy())
GS = mean_abs(gkey)
imp = pd.read_csv(SV / "importance_summary.csv", encoding="utf-8-sig")
impg = imp[imp["target_kind"] == "group"].copy()
assert len(impg) == 45
G45 = list(impg["target"])
others = [k for k in GS["key"] if k not in G45]
assert set(others) == set(OTHER_LABEL), others
assert set(GS["key"]) == set(G45) | set(others)
for sn in subs:
    tot = GS[f"{sn}_mean_abs_prob"].sum()
    GS[f"{sn}_share_all"] = GS[f"{sn}_mean_abs_prob"] / tot
    t45 = GS.loc[GS["key"].isin(G45), f"{sn}_mean_abs_prob"].sum()
    GS[f"{sn}_share_45"] = np.where(GS["key"].isin(G45), GS[f"{sn}_mean_abs_prob"] / t45, np.nan)
GS["in_45"] = GS["key"].isin(G45)
GS["label"] = [LABEL.get(k) or OTHER_LABEL[k] for k in GS["key"]]
GS["rank_all"] = GS["전체_share_all"].rank(ascending=False, method="min").astype(int)
GS = GS.sort_values("rank_all").reset_index(drop=True)
# 변수의 주된 채널(그림 색): 그 변수 안 단위 중 기여가 가장 큰 단위의 채널
unit_val = V.set_index("key")["전체_mean_abs_prob"]
main_ch = {}
for k in GS["key"]:
    us = sorted(set(var.to_numpy()[gkey == k]), key=lambda u: -unit_val[u])
    main_ch[k] = vch[us[0]][0]
GS["main_channel"] = GS["key"].map(main_ch)

# ---------------------------------------------------------------- 2. Theil's U
TG = pd.read_csv(TH / "theil_groups.csv", encoding="utf-8-sig").set_index("group")
TC = pd.read_csv(TH / "theil_columns.csv", encoding="utf-8-sig")
tmeta = json.loads((TH / "theil_meta.json").read_text(encoding="utf-8"))
nd = tmeta["data"]
assert set(TG.index) == set(G45), set(TG.index) ^ set(G45)

# ---------------------------------------------------------------- 3. 비교표
P = impg.set_index("target")
T = pd.DataFrame({"key": G45})
T["변수"] = T["key"].map(LABEL)
T["구분"] = T["key"].map(kind_of)
T["U"] = T["key"].map(TG["theil_u_max"])
T["U_col"] = T["key"].map(TG["column_at_max"])
T["U_ncol"] = T["key"].map(TG["n_columns"])
T["PI"] = T["key"].map(P["mean_I"])
gs = GS.set_index("key")
T["SHAP"] = T["key"].map(gs["전체_share_45"])
T["SHAP_all"] = T["key"].map(gs["전체_share_all"])
for c, rc in (("U", "U_rank"), ("PI", "PI_rank"), ("SHAP", "SHAP_rank")):
    T[rc] = T[c].rank(ascending=False, method="min").astype(int)
T = T.sort_values("PI_rank").reset_index(drop=True)


def spearman(a, b):
    ra, rb = pd.Series(a).rank(), pd.Series(b).rank()
    return float(np.corrcoef(ra, rb)[0, 1])


corr = {"U_PI": spearman(T["U"], T["PI"]), "U_SHAP": spearman(T["U"], T["SHAP"]),
        "PI_SHAP": spearman(T["PI"], T["SHAP"])}
top = {k: set(T.nsmallest(10, rc)["key"]) if False else set(T.sort_values(rc).head(10)["key"])
       for k, rc in (("U", "U_rank"), ("PI", "PI_rank"), ("SHAP", "SHAP_rank"))}
overlap = {"U_PI": len(top["U"] & top["PI"]), "U_SHAP": len(top["U"] & top["SHAP"]),
           "PI_SHAP": len(top["PI"] & top["SHAP"]), "all3": len(top["U"] & top["PI"] & top["SHAP"])}
T.to_csv(OUT / "비교표_45변수.csv", index=False, encoding="utf-8-sig")

# ---------------------------------------------------------------- 4. 표·json
C_out = pd.DataFrame({"채널": ORDER, "변수 수": [int(C.loc[c, "n_units"]) for c in ORDER],
                      "입력 컬럼 수": [int(C.loc[c, "n_cols"]) for c in ORDER],
                      **{sn: [r1(100 * C.loc[c, f"{sn}_share"]) for c in ORDER] for sn in ("전체", "국내", "해외")}})
C_out.to_csv(OUT / "SHAP_채널별_기여비중.csv", index=False, encoding="utf-8-sig")
GS_out = GS[["rank_all", "label", "key", "in_45", "main_channel", "전체_share_all", "국내_share_all", "해외_share_all",
             "검출 쌍_share_all", "전체_share_45"]].copy()
GS_out.to_csv(OUT / "SHAP_변수별_기여비중_51.csv", index=False, encoding="utf-8-sig")

pm = smeta["population"]
sm = smeta["sample"]
top10 = GS.head(10)
top10_45 = GS[GS["in_45"]].head(10)
summary = {
    "모델": "최종 모델(2차 모델 LSTM + 연도별 무작위 언더샘플링 + 식품 특성 갱신 + Koutsoumanis 생장식)",
    "방법": {"계산법": "Expected Gradients(shap.GradientExplainer), 한 건마다 200번 표집(100번씩 두 번)",
             "기준 자료": f"최종 모델의 학습 자료(연도별 무작위 언더샘플링으로 고른 학습 행)에서 무작위 {smeta['background']['n']}행",
             "기준 로그오즈": smeta["background"]["base_value_logit"],
             "확률 환산": "쌍마다 기여 × (예측 확률 − 기준 확률) ÷ (예측 로그오즈 − 기준 로그오즈)",
             "비중": "묶음(변수·채널) 안 컬럼 기여를 쌍마다 더한 뒤 절댓값을 가중 평균, 전체 합으로 나눔"},
    "쌍 수": {"평가 쌍 전체": pm["n_pairs_scored"], "평가 검출 쌍": pm["n_pos"], "평가 검출 시료": pm["n_pos_keys"],
            "계산한 쌍": sm["n"], "계산한 검출 쌍": sm["n_pos"], "계산한 불검출 쌍": sm["n_neg"],
            "불검출 쌍 가중치": sm["weight_neg"], "해외 쌍(계산한 쌍 중)": int(ov.sum()),
            "해외 검출 시료": int(pairs.loc[ov & (y == 1), "lims_data_key"].nunique()),
            "덜 찬 달 제외 쌍": pm["n_incomplete_excluded"]},
    "채널 비중(%)": {c: {sn: float(100 * C.loc[c, f"{sn}_share"]) for sn in subs} for c in ORDER},
    "채널 변수 수": {c: int(C.loc[c, "n_units"]) for c in ORDER},
    "상위 10개 변수(입력 전체 51개 중, %)": [
        {"순위": int(r["rank_all"]), "변수": r["label"], "permutation importance 45개 변수에 듦": bool(r["in_45"]),
         "전체": float(100 * r["전체_share_all"]), "국내": float(100 * r["국내_share_all"]),
         "해외": float(100 * r["해외_share_all"]), "검출 쌍": float(100 * r["검출 쌍_share_all"])}
        for _, r in top10.iterrows()],
    "상위 10개 변수(45개 변수 안, %)": [
        {"변수": r["label"], "45개 안 비중": float(100 * r["전체_share_45"]), "전체 입력 중 비중": float(100 * r["전체_share_all"])}
        for _, r in top10_45.iterrows()],
    "45개 변수 밖 입력 6개 비중 합(%)": float(100 * GS.loc[~GS["in_45"], "전체_share_all"].sum()),
    "국내·해외 차이(채널, %p, 해외 − 국내)": {c: float(100 * (C.loc[c, "해외_share"] - C.loc[c, "국내_share"])) for c in ORDER},
    "덧셈 점검(참고)": {"φ 합과 로그오즈 차 상관": smeta["additivity"].get("corr_sum_phi_vs_gap")},
    "Theil's U": {"학습 행": tmeta["data"], "상위 10": [
        {"변수": LABEL[k], "U": float(TG.loc[k, "theil_u_max"]), "대표 컬럼": TG.loc[k, "column_at_max"]}
        for k in TG.sort_values("rank").head(10).index], "범주 입력 참고": tmeta.get("reference_categorical_u")},
    "세 순위 비교(45개 변수)": {"Spearman": corr, "상위 10 겹침": overlap},
}
(OUT / "SHAP_요약_8.4절.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

# ---------------------------------------------------------------- 5. 그림
font_manager.fontManager.addfont("C:/Windows/Fonts/malgun.ttf")
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 9})
FIG_W_IN = 170 / 25.4
NAVY, ORANGE, GREEN, GREY = "#1F4E79", "#C55A11", "#548235", "#8C8C8C"
CGROUP = {"검사·검출 이력": NAVY, "식품 분류·품목": ORANGE, "생산 지역·원산국": ORANGE, "계절·예측 시차": GREY}
colr = lambda c: CGROUP.get(c, GREEN)  # noqa: E731


def style(ax):
    ax.tick_params(labelsize=9)
    ax.xaxis.label.set_size(9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#E0E0E0", linewidth=0.6)
    ax.set_axisbelow(True)


fig, (a1, a2) = plt.subplots(2, 1, figsize=(FIG_W_IN, 7.6), layout="constrained", gridspec_kw={"height_ratios": [11, 10]})
cs = C["전체_share"].sort_values()
vals = 100 * cs.to_numpy()
a1.barh(range(len(cs)), vals, color=[colr(c) for c in cs.index], height=0.62)
a1.set_yticks(range(len(cs)), cs.index)
for i, v_ in enumerate(vals):
    a1.text(v_ + 0.3, i, f"{r1(v_)}%", va="center", fontsize=9)
a1.set_xlim(0, max(vals) * 1.22)
a1.set_xlabel("기여 비중 (%)")
a1.set_title("채널별 기여 비중 (최종 모델)", fontsize=10)
tp = top10.iloc[::-1]
tv = 100 * tp["전체_share_all"].to_numpy()
a2.barh(range(len(tp)), tv, color=[colr(c) for c in tp["main_channel"]], height=0.62)
a2.set_yticks(range(len(tp)), tp["label"])
for i, v_ in enumerate(tv):
    a2.text(v_ + 0.2, i, f"{r1(v_)}%", va="center", fontsize=9)
a2.set_xlim(0, max(tv) * 1.2)
a2.set_xlabel("기여 비중 (%)")
a2.set_title("기여 상위 10개 변수 (최종 모델)", fontsize=10)
a2.legend(handles=[Patch(color=NAVY, label="검사·검출 이력"), Patch(color=ORANGE, label="식품 분류·품목 · 생산 지역·원산국"),
                   Patch(color=GREEN, label="기상·환경·생장 조건"), Patch(color=GREY, label="계절·예측 시차")],
          loc="lower right", fontsize=9, frameon=True)
for ax in (a1, a2):
    style(ax)
fig.savefig(OUT / "그림_SHAP_채널별_기여비중_상위10변수.png", dpi=200, facecolor="white")
plt.close(fig)

# Theil's U 막대(45개, 보고서 그림 5 와 같은 구분 색)
KCOL = {"기상": "#2E75D6", "검출 이력": "#F26B2E", "식품·토양": "#1FAE7E", "지역 지표·축사": "#6A4CD8",
        "Koutsoumanis 생장식": "#F08CB0"}
TU = T.sort_values("U_rank", kind="stable")
fig, ax = plt.subplots(figsize=(FIG_W_IN, 9.2), layout="constrained")
tu = TU.iloc[::-1]
ax.barh(range(len(tu)), tu["U"], color=[KCOL[k] for k in tu["구분"]], height=0.7)
ax.set_yticks(range(len(tu)), tu["변수"])
ax.tick_params(axis="y", labelsize=8)
for i, v_ in enumerate(tu["U"]):
    ax.text(v_ + tu["U"].max() * 0.01, i, f"{v_:.4f}", va="center", fontsize=7.5)
ax.set_xlim(0, tu["U"].max() * 1.15)
ax.set_xlabel("Theil's U(검출 | 변수) — 학습 자료")
ax.set_title("변수별 Theil's U (45개 변수)", fontsize=10)
ax.legend(handles=[Patch(color=v, label=k) for k, v in KCOL.items()], loc="lower right", fontsize=8.5, frameon=True)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", color="#E0E0E0", linewidth=0.6)
ax.set_axisbelow(True)
fig.savefig(OUT / "그림_TheilU_45변수.png", dpi=200, facecolor="white")
plt.close(fig)

pd.set_option("display.width", 250)
print(C_out.to_string(index=False))
print(GS_out.head(12).to_string(index=False))
print(T[["변수", "U", "U_rank", "U_col", "PI", "PI_rank", "SHAP", "SHAP_rank"]].to_string(index=False))
print(json.dumps({"corr": corr, "overlap": overlap, "top_U": sorted(top["U"]), "top_PI": sorted(top["PI"]),
                  "top_SHAP": sorted(top["SHAP"])}, ensure_ascii=False))


# ---------------------------------------------------------------- 5b. 해석·주석·방법 문장(숫자로 정해지는 사실만)
def nm(rc):
    return T.sort_values(rc).iloc[0]


u1, p1, s1 = nm("U_rank"), nm("PI_rank"), nm("SHAP_rank")
# Koutsoumanis 생장식: 표준화 값이 매우 큰 쌍(로짓 |f| > 20)의 몫
big = np.abs(fx) > 20
ko_cols = (grp == "생육확률(Koutsoumanis)").to_numpy()
kog = np.abs(PP[:, ko_cols].sum(1))
ko_big_share = float((w[big] * kog[big]).sum() / (w * kog).sum())
ko_n_big, ko_n_keys = int(big.sum()), int(pairs.loc[big, "lims_data_key"].nunique())
assert int(y[big].sum()) == 0 and not ov[big].any()
ko_pop_share = float(w[big].sum() / w.sum())
summary["Koutsoumanis 생장식 주의"] = {"비중 중 극단 쌍 몫": ko_big_share, "극단 쌍 수": ko_n_big, "극단 쌍 시료 수": ko_n_keys,
    "평가 쌍 전체 환산 비율": ko_pop_share, "극단 쌍 정의": "모델 로짓 절댓값 > 20(표준화한 액체배지 생육확률 입력이 10^22 이상)",
    "극단 쌍 확률 단위 기여 합": float(PP[big].sum(1).mean())}
(OUT / "SHAP_요약_8.4절.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
kind_top = {k: T.sort_values(rc).head(10)["구분"].value_counts().to_dict() for k, rc in
            (("U", "U_rank"), ("PI", "PI_rank"), ("SHAP", "SHAP_rank"))}


def kinds(d):
    return "·".join(f"{k} {v}개" for k, v in sorted(d.items(), key=lambda x: -x[1]))


INTERP = [
    f"세 순위 사이 Spearman 순위 상관은 Theil's U ↔ permutation importance {corr['U_PI']:.2f}, Theil's U ↔ SHAP "
    f"{corr['U_SHAP']:.2f}, permutation importance ↔ SHAP {corr['PI_SHAP']:.2f}이고, 상위 10개 겹침은 각각 "
    f"{overlap['U_PI']}개·{overlap['U_SHAP']}개·{overlap['PI_SHAP']}개, 세 방법 모두에 드는 변수는 {overlap['all3']}개임",
    f"1위는 Theil's U {u1['변수']} {u1['U']:.4f}, permutation importance {p1['변수']} {p1['PI']:.4f}, "
    f"SHAP {s1['변수']} {100 * s1['SHAP']:.1f}%임",
    f"상위 10개의 구분별 수는 Theil's U {kinds(kind_top['U'])}, permutation importance {kinds(kind_top['PI'])}, "
    f"SHAP {kinds(kind_top['SHAP'])}임",
]
NOTES_T = [
    "변수 45개와 permutation importance 값은 최종 모델 보고서 8.3절과 같음(3 fold × 10회 섞어 검증 구간 가중 PR-AUC 평균 하락)",
    f"Theil's U = 학습 자료(최종 모델 학습 기간 전체 시료 {nd['n_rows']:,}건, 검출 {nd['n_pos']:,}건, 언더샘플링 전)에서 "
    "검출 여부의 불확실성이 그 변수를 알 때 줄어드는 비율(0 ~ 1)",
    "숫자 컬럼은 10분위 구간(서로 다른 값이 10개 이하면 값 그대로), 결측은 따로 한 칸. 일별 시계열 컬럼은 60일 window 안 값 있는 "
    "날의 평균을 씀",
    "여러 컬럼으로 된 변수의 Theil's U 는 컬럼마다 구한 U 의 최댓값이고, 그 컬럼을 '대표 컬럼'에 적음('-' = 컬럼 하나인 변수)",
    "SHAP 비중 = 평가 자료 쌍의 확률 단위 기여(변수 안 컬럼 기여를 더한 뒤 절댓값)를 가중 평균해 45개 변수 합을 100으로 나눈 값. "
    f"45개에 들지 않는 입력 6개(시군구·시도·품목 2단계·품목 3단계 범주, 국내·해외 구분, 기준일과 window 끝 간격)는 비교에서 "
    f"뺐으며, 이 6개가 전체 기여의 {100 * GS.loc[~GS['in_45'], '전체_share_all'].sum():.1f}%를 차지함",
    "순위는 값이 클수록 1위, 같은 값은 같은 순위. Spearman 순위 상관은 45개 변수의 세 값으로 계산함",
    f"Koutsoumanis 생장식 SHAP 비중의 {100 * ko_big_share:.0f}%는 계산한 쌍 가운데 {ko_n_big}쌍(시료 {ko_n_keys}건, 모두 국내·"
    f"불검출, 평가 쌍 전체로 환산하면 약 {100 * ko_pop_share:.2f}%)에서 나옴. 이 쌍들은 액체배지 계수 생육확률이 1에 가깝지만 학습 "
    "자료에서는 이 값이 거의 모두 0이어서, 표준화한 모델 입력이 매우 큰 값이 되고 모델 예측 확률은 0이 됨",
]
METHOD = [
    ("대상 모델", "최종 모델: 2차 모델(LSTM, 2차 입력 전부)을 연도별 무작위 언더샘플링으로 뽑은 학습 자료로 학습하고, 갱신된 "
              "식품 특성 데이터와 Koutsoumanis 생장식 6컬럼을 더한 모델"),
    ("변수 45개", "permutation importance 와 같은 묶음: 기상 9개(기온·강수·바람·햇빛·지중온도·토양수분·습도·대기질·계절), "
              "검출 이력 19개, 식품 7개, 토양 6개, 지역 지표 2개, 축사 1개, Koutsoumanis 생장식 1개. 여러 컬럼으로 된 변수(예: 기온 = "
              "일별 기온 시계열·이동평균 차감 값·단기 기상·생장식 지수·생장 범위 컬럼)는 그 컬럼 전체를 한 변수로 봄"),
    ("Theil's U 정의", "U(검출 | X) = (H(검출) − H(검출 | X)) ÷ H(검출). H(검출) = 검출 여부의 엔트로피, H(검출 | X) = X 의 값을 "
                     "알 때 남는 엔트로피. 0 이면 X 를 알아도 검출 여부의 불확실성이 줄지 않고, 1 이면 X 로 검출 여부가 완전히 "
                     "정해짐. 'Alone in the Woods' 예제(버섯 데이터)와 같은 식이며, 결측은 한 범주로 셈. 비대칭 지표라 "
                     "U(검출 | X) 방향만 구함"),
    ("Theil's U 자료 범위", f"최종 모델 학습 기간 전체 시료 {nd['n_rows']:,}건(검출 {nd['n_pos']:,}건, 검출 비율 "
                         f"{100 * nd['pos_rate']:.2f}%, 해외 {nd['n_overseas']:,}건, 시료 기준일 {nd['d_min']} ~ {nd['d_max']}). "
                         f"최종 모델은 이 가운데 연도별 무작위 언더샘플링으로 고른 {nd['undersampled_refit_rows_for_reference']:,}건으로 "
                         "학습했으나, Theil's U 는 언더샘플링 전 전체 시료로 구함. 시료마다 학습 때와 같은 규칙으로 배정된 선행일수 h "
                         "하나를 쓰고, 값은 표준화·결측 채움 전의 원래 단위 값임"),
    ("구간 나누기", "숫자 컬럼: 값 있는 서로 다른 값이 10개 이하면 값 그대로 범주로 쓰고, 넘으면 10분위(0.1 ~ 0.9 분위수를 경계로 "
                 "10칸, 같은 값이 많아 경계가 겹치면 하나로 합쳐 10칸보다 적을 수 있음)로 나눔. 결측은 따로 한 칸. 범주 컬럼"
                 "(계절, 식품 수분활성도 표기 범주)은 그대로 씀(원-핫 컬럼은 원래 범주 하나로 되돌림)"),
    ("대표값 규칙", "일별 시계열 컬럼(기상·대기질·지중온도·토양수분·표준강수지수와 그 이동평균 차감 값)은 60일 window 안 값 있는 날의 "
                 "평균을 한 값으로 씀(모든 날이 결측이면 결측). 고정 컬럼은 그 값. 여러 컬럼으로 된 변수는 컬럼마다 U 를 구해 "
                 "최댓값을 그 변수의 U 로 하고, 그 컬럼을 비교표 '대표 컬럼'에 적음. 결측 표시 컬럼은 결측을 한 칸으로 세므로 "
                 "따로 쓰지 않음"),
    ("permutation importance", "최종 모델 보고서 8.3절 값 그대로: 변수의 컬럼 전체를 (선행일수, 국내·해외)가 같은 쌍끼리 함께 "
                              "뒤섞었을 때 검증 구간 가중 PR-AUC 가 떨어진 양(3 fold × 10회 평균)"),
    ("SHAP 방법", "신경망용 근사 계산법 Expected Gradients(한 건마다 기준 자료와 입력 사이 200개 점의 기울기 평균). 기준 자료 = "
                 f"최종 모델의 학습 자료에서 무작위로 뽑은 {smeta['background']['n']}행. 범주 입력(시군구·시도·품목)은 모델의 "
                 "임베딩 출력에 대해 구한 뒤 범주마다 합침. 모델 기여는 로그오즈 단위이므로 쌍마다 (예측 확률 − 기준 확률) ÷ "
                 "(예측 로그오즈 − 기준 로그오즈)를 곱해 확률 단위로 바꿈(기준 확률 = 기준 로그오즈를 확률로 바꾼 값)"),
    ("SHAP 자료 범위", f"평가 자료 (시료, 선행일수) 쌍 {pm['n_pairs_scored']:,}개 가운데 검출 쌍 전부({pm['n_pos']:,}개, 검출 시료 "
                      f"{pm['n_pos_keys']:,}건)와 무작위로 뽑은 불검출 쌍 {sm['n_neg']:,}개. 불검출 쌍마다 가중치(약 "
                      f"{sm['weight_neg']:.0f})를 주어 평가 쌍 전체를 대표하게 함"),
    ("SHAP 비중", "변수마다 그 컬럼들의 확률 단위 기여를 쌍마다 더하고 절댓값을 가중 평균한 값을, 45개 변수의 합으로 나눔. "
                 "45개에 들지 않는 입력 6개(시군구·시도·품목 2단계·품목 3단계 범주, 국내·해외 구분, 기준일과 window 끝 간격)는 "
                 "permutation importance 대상이 아니어서 비교표에서 뺌"),
    ("순위·상관", "세 지표 모두 값이 클수록 1위(같은 값은 같은 순위). Spearman 순위 상관 = 45개 변수에서 두 지표 순위의 피어슨 상관"),
]


# ---------------------------------------------------------------- 6. 엑셀(교수님께 보낼 파일 — 내부 용어·파일 이름·경로 없음)
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

COL_LABEL = json.loads((Path(__file__).resolve().parent / "col_labels.json").read_text(encoding="utf-8"))
F = "맑은 고딕"
thin = Side(style="thin", color="999999")
BOX = Border(left=thin, right=thin, top=thin, bottom=thin)
HEAD = PatternFill("solid", fgColor="DDEBF7")
wb = Workbook()
ws = wb.active
ws.title = "비교표"
ws["A1"] = "최종 모델 변수 45개의 Theil's U · permutation importance · SHAP 비교"
ws["A1"].font = Font(name=F, bold=True, size=12)
hdr = ["순번", "변수", "구분", "Theil's U", "Theil's U 순위", "Theil's U 대표 컬럼",
       "permutation importance", "permutation importance 순위", "SHAP 비중(%)", "SHAP 순위"]
R0 = 3
for j, h in enumerate(hdr, 1):
    c = ws.cell(R0, j, h)
    c.font, c.fill, c.border = Font(name=F, bold=True, size=10), HEAD, BOX
    c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
for i, r in T.iterrows():
    rep = "-" if int(r["U_ncol"]) == 1 else COL_LABEL[r["U_col"]]
    row = [i + 1, r["변수"], r["구분"], round(float(r["U"]), 5), int(r["U_rank"]), rep,
           round(float(r["PI"]), 5), int(r["PI_rank"]), round(100 * float(r["SHAP"]), 2), int(r["SHAP_rank"])]
    for j, v in enumerate(row, 1):
        c = ws.cell(R0 + 1 + i, j, v)
        c.font, c.border = Font(name=F, size=10), BOX
        if j in (4, 7):
            c.number_format = "0.00000"
        if j == 9:
            c.number_format = "0.00"
        c.alignment = Alignment(horizontal="left" if j in (2, 3, 6) else "center", vertical="center")
r = R0 + 1 + len(T) + 1
ws.cell(r, 1, "세 순위 사이 Spearman 순위 상관(45개 변수)").font = Font(name=F, bold=True, size=10)
lines = [("Theil's U ↔ permutation importance", corr["U_PI"], overlap["U_PI"]),
         ("Theil's U ↔ SHAP", corr["U_SHAP"], overlap["U_SHAP"]),
         ("permutation importance ↔ SHAP", corr["PI_SHAP"], overlap["PI_SHAP"])]
for j, h in enumerate(["비교", "Spearman 순위 상관", "상위 10개 중 겹치는 변수 수"], 1):
    c = ws.cell(r + 1, j + 1, h)
    c.font, c.fill, c.border = Font(name=F, bold=True, size=10), HEAD, BOX
for k, (nm, rho, ov_) in enumerate(lines):
    for j, v in enumerate([nm, round(rho, 3), ov_], 1):
        c = ws.cell(r + 2 + k, j + 1, v)
        c.font, c.border = Font(name=F, size=10), BOX
        c.alignment = Alignment(horizontal="left" if j == 1 else "center")
ws.cell(r + 5, 2, f"세 방법 상위 10개에 모두 드는 변수 수: {overlap['all3']}개").font = Font(name=F, size=10)

r = r + 7
ws.cell(r, 1, "해석").font = Font(name=F, bold=True, size=10)
for k, t in enumerate(INTERP):
    ws.cell(r + 1 + k, 1, f"- {t}").font = Font(name=F, size=10)
r = r + 2 + len(INTERP)
ws.cell(r, 1, "표 주석").font = Font(name=F, bold=True, size=10)
for k, t in enumerate(NOTES_T):
    ws.cell(r + 1 + k, 1, f"* {t}").font = Font(name=F, size=9)
for j, wd in enumerate([6, 26, 16, 11, 9, 34, 15, 13, 11, 9], 1):
    ws.column_dimensions[get_column_letter(j)].width = wd
ws.row_dimensions[R0].height = 32
ws.freeze_panes = ws.cell(R0 + 1, 3)

ws2 = wb.create_sheet("방법 설명")
ws2.column_dimensions["A"].width = 22
ws2.column_dimensions["B"].width = 110
ws2["A1"] = "방법 설명"
ws2["A1"].font = Font(name=F, bold=True, size=12)
for k, (a_, b_) in enumerate(METHOD, 3):
    ca, cb = ws2.cell(k, 1, a_), ws2.cell(k, 2, b_)
    ca.font, cb.font = Font(name=F, bold=True, size=10), Font(name=F, size=10)
    ca.alignment = Alignment(vertical="top", wrap_text=True)
    cb.alignment = Alignment(vertical="top", wrap_text=True)
    ca.border = cb.border = BOX
    ws2.row_dimensions[k].height = max(18, 15 * (1 + len(b_) // 75 + b_.count("\n")))
wb.save(OUT / "변수45_TheilU_PI_SHAP_비교.xlsx")
print("엑셀 저장")

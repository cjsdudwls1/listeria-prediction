# -*- coding: utf-8 -*-
"""최종 모델 변수 45개의 Theil's U · SHAP · permutation importance 상위 10개를 한 장에 모은 그림(Word 자료용, 로컬, 계산만).

대상 모델: 연구보고서 최종 모델(2차 LSTM + 연도별 무작위 언더샘플링 + 갱신 식품 특성 + 생육 확률 식).
변수 45개 = permutation importance 묶음(importance_summary.csv 의 target_kind = group).
계산(변수 묶음·확률 단위 환산·순위·SHAP 점 표집 시드)은 draw_compare.py 와 같음. 입력도 같음.

입력(--server): shap/ shap_arrays.npz·shap_columns.parquet·summary_columns.csv·values_raw.parquet,
               theil/theil_groups.csv, importance/importance_summary.csv
출력(--out): fig_all.png - A4 본문 폭 17cm 에 그대로 넣는 크기(그림 안 가장 작은 글자 7.5pt)
  (가) Theil's U 상위 10개: seaborn heatmap 꼴(한 줄, rocket 색, 칸 값)
  (나) SHAP 상위 10개: shap.summary_plot beeswarm 꼴(평균 |SHAP| 순, 확률 단위, 가중)
  (다) permutation importance 상위 10개: matplotlib 기본 파란 가로 막대
seaborn·shap 패키지 없이 matplotlib 으로 같은 꼴을 그림. 그림 글자는 맑은 고딕(--font, 제목 굵은 글꼴 --font-bold).

사용: python draw_all.py --server out/server --out out/word [--font C:/Windows/Fonts/malgun.ttf]
"""
import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize

ap = argparse.ArgumentParser()
ap.add_argument("--server", default=None, help="서버 결과 폴더(shap/·theil/·importance/ 가 있는 곳)")
ap.add_argument("--out", required=True, help="출력 폴더")
ap.add_argument("--font", default="C:/Windows/Fonts/malgun.ttf", help="맑은 고딕 글꼴 파일")
ap.add_argument("--font-bold", default="C:/Windows/Fonts/malgunbd.ttf", help="맑은 고딕 굵은 글꼴 파일(패널 제목)")
args = ap.parse_args()
R6 = Path(__file__).resolve().parents[1]                # 06_사후분석
SV = Path(args.server).resolve() if args.server else R6
OUT = Path(args.out).resolve()
OUT.mkdir(parents=True, exist_ok=True)
DPI = 400
SEED = 20261125
N_DRAW = 5000
TOPN = 10
FS = 7.5        # 그림 안 가장 작은 글자(pt) - 17cm 폭에 넣으면 실제 크기 그대로
FT = 8.5        # 패널 제목
W_IN = 17.0 / 2.54

font_manager.fontManager.addfont(args.font)
if Path(args.font_bold).exists():
    font_manager.fontManager.addfont(args.font_bold)
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False})

# ---------------------------------------------------------------- 0. 비교표(45개 변수의 Theil's U · PI · SHAP 비중)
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
    "생육확률(Koutsoumanis)": "생육 확률 식",
}
# 45개에 들지 않는 입력 6개(permutation importance 대상 아님): 시군구·시도·품목 2단계·품목 3단계 범주, 국내·해외 구분, 기준일과 window 끝 간격
OTHER_KEYS = {"sgg", "sido", "p2", "p3", "src_route", "g"}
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
        return "생육 확률 식"
    raise ValueError(g)


def sig(x):
    return 0.5 * (1.0 + np.tanh(np.asarray(x) / 2.0))   # 넘침 없는 시그모이드


SH = (SV / "shap") if args.server else R6 / "02_재예측대조_SHAP_연구보고서" / "결과" / "shap"
z = np.load(SH / "shap_arrays.npz", allow_pickle=False)
cols = [str(c) for c in z["columns"]]
w, y, fx, b = z["weight"].astype(float), z["y"].astype(int), z["fx"].astype(float), float(z["base_value"])
sc = pq.read_table(SH / "shap_columns.parquet", columns=["row"] + cols).to_pandas()
PHI = sc[cols].to_numpy(np.float64)
meta = pd.read_csv(SH / "summary_columns.csv").set_index("column").loc[cols]
idv, grp, var = meta["id"].astype(str), meta["group"].astype(str), meta["variable"].astype(str)
# 변수 묶음: 범주 입력(CAT5)·시차(TIME)는 변수 하나씩, 그 밖은 등록부 그룹
gkey = np.where(idv.isin(["CAT5", "TIME"]).to_numpy(), var.to_numpy(), grp.to_numpy())
# 확률 단위 환산: 쌍마다 φ × (σ(f) − σ(기준값)) ÷ (f − 기준값)
gap = fx - b
s = np.where(np.abs(gap) > 1e-9, (sig(fx) - sig(b)) / np.where(np.abs(gap) > 1e-9, gap, 1.0), sig(b) * (1 - sig(b)))
PP = PHI * s[:, None]
names = list(dict.fromkeys(gkey))
M = np.stack([PP[:, gkey == k].sum(1) for k in names], 1)
GS = pd.DataFrame({"key": names, "mean_abs": (w[:, None] * np.abs(M)).sum(0) / w.sum()})   # 묶음 기여 |·| 가중 평균

imp = pd.read_csv((SV / "importance" if args.server else R6 / "08_순열중요도" / "연구보고서_변수45" / "결과") / "importance_summary.csv", encoding="utf-8-sig")
impg = imp[imp["target_kind"] == "group"].copy()
assert len(impg) == 45
G45 = list(impg["target"])
assert set(GS["key"]) - set(G45) == OTHER_KEYS and set(G45) <= set(GS["key"])
GS["share_all"] = GS["mean_abs"] / GS["mean_abs"].sum()                       # 입력 51개 합 = 1
t45 = GS.loc[GS["key"].isin(G45), "mean_abs"].sum()
GS["share_45"] = np.where(GS["key"].isin(G45), GS["mean_abs"] / t45, np.nan)  # 45개 변수 합 = 1
TG = pd.read_csv((SV / "theil" if args.server else R6 / "09_TheilU_중요도비교" / "결과" / "theil") / "theil_groups.csv", encoding="utf-8-sig").set_index("group")
assert set(TG.index) == set(G45)

P = impg.set_index("target")
gs_ = GS.set_index("key")
T = pd.DataFrame({"key": G45})
T["변수"] = T["key"].map(LABEL)
T["구분"] = T["key"].map(kind_of)
T["U"] = T["key"].map(TG["theil_u_max"])      # 여러 컬럼 변수는 컬럼별 U 의 최댓값
T["PI"] = T["key"].map(P["mean_I"])
T["SHAP"] = T["key"].map(gs_["share_45"])
T["SHAP_all"] = T["key"].map(gs_["share_all"])
for c, rc in (("U", "U_rank"), ("PI", "PI_rank"), ("SHAP", "SHAP_rank")):
    T[rc] = T[c].rank(ascending=False, method="min").astype(int)   # 값이 클수록 1위, 같은 값은 같은 순위
T = T.sort_values("PI_rank").reset_index(drop=True)
assert len(T) == 45 and T["변수"].notna().all()
NAME = dict(zip(T["key"], T["변수"]))

# ---------------------------------------------------------------- 상위 10개(SHAP 묶음 값은 위와 같은 계산)
keys45 = list(T["key"])
G = {k: PP[:, gkey == k].sum(1) for k in keys45}
mabs = {k: float((w * np.abs(G[k])).sum() / w.sum()) for k in keys45}
tot45 = sum(mabs.values())
for _, r in T.iterrows():
    assert abs(mabs[r["key"]] / tot45 - r["SHAP"]) < 1e-12, r["key"]
TU = T.sort_values(["U", "key"], ascending=[False, True]).head(TOPN).reset_index(drop=True)
TS = T.sort_values("SHAP_rank").head(TOPN).reset_index(drop=True)
TP = T.sort_values("PI_rank").head(TOPN).reset_index(drop=True)
print(json.dumps({"Theil's U": list(TU["변수"]), "SHAP": list(TS["변수"]), "Permutation importance": list(TP["변수"])},
                 ensure_ascii=False, indent=1))

# ---------------------------------------------------------------- 그림 틀(인치 단위 배치)
H_IN = 4.55
fig = plt.figure(figsize=(W_IN, H_IN), dpi=DPI)


def ax_in(x0, y0, wd, ht):   # 인치 -> 그림 비율
    return fig.add_axes([x0 / W_IN, y0 / H_IN, wd / W_IN, ht / H_IN])


def title_in(x0, y0, text):
    fig.text(x0 / W_IN, y0 / H_IN, text, fontsize=FT, fontweight="bold", va="bottom", ha="left")


# ---------------------------------------------------------------- (가) Theil's U 히트맵(rocket)
ROCKET = LinearSegmentedColormap.from_list("rocket_like", list(zip(
    np.linspace(0, 1, 8), ["#03051A", "#35193E", "#701F57", "#AD1759", "#E13342", "#F37651", "#F6B48F", "#FAEBDD"])))


def lum(rgb):
    c = np.array(rgb[:3])
    c = np.where(c <= 0.03928, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def vlen(t):
    return sum(0.55 if ord(c) < 128 else 1.0 for c in t)


def wrap(t, n=5.0):
    toks = []
    for m in re.finditer(r"\([^)]*\)|[^\s(]+", t):
        u, glued = m.group(), m.start() > 0 and t[m.start() - 1] != " "
        if u.startswith("(") and vlen(u) > n + 0.6:
            parts = u.split()
            toks += [(parts[0], glued)] + [(p, False) for p in parts[1:]]
        else:
            toks.append((u, glued))
    lines, cur = [], ""
    for u, glued in toks:
        nxt = cur + ("" if glued else " ") + u if cur else u
        if cur and vlen(nxt) > n:
            lines.append(cur)
            cur = u
        else:
            cur = nxt
    lines.append(cur)
    return "\n".join(lines)


umax = float(T["U"].max())
norm = Normalize(0, umax)
HX0, HW, HY0, HH = 0.30, 5.95, 3.77, 0.5
ax = ax_in(HX0, HY0, HW, HH)
ax.pcolormesh(np.arange(TOPN + 1), [0, 1], TU["U"].to_numpy()[None, :], cmap=ROCKET, norm=norm)
for j, val in enumerate(TU["U"]):
    ax.text(j + 0.5, 0.5, f"{val:.3f}", ha="center", va="center", fontsize=FS,
            color="#262626" if lum(ROCKET(norm(val))) > 0.408 else "white")
ax.set_xlim(0, TOPN)
ax.set_ylim(1, 0)
ax.set_xticks(np.arange(TOPN) + 0.5, [wrap(t, 6.5) for t in TU["변수"]], fontsize=FS, linespacing=1.05)
ax.set_yticks([0.5], ["검출 여부"], rotation=90, va="center", fontsize=FS)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.tick_params(length=2.5, pad=2)
title_in(0.04, HY0 + HH + 0.07, "(가) Theil's U 상위 10개 (학습 자료)")
cax = ax_in(HX0 + HW + 0.08, HY0, 0.07, HH)
cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=ROCKET), cax=cax, ticks=[0, 0.03, 0.06])
cb.outline.set_visible(False)
cb.ax.tick_params(labelsize=FS, length=2, pad=1.5)

# ---------------------------------------------------------------- (나) SHAP beeswarm
vr = pq.read_table(SH / "values_raw.parquet").to_pandas()
assert (vr["row"].to_numpy() == sc["row"].to_numpy()).all()
ONEHOT = ("x_static:season_", "x_static:aw_label_")
rep = {}
for k in TS["key"]:
    cand = [c for c in np.array(cols)[gkey == k]
            if not bool(meta.loc[c, "is_indicator"]) and not c.startswith(ONEHOT)]
    a = [(w * np.abs(PP[:, cols.index(c)])).sum() / w.sum() for c in cand]
    rep[k] = cand[int(np.argmax(a))] if cand else None
rng = np.random.default_rng(SEED)
draw = rng.choice(len(w), size=N_DRAW, replace=False, p=w / w.sum())
RB = LinearSegmentedColormap.from_list("red_blue_like", [(0.0, 0.5433775, 0.9842214), (1.0, 0.0, 0.3164)])

BY0, BH = 0.36, 2.6      # 아래 두 패널 축 위치(인치)
ax = ax_in(1.42, BY0, 1.62, BH)
cax = ax_in(3.09, BY0, 0.05, BH)
nf, row_h = TOPN, 0.4
ax.axvline(0, color="#999999", zorder=-1, lw=0.6)
for pos in range(nf):
    ax.axhline(pos, color="#cccccc", lw=0.4, dashes=(1, 4), zorder=-1)
for i, k in enumerate(TS["key"]):
    pos = nf - 1 - i
    sh = G[k][draw]
    vals = np.full(len(draw), np.nan) if rep[k] is None else vr[rep[k]].to_numpy(np.float64)[draw]
    N = len(sh)
    quant = np.round(100 * (sh - sh.min()) / (sh.max() - sh.min() + 1e-12))
    inds = np.argsort(quant + rng.standard_normal(N) * 1e-6)
    layer, last, ys = 0, -1, np.zeros(N)
    for ind in inds:
        if quant[ind] != last:
            layer = 0
        ys[ind] = np.ceil(layer / 2) * ((layer % 2) * 2 - 1)
        layer += 1
        last = quant[ind]
    ys *= 0.9 * (row_h / np.max(ys + 1))
    ok = np.isfinite(vals)
    kw = dict(s=0.9, alpha=1, linewidth=0, rasterized=True, zorder=3)
    if ok.sum() > 0 and np.unique(vals[ok]).size > 1:
        vmin, vmax = np.nanpercentile(vals[ok], 5), np.nanpercentile(vals[ok], 95)
        if vmin == vmax:
            vmin, vmax = np.nanpercentile(vals[ok], 1), np.nanpercentile(vals[ok], 99)
            if vmin == vmax:
                vmin, vmax = np.min(vals[ok]), np.max(vals[ok])
        cv = np.clip(vals, vmin, vmax)
        ax.scatter(sh[~ok], pos + ys[~ok], color="#777777", **kw)
        ax.scatter(sh[ok], pos + ys[ok], c=cv[ok], cmap=RB, vmin=vmin, vmax=vmax, **kw)
    else:
        ax.scatter(sh, pos + ys, color="#777777", **kw)
ax.set_yticks(range(nf), list(TS["변수"])[::-1], fontsize=FS)
ax.set_ylim(-0.7, nf - 0.3)
ax.set_xlabel("SHAP 값(예측 확률에 준 영향)", fontsize=FS, labelpad=2)
ax.tick_params(axis="x", labelsize=FS, length=2, pad=1.5)
ax.tick_params(axis="y", length=0, pad=2)
for sp in ("right", "top", "left"):
    ax.spines[sp].set_visible(False)
ax.spines["bottom"].set_linewidth(0.6)
cb = fig.colorbar(plt.cm.ScalarMappable(cmap=RB), cax=cax, ticks=[0, 1])
cb.set_ticklabels(["낮음", "높음"])
cb.ax.tick_params(labelsize=FS, length=0, pad=1.5)
cb.set_label("변수 값", size=FS, labelpad=-8, rotation=90)
cb.outline.set_visible(False)
title_in(0.04, BY0 + BH + 0.1, "(나) SHAP 상위 10개 (평균 |SHAP| 순, 평가 쌍)")

# ---------------------------------------------------------------- (다) Permutation importance(matplotlib 기본 막대)
PX0 = 3.55
ax = ax_in(4.83, BY0, 1.72, BH)
ax.barh(list(TP["변수"]), list(TP["PI"]), color="#1f77b4")
ax.invert_yaxis()
ax.tick_params(axis="y", labelsize=FS, pad=2, length=2)
ax.tick_params(axis="x", labelsize=FS, pad=1.5, length=2)
ax.set_xticks([0, 0.003, 0.006, 0.009], ["0", "0.003", "0.006", "0.009"])
ax.set_xlabel("검증 구간 가중 PR-AUC 평균 하락", fontsize=FS, labelpad=2)
for sp in ax.spines.values():
    sp.set_linewidth(0.6)
title_in(PX0, BY0 + BH + 0.1, "(다) Permutation importance 상위 10개 (검증 점수)")

fig.savefig(OUT / "fig_all.png", dpi=DPI, facecolor="white")
plt.close(fig)
print("saved", OUT / "fig_all.png")

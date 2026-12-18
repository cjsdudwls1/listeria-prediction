# -*- coding: utf-8 -*-
"""최종 모델 변수 45개의 Theil's U · SHAP · permutation importance 비교 그림 3개·표·비교 통계(Word 자료용, 로컬, 계산만).

대상 모델: 연구보고서 최종 모델(2차 LSTM + 연도별 무작위 언더샘플링 + 갱신 식품 특성 + 생육 확률 식).
변수 45개 = permutation importance 묶음(importance_summary.csv 의 target_kind = group).

입력(--server, 서버에서 받은 결과 폴더):
  shap/   shap_arrays.npz·shap_columns.parquet·summary_columns.csv·values_raw.parquet·shap_meta.json (shap_run.py)
  theil/  theil_groups.csv (theil_run.py)
  importance/importance_summary.csv (최종 permutation importance)
출력(--out):
  fig_theil.png : seaborn heatmap 꼴(한 줄, rocket 색) - Theil's U 상위 20개, 두 패널(1~10, 11~20), 같은 색 범위
  fig_shap.png  : shap.summary_plot beeswarm 꼴 - 평균 |SHAP|(확률 단위, 가중) 상위 20개
  fig_pi.png    : matplotlib 기본 가로 막대 꼴 - permutation importance 상위 20개
  table45.csv, compare_stats.json
seaborn·shap 패키지 없이 matplotlib 으로 같은 꼴을 그림. 그림 글자는 맑은 고딕(--font).

사용: python draw_compare.py --server out/server --out out/word [--font C:/Windows/Fonts/malgun.ttf]
"""
import argparse
import json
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
args = ap.parse_args()
R6 = Path(__file__).resolve().parents[1]                # 06_사후분석
SV = Path(args.server).resolve() if args.server else R6
OUT = Path(args.out).resolve()
OUT.mkdir(parents=True, exist_ok=True)
DPI = 300
SEED = 20261125
N_DRAW = 5000

font_manager.fontManager.addfont(args.font)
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

# ---------------------------------------------------------------- 1. Theil's U 히트맵(rocket)
# seaborn rocket: 끝점 + color_palette('rocket', 6) 값(1/7 ~ 6/7 자리)
ROCKET = LinearSegmentedColormap.from_list("rocket_like", list(zip(
    np.linspace(0, 1, 8), ["#03051A", "#35193E", "#701F57", "#AD1759", "#E13342", "#F37651", "#F6B48F", "#FAEBDD"])))


def lum(rgb):   # seaborn 글자색 규칙(relative luminance > .408 이면 어두운 글자)
    c = np.array(rgb[:3])
    c = np.where(c <= 0.03928, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


TU = T.sort_values(["U", "key"], ascending=[False, True]).head(20).reset_index(drop=True)
umax = float(T["U"].max())
norm = Normalize(0, umax)


def vlen(s):   # 보이는 폭(한글 1, 영문·숫자·괄호 0.55)
    return sum(0.55 if ord(c) < 128 else 1.0 for c in s)


def wrap(s, n=5.0):
    """긴 이름을 여러 줄로(띄어쓰기에서 끊고 괄호 묶음은 되도록 한 줄, 한 줄 한글 n 글자 폭 안팎) - A4 폭에서 읽히게."""
    import re
    toks = []   # (글자, 앞 글자와 붙여 쓰는지)
    for m in re.finditer(r"\([^)]*\)|[^\s(]+", s):
        t, glued = m.group(), m.start() > 0 and s[m.start() - 1] != " "
        if t.startswith("(") and vlen(t) > n + 0.6:
            parts = t.split()
            toks += [(parts[0], glued)] + [(p, False) for p in parts[1:]]
        else:
            toks.append((t, glued))
    lines, cur = [], ""
    for t, glued in toks:
        nxt = cur + ("" if glued else " ") + t if cur else t
        if cur and vlen(nxt) > n:
            lines.append(cur)
            cur = t
        else:
            cur = nxt
    lines.append(cur)
    return "\n".join(lines)


fig = plt.figure(figsize=(6.3, 4.3), dpi=DPI)
gs = fig.add_gridspec(2, 2, width_ratios=[40, 1], left=0.06, right=0.9, top=0.94, bottom=0.15, hspace=1.05, wspace=0.05)
for p in range(2):
    ax = fig.add_subplot(gs[p, 0])
    part = TU.iloc[p * 10:(p + 1) * 10]
    v = part["U"].to_numpy()[None, :]
    ax.pcolormesh(np.arange(11), [0, 1], v, cmap=ROCKET, norm=norm)
    for j, val in enumerate(part["U"]):
        col = ROCKET(norm(val))
        ax.text(j + 0.5, 0.5, f"{val:.3f}", ha="center", va="center", fontsize=8.5,
                color="#262626" if lum(col) > 0.408 else "white")
    ax.set_xlim(0, 10)
    ax.set_ylim(1, 0)
    ax.set_xticks(np.arange(10) + 0.5, [wrap(t) for t in part["변수"]], rotation=0, fontsize=7, linespacing=1.1)
    ax.set_yticks([0.5], ["검출 여부"], rotation=90, va="center", fontsize=8.5)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    ax.tick_params(length=3)
    ax.set_title(f"Theil's U 상위 {p * 10 + 1}~{p * 10 + 10}위", fontsize=9, loc="left")
cax = fig.add_subplot(gs[:, 1])
cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=ROCKET), cax=cax)
cb.outline.set_visible(False)
cb.ax.tick_params(labelsize=8)
fig.savefig(OUT / "fig_theil.png", dpi=DPI, facecolor="white")
plt.close(fig)


# ---------------------------------------------------------------- 2. SHAP beeswarm
keys45 = list(T["key"])
G = {k: PP[:, gkey == k].sum(1) for k in keys45}
mabs = {k: float((w * np.abs(G[k])).sum() / w.sum()) for k in keys45}
# 원천 확인: 45개 안 비중·51개 안 비중이 비교표 SHAP·SHAP_all 과 같은지
tot_all = sum(float((w * np.abs(PP[:, gkey == k].sum(1))).sum() / w.sum()) for k in dict.fromkeys(gkey))
tot45 = sum(mabs.values())
for _, r in T.iterrows():
    assert abs(mabs[r["key"]] / tot45 - r["SHAP"]) < 1e-12, r["key"]
    assert abs(mabs[r["key"]] / tot_all - r["SHAP_all"]) < 1e-12, r["key"]

TS = T.sort_values("SHAP_rank").head(20).reset_index(drop=True)
vr = pq.read_table(SH / "values_raw.parquet").to_pandas()
assert (vr["row"].to_numpy() == sc["row"].to_numpy()).all()

ONEHOT = ("x_static:season_", "x_static:aw_label_")
rep = {}
for k in TS["key"]:
    cand = [c for c in np.array(cols)[gkey == k]
            if not bool(meta.loc[c, "is_indicator"]) and not c.startswith(ONEHOT)]
    if not cand:
        rep[k] = None
        continue
    a = [(w * np.abs(PP[:, cols.index(c)])).sum() / w.sum() for c in cand]
    rep[k] = cand[int(np.argmax(a))]

rng = np.random.default_rng(SEED)
draw = rng.choice(len(w), size=N_DRAW, replace=False, p=w / w.sum())
n_draw_pos = int(y[draw].sum())

# shap red_blue 꼴(파랑 -> 자홍 -> 빨강)
RB = LinearSegmentedColormap.from_list("red_blue_like", [(0.0, 0.5433775, 0.9842214), (1.0, 0.0, 0.3164)])

nf = len(TS)
row_h = 0.4
fig = plt.figure(figsize=(6.6, nf * 0.36 + 1.2), dpi=DPI)
ax = fig.add_axes([0.36, 0.085, 0.53, 0.895])
cax = fig.add_axes([0.905, 0.085, 0.012, 0.895])
ax.axvline(0, color="#999999", zorder=-1, lw=0.9)
for pos in range(nf):
    ax.axhline(pos, color="#cccccc", lw=0.5, dashes=(1, 5), zorder=-1)
rep_info = []
for i, k in enumerate(TS["key"]):
    pos = nf - 1 - i
    sh = G[k][draw]
    vals = np.full(len(draw), np.nan) if rep[k] is None else vr[rep[k]].to_numpy(np.float64)[draw]
    # shap beeswarm 쌓기(100칸)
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
    vmin = vmax = None
    if ok.sum() > 0 and np.unique(vals[ok]).size > 1:
        vmin, vmax = np.nanpercentile(vals[ok], 5), np.nanpercentile(vals[ok], 95)
        if vmin == vmax:
            vmin, vmax = np.nanpercentile(vals[ok], 1), np.nanpercentile(vals[ok], 99)
            if vmin == vmax:
                vmin, vmax = np.min(vals[ok]), np.max(vals[ok])
        cv = np.clip(vals, vmin, vmax)
        ax.scatter(sh[~ok], pos + ys[~ok], color="#777777", s=5, alpha=1, linewidth=0, rasterized=True, zorder=3)
        ax.scatter(sh[ok], pos + ys[ok], c=cv[ok], cmap=RB, vmin=vmin, vmax=vmax, s=5, alpha=1, linewidth=0,
                   rasterized=True, zorder=3)
    else:
        ok = np.zeros(len(draw), bool)
        ax.scatter(sh, pos + ys, color="#777777", s=5, alpha=1, linewidth=0, rasterized=True, zorder=3)
    rep_info.append({"순위": i + 1, "변수": NAME[k], "평균 |SHAP|(확률, 가중)": mabs[k],
                     "점 색 컬럼": None if rep[k] is None else rep[k].split(":", 1)[1],
                     "점 색 컬럼 값 기준": None if rep[k] is None else str(meta.loc[rep[k], "value_basis"]),
                     "색 범위(5~95 분위수)": None if vmin is None else [float(vmin), float(vmax)],
                     "값 없는 점(회색) 비율": float(1 - ok.mean()),
                     "점 SHAP 범위": [float(sh.min()), float(sh.max())]})
ax.set_yticks(range(nf), list(TS["변수"])[::-1], fontsize=9.5)
ax.set_ylim(-1, nf)
ax.set_xlabel("SHAP 값(예측 확률에 준 영향)", fontsize=10)
ax.tick_params(axis="x", labelsize=8.5)
ax.tick_params(axis="y", length=0)
for sp in ("right", "top", "left"):
    ax.spines[sp].set_visible(False)
ax.xaxis.set_ticks_position("bottom")
cb = fig.colorbar(plt.cm.ScalarMappable(cmap=RB), cax=cax, ticks=[0, 1])
cb.set_ticklabels(["낮음", "높음"])
cb.ax.tick_params(labelsize=9, length=0)
cb.set_label("변수 값", size=10, labelpad=-4, rotation=90)
cb.outline.set_visible(False)
fig.savefig(OUT / "fig_shap.png", dpi=DPI, facecolor="white")
plt.close(fig)

# ---------------------------------------------------------------- 3. PI 가로 막대(matplotlib 기본)
TP = T.sort_values("PI_rank").head(20)
fig, ax = plt.subplots(figsize=(6.6, 5.2), dpi=DPI)
ax.barh(list(TP["변수"]), list(TP["PI"]), color="#1f77b4")
ax.invert_yaxis()
ax.set_title("Permutation Importance (검증 구간 가중 PR-AUC 평균 하락)", fontsize=10.5)
ax.tick_params(axis="y", labelsize=8.5)
ax.tick_params(axis="x", labelsize=8.5)
fig.tight_layout()
fig.savefig(OUT / "fig_pi.png", dpi=DPI, facecolor="white")
plt.close(fig)

# ---------------------------------------------------------------- 4. 표·통계
tab = pd.DataFrame({
    "변수": T["변수"], "구분": T["구분"],
    "Theil's U": T["U"], "Theil's U 순위": T["U_rank"],
    "Permutation importance": T["PI"], "Permutation importance 순위": T["PI_rank"],
    "SHAP 기여 비중(%, 45개 변수 합=100)": 100 * T["SHAP"], "SHAP 순위": T["SHAP_rank"],
    "SHAP 기여 비중(%, 입력 51개 합=100, 8.4 기준)": 100 * T["SHAP_all"],
}).sort_values("Permutation importance 순위", kind="stable")
tab.to_csv(OUT / "table45.csv", index=False, encoding="utf-8-sig")


def spearman(a, b_):
    return float(np.corrcoef(pd.Series(a).rank(), pd.Series(b_).rank())[0, 1])


corr = {"Theil's U - Permutation importance": spearman(T["U"], T["PI"]),
        "Theil's U - SHAP": spearman(T["U"], T["SHAP"]),
        "Permutation importance - SHAP": spearman(T["PI"], T["SHAP"])}
top = {m: list(T.sort_values(rc, kind="stable").head(10)["key"]) for m, rc in
       (("Theil's U", "U_rank"), ("Permutation importance", "PI_rank"), ("SHAP", "SHAP_rank"))}
st = {m: set(v) for m, v in top.items()}
U_, P_, S_ = st["Theil's U"], st["Permutation importance"], st["SHAP"]
overlap = {"Theil's U - Permutation importance": len(U_ & P_), "Theil's U - SHAP": len(U_ & S_),
           "Permutation importance - SHAP": len(P_ & S_), "세 방법 모두": len(U_ & P_ & S_)}
smp = json.loads((SH / "shap_meta.json").read_text(encoding="utf-8"))["sample"]
stats = {
    "대상": "45개 변수(permutation importance 묶음)",
    "Spearman 순위 상관": corr,
    "상위 10개 겹침 수": overlap,
    "세 방법 상위 10개에 모두 드는 변수": [NAME[k] for k in T["key"] if k in (U_ & P_ & S_)],
    "두 방법 상위 10개에 드는 변수": {
        "Theil's U ∩ Permutation importance": [NAME[k] for k in top["Theil's U"] if k in P_],
        "Theil's U ∩ SHAP": [NAME[k] for k in top["Theil's U"] if k in S_],
        "Permutation importance ∩ SHAP": [NAME[k] for k in top["Permutation importance"] if k in S_]},
    "방법별 상위 10개(순서대로)": {m: [NAME[k] for k in v] for m, v in top.items()},
    "SHAP 그림 방법": {
        "SHAP 값": "쌍마다 그 변수 컬럼들의 SHAP 을 확률 단위로 바꿔 더한 값(비교표 SHAP 비중과 같은 정의)",
        "변수 순서": "평균 |SHAP|(불검출 쌍 가중치 반영 가중 평균) 큰 순 = 비교표 SHAP 순위 1~20",
        "점 표집": f"계산한 {smp['n']:,}쌍(검출 {smp['n_pos']:,}·불검출 {smp['n_neg']:,}, 불검출 가중치 "
                 f"{smp['weight_neg']:.1f})에서 가중치에 비례해 복원 없이 {N_DRAW:,}쌍 무작위 추출(시드 {SEED}), "
                 f"뽑힌 검출 쌍 {n_draw_pos}개 - 평가 쌍 전체 분포를 나타냄",
        "점 색": "변수 안 값 컬럼(결측 표시·원핫 칸 제외) 가운데 평균 |SHAP|이 가장 큰 컬럼 하나의 원래 단위 값"
                "(시계열 컬럼은 window 마지막 7일 평균), 색 범위는 그 값의 5~95 분위수로 자름, 값 없는 점은 회색",
        "변수별": rep_info},
}
(OUT / "compare_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({k: stats[k] for k in ("Spearman 순위 상관", "상위 10개 겹침 수", "세 방법 상위 10개에 모두 드는 변수",
                                        "두 방법 상위 10개에 드는 변수")}, ensure_ascii=False, indent=1))
print(stats["SHAP 그림 방법"]["점 표집"])
for r in rep_info:
    print(r)

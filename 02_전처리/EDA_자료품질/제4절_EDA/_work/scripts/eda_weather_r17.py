"""(17회차) 제4절 새 항목 자료 — 기상·생장 변수와 검출 여부의 관계, 그림 10(검출·불검출 분포) 다시 그리기,
기준규격외 검출 구성. 원래 스크립트·CSV·그림은 그대로 두고 새 이름으로만 씀.

자료(EDA 스크립트가 쓴 것과 같은 파일, 읽기만 함):
- 시료 표 mirror/results/s0/0-1/apply/samples.parquet (676,150행; y·src_route·sgg·p2·p3·d)
- 변수 표 _work/feats/feats.parquet (build_feats.py 가 최종 판 입력 조립 함수로 만든 window 요약값, 필요한 칼럼만)
- 보조_PointBiserial_전체.csv (eda_rel.py 결과, 314개 변수)
- 시군구 일별 기상 mirror/results/s0/0-4_v2/시군구_일별_기상_0-4_합본.parquet (월별 그림의 당일 값, 필요한 칼럼만)
- 품목 이름표 _work/labels/t_prdlst_cl.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).parent))
import common as cm  # noqa: E402
from common import plt, save_fig, save_csv, style_ax, C_DOM, C_OV, C_GRAY, C_REF, C_TEXT  # noqa: E402
import varmeta as vm  # noqa: E402

BASE, WORK, MIR = cm.BASE, cm.WORK, cm.MIR
facts: dict = {}

# ------------------------------------------------------------------ 자료
s = pq.read_table(MIR / "results/s0/0-1/apply/samples.parquet",
                  columns=["lims_data_key", "y", "src_route", "sgg", "p2", "p3", "d"]).to_pandas()
s["d"] = pd.to_datetime(s["d"])
assert len(s) == 676_150 and int(s["y"].sum()) == 1_969

# ------------------------------------------------------------------ (1) Point-biserial: 검출 이력 제외 상위 10 / 기상 관측값 상위 10
pb = pd.read_csv(BASE / "보조_PointBiserial_전체.csv", encoding="utf-8-sig")
assert len(pb) == 314
pb["abs"] = pb["Point-biserial r"].abs()


def pb_top(df, name):
    t = df.sort_values("abs", ascending=False).head(10).reset_index(drop=True)
    t.insert(0, "순위", range(1, len(t) + 1))
    t["Point-biserial r(표기)"] = t["Point-biserial r"].map(lambda v: f"{v:+.5f}")
    t["관계 방향"] = np.where(t["Point-biserial r"] > 0, "검출과 같은 방향", "검출과 반대 방향")
    t["변수군(t4_10)"] = t["칼럼"].map(vm.var_group_t410)
    save_csv(t[["순위", "변수", "변수군(t4_10)", "Point-biserial r(표기)", "관계 방향", "값 있는 행", "그 행의 검출",
                "Point-biserial r", "칼럼", "변수군"]], name)
    return t


nh = pb[pb["변수군"] != "검출 이력"]
t19 = pb_top(nh, "t4_19_PointBiserial_이력제외_상위10.csv")
WX_FAM = ("기상", "이동평균 차감", "표준강수지수", "단기 기상", "습도·이슬점")
wx = pb[pb["변수군"].isin(WX_FAM)]
t19b = pb_top(wx, "t4_19b_PointBiserial_기상관측_상위10.csv")
facts["pb"] = {
    "이력제외_변수수": int(len(nh)), "기상관측_변수수": int(len(wx)),
    "이력제외_abs_max": float(nh["abs"].max()), "기상관측_abs_max": float(wx["abs"].max()),
    "이력제외_abs>0.02": int((nh["abs"] > 0.02).sum()), "기상관측_abs>0.02": int((wx["abs"] > 0.02).sum()),
    "기상관측_abs>0.01": int((wx["abs"] > 0.01).sum()),
    "이력제외_상위10_변수군": t19["변수군"].value_counts().to_dict(),
    "기상관측_상위10_변수군": t19b["변수군(t4_10)"].value_counts().to_dict(),
    "이력_abs_min": float(pb[pb["변수군"] == "검출 이력"]["abs"].min()),
    "이력_abs_max": float(pb[pb["변수군"] == "검출 이력"]["abs"].max()),
}

# ------------------------------------------------------------------ (2) 주요 기상 변수 10분위 검출률(국내)
VARS = [("avg_temp__mean", "평균기온 (60일 평균)", "℃"),
        ("rain__sum", "강수량 (60일 합계)", "mm"),
        ("rh1", "하루 전 상대습도", "%"),
        ("solar_rad__mean", "일사량 (60일 평균)", "MJ/m²"),
        ("soil_moist__mean", "토양수분 (60일 평균)", "%"),
        ("avg_wind__mean", "평균풍속 (60일 평균)", "m/s")]
for c, lab, _ in VARS:
    assert vm.var_label(c) == lab, (c, vm.var_label(c), lab)
f = pq.read_table(WORK / "feats/feats.parquet", columns=["lims_data_key"] + [c for c, _, _ in VARS]).to_pandas()
m = s.merge(f, on="lims_data_key", how="left", validate="one_to_one")
dom = m[m["src_route"] == "domestic"].copy()
assert len(dom) == 628_586 and int(dom["y"].sum()) == 1_844
dom_rate = dom["y"].mean() * 100
rows = []
for c, lab, unit in VARS:
    v = dom[[c, "y"]].dropna()
    q = pd.qcut(v[c], 10, labels=False, duplicates="drop")
    g = v.groupby(q).agg(건수=("y", "size"), 검출=("y", "sum"), 최솟값=(c, "min"), 최댓값=(c, "max"))
    for k, r in g.iterrows():
        rows.append({"변수": lab, "단위": unit, "칼럼": c, "구간": int(k) + 1, "구간 수": len(g),
                     "최솟값": r["최솟값"], "최댓값": r["최댓값"], "건수": int(r["건수"]), "검출": int(r["검출"]),
                     "검출률(%)": r["검출"] / r["건수"] * 100, "값 있는 행": len(v), "그 행의 검출": int(v["y"].sum())})
dec = pd.DataFrame(rows)
dec["검출률(표기)"] = dec["검출률(%)"].map(lambda x: f"{x:.2f}")
save_csv(dec, "t4_20_기상변수_10분위_검출률.csv")
facts["decile"] = {}
for c, lab, unit in VARS:
    d_ = dec[dec["칼럼"] == c]
    top = d_.loc[d_["검출률(%)"].idxmax()]
    low = d_.loc[d_["검출률(%)"].idxmin()]
    facts["decile"][lab] = {
        "구간수": int(d_["구간 수"].iloc[0]), "값있는행": int(d_["값 있는 행"].iloc[0]),
        "1구간": [round(float(d_.iloc[0]["최솟값"]), 2), round(float(d_.iloc[0]["최댓값"]), 2), round(float(d_.iloc[0]["검출률(%)"]), 2)],
        "10구간": [round(float(d_.iloc[-1]["최솟값"]), 2), round(float(d_.iloc[-1]["최댓값"]), 2), round(float(d_.iloc[-1]["검출률(%)"]), 2)],
        "최고": [int(top["구간"]), round(float(top["검출률(%)"]), 2)],
        "최저": [int(low["구간"]), round(float(low["검출률(%)"]), 2)],
        "검출률_전체": [round(float(x), 2) for x in d_["검출률(%)"]],
    }

fig, axes = plt.subplots(2, 3, figsize=(6.2, 4.3), sharey=True)
ymax = dec["검출률(%)"].max() * 1.22
for ax, (c, lab, unit) in zip(axes.flat, VARS):
    d_ = dec[dec["칼럼"] == c]
    ax.bar(d_["구간"], d_["검출률(%)"], width=0.72, color=C_DOM)
    ax.axhline(dom_rate, color=C_REF, linestyle="--", linewidth=0.9)
    ax.set_title(f"{lab}", fontsize=8.5, color=C_TEXT, pad=3)
    lo, hi = d_.iloc[0], d_.iloc[-1]
    fmt = (lambda x: f"{x:,.0f}") if c == "rain__sum" else (lambda x: f"{x:.1f}")
    ax.text(0.02, 0.97, f"1구간 {fmt(lo['최솟값'])}~{fmt(lo['최댓값'])}{unit}\n10구간 {fmt(hi['최솟값'])}~{fmt(hi['최댓값'])}{unit}",
            transform=ax.transAxes, ha="left", va="top", fontsize=8, color=C_TEXT)
    ax.set_xticks(range(1, 11))
    ax.tick_params(axis="both", labelsize=8)
    ax.set_ylim(0, ymax)
    style_ax(ax, "y")
for ax in axes[:, 0]:
    ax.set_ylabel("검출률(%)", fontsize=8)
for ax in axes[1, :]:
    ax.set_xlabel("구간(값이 작은 쪽 → 큰 쪽)", fontsize=8)
fig.tight_layout(h_pad=1.0, w_pad=0.6)
save_fig(fig, "f4_12_기상변수_10분위_검출률.png")

# ------------------------------------------------------------------ (3) 월별 검출률과 기상 흐름(국내)
w = pq.read_table(MIR / "results/s0/0-4_v2/시군구_일별_기상_0-4_합본.parquet",
                  columns=["sgg_code", "date", "avg_temp", "rain", "rh"]).to_pandas()
w["date"] = pd.to_datetime(w["date"])
dm = dom[["lims_data_key", "y", "sgg", "d", "avg_temp__mean", "rain__sum", "rh1"]].merge(
    w.rename(columns={"sgg_code": "sgg", "date": "d"}), on=["sgg", "d"], how="left", validate="many_to_one")
assert len(dm) == len(dom)
dm["month"] = dm["d"].dt.month
mon = dm.groupby("month").agg(건수=("y", "size"), 검출=("y", "sum"),
                              당일평균기온=("avg_temp", "mean"), window평균기온=("avg_temp__mean", "mean"),
                              당일강수량=("rain", "mean"), window강수량합계=("rain__sum", "mean"),
                              당일상대습도=("rh", "mean"), 하루전상대습도=("rh1", "mean"),
                              당일값있는행=("avg_temp", "count")).reset_index()
mon["검출률(%)"] = mon["검출"] / mon["건수"] * 100
mon.insert(0, "월", mon.pop("month"))
save_csv(mon, "t4_21_월별_검출률_기상.csv")
facts["monthly"] = {
    "당일값_결측행": int(len(dm) - dm["avg_temp"].notna().sum()),
    "검출률": {int(r["월"]): round(float(r["검출률(%)"]), 2) for _, r in mon.iterrows()},
    "당일평균기온": {int(r["월"]): round(float(r["당일평균기온"]), 1) for _, r in mon.iterrows()},
    "window평균기온": {int(r["월"]): round(float(r["window평균기온"]), 1) for _, r in mon.iterrows()},
    "window강수량합계": {int(r["월"]): round(float(r["window강수량합계"]), 0) for _, r in mon.iterrows()},
    "하루전상대습도": {int(r["월"]): round(float(r["하루전상대습도"]), 1) for _, r in mon.iterrows()},
    "당일강수량": {int(r["월"]): round(float(r["당일강수량"]), 1) for _, r in mon.iterrows()},
    "pearson_월검출률_당일기온": float(np.corrcoef(mon["검출률(%)"], mon["당일평균기온"])[0, 1]),
    "pearson_월검출률_window기온": float(np.corrcoef(mon["검출률(%)"], mon["window평균기온"])[0, 1]),
}

x = mon["월"].to_numpy()
fig, axes = plt.subplots(3, 1, figsize=(6.0, 5.4), sharex=True, gridspec_kw={"height_ratios": [1.15, 1, 1]})
ax = axes[0]
ax.bar(x, mon["검출률(%)"], width=0.7, color=C_DOM)
ax.axhline(dom_rate, color=C_REF, linestyle="--", linewidth=0.9)
for xi, v in zip(x, mon["검출률(%)"]):
    ax.text(xi, v + 0.008, f"{v:.2f}", ha="center", va="bottom", fontsize=8, color=C_TEXT)
ax.set_ylabel("검출률(%)", fontsize=8)
ax.set_ylim(0, mon["검출률(%)"].max() * 1.25)
ax.set_title("국내 월별 검출률", fontsize=8.5, loc="left", color=C_TEXT)
ax = axes[1]
ax.plot(x, mon["당일평균기온"], color=C_OV, linewidth=2, marker="o", markersize=4, label="검체 기준일 당일 평균기온")
ax.plot(x, mon["window평균기온"], color=C_GRAY, linewidth=2, marker="s", markersize=4, label="평균기온 (60일 평균)")
ax.set_ylabel("℃", fontsize=8)
ax.legend(fontsize=8, frameon=False, loc="upper left")
ax.set_title("월별 평균기온(검체 평균)", fontsize=8.5, loc="left", color=C_TEXT)
ax = axes[2]
ax.plot(x, mon["window강수량합계"], color=C_DOM, linewidth=2, marker="o", markersize=4, label="강수량 (60일 합계)")
ax.set_ylabel("mm", fontsize=8)
ax.set_title("월별 강수량 (60일 합계)(검체 평균)", fontsize=8.5, loc="left", color=C_TEXT)
ax.set_xticks(range(1, 13))
ax.set_xticklabels([f"{i}월" for i in range(1, 13)])
for a in axes:
    a.tick_params(axis="both", labelsize=8)
    style_ax(a, "y")
fig.tight_layout(h_pad=0.8)
save_fig(fig, "f4_13_월별_검출률_기상.png")

# ------------------------------------------------------------------ (4) 그림 10 다시 그리기(검출 막대가 보이게 두 칸)
n = len(s)
pos = int(s["y"].sum())
neg = n - pos
rt = s.groupby("src_route")["y"].agg(["size", "sum"])
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.2, 2.9), gridspec_kw={"width_ratios": [1.15, 1]})
a1.barh([1, 0], [neg, pos], color=[C_GRAY, C_DOM], height=0.55)
a1.set_xscale("log")
a1.set_xlim(1e2, 4e6)
a1.set_yticks([1, 0])
a1.set_yticklabels(["불검출", "검출"], fontsize=8)
a1.text(neg * 1.15, 1, f"{neg:,}건\n({neg / n * 100:.2f}%)", va="center", fontsize=8, color=C_TEXT)
a1.text(pos * 1.15, 0, f"{pos:,}건\n({pos / n * 100:.2f}%)", va="center", fontsize=8, color=C_TEXT)
a1.set_xticks([1e2, 1e3, 1e4, 1e5, 1e6])
a1.set_xticklabels(["100", "1,000", "1만", "10만", "100만"])
a1.minorticks_off()
a1.set_xlabel("건수(로그 스케일)", fontsize=8)
a1.set_title("검출·불검출 건수", fontsize=8.5, loc="left", color=C_TEXT)
a1.tick_params(axis="x", labelsize=8)
style_ax(a1, "x")
labs = ["국내", "해외", "전체"]
vals = [rt.loc["domestic", "sum"] / rt.loc["domestic", "size"] * 100, rt.loc["overseas", "sum"] / rt.loc["overseas", "size"] * 100,
        pos / n * 100]
cnts = [int(rt.loc["domestic", "sum"]), int(rt.loc["overseas", "sum"]), pos]
a2.bar(range(3), vals, color=[C_DOM, C_OV, C_GRAY], width=0.6)
for i, (v, k) in enumerate(zip(vals, cnts)):
    a2.text(i, v + 0.006, f"{v:.2f}%\n(검출 {k:,}건)", ha="center", va="bottom", fontsize=8, color=C_TEXT)
a2.set_xticks(range(3))
a2.set_xticklabels(labs, fontsize=8)
a2.set_ylim(0, 0.42)
a2.set_ylabel("검출률(%)", fontsize=8)
a2.set_title("국내/해외 구분별 검출률", fontsize=8.5, loc="left", color=C_TEXT)
a2.tick_params(axis="y", labelsize=8)
style_ax(a2, "y")
fig.tight_layout(w_pad=1.2)
save_fig(fig, "f4_07b_검출_불검출_분포_r17.png")
facts["fig10"] = {"n": n, "pos": pos, "neg": neg, "route": {k: [int(rt.loc[k, "size"]), int(rt.loc[k, "sum"])] for k in rt.index}}

# ------------------------------------------------------------------ (5) 기준규격외 검출 구성
cl = pd.read_csv(WORK / "labels/t_prdlst_cl.csv", dtype=str).set_index("prdlst_cd")
nm, top = cl["kor_nm"].to_dict(), cl["htrk_prdlst_cd"].to_dict()
s["lv1"] = s["p2"].map(top).map(nm)
z = s[s["lv1"] == "기준규격외"]
zc = (z.groupby(["src_route", "p2", "p3"])["y"].agg(건수="size", 검출="sum").reset_index())
zc["품목군"] = zc["p2"].map(nm)
zc["식품종"] = zc["p3"].map(nm)
zc = zc.sort_values(["검출", "건수"], ascending=False)
save_csv(zc[["src_route", "p2", "품목군", "p3", "식품종", "건수", "검출"]], "t4_22_기준규격외_검출구성.csv")
zl2 = cl[(cl["lv"] == "2.0") & (cl["hrnk_prdlst_cd"] == "Z0000000000000")]
facts["zclass"] = {
    "건수": int(len(z)), "검출": int(z["y"].sum()), "국내건수": int((z["src_route"] == "domestic").sum()),
    "검출있는_식품종": zc[zc["검출"] > 0][["품목군", "식품종", "p3", "건수", "검출"]].astype(str).values.tolist(),
    "시료_품목군수": int(z["p2"].nunique()), "시료_품목군": z["p2"].map(nm).value_counts().to_dict(),
    "분류표_Z_2단계_수": int(len(zl2)), "분류표_Z_2단계_이름": zl2["kor_nm"].tolist(),
}
json.dump(facts, open(WORK / "weather_r17_facts.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
print(json.dumps(facts, ensure_ascii=False, indent=1, default=str)[:9000])

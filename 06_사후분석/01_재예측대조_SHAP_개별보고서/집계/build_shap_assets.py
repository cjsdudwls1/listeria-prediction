"""shap 묶음: 아플라톡신 v20 XAI 절(채널별 기여 비중 표·그림) 꼴의 표·그림·근거.

계산은 shap_post/measure_compare.py 의 'A = 아플라톡신 방식'(확률 단위)을 그대로 다시 함:
  쌍마다 φ × (σ(f) − σ(기준값)) ÷ (f − 기준값) → 변수(summary_columns.variable) 단위 컬럼 합 → |·| 가중 평균
  → 채널 = 변수 값 합, 비중 = 채널 합 ÷ 전체 합. 결과를 measure 출력과 대조(assert).
(나) 판(11-19 4회차 검수): 같은 계산을 입력 컬럼(194) 단위로 → _alt_컬럼194/(표·그림·상위 10·194컬럼). 담당자·사용자가 단위를 고름.
검수 하 근거: 덧셈 성질(φ 합 vs 로그오즈 차)·해외 대기질 모델 입력 값(values_model 0.0 / values_raw 결측) → facts.json.
읽기만: report_1118_out/shap/, shap_post/out/channel_map.csv, shap_post/measure/, vars/tables/T3-24.
쓰기: report_assets/shap/ 아래만.
"""
from __future__ import annotations

import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from matplotlib import font_manager

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]                 # 리스테리아 폴더
SH = HERE.parent / "결과" / "shap"
CMAP = HERE.parents[1] / "08_순열중요도" / "개별보고서_채널" / "channel_map.csv"
MEAS = HERE / "measure"                # 집계/measure_compare.py 결과
T324 = ROOT / "02_전처리" / "EDA_자료품질" / "제3절_변수" / "tables" / "T3-24_입력변수_전체목록_194.csv"
OUT = HERE.parent / "결과" / "보고서_표그림"
CHK = OUT / "_check"
CHK.mkdir(parents=True, exist_ok=True)


def r1(x: float) -> str:
    """% 값을 소수 1자리로 반올림 한 번(사사오입)."""
    return str(Decimal(repr(float(x))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


# ---------- 1. 계산(measure_compare.py A 방식 그대로) ----------
z = np.load(SH / "shap_arrays.npz", allow_pickle=False)
cols = [str(c) for c in z["columns"]]
w, y, fx, b = z["weight"].astype(float), z["y"].astype(int), z["fx"].astype(float), float(z["base_value"])
PHI = pq.read_table(SH / "shap_columns.parquet", columns=cols).to_pandas().to_numpy(np.float64)
pairs = pq.read_table(SH / "shap_pairs.parquet", columns=["src_route"]).to_pandas()
ov = pairs["src_route"].astype(str).eq("overseas").to_numpy()
meta = pd.read_csv(SH / "summary_columns.csv").set_index("column").loc[cols]
var = meta["variable"].astype(str).to_numpy()
cm = pd.read_csv(CMAP, index_col=0)["channel"]
assert set(cm.index) == set(cols) and len(cm) == 194
ch = cm.reindex(cols).to_numpy()


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


gap = fx - b
s = np.where(np.abs(gap) > 1e-9, (sig(fx) - sig(b)) / np.where(np.abs(gap) > 1e-9, gap, 1.0), sig(b) * (1 - sig(b)))
vars_ = list(dict.fromkeys(var))
VP = np.stack([PHI[:, var == v].sum(1) for v in vars_], 1)
vch = np.array([ch[var == v][0] for v in vars_])
for v in vars_:  # 변수 안 컬럼이 모두 같은 채널인지
    assert len(set(ch[var == v])) == 1, v
subs = {"전체": (np.ones(len(y), bool), w), "국내": (~ov, w), "해외": (ov, w), "검출 쌍": (y == 1, np.ones(len(y)))}
V = pd.DataFrame({"variable": vars_, "channel": vch})
for name, (m, ww) in subs.items():
    a = (ww[m][:, None] * np.abs(VP[m] * s[m][:, None])).sum(0) / ww[m].sum()
    V[f"{name}_mean_abs_prob"] = a
    V[f"{name}_share"] = a / a.sum()
V["전체_rank"] = V["전체_mean_abs_prob"].rank(ascending=False, method="min").astype(int)
V = V.sort_values("전체_rank").reset_index(drop=True)

# 대조 1: measure 출력(변수)
MV = pd.read_csv(MEAS / "measure_compare_variables.csv").set_index("variable")
dmax = 0.0
for name in subs:
    d = np.abs(V.set_index("variable")[f"{name}_share"] - MV.loc[V["variable"], f"{name}_확률_share"].to_numpy())
    dmax = max(dmax, float(d.max()))
assert dmax < 1e-12, dmax

# 116 변수 묶음 구성(11-19 검수: 본문 설명과 맞춤) - 값·결측 쌍 63, food_aw 10컬럼, season 4, src_route 2, wind_dir 2, wind_dir_anom 2
GRP = meta.groupby("variable").size()
multi = GRP[GRP > 1]
assert set(multi[multi > 2].index) == {"food_aw", "season"} and multi["food_aw"] == 10 and multi["season"] == 4
assert {v: multi[v] for v in ("src_route", "wind_dir", "wind_dir_anom")} == {"src_route": 2, "wind_dir": 2, "wind_dir_anom": 2}
pairs_na = [v for v in multi.index if multi[v] == 2 and v not in ("src_route", "wind_dir", "wind_dir_anom")]
assert len(pairs_na) == 63 and int((multi - 1).sum()) == 194 - 116
for v in pairs_na:
    cc = meta.index[meta["variable"] == v]
    assert sum(c.endswith("__na") or "_na" in c for c in cc) >= 1, (v, list(cc))
assert set(meta.index[meta["variable"] == "src_route"]) == {"x_static:ov_struct_na", "x_static:src_route01"}

# 채널
n_cols = cm.groupby(cm).size()
C = V.groupby("channel").agg(**{f"{n}_mean_abs_prob": (f"{n}_mean_abs_prob", "sum") for n in subs},
                             n_var=("variable", "size"))
C["n_cols"] = n_cols.reindex(C.index)
for n in subs:
    C[f"{n}_share"] = C[f"{n}_mean_abs_prob"] / C[f"{n}_mean_abs_prob"].sum()
MC = pd.read_csv(MEAS / "measure_compare_channels.csv").set_index("channel")
dmaxc = max(float(np.abs(C[f"{n}_share"] - MC.loc[C.index, f"{n}_확률_share"]).max()) for n in subs)
assert dmaxc < 1e-12, dmaxc
assert (C["n_var"] == MC.loc[C.index, "n_var"]).all()
assert int(C["n_cols"].sum()) == 194 and int(C["n_var"].sum()) == len(vars_) == 116

# 대조 2: 사용자에게 보고한 요약(final_msg.md)의 아플라톡신 방식 숫자
for chn, pct in {"식품 분류·품목": "21.8", "검사·검출 이력": "19.3", "생산 지역·원산국": "18.2", "리스테리아 생장 조건": "16.4"}.items():
    assert r1(100 * C.loc[chn, "전체_share"]) == pct, chn

# ---------- 2. 표(X01): 채널 | 변수 수(비중을 잰 변수 단위, 합 116) | 전체 | 국내 | 해외 ----------
# 11-19 검수: 표의 '변수 수' = 본문 '116개 변수'·상위 10 변수와 같은 단위(입력 컬럼 수 194 는 X01b)
ORDER = ["검사·검출 이력", "식품 분류·품목", "생산 지역·원산국", "계절·예측 시차", "기온·열환경", "습도·수분환경", "바람",
         "대기질", "토양환경", "리스테리아 생장 조건", "지역 외부 지표"]  # [A] 표 행 순서 + 우리에만 있는 바람·지역 외부 지표
assert set(ORDER) == set(C.index)
T = pd.DataFrame({"채널": ORDER,
                  "변수 수": [int(C.loc[c, "n_var"]) for c in ORDER],
                  "전체": [r1(100 * C.loc[c, "전체_share"]) for c in ORDER],
                  "국내": [r1(100 * C.loc[c, "국내_share"]) for c in ORDER],
                  "해외": [r1(100 * C.loc[c, "해외_share"]) for c in ORDER]})
T.to_csv(OUT / "X01_표_채널별_기여비중.csv", index=False, encoding="utf-8-sig")
col_sum = {k: round(sum(float(v) for v in T[k]), 1) for k in ("전체", "국내", "해외")}

# 근거(보고서에 넣지 않음): 반올림 전 값·변수 단위 수·검출 쌍 열
CB = C.loc[ORDER].copy()
CB.insert(0, "컬럼 수(입력 194개 기준)", CB.pop("n_cols"))
CB.insert(1, "변수 수(비중을 잰 116개 기준 = X01 표)", CB.pop("n_var"))
CB.to_csv(OUT / "X01b_참고_채널별_기여비중_근거.csv", encoding="utf-8-sig")

# ---------- 3. 상위 10 변수 이름표 ----------
t324 = pd.read_csv(T324).set_index("변수명")
base_col = (meta.assign(nm=[c.split(":", 1)[1] for c in cols])
            .query("is_indicator == False").groupby("variable")["nm"].apply(list))
SHORT = {  # 그림 이름표 — T3-24 '변수 뜻'을 줄인 것(뜻을 바꾸지 않음). 12회차(11-20): 품목 2단계 → 품목군, 3단계 → 식품종(사용자 '아플라톡신에 맞춰')
    "sgg": "시군구(해외는 나라)",
    "p3": "식품종",
    "p2": "품목군",
    "sido": "시도",
    "hist_logn5y_u": "식품종×시군구 · 5년 로그 검사 수",
    "hist_logn1y_u": "식품종×시군구 · 1년 로그 검사 수",
    "hist_logn1y_p3": "식품종 · 1년 로그 검사 수",
    "hist_logn1y_sgg": "시군구 · 1년 로그 검사 수",
    "woe_sgg": "시군구 · 5년 WOE",
    "woe_p2": "품목군 · 5년 WOE",
    "hist_unc1y_p3": "식품종 · 1년 검출률 불확실성",
    "hist_rate5y_p3": "식품종 · 5년 스무딩 검출률",
    "gr1_npos": "온도 생장 적합도 > 0 인 날 수",
    "soil_moist": "토양수분",
}
NOLABEL = "설명 없음 - 확인 필요"
rows = []
for _, r in V.head(10).iterrows():
    v = r["variable"]
    bc = base_col.get(v, [])
    meaning = " / ".join(str(t324.loc[c, "변수 뜻"]) for c in bc if c in t324.index) or NOLABEL
    rows.append({"순위": int(r["전체_rank"]), "변수(116 단위, variables_all_116.csv 와 같은 이름)": v,
                 "값 컬럼명(입력 컬럼, 결측 표시 컬럼 제외)": " + ".join(bc), "그림 이름": SHORT.get(v, NOLABEL),
                 "변수 뜻(T3-24)": meaning, "채널": r["channel"],
                 "전체(%)": r1(100 * r["전체_share"]), "국내(%)": r1(100 * r["국내_share"]),
                 "해외(%)": r1(100 * r["해외_share"]), "검출 쌍(%)": r1(100 * r["검출 쌍_share"]),
                 "전체 비중(반올림 전)": r["전체_share"]})
TOP = pd.DataFrame(rows)
TOP.to_csv(OUT / "X02b_참고_기여상위10변수.csv", index=False, encoding="utf-8-sig")
V.to_csv(CHK / "variables_all_116.csv", index=False, encoding="utf-8-sig")

# ---------- 4. 그림(X02): [A] 꼴 두 판 ----------
font_manager.fontManager.addfont("C:/Windows/Fonts/malgun.ttf")   # 맑은 고딕(없으면 글꼴 이름만 지정해도 됨)
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 9})
# 11-19 5회차: 보고서에 놓일 폭(본문 170mm = 6.69in)으로 그려 1:1 로 놓이게 함 - 모든 글자 9pt 이상(제목 10pt). 숫자·색·정렬은 그대로, 판 배치만 좌우 → 위아래
FIG_W_IN = 170 / 25.4
NAVY, ORANGE, GREEN, GREY = "#1F4E79", "#C55A11", "#548235", "#8C8C8C"
GROUP = {"검사·검출 이력": NAVY, "식품 분류·품목": ORANGE, "생산 지역·원산국": ORANGE, "계절·예측 시차": GREY}
colr = lambda c: GROUP.get(c, GREEN)
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator


def draw(ch_share: pd.Series, top: pd.DataFrame, path: Path) -> None:
    """ch_share = 채널 → 비중(0~1), top = 상위 10(순위 차례, '그림 이름'·'채널'·'전체 비중(반올림 전)')."""
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(FIG_W_IN, 7.6), layout="constrained",
                                 gridspec_kw={"height_ratios": [11, 10]})
    cs = ch_share.sort_values(ascending=True)
    vals = 100 * cs.to_numpy()
    a1.barh(range(len(cs)), vals, color=[colr(c) for c in cs.index], height=0.62)
    a1.set_yticks(range(len(cs)), cs.index)
    for i, v_ in enumerate(vals):
        a1.text(v_ + 0.3, i, f"{r1(v_)}%", va="center", fontsize=9)
    a1.set_xlim(0, max(vals) * 1.22)
    a1.set_xlabel("기여 비중 (%)")
    a1.set_title("채널별 기여 비중 (최종 모델)", fontsize=10)
    tp = top.iloc[::-1]
    tv = 100 * tp["전체 비중(반올림 전)"].to_numpy()
    a2.barh(range(len(tp)), tv, color=[colr(c) for c in tp["채널"]], height=0.62)
    a2.set_yticks(range(len(tp)), tp["그림 이름"])
    a2.set_xlabel("기여 비중 (%)")
    a2.xaxis.set_major_locator(MaxNLocator(integer=True))
    a2.set_title("기여 상위 10개 변수 (최종 모델)", fontsize=10)
    a2.legend(handles=[Patch(color=NAVY, label="검사·검출 이력"), Patch(color=ORANGE, label="식품 분류·품목 · 생산 지역·원산국"),
                       Patch(color=GREEN, label="기상·환경·생장 조건"), Patch(color=GREY, label="계절·예측 시차")],
              loc="lower right", fontsize=9, frameon=True)
    for ax in (a1, a2):
        ax.tick_params(labelsize=9)
        ax.xaxis.label.set_size(9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color="#E0E0E0", linewidth=0.6)
        ax.set_axisbelow(True)
    fig.savefig(path, dpi=200, facecolor="white")   # bbox tight 안 씀 - 픽셀 폭 = 170mm × 200dpi 고정
    plt.close(fig)


draw(C["전체_share"], TOP, OUT / "X02_그림_채널별_기여비중_상위10변수.png")

# ---------- 4b. (나) 판 = 입력 컬럼(194) 단위로 잰 같은 표·그림(11-19 4회차 검수 - 담당자·사용자가 단위를 고를 수 있게) ----------
# 다른 점은 단 하나: 변수 안 컬럼을 부호째 더하지 않고 컬럼마다 |확률 단위 기여| 를 가중 평균함(채널 = 컬럼 값 합)
ALT = OUT / "_alt_컬럼194"
ALT.mkdir(exist_ok=True)
CC = pd.DataFrame({"column": cols, "variable": var, "channel": ch, "is_indicator": meta["is_indicator"].astype(bool).to_numpy()})
for name, (m, ww) in subs.items():
    a = (ww[m][:, None] * np.abs(PHI[m] * s[m][:, None])).sum(0) / ww[m].sum()
    CC[f"{name}_mean_abs_prob"] = a
    CC[f"{name}_share"] = a / a.sum()
CC["전체_rank"] = CC["전체_mean_abs_prob"].rank(ascending=False, method="min").astype(int)
CC = CC.sort_values("전체_rank").reset_index(drop=True)
CA = CC.groupby("channel").agg(**{f"{n}_share": (f"{n}_share", "sum") for n in subs}, n_cols=("column", "size"))
TA = pd.DataFrame({"채널": ORDER,
                   "입력 컬럼 수": [int(CA.loc[c, "n_cols"]) for c in ORDER],
                   "전체": [r1(100 * CA.loc[c, "전체_share"]) for c in ORDER],
                   "국내": [r1(100 * CA.loc[c, "국내_share"]) for c in ORDER],
                   "해외": [r1(100 * CA.loc[c, "해외_share"]) for c in ORDER]})
TA.to_csv(ALT / "X01_표_채널별_기여비중_컬럼기준.csv", index=False, encoding="utf-8-sig")
# 12회차: 반올림 전 채널 비중(그림 다시 그리기용 - 본 폴더 X01b 와 같은 꼴, 컬럼 단위)
CA.loc[ORDER].rename_axis("channel").to_csv(ALT / "X01b_참고_채널별_기여비중_근거_컬럼기준.csv", encoding="utf-8-sig")
col_sum_alt = {k: round(sum(float(v) for v in TA[k]), 1) for k in ("전체", "국내", "해외")}
rows = []
for _, r in CC.head(10).iterrows():
    v, c = r["variable"], r["column"]
    lab = SHORT.get(v, NOLABEL) + (" 결측 표시" if r["is_indicator"] and v in SHORT else "")
    rows.append({"순위": int(r["전체_rank"]), "입력 컬럼명": c.split(":", 1)[1], "변수(116 단위)": v, "그림 이름": lab,
                 "채널": r["channel"], "전체(%)": r1(100 * r["전체_share"]), "국내(%)": r1(100 * r["국내_share"]),
                 "해외(%)": r1(100 * r["해외_share"]), "전체 비중(반올림 전)": r["전체_share"]})
TOPA = pd.DataFrame(rows)
TOPA.to_csv(ALT / "X02b_참고_기여상위10_컬럼기준.csv", index=False, encoding="utf-8-sig")
CC.to_csv(ALT / "columns_all_194.csv", index=False, encoding="utf-8-sig")
draw(CA["전체_share"], TOPA, ALT / "X02_그림_채널별_기여비중_상위10변수_컬럼기준.png")
same_top10 = TOPA["변수(116 단위)"].tolist() == TOP["변수(116 단위, variables_all_116.csv 와 같은 이름)"].tolist()

# ---------- 4c. 검수 하 근거: 덧셈 성질·해외 대기질 입력 값 ----------
sum_phi = PHI.sum(1)
add_check = {"corr_sum_phi_vs_logit_gap": float(np.corrcoef(sum_phi, gap)[0, 1]),
             "median_rel_diff_sum_phi_vs_logit_gap": float(np.median(np.abs(sum_phi - gap) / np.abs(gap)))}
AQ = [c for c in cols if cm[c] == "대기질"]
vm = pq.read_table(SH / "values_model.parquet", columns=["row"] + AQ).to_pandas()
vr = pq.read_table(SH / "values_raw.parquet", columns=AQ).to_pandas()
assert (vm["row"].to_numpy() == np.arange(len(vm))).all() and len(vm) == len(y)
aq_check = {"columns": AQ, "n_overseas_pairs": int(ov.sum()),
            "overseas_model_input_all_zero": bool((vm.loc[ov, AQ].to_numpy() == 0).all()),
            "overseas_raw_all_missing": bool(vr.loc[ov, AQ].isna().to_numpy().all()),
            "domestic_model_input_nonzero_share": float((vm.loc[~ov, AQ].to_numpy() != 0).mean()),
            "n_indicator_columns_in_channel": int(meta.loc[AQ, "is_indicator"].astype(bool).sum())}
assert aq_check["overseas_model_input_all_zero"] and aq_check["overseas_raw_all_missing"] and len(AQ) == 6

# ---------- 5. 문단 숫자 근거 ----------
st = pd.read_csv(SH / "summary_seq_time.csv")
sa = st[st["h_group"] == "all"].sort_values("t_index")
assert len(sa) == 60 and sa["t_index"].tolist() == list(range(60))
rms = sa["w_rms_shap_denoised"].to_numpy()
PT = z["phi_time"].astype(float)
prof_a = (w[:, None] * np.abs(PT * s[:, None])).sum(0) / w.sum()  # 아플라톡신 방식으로 잰 날짜별
win = {f"{lab}_last{k}": float(p[-k:].sum() / p.sum()) for lab, p in (("rms_denoised", rms), ("aflatoxin_prob", prof_a))
       for k in (1, 3, 7, 10)}
pd.DataFrame({"days_before_E": sa["days_before_E"].to_numpy(), "rms_denoised_logit": rms,
              "mean_abs_prob": prof_a}).to_csv(CHK / "window_day_share.csv", index=False, encoding="utf-8-sig")
ex = json.loads((HERE / "measure" / "extras.json").read_text(encoding="utf-8"))
cmeta = json.loads((HERE / "measure" / "channel_meta.json").read_text(encoding="utf-8"))
smeta = json.loads((SH / "shap_meta.json").read_text(encoding="utf-8"))
env5 = ["토양환경", "기온·열환경", "습도·수분환경", "바람", "대기질"]
facts = {
    "col_sum_rounded": col_sum,
    "top3_channel_share": float(C.loc[["식품 분류·품목", "검사·검출 이력", "생산 지역·원산국"], "전체_share"].sum()),
    "top4_channel_share": float(C.loc[["식품 분류·품목", "검사·검출 이력", "생산 지역·원산국", "리스테리아 생장 조건"], "전체_share"].sum()),
    "env5_share": {k: float(C.loc[env5, f"{k}_share"].sum()) for k in ("전체", "국내", "해외")},
    "L1_share": {k: float(V.set_index("variable").loc["L1", f"{k}_share"]) for k in ("전체", "국내", "해외")},
    "window": win,
    "n": cmeta["n"],
    "test_population": ex["test_population"],
    "weight_neg": float(np.unique(np.round(w[y == 0], 6)).tolist()[0]) if len(np.unique(np.round(w[y == 0], 6))) == 1 else
    sorted(set(np.round(w[y == 0], 3).tolist())),
    "background": {k: smeta["background"][k] for k in ("n", "from", "base_value_logit", "sigmoid_of_mean_logit")},
    "nsamples": smeta["args"]["nsamples"], "started": smeta["started"], "finished": smeta["finished"],
    "additivity_corr": smeta["additivity"]["corr_sum_phi_vs_gap"],
    "check_max_diff_vs_measure": {"variables": dmax, "channels": dmaxc},
    "additivity": add_check,
    "overseas_air_quality_input": aq_check,
    "alt_column_unit": {"col_sum_rounded": col_sum_alt, "same_top10_variables_and_order": same_top10,
                        "share_pct": {c: {k: r1(100 * CA.loc[c, f"{k}_share"]) for k in ("전체", "국내", "해외")} for c in ORDER},
                        "top4_channel_share": float(CA.loc[["식품 분류·품목", "검사·검출 이력", "생산 지역·원산국", "리스테리아 생장 조건"], "전체_share"].sum()),
                        "top3_channel_share": float(CA.loc[["식품 분류·품목", "검사·검출 이력", "생산 지역·원산국"], "전체_share"].sum()),
                        "env5_share": {k: float(CA.loc[env5, f"{k}_share"].sum()) for k in ("전체", "국내", "해외")},
                        "L1_share": {k: float(CC.loc[CC["variable"] == "L1", f"{k}_share"].sum()) for k in ("전체", "국내", "해외")}},
}
(CHK / "facts.json").write_text(json.dumps(facts, ensure_ascii=False, indent=1, default=float), encoding="utf-8")

pd.set_option("display.width", 220)
print(T.to_string(index=False))
print("열 합(반올림 뒤):", col_sum)
print(TOP[["순위", "값 컬럼명(입력 컬럼, 결측 표시 컬럼 제외)", "그림 이름", "채널", "전체(%)", "국내(%)", "해외(%)"]].to_string(index=False))
print(json.dumps({k: facts[k] for k in ("top3_channel_share", "top4_channel_share", "env5_share", "L1_share", "window",
                                         "weight_neg", "check_max_diff_vs_measure", "additivity", "overseas_air_quality_input",
                                         "alt_column_unit")}, ensure_ascii=False, indent=1, default=float))
print("(나) 컬럼 단위 표:")
print(TA.to_string(index=False))
print(TOPA[["순위", "입력 컬럼명", "그림 이름", "채널", "전체(%)", "국내(%)", "해외(%)"]].to_string(index=False))

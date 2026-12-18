# -*- coding: utf-8 -*-
"""방법론_확인계산.py — 안내 파일(00_먼저_읽기.md) '방법론 질문과 답' 의 숫자를 묶음 안 파일만으로 다시 계산함.
학습·재예측 없음, 읽기만. 보고서(v16·v6)에 없는 보조 계산임.

실행(리스테리아 폴더에서):
    python -X utf8 -B 06_사후분석/10_범주OOV_방법론확인/방법론_확인계산.py . 06_사후분석/10_범주OOV_방법론확인
    (-B: lst 를 import 하므로 __pycache__ 를 만들지 않게 함)
입력(묶음 안):
    05_최종모델/개별보고서_3-0-LSTM/예측/pred_refit.parquet                                              최종 모델 평가 예측(쌍 단위)
    데이터/results/s0/0-1/apply/samples.parquet          검체 표(정답·지역·식품분류·기준일)
    데이터/results/s0/0-1/apply/12_incomplete_months.json 평가에서 뺀 덜 찬 달
    데이터/results/s0/0-6_static_v2/식품_고정표.parquet    최종 모델 식품 고정표
    데이터/results/s0/0-4_v2/시군구_일별_기상_0-4_합본.parquet 국내 시군구 일별 기상
    04_본실험/결과/03_…/_단계/3-0/3-0-D_stage_table_report.csv  후보 13개(갱신 전) fold 별 검증 점수
    04_본실험/코드/lst/                                          지표 함수(metrics)·동점 순서(hassign)·생육 확률 식 계수(wxfeat)
    05_최종모델/개별보고서_3-0-LSTM/예측/pred_fold1~3.parquet                                            최종 모델 검증 예측(F)
    데이터/results/s0/0-10/te7a_*_pred_7-a-5y-ku010-kp010.parquet 과거 검출률 기준선 검증·평가 예측(F)
    05_최종모델/개별보고서_3-0-LSTM/inputs_refit/dl_preprocessor.json 범주 번호표(G)
    같은 폴더 seen_srv.json                  저장 refit 모델의 범주 seen 버퍼(G)
    데이터/results/logs/all_stage_test_table.csv            단계별 판의 검증·평가 구간 가중 PR-AUC(H)
    04_본실험/결과/… 의 단계 표(2-1b-L·3-0-D·3-0-D-food2)  fold 별 검증(H)
    데이터/results/s2/2-select/2_prep_selection.json       2차 준비에서 고른 LSTM 판(H)
    (I 는 위 검체 표의 y·src_route·d·h 만 읽음 — 지하수 2019년판 공지 전 자료가 들어간 학습 검체 수)
출력: 방법론_확인계산.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else ".")
OUT = os.path.abspath(sys.argv[2] if len(sys.argv) > 2 else ROOT)
FR = os.path.join(ROOT, "데이터", "results")
R04 = os.path.join(ROOT, "04_본실험", "결과")      # 단계 표(stage_table_report.csv)는 본실험 결과 쪽에 있음
ST = {"s3/3-0-D": os.path.join(R04, "03_2차_모델구조13개비교", "_단계", "3-0", "3-0-D_stage_table_report.csv"),
      "s2/2-1b-L": os.path.join(R04, "02_2차준비_스무딩k·이동평균N·문헌변수", "_단계", "2", "2-1b-L_stage_table_report.csv"),
      "s3/3-0-D-food2": os.path.join(R04, "05_식품특성갱신", "_단계", "3-0-D-food2", "stage_table_report.csv")}
sys.path.insert(0, os.path.join(ROOT, "04_본실험", "코드"))
from lst import metrics as mt          # noqa: E402
from lst.hassign import u_tie_many     # noqa: E402
from lst.wxfeat import KOUTSOUMANIS    # noqa: E402

res = {}
smp = pq.read_table(os.path.join(FR, "s0/0-1/apply/samples.parquet"),
                    columns=["lims_data_key", "y", "src_route", "d", "sgg", "p2", "p3"]).to_pandas()
smp["d"] = pd.to_datetime(smp["d"])

# ---------------------------------------------------------------- A. 최종 모델 평가 쌍
pred = pq.read_table(os.path.join(ROOT, "05_최종모델", "개별보고서_3-0-LSTM", "예측", "pred_refit.parquet")).to_pandas()
m = pred.merge(smp, on="lims_data_key", how="left", validate="many_to_one")
inc = json.load(open(os.path.join(FR, "s0/0-1/apply/12_incomplete_months.json"), encoding="utf-8"))["incomplete"]
ym = m["d"].dt.strftime("%Y-%m")
keep = np.ones(len(m), bool)
for r, mon in inc:
    keep &= ~((m["src_route"] == r) & (ym == mon)).to_numpy()
m = m[keep].reset_index(drop=True)
y = m["y"].to_numpy(np.int64)
s = m["pred"].to_numpy(float)
h = m["h"].to_numpy(np.int64)
keys = m["lims_data_key"].to_numpy(object)
u = u_tie_many(keys, h)
d = m["d"].to_numpy("datetime64[D]")
T = d - h.astype("timedelta64[D]")
A = {"설명": "최종 모델 평가 쌍(예측 기준일 T 2025-07-01~2026-05-01, 덜 찬 달 제외) — 보고서와 같은 쌍인지 먼저 확인",
     "쌍": int(len(y)), "검출 쌍": int(y.sum()),
     "구간 가중 PR-AUC": round(mt.pr_auc_band_weighted(y, s, h, u), 6),
     "통합 PR-AUC": round(mt.pr_auc_pooled(y, s, u), 6)}
A["h 별"] = {int(k): {"d 최소": str(d[h == k].min()), "d 최대": str(d[h == k].max()),
                      "쌍 검출률": round(float(y[h == k].mean()), 5)} for k in (1, 10, 20, 30, 40, 50, 60)}
lo, hi = np.datetime64("2025-08-30"), np.datetime64("2026-05-02")
c = (d >= lo) & (d <= hi)
byh_all = mt.pr_auc_by_h(y, s, h, u)
byh_c = mt.pr_auc_by_h(y[c], s[c], h[c], u[c])
A["공통 d 범위"] = {"범위": "2025-08-30~2026-05-02(모든 h 에 함께 들어가는 검체 기준일)", "쌍": int(c.sum()), "검출 쌍": int(y[c].sum()),
                  "구간 가중 PR-AUC": round(mt.band_weighted(byh_c), 6),
                  "구간 평균(1~20·21~40·41~60)": [round(x, 4) for x in mt.band_means(byh_c)],
                  "전체 쌍 구간 평균": [round(x, 4) for x in mt.band_means(byh_all)],
                  "h1": round(float(byh_c[0]), 4),
                  "최저 h": int(np.nanargmin(byh_c) + 1), "최저": round(float(np.nanmin(byh_c)), 4),
                  "최고 h": int(np.nanargmax(byh_c) + 1), "최고": round(float(np.nanmax(byh_c)), 4)}
# 선행일수별 PR-AUC(1~60) — 공통 d 범위와 전체 쌍. 예보 구간(h 1~10은 window 끝 = d) 경계 근처 비교용
A["공통 d 범위"]["h 별 PR-AUC(h 1~60)"] = [round(float(x), 4) for x in byh_c]
A["전체 쌍 h 별 PR-AUC(h 1~60)"] = [round(float(x), 4) for x in byh_all]
A["h 1~6·7~12 평균"] = {"전체 쌍": [round(float(np.nanmean(byh_all[0:6])), 4), round(float(np.nanmean(byh_all[6:12])), 4)],
                      "공통 d 범위": [round(float(np.nanmean(byh_c[0:6])), 4), round(float(np.nanmean(byh_c[6:12])), 4)]}
A["구간별 쌍 검출률"] = {f"{a}~{b}": {"전체": round(float(y[(h >= a) & (h <= b)].mean()), 5),
                                 "공통 d": round(float(y[(h >= a) & (h <= b) & c].mean()), 5)}
                       for a, b in ((1, 20), (21, 40), (41, 60))}
o = np.argsort(T, kind="stable")
Ts = T[o]
bd = np.flatnonzero(np.r_[True, Ts[1:] != Ts[:-1], True])
pooled = mt.top_q_capture(y, s, u, (1, 5, 10, 20, 30))
perT = {}
for q in (1, 5, 10, 20, 30):
    cap = 0
    for a, b in zip(bd[:-1], bd[1:]):
        ix = o[a:b]
        oo = mt.tie_broken_order(s[ix], u[ix])
        k = -(-q * len(ix) // 100)
        cap += y[ix][oo[:k]].sum()
    perT[q] = {"예측 기준일별": round(cap / y.sum(), 4), "1년치 한 줄": round(pooled[q], 4)}
A["상위 q% 포착률"] = perT
uk, cnt = np.unique(keys, return_counts=True)
A["검체"] = {"채점 검체": int(len(uk)), "60쌍 검체": int((cnt == 60).sum()), "30쌍 미만 검체": int((cnt < 30).sum()),
             "검체당 평균 쌍": round(float(cnt.mean()), 2)}
tp = smp[(smp.d >= "2025-07-02") & (smp.d <= "2026-06-30") & (smp.y == 1)]
g1 = tp.groupby(["sgg", "p2", "p3", "d"]).size()
g2 = tp.groupby(["sgg", "p3"]).size().sort_values(ascending=False)
A["평가 기간 검출 검체 묶음"] = {"검출 검체": int(len(tp)), "(시군구,2차,3차,기준일) 묶음 수": int(len(g1)), "가장 큰 묶음": int(g1.max()),
                         "2건 이상 묶음에 든 검출": int(g1[g1 >= 2].sum()),
                         "(시군구,3차) 조합 수": int(len(g2)), "상위 5조합 검출": [int(x) for x in g2.iloc[:5]],
                         "상위 5조합 비중": round(float(g2.iloc[:5].sum() / g2.sum()), 3)}
# 통합 PR-AUC 계산 방식 비교: 이 코드(CODE/lst/metrics.py)의 사다리꼴 면적 대 v6 공통부 식(임계값별 재현율 증가분 × 정밀도의 합).
# 두 값 모두 같은 동점 풀기 순서(md5(검체|h), mt.tie_broken_order)로 쌍마다 한 점인 곡선에서 계산
oo_all = mt.tie_broken_order(s, u)
tp_c = np.cumsum(y[oo_all])
prec_c = tp_c / np.arange(1, len(y) + 1)
A["통합 PR-AUC 계산 방식 비교"] = {
    "설명": "최종 모델 평가 쌍(위와 같은 쌍), 동점은 md5(검체|h) 순서로 풀어 쌍마다 한 점. "
            "사다리꼴 = 이 코드의 계산(정밀도-재현율 곡선 아래 사다리꼴 면적, mt.pr_auc_pooled), "
            "계단 합 = v6 공통부 식(재현율 증가분 × 그 점의 정밀도를 모두 더함 = 검출 쌍 위치의 정밀도 평균)",
    "사다리꼴": round(mt.pr_auc_pooled(y, s, u), 6),
    "계단 합": round(float(prec_c[y[oo_all] == 1].sum() / y.sum()), 6)}
rng = np.random.default_rng(0)
rnd = [mt.pr_auc_pooled(y, rng.random(len(y)), u) for _ in range(20)]
A["무작위 점수 통합 PR-AUC"] = {"설명": "같은 정답·같은 계산 함수, 점수만 균등 난수(20회 평균)", "평균": round(float(np.mean(rnd)), 5),
                           "쌍 검출률": round(float(y.mean()), 5)}
grp = m["p2"].isin(["Z3800000000000", "Z2700000000000"]).to_numpy()


def auc(yy, ss):
    r = pd.Series(ss).rank().to_numpy()
    n1 = yy.sum()
    n0 = len(yy) - n1
    return float((r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


A["2차식품분류 묶음별"] = {}
for name, mk in (("Z3800000000000·Z2700000000000", grp), ("그 밖", ~grp), ("전체", np.ones(len(y), bool))):
    pa = mt.pr_auc_pooled(y[mk], s[mk], u[mk])
    A["2차식품분류 묶음별"][name] = {"쌍": int(mk.sum()), "검출 쌍": int(y[mk].sum()), "통합 PR-AUC": round(pa, 4),
                               "쌍 검출률 대비 배수": round(pa / y[mk].mean(), 2), "AUC": round(auc(y[mk], s[mk]), 3)}
res["A_최종모델_평가쌍"] = A

# ---------------------------------------------------------------- B. 검체 표(전체 기간)
pos = smp[smp.y == 1]
two = ["Z3800000000000", "Z2700000000000"]
gd = pos.groupby(["sgg", "p3", "d"]).size()
B = {"검출 검체": int(len(pos)), "Z38·Z27 검출": int(pos.p2.isin(two).sum()),
     "같은 날 같은 (시군구,3차) 검출 5건 이상 묶음": int((gd >= 5).sum()), "그 묶음에 든 검출": int(gd[gd >= 5].sum())}
per = {"fold1 검증": ("2022-07-02", "2023-06-30"), "fold2 검증": ("2023-07-02", "2024-06-30"),
       "fold3 검증": ("2024-07-02", "2025-06-30"), "평가": ("2025-07-02", "2026-06-30")}
B["분할별"] = {}
for k, (a, b) in per.items():
    p = pos[(pos.d >= a) & (pos.d <= b)]
    uu = p.groupby(["sgg", "p3"]).size().sort_values(ascending=False)
    B["분할별"][k] = {"검체 기준일 범위": a + "~" + b, "검출": int(len(p)),
                    "상위 1 (시군구,3차) 검출": int(uu.iloc[0]), "그 비중": round(float(uu.iloc[0] / len(p)), 3),
                    "Z38·Z27 비중": round(float(p.p2.isin(two).mean()), 3)}
B["이력 기준일 직전"] = {"설명": "90일 = (C−90일, C], 1년 = (C−365일, C], 검체 기준일 d 기준"}
for C in ("2022-06-30", "2023-06-30", "2024-06-30", "2025-06-30"):
    Cd = pd.Timestamp(C)
    w90 = smp[(smp.d > Cd - pd.Timedelta(days=90)) & (smp.d <= Cd)]
    w1y = smp[(smp.d > Cd - pd.Timedelta(days=365)) & (smp.d <= Cd)]
    B["이력 기준일 직전"][C] = {"90일 검체": int(len(w90)), "90일 검출": int(w90.y.sum()), "1년 검출": int(w1y.y.sum()),
                             "90일 검출 ÷ 1년 검출": round(float(w90.y.sum() / w1y.y.sum()), 3)}
res["B_검체표"] = B

# ---------------------------------------------------------------- C. 생육 확률 식(Koutsoumanis) 계수로 계산한 값
food = pq.read_table(os.path.join(FR, "s0/0-6_static_v2/식품_고정표.parquet")).to_pandas()
ok = food.dropna(subset=["food_aw", "food_ph"])
ok = ok[ok.food_aw <= 1]


def ko(cf, t, ph, aw):
    bw = np.sqrt(1 - aw)
    return (cf[0] + cf[1] * t + cf[2] * ph + cf[3] * bw + cf[4] * t * ph + cf[5] * t * bw
            + cf[6] * ph * bw + cf[7] * t * t + cf[8] * ph * ph)


Ck = {"설명": "식품 고정표(갱신 판)에 aw·pH 가 있는 3차식품분류 × 기온 −5~35℃(1℃ 간격), 계수 = lst/wxfeat.py KOUTSOUMANIS 그대로"}
for med, cf in KOUTSOUMANIS.items():
    z = np.array([ko(cf, t, ok.food_ph.to_numpy(), ok.food_aw.to_numpy()) for t in np.arange(-5, 36, 1.0)])
    P = 1 / (1 + np.exp(-np.clip(z, -700, 700)))
    Ck[med] = {"3차식품분류 수": int(len(ok)), "P < 1e-6 비율": round(float((P < 1e-6).mean()), 4),
               "한 번이라도 P > 0.5 인 분류 수": int((P.max(axis=0) > 0.5).sum())}
Ck["예: broth, 20℃·pH 6.5·aw 0.98 의 logit"] = round(float(ko(KOUTSOUMANIS["broth"], 20.0, 6.5, 0.98)), 2)
# aw 값별로 기온 4~30℃(1℃)·pH 4.5~7.5(0.1) 격자에서 가장 큰 logit(같은 계수, 식품 고정표와 무관한 격자 계산)
_tg, _pg = np.meshgrid(np.arange(4, 31, 1.0), np.round(np.arange(4.5, 7.51, 0.1), 1))
Ck["aw 별 최대 logit(기온 4~30℃·pH 4.5~7.5 격자)"] = {
    med: {str(a): round(float(ko(cf, _tg, _pg, a).max()), 1) for a in (0.97, 0.98, 0.99, 0.995)}
    for med, cf in KOUTSOUMANIS.items()}
res["C_생육확률식"] = Ck

# ---------------------------------------------------------------- D. 국내 시군구 일평균기온 분포
w = pq.read_table(os.path.join(FR, "s0/0-4_v2/시군구_일별_기상_0-4_합본.parquet"), columns=["date", "avg_temp"]).to_pandas()
w = w[pd.to_datetime(w["date"]) >= "2015-01-01"]
at = w["avg_temp"].dropna()
res["D_국내기온"] = {"설명": "국내 시군구 일평균기온(2015-01-01~), 빈 값 제외",
                   "30~37℃ 인 날 비율": round(float(((at >= 30) & (at <= 37)).mean()), 4)}

# ---------------------------------------------------------------- E. 후보 13개 상위 3구조의 fold 별 집계(갱신 전 자료)
st = pd.read_csv(ST["s3/3-0-D"], encoding="utf-8-sig").set_index("단계·판")
top3 = ["3-0-LSTM", "3-0-GRU", "3-0-TRF"]
fk = ["fold 1", "fold 2", "fold 3"]
fv = st.loc[top3, fk].astype(float)
rk = fv.rank(ascending=False, axis=0)
ratio = fv.div(fv.loc["3-0-LSTM"], axis=1)
res["E_후보13_상위3구조"] = {
    "설명": "입력 = s3/3-0-D/stage_table_report.csv 의 fold 1~3 검증 구간 가중 PR-AUC(갱신 전 자료 후보)",
    "fold 값": {k: [round(float(x), 6) for x in fv.loc[k]] for k in top3},
    "3 fold 평균": {k: round(float(fv.loc[k].mean()), 6) for k in top3},
    "fold 별 순위(상위 3구조 안)": {k: [int(x) for x in rk.loc[k]] for k in top3},
    "fold 별 순위 평균": {k: round(float(rk.loc[k].mean()), 2) for k in top3},
    "fold 마다 LSTM 대비 비율의 평균": {k: round(float(ratio.loc[k].mean()), 4) for k in top3},
    "LSTM fold 2 가 세 fold 합에서 차지하는 비중": round(float(fv.loc["3-0-LSTM", "fold 2"] / fv.loc["3-0-LSTM"].sum()), 3),
    "평균 차이(LSTM−GRU, LSTM−TRF)": [round(float(fv.loc["3-0-LSTM"].mean() - fv.loc[k].mean()), 6) for k in ("3-0-GRU", "3-0-TRF")]}

# ---------------------------------------------------------------- F. 과거 검출률 기준선(7-a) 대 최종 모델 — 운영점(재현율 기준)
TE = os.path.join(FR, "s0/0-10")
TE_NAME = "7-a-5y-ku010-kp010"


def op_points(yy, ss, recalls=(0.80, 0.85, 0.90)):
    """같은 값 묶음째(임계값 ≥ t 를 검사 대상)로 재현율 r 이상이 되는 가장 높은 임계값의 운영점."""
    thr, tp, fp = mt.threshold_candidates(yy, ss)
    n, npos = len(yy), int(yy.sum())
    out = {}
    for r in recalls:
        i = int(np.flatnonzero(tp >= r * npos)[0])
        tn = (n - npos) - int(fp[i])
        out[f"{r:.2f}"] = {"임계값": float(thr[i]), "재현율": round(float(tp[i] / npos), 4),
                           "검사 대상 비율": round(float((tp[i] + fp[i]) / n), 4), "검사축소율(TN÷전체)": round(tn / n, 4)}
    return out


def at_thr(yy, ss, t):
    """임계값 t(예측 ≥ t 를 검출 판정)를 그대로 적용한 재현율·검사축소율."""
    flag = ss >= t
    tp = int((flag & (yy == 1)).sum())
    tn = int((~flag & (yy == 0)).sum())
    return {"임계값": float(t), "재현율": round(tp / int(yy.sum()), 4), "검사 대상 비율": round(float(flag.mean()), 4),
            "검사축소율(TN÷전체)": round(tn / len(yy), 4)}


ysm = smp.set_index("lims_data_key")["y"]
# 검증: 최종 모델 fold 1~3 검증 예측(예측/pred_fold*.parquet) + 기준선 fold 별 검증 예측(검체 단위 → 같은 (fold, 검체) 쌍에 펼침)
cvp = pq.read_table(os.path.join(TE, f"te7a_cv_pred_{TE_NAME}.parquet"), columns=["fold", "lims_data_key", "p_hat"]).to_pandas()
fv_parts = []
for f in ("fold1", "fold2", "fold3"):
    pf = pq.read_table(os.path.join(ROOT, "05_최종모델", "개별보고서_3-0-LSTM", "예측", f"pred_{f}.parquet")).to_pandas()
    fv_parts.append(pf.merge(cvp[cvp.fold == f], on=["fold", "lims_data_key"], how="left", validate="many_to_one"))
V = pd.concat(fv_parts, ignore_index=True)
assert V["p_hat"].notna().all()
yv = V["lims_data_key"].map(ysm).to_numpy(np.int64)
sv_final, sv_base = V["pred"].to_numpy(float), V["p_hat"].to_numpy(float)
uv = u_tie_many(V["lims_data_key"].to_numpy(object), V["h"].to_numpy(np.int64))
hv = V["h"].to_numpy(np.int64)
fold_pr = {}
for nm, sc in (("최종", sv_final), ("기준선", sv_base)):
    fold_pr[nm] = [round(mt.pr_auc_band_weighted(yv[(V.fold == f).to_numpy()], sc[(V.fold == f).to_numpy()],
                                                 hv[(V.fold == f).to_numpy()], uv[(V.fold == f).to_numpy()]), 4)
                   for f in ("fold1", "fold2", "fold3")]
# 평가: A 의 평가 쌍(덜 찬 달 제외)에 기준선 평가 예측을 붙임
tep = pq.read_table(os.path.join(TE, f"te7a_test_pred_{TE_NAME}.parquet"), columns=["lims_data_key", "p_hat"]).to_pandas()
mb = m[["lims_data_key"]].merge(tep, on="lims_data_key", how="left", validate="many_to_one")
assert mb["p_hat"].notna().all()
st_base = mb["p_hat"].to_numpy(float)
thr_v = {"최종": mt.select_threshold(yv, sv_final), "기준선": mt.select_threshold(yv, sv_base)}
F = {"설명": "기준선 = s0/0-10 고른 칸(7-a-5y-ku010-kp010, 학습 없음, 검체마다 한 값을 모든 h 쌍에 씀). "
           "운영점 = 같은 값 묶음째로 재현율 r 이상이 되는 가장 높은 임계값(그 데이터 정답으로 정한 사후 비교). "
           "'검증 임계값 적용' = 프로젝트 규칙(lst.metrics.select_threshold: 검증 재현율 0.8 이상 중 정밀도 최대)으로 세 fold 검증 예측에서 정한 값을 평가에 그대로 적용",
     "검증 쌍": int(len(yv)), "검증 검출 쌍": int(yv.sum()), "평가 쌍": int(len(y)), "평가 검출 쌍": int(y.sum()),
     "검증 fold 별 구간 가중 PR-AUC(기록 대조용)": fold_pr,
     "평가 구간 가중 PR-AUC(기록 대조용)": {"최종": round(mt.pr_auc_band_weighted(y, s, h, u), 4),
                                    "기준선": round(mt.pr_auc_band_weighted(y, st_base, h, u), 4)},
     "검증 운영점": {"최종": op_points(yv, sv_final), "기준선": op_points(yv, sv_base)},
     "평가 운영점": {"최종": op_points(y, s), "기준선": op_points(y, st_base)},
     "검증 임계값 적용(평가)": {k: {"검증 임계값": round(v["threshold"], 6), "검증 재현율": round(v["recall"], 4),
                             "평가": at_thr(y, (s if k == "최종" else st_base), v["threshold"])} for k, v in thr_v.items()},
     "평가 상위 q% 포착률(1년치 한 줄)": {"최종": {q: round(x, 4) for q, x in mt.top_q_capture(y, s, u, (1, 5, 10, 20, 30, 40, 50)).items()},
                                    "기준선": {q: round(x, 4) for q, x in mt.top_q_capture(y, st_base, u, (1, 5, 10, 20, 30, 40, 50)).items()}},
     "검증 상위 q% 포착률(세 fold 합쳐 한 줄)": {"최종": {q: round(x, 4) for q, x in mt.top_q_capture(yv, sv_final, uv, (1, 5, 10, 20, 30, 40, 50)).items()},
                                       "기준선": {q: round(x, 4) for q, x in mt.top_q_capture(yv, sv_base, uv, (1, 5, 10, 20, 30, 40, 50)).items()}}}
res["F_기준선_운영점"] = F

# ---------------------------------------------------------------- G. 평가 쌍 가운데 처음 보는 범주(저장 refit 모델 seen 버퍼 기준)에 드는 쌍
pre = json.load(open(os.path.join(ROOT, "05_최종모델", "개별보고서_3-0-LSTM", "inputs_refit", "dl_preprocessor.json"), encoding="utf-8"))
seen = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "seen_srv.json"), encoding="utf-8"))["refit"]
G = {"설명": "범주 번호 i(0 = 번호표 밖) → 번호표 vocab[i−1]. seen_srv.json 'refit' 의 false 번호(0 제외) = 저장 refit 모델이 가중치 학습 행에서 보지 못한 범주. "
           "평가 쌍(A 와 같은 쌍) 가운데 시군구·시도·2차·3차 중 하나라도 그 범주인 쌍"}
cat_cols = ["sido", "sgg", "p2", "p3"]
unseen = {c: sorted(pre["vocab"][c][i - 1] for i in seen[f"tail.cat.seen{j}"]["false_idx"] if i > 0) for j, c in enumerate(cat_cols)}
cs = pq.read_table(os.path.join(FR, "s0/0-1/apply/samples.parquet"), columns=["lims_data_key", "sido"]).to_pandas()
mm = m[["lims_data_key", "sgg", "p2", "p3"]].merge(cs, on="lims_data_key", how="left", validate="many_to_one")
hit = np.zeros(len(mm), bool)
for c in cat_cols:
    hit |= mm[c].astype(str).isin(unseen[c]).to_numpy()
G["처음 보는 범주"] = unseen
G["해당 쌍"] = int(hit.sum())
G["비율"] = round(float(hit.mean()), 5)
G["해당 쌍 검출"] = int(y[hit].sum())
G["해당 검체"] = int(mm.loc[hit, "lims_data_key"].nunique())
res["G_평가쌍_처음보는범주"] = G

# ---------------------------------------------------------------- H. 같은 LSTM 으로 본 단계별 검증·평가(1차 → 2차 준비 → 2차 선정 → 최종)
ast = pd.read_csv(os.path.join(FR, "logs/all_stage_test_table.csv"), encoding="utf-8-sig")
sel = json.load(open(os.path.join(FR, "s2/2-select/2_prep_selection.json"), encoding="utf-8"))
ff = ["fold 1", "fold 2", "fold 3"]


def st_row(stage_dir, plate):
    t = pd.read_csv(ST[stage_dir], encoding="utf-8-sig").set_index("단계·판")
    r = t.loc[plate]
    return {"검증(3 fold 평균)": round(float(r["CV 구간 가중(평균)"]), 6), "fold 1·2·3": [round(float(r[k]), 6) for k in ff],
            "평가": round(float(r["test 구간 가중"]), 6), "근거 표": f"{stage_dir}/stage_table_report.csv"}

fin_te = float(pd.read_csv(ST["s3/3-0-D-food2"], encoding="utf-8-sig")
               .set_index("단계·판").loc["3-0-LSTM", "test 구간 가중"])   # 최종 판은 all_stage_test_table.csv(11-12 시점)에 없음


def grp(prefix):
    g = ast[ast.plate.str.startswith(prefix)]
    return {"판": {p: {"검증": round(float(c), 6), "평가": round(float(t_), 6)} for p, c, t_ in zip(g.plate, g.cv, g.test)},
            "판 수": int(len(g)), "평가가 최종보다 높은 판 수": int((g.test > fin_te).sum())}


H = {"설명": "입력 = logs/all_stage_test_table.csv(검증·평가 구간 가중 PR-AUC)와 각 단계 stage_table_report.csv(fold 별 검증). "
             "1차 LSTM = 1-2 단계 LSTM 10판(기상 19변수, window 10~100일), 2차 준비 LSTM = 2-1b-L 4판(1차 W_DL LSTM + 이동평균 차감 채널만, N 5·7·15·30), "
             "2차 선정 = 후보 13개 1위 3-0-LSTM(갱신 전), 최종 = 식품 갱신 판 3-0-LSTM",
     "최종 평가": round(fin_te, 6),
     "2차 준비에서 고른 LSTM 판(2_prep_selection.json:n_ma_dl_variant)": sel["n_ma_dl_variant"],
     "1차 LSTM 10판": grp("1-LSTM-W"), "2차 준비 LSTM 4판": grp("2-1b-L-N"),
     "흐름": {"1차 LSTM(W060, window 결정 60일과 같은 판)": st_row("s2/2-1b-L", "1-LSTM-W060"),
             "2차 준비 고른 판(" + sel["n_ma_dl_variant"] + ")": st_row("s2/2-1b-L", sel["n_ma_dl_variant"]),
             "2차 선정(3-0-LSTM, 갱신 전)": st_row("s3/3-0-D", "3-0-LSTM"),
             "최종(3-0-LSTM, 식품 갱신)": st_row("s3/3-0-D-food2", "3-0-LSTM"),
             "1차 선정(1-CAT-W060-sum, CatBoost)": st_row("s3/3-0-D", "1-CAT-W060-sum")}}
a_ = H["흐름"]["2차 준비 고른 판(" + sel["n_ma_dl_variant"] + ")"]
b_ = H["흐름"]["2차 선정(3-0-LSTM, 갱신 전)"]
H["2차 준비 고른 판 → 2차 선정 변화"] = {"검증": round(b_["검증(3 fold 평균)"] - a_["검증(3 fold 평균)"], 6),
                                  "fold 1·2·3": [round(y2 - y1, 6) for y1, y2 in zip(a_["fold 1·2·3"], b_["fold 1·2·3"])],
                                  "평가": round(b_["평가"] - a_["평가"], 6)}
res["H_LSTM_단계별"] = H

# ---------------------------------------------------------------- I. 지하수 2019년판 공지 전 자료가 들어간 학습 검체 수(v16 p40·p99 의 919건·검출 2건)
# 검체 표의 h 는 학습 행에 쓴 선행일수(검체마다 1개). 예측 기준일 T = d − h. 국내 검체만(해외는 지하수 결측).
# 공지일(2020-01-06)은 v16 본문 값이며 이 계산은 그 날짜를 받아 건수만 셈.
s_i = pq.read_table(os.path.join(FR, "s0/0-1/apply/samples.parquet"), columns=["y", "src_route", "d", "h"]).to_pandas()
s_i["T"] = pd.to_datetime(s_i["d"]) - pd.to_timedelta(s_i["h"].astype("int64"), unit="D")
I = {"설명": "국내 검체 가운데 학습 행의 예측 기준일 T(= d − h)가 2020-01-01 ~ 끝날(끝날 포함)인 검체 수와 검출 수. "
            "끝날 2020-01-06 = v16 본문의 2019년판 발간 공지일(T 가 공지일 당일이어도 T−1 까지 자료를 쓰므로 공지 전 자료가 들어감). "
            "참고로 끝날을 2020-01-05 로 둔 값도 적음"}
for hi in ("2020-01-06", "2020-01-05"):
    m = (s_i.src_route == "domestic") & (s_i["T"] >= pd.Timestamp("2020-01-01")) & (s_i["T"] <= pd.Timestamp(hi))
    I["T 2020-01-01 ~ " + hi] = {"국내 검체": int(m.sum()), "검출": int(s_i.loc[m, "y"].sum())}
res["I_지하수_공지전_학습검체"] = I

os.makedirs(OUT, exist_ok=True)
with open(os.path.join(OUT, "방법론_확인계산.json"), "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False, indent=1))

"""5-2 모델 입력 전처리: 정적 변수 결측 현황·결측 표시 컬럼(M08), 범주 목록과 모르는 범주(M10).
원천: samples.parquet, 서버 results/s0/0-6_missing/missing_detail.csv(식품 외 컬럼, 옛 식품표 기준이라 식품 컬럼은 다시 셈),
results/s0/0-6_static_v2/식품_고정표.parquet(최종 판 식품표), 최종 판 dl_preprocessor.json(범주 목록·결측 표시 목록),
_work/fitinfo_srv.json·_work/seen_srv.json(서버 저장 모델에서 읽기만 한 조기 종료 행 수·seen 버퍼)."""
import sys
import numpy as np, pandas as pd, pyarrow.parquet as pq
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from m_common import *
sys.stdout.reconfigure(encoding="utf-8")
S0 = SRV / "results/s0"

smp = pq.read_table(SAMPLES, columns=["lims_data_key", "y", "src_route", "sido", "sgg", "p2", "p3", "d", "h"]).to_pandas()
smp["dd"] = pd.to_datetime(smp["d"]).values.astype("datetime64[D]")
cut = np.datetime64("2025-06-30")
tr = smp[smp["dd"] <= cut]
ov = tr["src_route"] == "overseas"
print("학습 기간 시료:", len(tr), "국내", int((~ov).sum()), "해외", int(ov.sum()))
print("lims_data_key 중복:", int(smp["lims_data_key"].duplicated().sum()))
print("p2 코드없음:", int((smp["p2"] == "코드없음").sum()), "p3 코드없음:", int((smp["p3"] == "코드없음").sum()))
print("sido 값:", smp["sido"].value_counts().to_dict())

# 식품 고정표 v2(최종 판)
food = pq.read_table(S0 / "0-6_static_v2/식품_고정표.parquet").to_pandas().set_index("p3")
fcols = ["food_aw", "food_ph", "food_na", "rg_aw_lim", "rg_aw_opt_dist", "rg_ph_lim", "rg_ph_opt_dist"]
F = food.reindex(tr["p3"].astype(str))[fcols].reset_index(drop=True)
F.index = tr.index
F["gr2"] = np.where(F["food_aw"].isna() | F["food_ph"].isna(), np.nan, 1.0)  # 일평균기온은 창 안에 빈 날 없음(M06) → aw·pH 중 하나라도 비면 gr2 9칸 결측


def rate(mask_nan, sub):
    return f"{100*mask_nan[sub].mean():.2f}%"

md = pd.read_csv(S0 / "0-6_missing/missing_detail.csv", encoding="utf-8-sig")
mdt = md[md["kind"] == "table"].set_index("variable")


def md_rate(v):
    r = mdt.loc[v]
    return f"{100*r['n_dom_nan']/r['n_dom']:.2f}%", f"{100*r['n_ov_nan']/r['n_ov']:.2f}%"

rows = []
pre = jload(FINAL / "inputs_refit/dl_preprocessor.json")
st_ind = [c[:-4] for c in pre["static_names"] if c.endswith("__na")]
assert len(st_ind) == 44, len(st_ind)


def food_row(label, cols, ind, cause):
    m = F[cols[0]].isna()
    rows.append([label, len(cols), ind, rate(m, ~ov), rate(m, ov), cause, ", ".join(cols)])


# 식품 특성 값 출처(자료 구성 단계의 대입 규칙): 3단계 자기값 → 하위 코드 값의 중앙값 → 짝인 2단계 값 → 결측(0-6_static_v2 점검.json FD1.rules·식품_값출처_세기.csv)
fsrc = pd.read_csv(S0 / "0-6_static_v2/식품_값출처_세기.csv", encoding="utf-8-sig")
FSRC = {(r["항목"], r["값 출처"]): int(r["3단계 코드 수"]) for _, r in fsrc.iterrows()}
ck_food = jload(S0 / "0-6_static_v2/점검.json")["FD1"]
for it_ in ["aw", "ph", "na"]:
    assert {k: FSRC[(it_, k)] for k in ["자기값", "하위중앙", "2단계값", "결측"]} == {k: ck_food["rules"][it_][k] for k in ["자기값", "하위중앙", "2단계값", "결측"]}, it_
    assert FSRC[(it_, "결측")] == ck_food["missing_codes"][it_]
_m02 = jload(WORK / "m02_weather.json")                                              # m02 가 먼저 돌아 있어야 함(2월 29일 채움 수)
FEB_ALL = 3 * int(_m02["feb29"]["per_var"])                                          # 3변수 × 768 = 2,304
assert FEB_ALL == 2304 and _m02["td_override"]["raw"] == 79.7
N_MISS = {k: FSRC[(k, "결측")] for k in ["aw", "ph", "na"]}                         # 30·19·27
N_IMP = {k: FSRC[(k, "하위중앙")] + FSRC[(k, "2단계값")] for k in ["aw", "ph", "na"]}  # 6·6·5
assert (N_MISS["aw"], N_MISS["ph"], N_MISS["na"]) == (30, 19, 27) and (N_IMP["aw"], N_IMP["ph"], N_IMP["na"]) == (6, 6, 5)
food_row("식품 특성: 수분활성도", ["food_aw"], 1, f"식품 특성 표(ba_data.t_aw_cl, 2026-11-12 갱신본)에 자기값·하위 코드 값의 중앙값·2단계 코드 값이 모두 없는 3단계 코드({N_MISS['aw']}개), '코드없음' 범주")
food_row("식품 특성: pH", ["food_ph"], 1, f"같은 표에 자기값·하위 코드 값의 중앙값·2단계 코드 값이 모두 없는 3단계 코드({N_MISS['ph']}개), '코드없음' 범주")
food_row("식품 특성: 염도", ["food_na"], 1, f"같은 표에 자기값·하위 코드 값의 중앙값·2단계 코드 값이 모두 없는 3단계 코드({N_MISS['na']}개), '코드없음' 범주")
food_row("생장 범위: 수분활성도", ["rg_aw_lim", "rg_aw_opt_dist"], 2, "수분활성도가 빈 품목")
food_row("생장 범위: pH", ["rg_ph_lim", "rg_ph_opt_dist"], 2, "pH 가 빈 품목")
m = F["gr2"].isna()
rows.append(["생장식 지수: 최대 생장 속도·성장 확률", 9, 9, rate(m, ~ov), rate(m, ov),
             "수분활성도·pH 중 하나라도 빈 품목(일평균기온은 window 안에 빈 날 없음)", "gr2_mu·gr2_pscotta·gr2_pl5 × (mean·last10·max)"])
for lab, vs, cause in [
    ("검출 이력: 스무딩 검출률(5년·1년 × 3수준)", ["hist_rate5y_p3", "hist_rate5y_sgg", "hist_rate5y_u", "hist_rate1y_p3", "hist_rate1y_sgg", "hist_rate1y_u"], "집계 기간 전체가 자료 시작(2015-04-07) 전이거나 그 기간 전체 검사 수 0"),
    ("검출 이력: 로그 검사 수(5년·1년 × 3수준)", ["hist_logn5y_p3", "hist_logn5y_sgg", "hist_logn5y_u", "hist_logn1y_p3", "hist_logn1y_sgg", "hist_logn1y_u"], "같음"),
    ("검출 이력: WOE(시도·지역·2단계·3단계)", ["woe_sido", "woe_sgg", "woe_p2", "woe_p3"], "같음"),
    ("검출 이력: 1년 검출률 불확실성(3수준)", ["hist_unc1y_p3", "hist_unc1y_sgg", "hist_unc1y_u"], "같음"),
    ("토양: pH", ["soil_ph"], "예측기준일 전 3년 안 토양검정 기록 없음(국내), 해외는 나라 토양 pH 표에 값 없음"),
    ("토양: 유기물", ["soil_om"], "예측기준일 전 3년 안 토양검정 기록 없음(국내), 해외는 원천 없음(전부 결측)"),
    ("토양: 유효인산", ["soil_vldpha"], "같음"),
    ("생장 범위: 토양 pH", ["rg_soilph_opt", "rg_soilph_lim", "rg_soilph_opt_dist"], "토양 pH 가 빈 행"),
    ("지역 지표: 친환경 인증 면적 비율", ["eco_ratio"], "최근 5개 자료연도에 그 시군구 값 없음, 해외는 원천 없음"),
    ("지역 지표: 지하수 정기수질검사 적합률", ["gw_pass_rate"], "같음"),
    ("축사 밀도", ["L1"], "축사 목록에 없는 시군구(국내 33곳만 값), 해외는 나라별 값이 없는 나라"),
]:
    rr = [md_rate(v) for v in vs]
    # 묶음 안 칼럼의 결측률이 다르면 칼럼마다 이어 적음(검수 상: 첫 칼럼만 읽던 문제)
    dr = "·".join(dict.fromkeys(x[0] for x in rr)); orr = "·".join(dict.fromkeys(x[1] for x in rr))
    rows.append([lab, len(vs), len(vs), dr, orr, cause, ", ".join(vs)])
n_ind = sum(r[2] for r in rows)
assert n_ind == 44 == len(st_ind), n_ind
print("결측 표시 합 44 = dl_preprocessor static 표시 44:", True)
ml = jload(S0 / "0-6_missing/missing_lists.json")
assert ml["daily_range"].startswith("[d − 149, d]"), ml["daily_range"]
n_st_num = len(pre["st_mean"])                      # 표준화하는 정적 숫자 컬럼 수(71) — 나머지 14개는 0/1·원-핫·g÷50
assert n_st_num == 71, n_st_num
write_csv("M08_표_정적변수_결측과_결측표시.csv",
          ["구분", "컬럼 수", "결측 표시 컬럼 수", "국내 결측률", "해외 결측률", "결측 이유", "참고: 모델 컬럼 이름"], rows,
          body_facts=True,
          after=["LSTM은 학습 자료 평균·표준편차로 표준화한 뒤 비어 있는 값을 0으로 두고, 결측이 있는 원 변수마다 결측 표시를 붙임"
                 "(시퀀스 20채널·정적 44개, 해외 원천에 없는 변수는 해외 구조적 결측 1개). 모델 입력을 만드는 단계에서는 이 밖에 값을 채우거나 바꾸지 않음",
                 f"자료 구성 단계에서는 2월 29일 농업기상 3변수 값을 채우고({FEB_ALL:,}개), 이슬점온도 1개 값을 결측으로 두었으며, 식품 특성은 3단계 코드에 값이 없으면 "
                 f"하위 코드 값의 중앙값이나 2단계 코드 값을 넣음(수분활성도 {N_IMP['aw']}개·pH {N_IMP['ph']}개·염도 {N_IMP['na']}개 코드)",
                 "결측 표시는 학습 기간 자료(기준일 2025-06-30 이하)에서 결측이 있는 원 변수에 붙이며, 일별 기상은 기준일 149일 전 ~ 기준일"
                 "(모든 window 길이·선행일수를 덮는 범위), 정적 변수는 선행일수 1~60 전체를 보고 정함",
                 "트리 모델(부스팅·랜덤 포레스트·ExtraTrees)은 결측을 채우지 않고 그대로 분할 조건에 씀(채운 값이 실제 관측값으로 오해되지 않게). "
                 "로지스틱 회귀는 LSTM과 같은 표준화와 결측 표시를 씀"],
          src=[f"대상 = 최종 학습 기간(기준일 2025-06-30 이하) 국내 {int((~ov).sum()):,}건·해외 {int(ov.sum()):,}건. 이 표의 값은 결측과 중복(2.가.1) 본문 문장(MAP 2-2)의 결측률 근거",
               "식품 관련 6행(식품 특성 3·생장 범위 2·생장식 지수)은 최종 판 식품 고정표(results/s0/0-6_static_v2/식품_고정표.parquet)로 학습 기간 시료마다 다시 셈(식품 값은 선행일수와 무관)",
               "나머지 행은 results/s0/0-6_missing/missing_detail.csv 의 (학습 기간 시료 × 선행일수 1~60) 쌍 기준 값 — 학습 행(시료마다 h 1개)과는 조금 다를 수 있음(축사 밀도는 시군구·나라로만 정해져 같음)",
               "행 안 컬럼마다 결측률이 다르면 '·' 로 이어 적음. 토양 유기물·유효인산은 두 행으로 나눔(국내 303,916·287,139 / 32,504,580 쌍, 해외 둘 다 전부 결측)",
               "결측 표시 목록 = 최종 판 dl_preprocessor.json static_names 의 __na 44개(missing_lists.json order2)와 행 합이 같음(스크립트 assert)",
               f"결측 표시를 정한 범위 = missing_lists.json daily_range '{ml['daily_range']}'(일별), 표 변수는 선행일수 1~60 쌍(계획서 §4-2 결측 줄)",
               f"표준화하는 정적 숫자 컬럼 = dl_preprocessor.json st_mean {n_st_num}개, 그대로 넣는 14개 = g÷50·국내/해외·계절 원-핫 4·수분활성도 표기 원-핫 8",
               "결측 이유 = 계획서 §5·§5-1·부록 A-3·A-4 와 0-6_static_v2/점검.json 문구, 식품 코드 수(30·19·27) = 점검.json missing_codes. '채운 값이 실제 관측값으로 오해되지 않게' = [C] I 1.3 결측 처리 줄",
               "식품 특성 대입 규칙(자료 구성 단계) = 0-6_static_v2/식품_값출처_세기.csv·점검.json FD1.rules: 3단계 코드 220개마다 자기값 → 하위 코드 값의 중앙값 → 2단계 값 → 결측 "
               f"(자기값 {FSRC[('aw', '자기값')]}·{FSRC[('ph', '자기값')]}·{FSRC[('na', '자기값')]}, 하위중앙 {FSRC[('aw', '하위중앙')]}·{FSRC[('ph', '하위중앙')]}·{FSRC[('na', '하위중앙')]}, "
               f"2단계값 {FSRC[('aw', '2단계값')]}·{FSRC[('ph', '2단계값')]}·{FSRC[('na', '2단계값')]}, 결측 {N_MISS['aw']}·{N_MISS['ph']}·{N_MISS['na']} — 수분활성도·pH·염도 순, assert). vars 묶음 T3-11 과 같은 값",
               "11-19 3차 검수 중 지적: 예전 1번째 줄 끝 '원 값은 채우거나 바꾸지 않음'은 같은 절의 2월 29일 채움(M05)·이슬점 1개 값(M07)·식품 대입 규칙과 어긋나 범위를 '모델 입력을 만드는 단계'로 좁히고, 자료 구성 단계 사실 한 줄을 더함",
               "'참고:' 컬럼은 보고서 표에 넣지 않음"])

# ---------------- 범주 목록(M10) — 범주 목록은 전체 시료 범주로 고정(inputs.py InputContext.vocab, 계획서 부록 A-8).
# 모델이 아는 범주(seen) = DLClassifier.fit 에서 조기 종료용 10%((시군구, 기준일) 단위)를 뺀 가중치 학습 행의 범주(CatEmbedding.set_seen(x_cat[tr_idx])).
# dl_preprocessor.json 의 seen 은 학습 행 전체(585,102)로 만든 값이라 모델이 쓰는 seen 이 아님 → split_es_groups 를 그대로 재현하고,
# 서버 저장 모델의 seen 버퍼(scripts/srv_seen.py → _work/seen_srv.json)와 번호 단위로 대조함.
vocab = {k: [str(x) for x in v] for k, v in pre["vocab"].items()}
fit = jload(WORK / "fitinfo_srv.json")
srv_seen = jload(WORK / "seen_srv.json")
trs = smp[smp["dd"] <= cut].reset_index(drop=True)
dint_tr = trs["dd"].values.astype("datetime64[D]").astype(np.int64)


def split_es(sgg_arr, d_arr, seed=42, frac=0.10):
    """lst/models_dl.split_es_groups 와 같은 규칙: (시군구, 기준일) 묶음을 정렬 번호로 만들고 default_rng(seed) 순열 앞 10% 묶음."""
    mi = pd.MultiIndex.from_arrays([pd.Index(sgg_arr), pd.Index(d_arr)])
    codes, _ = pd.factorize(mi, sort=True)
    codes = np.asarray(codes)
    ng = int(codes.max()) + 1
    k = max(1, int(round(frac * ng)))
    chosen = np.zeros(ng, dtype=bool)
    chosen[np.random.default_rng(int(seed)).permutation(ng)[:k]] = True
    return chosen[codes]


es = split_es(trs["sgg"].astype(str).to_numpy(), dint_tr)
es_md5 = __import__("hashlib").md5(np.ascontiguousarray(np.sort(np.flatnonzero(es)).astype(np.int64)).tobytes()).hexdigest()
assert int(es.sum()) == fit["refit"]["n_es"] == 58901 and int(trs["y"].to_numpy()[es].sum()) == fit["refit"]["n_pos_es"] == 174
assert es_md5 == srv_seen["refit"]["es_rows_md5"], (es_md5, srv_seen["refit"]["es_rows_md5"])   # 조기 종료 행이 서버 학습과 같음
wtr = trs[~es]
ev = smp[(smp["dd"] >= np.datetime64(EVAL_D0)) & (smp["dd"] <= np.datetime64(EVAL_D1))]
assert len(ev) == 90740, len(ev)
# 평가 채점 쌍(덜 찬 달 뺌) — 모르는 범주 시료가 차지하는 쌍 비율
dI = ev["dd"].values.astype("datetime64[D]").astype(np.int64)
T0, T1 = int(np.datetime64("2025-07-01").astype(np.int64)), int(np.datetime64("2026-05-01").astype(np.int64))
npair = np.clip(np.minimum(60, dI - T0) - np.maximum(1, dI - T1) + 1, 0, None)
inc = (ev["src_route"].to_numpy() == "overseas") & (ev["dd"].values >= np.datetime64("2026-06-01"))
npair = np.where(inc, 0, npair)
assert int(npair.sum()) == 4609526
yev = ev["y"].to_numpy().astype(int)
rows2 = []
unk_any = np.zeros(len(ev), dtype=bool)
info = {}
for j, (c, lab) in enumerate([("sido", "시도(해외는 1개 범주)"), ("sgg", "시군구(해외는 나라)"), ("p2", "품목 2단계"), ("p3", "품목 3단계")]):
    allc = set(smp[c].astype(str)); trc = set(trs[c].astype(str)); wc = set(wtr[c].astype(str)); evc = set(ev[c].astype(str))
    assert set(vocab[c]) == allc, c                                  # 범주 목록 = 전체 시료 범주
    sv = srv_seen["refit"][f"tail.cat.seen{j}"]
    loc_false = [0] + [i + 1 for i, v in enumerate(vocab[c]) if v not in wc]
    assert sv["n"] == len(vocab[c]) + 1 and sv["true"] == len(wc) and sv["false_idx"] == loc_false, (c, sv, loc_false)   # 모델 seen 버퍼 = 재현값(번호 단위)
    only = sorted(evc - trc)                                         # 평가 시료에만 있는 범주
    es_only = sorted(trc - wc)                                       # 학습 자료에 있으나 조기 종료용 자료에만 든 범주
    unk = sorted(evc - wc)                                           # 평가에서 모르는 범주로 처리된 범주
    isin_only = ev[c].astype(str).isin(only).to_numpy()
    isin_unk = ev[c].astype(str).isin(unk).to_numpy()
    unk_any |= isin_unk
    dom = lambda df, r: set(df.loc[df["src_route"] == r, c].astype(str))
    trn = f"{len(trc)}" if c != "sgg" else f"{len(trc)}(국내 {len(dom(trs, 'domestic'))}·해외 {len(dom(trs, 'overseas'))})"
    wn = f"{len(wc)}" if c != "sgg" else f"{len(wc)}(국내 {len(dom(wtr, 'domestic'))}·해외 {len(dom(wtr, 'overseas'))})"
    info[c] = {"vocab": len(vocab[c]), "train": len(trc), "train_dom": len(dom(trs, "domestic")), "train_ov": len(dom(trs, "overseas")),
               "weight_train": len(wc), "weight_train_dom": len(dom(wtr, "domestic")), "weight_train_ov": len(dom(wtr, "overseas")),
               "eval": len(evc), "eval_only": len(only), "eval_only_samples": int(isin_only.sum()),
               "es_only": es_only, "es_only_train_samples": {v: int((trs[c].astype(str) == v).sum()) for v in es_only},
               "es_only_eval_samples": {v: int((ev[c].astype(str) == v).sum()) for v in es_only},
               "unk": len(unk), "unk_samples": int(isin_unk.sum()), "unk_pairs": int(npair[isin_unk].sum()), "unk_pos_pairs": int((npair * yev)[isin_unk].sum())}
    rows2.append([lab, len(vocab[c]), trn, wn, len(evc), f"{len(only)}({int(isin_only.sum())}건)", f"{len(unk)}({int(isin_unk.sum())}건)", None, c])
emb = jload(FINAL / "applied_params_refit.json")
for r, n, dim in zip(rows2, emb["cat_sizes"], emb["emb_dims"]):
    assert n == r[1] + 1 and dim == min(50, (n + 1) // 2), (r[0], n, dim)   # 임베딩 행 수 = 범주 목록 크기 + 1(모르는 범주), 차원 = min(50, (행 수 + 1) ÷ 2 의 몫)
    r[7] = f"{n} → {dim}"
unk_n, unk_p = int(unk_any.sum()), int(npair[unk_any].sum())
unk_pos = int((npair * yev)[unk_any].sum())
info["any"] = {"samples": unk_n, "pairs": unk_p, "pos_pairs": unk_pos, "pair_share": unk_p / int(npair.sum())}
print("범주:", info)
# 기대값(11-19 검수 재현): 시군구 349·3단계 213, 모르는 범주 평가 쌍 3,725(검출 0)
assert info["sgg"]["weight_train"] == 349 and info["p3"]["weight_train"] == 213 and unk_p == 3725 and unk_pos == 0, info["any"]
sg, p3 = info["sgg"], info["p3"]
es_ev_p3 = sum(p3["es_only_eval_samples"].values())
es_ev_sg = sum(sg["es_only_eval_samples"].values())
assert len(sg["es_only"]) == 1 and len(p3["es_only"]) == 1 and es_ev_sg == 0
assert all(v == 1 for v in sg["es_only_train_samples"].values()) and all(v == 1 for v in p3["es_only_train_samples"].values())
old = OUT / "M10_표_범주변수_번호표.csv"
for f in [old, old.with_suffix(".notes.txt")]:
    if f.exists():
        f.unlink()                                                   # 옛 이름('번호표') 파일 지움 — 새 이름 M10_표_범주변수_범주목록
write_csv("M10_표_범주변수_범주목록.csv",
          ["범주", "범주 목록 크기(전체 시료로 고정)", "최종 학습 자료에 나온 범주 수", "가중치 학습에 쓴 범주 수", "평가 시료의 범주 수",
           "평가 시료에만 있는 범주 수(그 시료 수)", "평가에서 모르는 범주로 처리된 수(그 시료 수)", "임베딩 행 수(범주 목록 크기 + 모르는 범주 1) → 차원", "참고: 모델 컬럼 이름"], rows2,
          body_facts=True,
          after=["품목 2단계와 3단계는 시료 자료의 학습용 품목 코드 두 컬럼을 그대로 씀. 범주 목록은 전체 시료 676,150건의 범주로 고정함(평가 기간 범주 포함, 정답은 쓰지 않음)",
                 f"최종 학습 자료(기준일 2025-06-30 이하)에 나온 범주는 시도 {info['sido']['train']}·시군구 {sg['train']}곳(국내 {sg['train_dom']}·해외 나라 {sg['train_ov']})·"
                 f"품목 2단계 {info['p2']['train']}종·3단계 {p3['train']}종이며, 조기 종료용 10%를 뺀 가중치 학습 행에 나온 범주는 시도 {info['sido']['weight_train']}·"
                 f"시군구 {sg['weight_train']}곳(국내 {sg['weight_train_dom']}·해외 {sg['weight_train_ov']})·2단계 {info['p2']['weight_train']}종·3단계 {p3['weight_train']}종임",
                 f"가중치 학습 행에 없던 범주는 모델이 본 적 없는 값이므로 '모르는 범주'(임베딩 0 벡터, 학습되지 않는 고정값)로 처리함. "
                 f"평가 시료에만 있는 해외 나라 {sg['eval_only']}곳({sg['eval_only_samples']}건)·품목 3단계 {p3['eval_only']}종({p3['eval_only_samples']}건)과, "
                 f"학습 자료에 1건뿐이라 조기 종료용 자료에만 들어간 해외 나라 1곳·3단계 1종도 모르는 범주로 처리됨(평가에는 그 3단계 1종 시료 {es_ev_p3}건이 있음). "
                 f"평가 채점 쌍으로는 {100*info['any']['pair_share']:.3f}%({unk_p:,}쌍, 검출 {unk_pos})임",
                 "임베딩 행 수는 범주 목록 크기에 모르는 범주 1을 더한 값이고, 임베딩 차원은 min(50, (임베딩 행 수 + 1) ÷ 2의 몫)임"
                 "(" + "·".join(f"{lab} {n}행 → {dim}차원" for lab, n, dim in zip(["시도", "시군구", "품목 2단계", "3단계"], emb["cat_sizes"], emb["emb_dims"])) + ")"],
          src=["범주 목록: 최종 판 inputs_refit/dl_preprocessor.json vocab = 시료 표 전체 범주(코드 lst/inputs.py InputContext.vocab '전체 범주로 고정', 계획서 부록 A-8) — assert",
               "모델이 아는 범주 = lst/models_dl.py DLClassifier.fit 의 CatEmbedding.set_seen(x_cat[tr_idx])(조기 종료용 10% 를 뺀 가중치 학습 행). "
               "dl_preprocessor.json 의 seen 은 학습 행 전체(585,102)로 만든 값이라 모델이 쓰는 값이 아님(11-19 2차 검수 상 지적 — 예전 assert 는 이 값과 비교해 늘 참이었음)",
               f"재현: split_es_groups 규칙((sgg, 기준일 일수) factorize sort=True, default_rng(42) 순열 앞 10%)으로 최종 학습 조기 종료 행 {int(es.sum()):,}(검출 {int(trs['y'].to_numpy()[es].sum())}) = "
               f"fit_info n_es·n_pos_es, 조기 종료 행 md5 {es_md5} = 서버 저장 모델 fit_info es_rows_md5(assert)",
               "서버 대조: scripts/srv_seen.py(서버 CPU 에서 읽기만, 표준입력 실행) → _work/seen_srv.json — model_refit tail.cat.seen0~3 의 True 수·False 번호가 재현값과 번호 단위로 같음(assert; fold1~3 도 같은 방식으로 같음 — _work/tmpchk/es_md5.py 결과)",
               f"조기 종료용 자료에만 든 범주: 시군구 {sg['es_only']}(학습 {sg['es_only_train_samples']}건, 평가 {sg['es_only_eval_samples']}건), "
               f"3단계 {p3['es_only']}(학습 {p3['es_only_train_samples']}건, 평가 {p3['es_only_eval_samples']}건)",
               f"평가에서 모르는 범주: 시군구 {sg['unk']}종 {sg['unk_samples']}건·{sg['unk_pairs']}쌍, 3단계 {p3['unk']}종 {p3['unk_samples']}건·{p3['unk_pairs']}쌍, 합 {unk_n}건·{unk_p:,}쌍(검출 {unk_pos}) "
               "— 검수 재현 계산과 같은 값",
               "학습에 안 나온 범주는 lst/models_dl.py CatEmbedding 이 번호 0(padding_idx, 0 벡터 고정)으로 보냄. 임베딩 차원 = applied_params_refit.json cat_sizes·emb_dims",
               "평가 시료 정의 = 기준일 2025-07-02 ~ 2026-06-30(M03 과 같음). 2025-07-01 308건은 학습·평가 어디에도 없음",
               "'참고:' 컬럼은 보고서 표에 넣지 않음"])
import json as _j
(WORK / "m03_static.json").write_text(_j.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
print(open(OUT / "M08_표_정적변수_결측과_결측표시.csv", encoding="utf-8-sig").read())
print(open(OUT / "M10_표_범주변수_범주목록.csv", encoding="utf-8-sig").read())

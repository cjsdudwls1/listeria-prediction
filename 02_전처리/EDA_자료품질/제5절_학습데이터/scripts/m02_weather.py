"""5-2 모델 입력 전처리: 일별 기상 시계열 결측률·값 범위·국내 관측소 연계 거리.
창 = 시료마다 자기 선행일수 h 의 60일 창(E = min(d, T+10), S = E-59, T = d-h) — 학습 행과 같은 창.
원천: samples.parquet, 0-4_v2 합본(국내 시군구×일), 0-4_weather_overseas 1차(해외 나라×일), 0-4_spi 3표, 0-4_v2/점검_변수별.csv."""
import sys
import numpy as np, pandas as pd, pyarrow.parquet as pq
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from m_common import *
sys.stdout.reconfigure(encoding="utf-8")
S0 = SRV / "results/s0"
W = 60; LEAD = 10
VARS = ["avg_temp", "max_temp", "min_temp", "rain", "avg_wind", "max_wind", "sunshine", "solar_rad",
        "soil_t5", "soil_t10", "soil_t20", "soil_t30", "soil_t_nas", "soil_moist", "no2", "co", "so2",
        "wind_dir_sin", "wind_dir_cos"]
KOR = {"avg_temp": "평균기온", "max_temp": "최고기온", "min_temp": "최저기온", "rain": "강수량",
       "avg_wind": "평균풍속", "max_wind": "최대풍속", "sunshine": "일조시간", "solar_rad": "일사량",
       "soil_t5": "지중온도 5cm", "soil_t10": "지중온도 10cm", "soil_t20": "지중온도 20cm", "soil_t30": "지중온도 30cm",
       "soil_t_nas": "지중온도(농업기상)", "soil_moist": "토양수분", "no2": "이산화질소", "co": "일산화탄소",
       "so2": "아황산가스", "wind_dir_sin": "풍향 sin", "wind_dir_cos": "풍향 cos",
       "spi3": "표준강수지수 3개월(SPI3)", "spi6": "표준강수지수 6개월(SPI6)", "rh": "상대습도", "td": "이슬점온도"}
SPI_INFO = {}

UNIT = {"avg_temp": "℃", "max_temp": "℃", "min_temp": "℃", "rain": "mm", "avg_wind": "m/s", "max_wind": "m/s", "sunshine": "시간", "solar_rad": "MJ/m²",
        "soil_t5": "℃", "soil_t10": "℃", "soil_t20": "℃", "soil_t30": "℃", "soil_t_nas": "℃", "soil_moist": "%", "no2": "ppm", "co": "ppm", "so2": "ppm",
        "wind_dir_sin": "-1~1", "wind_dir_cos": "-1~1", "spi3": "표준화 값", "spi6": "표준화 값", "rh": "%", "td": "℃"}
smp = pq.read_table(SAMPLES, columns=["sgg", "d", "h", "src_route"]).to_pandas()
_dd = pd.to_datetime(smp["d"]).values.astype("datetime64[D]")
smp = smp[_dd <= np.datetime64(TRAIN_END)].reset_index(drop=True)      # 최종 학습 자료(기준일 <= 2025-06-30, 585,102건)
assert len(smp) == 585102, len(smp)
d = pd.to_datetime(smp["d"]).values.astype("datetime64[D]").astype(np.int64)
h = smp["h"].to_numpy().astype(np.int64)
T = d - h
E = np.minimum(d, T + LEAD)
S = E - (W - 1)
R = np.minimum(d, E + 1)
ov = (smp["src_route"] == "overseas").to_numpy()
sgg = smp["sgg"].astype(str).to_numpy()


def cube(df, ucol, dcol, cols):
    u = df[ucol].astype(str).to_numpy()
    dd = pd.to_datetime(df[dcol]).values.astype("datetime64[D]").astype(np.int64)
    units = np.unique(u)
    d0 = dd.min()
    nd = dd.max() - d0 + 1
    ui = np.searchsorted(units, u)
    di = dd - d0
    arrs = {}
    for c in cols:
        a = np.full((len(units), nd), np.nan, dtype=np.float32)
        a[ui, di] = df[c].to_numpy(dtype=np.float32)
        arrs[c] = a
    return units, d0, nd, arrs


dom = pq.read_table(S0 / "0-4_v2/시군구_일별_기상_0-4_합본.parquet").to_pandas()
ovw = pq.read_table(S0 / "0-4_weather_overseas/해외_나라_일별_기상_1차.parquet").to_pandas().rename(columns={"avg_rhm": "rh", "avg_td": "td"})
cD = cube(dom, "sgg_code", "date", VARS + ["rh", "td"])
cO = cube(ovw, "sgg", "date", VARS + ["rh", "td"])
sD = cube(pq.read_table(S0 / "0-4_spi/SPI_국내_관측_0-4.parquet").to_pandas(), "sgg_code", "date", ["spi3", "spi6"])
fD = cube(pq.read_table(S0 / "0-4_spi/SPI_국내_예보_0-4.parquet").to_pandas(), "sgg_code", "date", ["spi3", "spi6"])
sO = cube(pq.read_table(S0 / "0-4_spi/SPI_해외_0-4.parquet").to_pandas(), "sgg", "date", ["spi3", "spi6"])


def gather(c, mask, var, start, length):
    units, d0, nd, arrs = c
    s_m = sgg[mask]
    idx = np.searchsorted(units, s_m)
    idxc = np.minimum(idx, len(units) - 1)
    ok = (idx < len(units)) & (units[idxc] == s_m)
    out = np.full((int(mask.sum()), length), np.nan, dtype=np.float32)
    off = start[mask] - d0
    cols = off[:, None] + np.arange(length)[None, :]
    inr = (cols >= 0) & (cols < nd)
    rr = np.where(ok)[0]
    sub = arrs[var][idxc[ok][:, None], np.clip(cols[ok], 0, nd - 1)]
    sub[~inr[ok]] = np.nan
    out[rr] = sub
    return out, int((~ok).sum())


def fmtq(x, v):
    if v in ("no2", "co", "so2", "wind_dir_sin", "wind_dir_cos"):
        return f"{x:.3f}"
    if v.startswith("spi"):
        return f"{x:.2f}"
    return f"{x:.1f}"


rows_miss, rows_rng = [], []


def lab_u(v, base=None):
    """M07 변수 칸: [A] 처럼 변수 이름만 두고 단위는 괄호로(이름 끝이 괄호면 그 안에 붙임)."""
    nm = base or KOR[v]
    if nm.endswith(")"):
        return f"{nm[:-1]}, {UNIT[v]})"
    return f"{nm}({UNIT[v]})"


for v in VARS:
    xd, md = gather(cD, ~ov, v, S, W)
    xo, mo = gather(cO, ov, v, S, W)
    if v == "avg_temp":
        print("기상 표에 단위가 없는 시료(국내/해외):", md, mo)
    nd_, no_ = int(np.isnan(xd).sum()), int(np.isnan(xo).sum())
    rows_miss.append([KOR[v], f"{100*(nd_+no_)/(xd.size+xo.size):.2f}%", f"{100*nd_/xd.size:.2f}%", f"{100*no_/xo.size:.2f}%",
                      f"{int(np.isnan(xd).any(1).sum()):,}", f"{int(np.isnan(xo).any(1).sum()):,}", v])
    allv = np.concatenate([xd.ravel(), xo.ravel()])
    allv = allv[~np.isnan(allv)]
    q = np.percentile(allv, [0, 1, 50, 99, 100])
    rows_rng.append([lab_u(v)] + [fmtq(x, v) for x in q] + [f"{allv.size:,}", v])

for v in ["spi3", "spi6"]:
    xd_o, _ = gather(sD, ~ov, v, S, W)
    xd_f, _ = gather(fD, ~ov, v, S, W)
    xo, _ = gather(sO, ov, v, S, W)
    fc_d = (S[~ov][:, None] + np.arange(W)[None, :]) >= T[~ov][:, None]
    xd = np.where(fc_d, xd_f, xd_o)
    nd_, no_ = int(np.isnan(xd).sum()), int(np.isnan(xo).sum())
    rows_miss.append([KOR[v], f"{100*(nd_+no_)/(xd.size+xo.size):.2f}%", f"{100*nd_/xd.size:.2f}%", f"{100*no_/xo.size:.2f}%",
                      f"{int(np.isnan(xd).any(1).sum()):,}", f"{int(np.isnan(xo).any(1).sum()):,}", v])
    SPI_INFO[v] = {"dom_obs_rate": float(np.isnan(xd[~fc_d]).mean()), "dom_fc_rate": float(np.isnan(xd[fc_d]).mean()),
                   "dom_all_rate": float(np.isnan(xd).mean()), "dom_nan_obs": int(np.isnan(xd[~fc_d]).sum()), "dom_nan_fc": int(np.isnan(xd[fc_d]).sum()),
                   "ov_rate": float(np.isnan(xo).mean()), "dom_samples_with_nan": int(np.isnan(xd).any(1).sum())}
    print(v, SPI_INFO[v])
    allv = np.concatenate([xd.ravel(), xo.ravel()])
    allv = allv[~np.isnan(allv)]
    q = np.percentile(allv, [0, 1, 50, 99, 100])
    rows_rng.append([lab_u(v)] + [fmtq(x, v) for x in q] + [f"{allv.size:,}", v])

for v in ["rh", "td"]:
    xd, _ = gather(cD, ~ov, v, R - 1, 1)
    xo, _ = gather(cO, ov, v, R - 1, 1)
    nd_, no_ = int(np.isnan(xd).sum()), int(np.isnan(xo).sum())
    rows_miss.append([KOR[v] + "(기준점 전날 1일)", f"{100*(nd_+no_)/(xd.size+xo.size):.2f}%", f"{100*nd_/xd.size:.2f}%",
                      f"{100*no_/xo.size:.2f}%", f"{nd_:,}", f"{no_:,}", v + "1"])
    allv = np.concatenate([xd.ravel(), xo.ravel()])
    allv = allv[~np.isnan(allv)]
    q = np.percentile(allv, [0, 1, 50, 99, 100])
    rows_rng.append([lab_u(v, KOR[v] + "(기준점 전날)")] + [fmtq(x, v) for x in q] + [f"{allv.size:,}", v + "1"])

n_dom, n_ov = int((~ov).sum()), int(ov.sum())
s3, s6 = SPI_INFO["spi3"], SPI_INFO["spi6"]

# ---- 원자료 예외 2가지(국내 0-4 점검.json): 농업기상 2/29 채움, 이슬점 1개 값 결측 처리
ck4 = jload(S0 / "0-4_v2/점검.json")
feb = ck4["2/29 채움"]
FEB_DATES = sorted(feb)
assert FEB_DATES == ["2016-02-29", "2020-02-29", "2024-02-29"], FEB_DATES
for dd_ in FEB_DATES:
    for v in ["rain", "soil_t_nas", "soil_moist"]:
        x = feb[dd_][v]
        assert x["빈 칸(채우기 전)"] == 256 and x["채운 칸"] == 256 and x["채울 값이 없어 빈 칸"] == 0 and x["값 있던 칸(안 바꿈)"] == 0, (dd_, v, x)
N_FEB = 256 * len(FEB_DATES)                        # 변수마다 768개
ovr = ck4["원자료 바꾼 칸(raw_overrides)"]
assert ovr["적용 칸 수"] == 1 and len(ovr["칸"]) == 1
OV1 = ovr["칸"][0]
assert OV1["input"] == "asos_daily" and OV1["column"] == "avg_td" and OV1["date"] == "2025-06-14" and OV1["value"] is None
TD_RAW = round(float(OV1["원래 값"]), 1)              # 79.7
assert TD_RAW == 79.7 and "21.0" in OV1["reason"]
SPI_ZERO = jload(S0 / "0-4_spi/점검.json")["국내 우리 식"]["ASOS"]["sum_rn_null_as_zero_rows"]
assert SPI_ZERO == ck4["관측망"]["ASOS"]["sum_rn_null_as_zero_rows"] == 256638

# ---- 결측 표시 범위 점검: 일별 기상 결측 표시 목록은 기준일 149일 전 ~ 기준일(모든 window·선행일수 합집합)로 정함.
#      60일 window 에서는 어떤 선행일수든 [d − 116, d](window 시작 − 7일(차감) ~ 기준일) 안만 씀 → 그 안의 해외 빈 날을 따로 셈.
V9 = ["avg_temp", "max_temp", "min_temp", "rain", "avg_wind", "max_wind", "sunshine", "solar_rad", "soil_moist"]
_smp_all = pq.read_table(SAMPLES, columns=["sgg", "d", "src_route"]).to_pandas()
_dall = pd.to_datetime(_smp_all["d"]).values.astype("datetime64[D]")
_ovt = _smp_all[(_dall <= np.datetime64(TRAIN_END)) & (_smp_all["src_route"] == "overseas").to_numpy()].reset_index(drop=True)
_d_ov = pd.to_datetime(_ovt["d"]).values.astype("datetime64[D]").astype(np.int64)
_save_sgg = sgg
sgg = _ovt["sgg"].astype(str).to_numpy()            # gather() 가 쓰는 전역 단위 배열을 해외 학습 시료로 잠시 바꿈
_m_all = np.ones(len(_ovt), dtype=bool)
gap150, gap117 = np.zeros(len(_ovt), bool), np.zeros(len(_ovt), bool)
for v in V9:
    x150, _ = gather(cO, _m_all, v, _d_ov - 149, 150)
    gap150 |= np.isnan(x150).any(1)
    gap117 |= np.isnan(x150[:, 33:]).any(1)         # [d − 116, d]
sgg = _save_sgg
g150_d = sorted(set(str(np.datetime64(int(x), "D")) for x in _d_ov[gap150]))
g150_n = sorted(set(_ovt.loc[gap150, "sgg"].astype(str)))
print("해외 학습 시료 중 [d−149, d] 에 빈 날 있는 시료:", int(gap150.sum()), g150_d, g150_n, "/ [d−116, d] 에 빈 날:", int(gap117.sum()))
assert int(gap117.sum()) == 0                        # 60일 window(모든 선행일수)·차감 7일에서는 빈 날 없음 → 9변수·차감 9채널 결측 표시는 늘 0
OV_FIRST_DAY = str(pd.to_datetime(ovw["date"]).min().date())
assert OV_FIRST_DAY == "2015-01-01"
MISS150 = {"n_samples": int(gap150.sum()), "d": g150_d, "nations": g150_n, "n_gap_d116": int(gap117.sum()), "ov_weather_first_day": OV_FIRST_DAY}

write_csv("M06_표_일별기상_결측률.csv",
          ["변수", "전체", "국내", "해외", "참고: 빈 날이 있는 국내 시료", "참고: 빈 날이 있는 해외 시료", "참고: 모델 컬럼 이름"], rows_miss,
          foot=[f"최종 학습 자료 {n_dom + n_ov:,}건(국내 {n_dom:,}·해외 {n_ov:,})의 시료마다 학습 행과 같은 선행일수의 60일 window 기준이며, 결측률 = 빈 날 수 ÷ (시료 수 × 60일)임"],
          after=["국내 강수량·지중온도(농업기상)·토양수분의 결측률은 농업기상 관측에 없는 2월 29일(2016·2020·2024년) 값을 채운 뒤의 값임. "
                 "해외 100%인 변수(지중온도 5종·이산화질소·일산화탄소·아황산가스·풍향 2·이슬점)는 해외 기상 원천(나라별 일 기상)에 없는 변수이며, "
                 "모델에는 컬럼별 결측 표시 대신 '해외 구조적 결측' 1개 컬럼으로 표시함",
                 (f"표준강수지수의 국내 빈 값은 예측기준일 전날까지의 기간(기상청 표준강수지수 일자료)에서 나오며, 그 기간만 보면 3개월 {100*s3['dom_obs_rate']:.2f}%·6개월 {100*s6['dom_obs_rate']:.2f}%임"
                  + ("" if s3["dom_nan_fc"] == 0 and s6["dom_nan_fc"] == 0 else
                     f"(예측기준일부터 window 끝까지는 " + "·".join(x for x in [f"3개월 {s3['dom_nan_fc']:,}개" if s3["dom_nan_fc"] else "",
                                                                         f"6개월 {s6['dom_nan_fc']:,}개" if s6["dom_nan_fc"] else ""] if x) + " 값만 비어 있음)")),
                 "상대습도·이슬점온도는 60일 시퀀스가 아니라 기준점(기준일과 window 끝 다음 날 중 이른 날) 전날 값 1개로 들어가므로 그 1일 기준임"],
          src=["원천: 국내 = results/s0/0-4_v2/시군구_일별_기상_0-4_합본.parquet, 해외 = results/s0/0-4_weather_overseas/해외_나라_일별_기상_1차.parquet, 표준강수지수 = results/s0/0-4_spi 3표(md5 = 최종 판 run_meta inputs_md5)",
               "window: 예측기준일 T = d − h, 끝 E = min(d, T + 10), 시작 = E − 59, 기준점 R = min(d, E + 1) — lst/windows.py·계획서 §4-1",
               "표준강수지수: 국내 T 전날까지 = 기상청 일자료 가까운 3지점 평균, T ~ E = 일강수 계산값(SPI_국내_예보), 해외 = 나라 일강수 계산값(계획서 §4-5)",
               f"표준강수지수 국내 빈 값 수(관측 기간·예보 자리): 3개월 {s3['dom_nan_obs']:,}·{s3['dom_nan_fc']:,}, 6개월 {s6['dom_nan_obs']:,}·{s6['dom_nan_fc']:,}, 해외 결측률 {100*s3['ov_rate']:.2f}%·{100*s6['ov_rate']:.2f}%",
               "국내 강수량·지중온도(농업기상)·토양수분의 0.00% 는 2/29(2016·2020·2024) 채움 뒤 값(0-4_v2/점검.json '2/29 채움' — 변수마다 768개, 채울 값이 없는 칸 0)",
               "이동평균 차감 채널(19)은 원 변수가 빈 날과 앞 7일이 모두 빈 날에 빔(이 표에는 없음)",
               f"결측 표시 범위 점검: 해외 학습 시료 중 기준일 149일 전 ~ 기준일에 9변수 빈 날이 있는 시료 {MISS150['n_samples']}건(기준일 {', '.join(g150_d)}, {', '.join(g150_n)}), "
               f"60일 window 가 닿을 수 있는 기준일 116일 전 ~ 기준일에는 0건(assert) — 해외 기상 첫날 {OV_FIRST_DAY}",
               "'참고:' 컬럼은 보고서 표에 넣지 않음"])
write_csv("M07_표_기상변수_값범위.csv",
          ["변수", "최솟값", "하위 1%", "중앙값", "상위 1%", "최댓값", "참고: 값 있는 수", "참고: 모델 컬럼 이름"], rows_rng,
          foot=["최종 학습 자료의 60일 window 일별 값(국내·해외 합산, 빈 값 제외)이며, 상대습도·이슬점온도는 기준점 전날 1일 값임"],
          before=[f"통계적으로 극단적인 값은 삭제하거나 잘라내지 않고 원천 값을 그대로 씀. 단, 이슬점온도 1개 값(종관기상관측 1개 지점의 {OV1['date']} 값 {TD_RAW}℃, 같은 날 평균기온 21.0℃보다 높음)은 "
                  "결측으로 두고 가까운 3곳 평균에서 제외함",
                  "해외 풍속(km/h ÷ 3.6)·일조시간(초 ÷ 3,600)·토양수분(m³/m³ × 100)만 국내 단위로 맞춤. 토양수분의 음수와 50.0은 결측을 나타내는 값일 수 있으나 원천 값 그대로 둠"],
          src=["단위: 코드 문구·원천 컬럼 설명 기준(vars 묶음 T3-01 과 같음), 해외 단위 맞춤 = 계획서 부록 A-2, 토양수분 원값 유지 = 계획서 §4-3",
               "토양수분 문구 근거 = 계획서(최종실험_계획_20261102.md) 692행 'soil_moist 의 음수·50.0 은 원값 그대로(원자료 유지 — 바꾸려면 담당자 승인), 결측 코드라면 표준화·window 요약이 끌릴 수 있음'·136행 '음수·50.0 원값 유지'(11-19 3차 검수 하 지적: 50.0 을 따로 적은 이유를 계획서 문구대로 붙임)",
               f"이슬점 1개 값 결측 처리 = 0-4_v2/점검.json '원자료 바꾼 칸(raw_overrides)': station {OV1['station']}, {OV1['date']}, avg_td 원래 값 {OV1['원래 값']:.4f}, "
               f"사유 '{OV1['reason']}' — 계획서 부록 A-2 같은 줄. 이 날짜는 최종 학습 기간 안이라 이슬점 최댓값에 영향을 줄 수 있음(바꾼 뒤 최댓값 = 이 표 값)",
               "대상·window 는 M06 과 같음(최종 학습 자료 585,102건)", "'참고:' 컬럼은 보고서 표에 넣지 않음"])

ck = pd.read_csv(S0 / "0-4_v2/점검_변수별.csv", encoding="utf-8-sig")
assert int(ck["대체 칼럼 값이 들어간 칸"].sum()) == 0
FEB_SRC = {"rain": f"(2월 29일은 종관기상관측 일강수 3곳 평균, 빈 값 0mm)",
           "soil_t_nas": "(2월 29일은 2월 28일 값 + 종관기상관측 10cm 지중온도 변화)",
           "soil_moist": "(2월 29일은 2월 28일 값)"}
# 풍향 sin·cos 은 DB 컬럼이 아님: 점검 파일의 '기본'(…max_ws1_sin·…max_ws1_cos)은 코드 안 이름이고, 원천 DB 컬럼은 max_ws1(도) 하나임
# (최종 코드 lst/kweather.py: max_ws1 → 관측소·날마다 np.sin/np.cos(deg2rad) → 3곳 평균). 11-19 3차 검수 중 지적.
_kw = (SRV / "code_frozen/food2c_20261113/lst/kweather.py").read_text(encoding="utf-8")
assert 'rad = np.deg2rad(vals["max_ws1"]' in _kw and 'vals["max_ws1_sin"] = np.sin(rad)' in _kw and 'vals["max_ws1_cos"] = np.cos(rad)' in _kw
WIND_SRC = "api_data_info.kma_asos_daily_info.max_ws1(도)을 관측소·날마다 sin·cos로 바꾼 뒤 3곳 평균"
rows_d = []
for _, r in ck.iterrows():
    c = r["칼럼"]
    miss = int(r["2015-01-01 이후 결측 칸"])
    src_c = r["기본"]
    if c in ("wind_dir_sin", "wind_dir_cos"):
        assert src_c == f"api_data_info.kma_asos_daily_info.max_ws1_{c[-3:]}", src_c
        src_c = WIND_SRC
    rows_d.append([KOR.get(c, c), src_c + (" " + FEB_SRC[c] if c in FEB_SRC else ""), int(r["기본 값 있는 관측소 수"]),
                   f"{r['고른 관측소까지 평균 거리 중앙값(km)']:.1f}", f"{r['고른 관측소까지 평균 거리 90%(km)']:.1f}",
                   f"{r['고른 관측소까지 평균 거리 최대(km)']:.1f}", f"{miss}(2월 29일 {N_FEB}개 채운 뒤)" if c in FEB_SRC else miss, c])
write_csv("M05_표_국내기상_관측소연계거리.csv",
          ["변수", "원천(DB 표.컬럼)", "값 있는 관측소 수", "고른 3곳까지 평균 거리 중앙값(km)", "90%(km)", "최대(km)", "2015-01-01 이후 빈 값 수", "참고: 모델 컬럼 이름"], rows_d,
          body_facts=True,
          after=["국내 기상은 날마다 그날 값이 있는 관측소 중 시군구 대표 좌표(시군구청, 섬으로 흩어진 옹진군은 시료 좌표 중앙값)에서 가까운 3곳의 단순 평균이며, 거리 상한과 단위 변환은 두지 않음. "
                 "고른 3곳까지의 평균 거리 중앙값은 시군구 × 일 기준으로 기온 23.0km·강수 16.4km·지중온도 43.3km·대기질 5.1~5.2km임(시료 건별 거리가 아님)",
                 f"농업기상 관측에는 2월 29일 자료가 없어, 2016·2020·2024년 2월 29일의 강수량·지중온도(농업기상)·토양수분은 256개 시군구 모두 채움({len(FEB_DATES)}일 × 3변수 × 256 = {3 * N_FEB:,}개). "
                 "강수량은 같은 날 종관기상관측 일강수의 가까운 3곳 평균(빈 값은 무강수 0mm), 지중온도(농업기상)는 2월 28일 값에 종관기상관측 10cm 지중온도의 2월 28일 → 2월 29일 변화를 더한 값, 토양수분은 2월 28일 값임",
                 "이 채움과 날마다 값이 있는 관측소를 고르는 규칙으로, 2015-01-01 이후 국내 시군구 × 일 기상에는 빈 값이 없음. 이 밖에는 빈 값을 채우지 않음",
                 f"해외 기상은 나라별 일 기상(나라마다 좌표 1곳, {OV_FIRST_DAY} ~ 2026-06-30)을 그대로 씀",
                 "평균·최고·최저기온, 평균·최대풍속, 일사량, 상대습도는 종관기상관측에 값이 없을 때 농업기상 관측 값을 쓰도록 정해 두었으나, 실제로 농업기상 값이 들어간 경우는 없음"],
          src=["원천: 서버 results/s0/0-4_v2/점검_변수별.csv(단계 0-4 점검) — '대체' 칼럼(농업기상)이 정해진 변수 7개, '대체 칼럼 값이 들어간 칸' 합 0 확인(스크립트 assert)",
               f"2/29 채움 = 0-4_v2/점검.json '2/29 채움'(날짜·변수마다 채운 칸 256, 채울 값이 없는 칸 0 — assert), 방법 = s0_4_weather_domestic.py 머리말·계획서 부록 A-2·§4-3 '거리 상한·채움·변환 없음. NAS 2/29 채움'",
               f"종관기상관측 sum_rn 빈 값 = 무강수 0mm(계획서 부록 A-2 '기상청 자료 규칙 — 결측 채움 아님'): 0 으로 읽은 행 {SPI_ZERO:,}(0-4_v2·0-4_spi 점검.json 같은 값)",
               "거리 = 그 시군구·날에 고른 3곳까지 거리의 평균, 중앙값·90%·최대는 시군구 × 일에 대해 셈. 기간 2014-04-07 ~ 2026-10-13(0-4_v2 점검.json 기간)",
               "풍향 sin·cos 원천: 점검_변수별.csv '기본'의 max_ws1_sin·max_ws1_cos 는 코드 안 이름(DB 컬럼 아님). 서버 원천 사본 raw_kma_asos_daily_info.parquet 에는 max_ws1 만 있고, "
               "code_frozen lst/kweather.py 276~279행이 max_ws1(도) → 관측소·날마다 sin·cos → 3곳 평균(스크립트에서 코드 글자 assert). vars 묶음 T3-01b·T3-02 와 같은 원천 표기",
               "'참고:' 컬럼은 보고서 표에 넣지 않음"])
import json as _j
(WORK / "m02_weather.json").write_text(_j.dumps({"SPI": SPI_INFO, "n_dom": n_dom, "n_ov": n_ov, "feb29": {"dates": FEB_DATES, "per_var": N_FEB},
                                                 "td_override": {"date": OV1["date"], "raw": TD_RAW}, "spi_zero_rows": SPI_ZERO,
                                                 "miss150": MISS150}, ensure_ascii=False, indent=1), encoding="utf-8")
print("완료")

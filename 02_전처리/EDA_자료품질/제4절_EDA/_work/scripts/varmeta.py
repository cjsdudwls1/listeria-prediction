"""제4절 6항 변수 이름표 — 칼럼 이름 → 한글 이름·변수군·출처.

한글 이름 출처:
- 기상 19 = 학습 코드 lst/kweather.py VARIABLES 의 ko(원천 칼럼: 기상청 지상관측·농업기상·에어코리아) —
  '지중온도(NAS, 깊이 설명 없음)' 은 보고서용으로 '지중온도(농업기상, 깊이 설명 없음)' 으로 씀(NAS = 농업기상 표,
  DB 표 코멘트 '농촌진흥청 국립농업과학원_농업기상 기본 관측데이터 조회').
- 이동평균 차감·SPI·생장식·생장 범위·단기 기상·습도·이력·식품·토양·지역 지표·축사 = 변수 설명 문서
  (09_보고서/기술검증_제출_문서/리스테리아_예측모델_변수설명.hwp) 문구와 학습 코드(lst/wxfeat.py·static_feats.py·
  history.py) 칼럼 정의.
- 11-19 검수 반영: 이름·변수군을 제3절 묶음(vars/tables T3-14·T3-16·T3-19·T3-21·T3-23·T3-24)과 같게 맞춤
  (온도 생장 적합도·최대 성장 속도·성장 확률 Scott A 균주·L5 균주·Listeria spp. 검출확률·하루 전 이슬점,
  변수군 일조·일사·생장식 지수·축사 밀도, 이력 단위 '시군구(해외 나라)'·'품목 3단계 × 시군구(해외 나라)',
  WOE 단위 '품목 2단계 전국'·'품목 3단계 전국', 범주형 sgg '시군구(해외는 나라 …)').
- 11-19 2차 검수: 범주형 이름은 짧게(시도·시군구(해외는 나라)·경로·식품 수분활성도 값 표기 범주), 범주 구성은 표 아래 ※.
"""
from __future__ import annotations

WEATHER_KO = {
    "avg_temp": "평균기온", "max_temp": "최고기온", "min_temp": "최저기온", "rain": "강수량",
    "avg_wind": "평균풍속", "max_wind": "최대풍속", "sunshine": "일조시간", "solar_rad": "일사량",
    "soil_t5": "지중온도 5cm", "soil_t10": "지중온도 10cm", "soil_t20": "지중온도 20cm", "soil_t30": "지중온도 30cm",
    "soil_t_nas": "지중온도(농업기상, 깊이 설명 없음)", "soil_moist": "토양수분",
    "no2": "이산화질소", "co": "일산화탄소", "so2": "아황산가스",
    "wind_dir_sin": "최다풍향 sin", "wind_dir_cos": "최다풍향 cos",
}
UNIT = {"avg_temp": "℃", "max_temp": "℃", "min_temp": "℃", "rain": "mm", "avg_wind": "m/s", "max_wind": "m/s",
        "sunshine": "시간", "solar_rad": "MJ/m²", "soil_t5": "℃", "soil_t10": "℃", "soil_t20": "℃", "soil_t30": "℃",
        "soil_t_nas": "℃", "soil_moist": "%", "no2": "ppm", "co": "ppm", "so2": "ppm", "wind_dir_sin": "−1~1",
        "wind_dir_cos": "−1~1", "spi3": "지수", "spi6": "지수"}
WEATHER_GROUP = {"avg_temp": "기온", "max_temp": "기온", "min_temp": "기온", "rain": "강수", "avg_wind": "바람",
                 "max_wind": "바람", "sunshine": "일조·일사", "solar_rad": "일조·일사", "soil_t5": "지중온도", "soil_t10": "지중온도",
                 "soil_t20": "지중온도", "soil_t30": "지중온도", "soil_t_nas": "지중온도", "soil_moist": "토양수분",
                 "no2": "대기질", "co": "대기질", "so2": "대기질", "wind_dir_sin": "바람", "wind_dir_cos": "바람"}
SPI_KO = {"spi3": "표준강수지수 3개월", "spi6": "표준강수지수 6개월"}
WEATHER19 = tuple(WEATHER_KO)
CHANNELS = WEATHER19 + tuple(f"{v}_anom7" for v in WEATHER19) + ("spi3", "spi6")
CUM = ("rain", "sunshine", "solar_rad")
STAT_KO = {"mean": "60일 평균", "std": "60일 표준편차", "min": "60일 최솟값", "max": "60일 최댓값",
           "last": "끝날 값", "slope": "60일 추세기울기", "sum": "60일 합계"}
STATS = ("mean", "std", "min", "max", "last", "slope")


def channel_ko(ch: str) -> str:
    if ch in SPI_KO:
        return SPI_KO[ch]
    if ch.endswith("_anom7"):
        return WEATHER_KO[ch[:-6]] + " 차감"
    return WEATHER_KO[ch]


def channel_family(ch: str) -> str:
    if ch in SPI_KO:
        return "표준강수지수"
    if ch.endswith("_anom7"):
        return "이동평균 차감"
    return "기상"


# 정적 수치 71 — (한글 이름, 변수군, 설명)
_S = "60일 평균"; _S10 = "최근 10일 평균"; _MX = "60일 최댓값"
STATIC = {
    # 단기 기상(WX5) — 기준점 R = min(d, E + 1), R − 1 끝
    "t3": ("앞 3일 평균기온", "단기 기상", "R−3 ~ R−1 평균기온 평균"),
    "trange7": ("앞 7일 일교차 평균", "단기 기상", "R−7 ~ R−1 (최고기온 − 최저기온) 평균"),
    "rain_lag2": ("2일 전 강수량", "단기 기상", "R−2 강수량"),
    "rain_mean25": ("앞 25일 평균 강수량", "단기 기상", "R−25 ~ R−1 강수량 평균"),
    "wind_lag2": ("2일 전 평균풍속", "단기 기상", "R−2 평균풍속"),
    "solar_23": ("2·3일 전 일사량 평균", "단기 기상", "R−3·R−2 일사량 평균"),
    # 습도·이슬점(WX6)
    "rh1": ("하루 전 상대습도", "습도·이슬점", "R−1 평균 상대습도"),
    "td1": ("하루 전 이슬점", "습도·이슬점", "R−1 평균 이슬점온도(해외는 자료 없음)"),
    # 생장식 지수(WX3) — 이름은 제3절 T3-21·T3-23·T3-24 와 같음
    "gr1_mean": ("온도 생장 적합도 (" + _S + ")", "생장식 지수", "날마다 평균기온으로 계산한 생장 적합도(γT)의 window 요약"),
    "gr1_mean10": ("온도 생장 적합도 (" + _S10 + ")", "생장식 지수", "같은 값의 최근 10일(E−9 ~ E) 평균"),
    "gr1_sum": ("온도 생장 적합도 (60일 합계)", "생장식 지수", "같은 값의 window 합계"),
    "gr1_npos": ("온도 생장 적합도 (0 초과 일수)", "생장식 지수", "같은 값이 0보다 큰 날 수"),
    "gr2_mu_mean": ("최대 성장 속도 (" + _S + ")", "생장식 지수", "평균기온·식품 수분활성도·pH로 계산한 최대 성장 속도(µmax) 요약"),
    "gr2_mu_mean10": ("최대 성장 속도 (" + _S10 + ")", "생장식 지수", ""),
    "gr2_mu_max": ("최대 성장 속도 (" + _MX + ")", "생장식 지수", ""),
    "gr2_pscotta_mean": ("성장 확률 Scott A 균주 (" + _S + ")", "생장식 지수", "평균기온·식품 수분활성도·pH로 계산한 성장 확률(Scott A 계수) 요약"),
    "gr2_pscotta_mean10": ("성장 확률 Scott A 균주 (" + _S10 + ")", "생장식 지수", ""),
    "gr2_pscotta_max": ("성장 확률 Scott A 균주 (" + _MX + ")", "생장식 지수", ""),
    "gr2_pl5_mean": ("성장 확률 L5 균주 (" + _S + ")", "생장식 지수", "평균기온·식품 수분활성도·pH로 계산한 성장 확률(L5 계수) 요약"),
    "gr2_pl5_mean10": ("성장 확률 L5 균주 (" + _S10 + ")", "생장식 지수", ""),
    "gr2_pl5_max": ("성장 확률 L5 균주 (" + _MX + ")", "생장식 지수", ""),
    "gr3_mean": ("Listeria spp. 검출확률 (" + _S + ")", "생장식 지수", "날마다 2일 전 강수량으로 계산한 Listeria spp. 검출확률 요약"),
    "gr3_mean10": ("Listeria spp. 검출확률 (" + _S10 + ")", "생장식 지수", ""),
    "gr3_max": ("Listeria spp. 검출확률 (" + _MX + ")", "생장식 지수", ""),
    # 생장 범위(WX4) — 기상
    "rg_tmax_opt_mean": ("최고기온 최적 범위 안 비율 (" + _S + ")", "생장 범위", "최고기온이 30~37℃ 안인 날 비율"),
    "rg_tmax_opt_mean10": ("최고기온 최적 범위 안 비율 (" + _S10 + ")", "생장 범위", ""),
    "rg_tavg_opt_dist_mean": ("평균기온 최적 범위까지 거리 (" + _S + ")", "생장 범위", "평균기온과 30~37℃ 범위 사이 거리"),
    "rg_tavg_opt_dist_mean10": ("평균기온 최적 범위까지 거리 (" + _S10 + ")", "생장 범위", ""),
    "rg_t_out_lim_mean": ("기온 한계 범위 밖 비율 (" + _S + ")", "생장 범위", "최저기온 < −2℃ 또는 최고기온 > 45℃인 날 비율"),
    "rg_t_out_lim_mean10": ("기온 한계 범위 밖 비율 (" + _S10 + ")", "생장 범위", ""),
    "rg_soilt_opt_mean": ("지중온도 최적 범위 안 비율 (" + _S + ")", "생장 범위", "지중온도 5cm가 8~15℃ 안인 날 비율"),
    "rg_soilt_opt_mean10": ("지중온도 최적 범위 안 비율 (" + _S10 + ")", "생장 범위", ""),
    "rg_soilt_lim_mean": ("지중온도 한계 범위 안 비율 (" + _S + ")", "생장 범위", "지중온도 5cm가 8~30℃ 안인 날 비율"),
    "rg_soilt_lim_mean10": ("지중온도 한계 범위 안 비율 (" + _S10 + ")", "생장 범위", ""),
    "rg_soilt_opt_dist_mean": ("지중온도 최적 범위까지 거리 (" + _S + ")", "생장 범위", "지중온도 5cm와 8~15℃ 범위 사이 거리"),
    "rg_soilt_opt_dist_mean10": ("지중온도 최적 범위까지 거리 (" + _S10 + ")", "생장 범위", ""),
    # 생장 범위 — 품목(식품 고정표)·토양 pH
    "rg_aw_lim": ("식품 수분활성도 한계 범위 안", "생장 범위", "식품 수분활성도가 0.90~0.997 안이면 1"),
    "rg_aw_opt_dist": ("식품 수분활성도 최적값까지 거리", "생장 범위", "|수분활성도 − 0.97|"),
    "rg_ph_lim": ("식품 pH 한계 범위 안", "생장 범위", "식품 pH가 4.0~9.6 안이면 1"),
    "rg_ph_opt_dist": ("식품 pH 최적값까지 거리", "생장 범위", "|pH − 7.0|"),
    "rg_soilph_opt": ("토양 pH 최적 범위 안", "생장 범위", "토양 pH가 6.5~7.0 안이면 1"),
    "rg_soilph_lim": ("토양 pH 한계 범위 안", "생장 범위", "토양 pH가 5.0~8.0 안이면 1"),
    "rg_soilph_opt_dist": ("토양 pH 최적 범위까지 거리", "생장 범위", "토양 pH와 6.5~7.0 범위 사이 거리"),
}
_LV = {"p3": "품목 3단계 전국", "sgg": "시군구(해외 나라) 전 품목", "u": "품목 3단계 × 시군구(해외 나라)"}
for L, lk in (("5y", "5년"), ("1y", "1년")):
    for lv, lko in _LV.items():
        STATIC[f"hist_rate{L}_{lv}_k100"] = (f"{lk} 검출률 ({lko})", "검출 이력", "스무딩 검출률 (검출 수 + 100 × 같은 기간 전체 검출률) ÷ (검사 수 + 100)")
for L, lk in (("5y", "5년"), ("1y", "1년")):
    for lv, lko in _LV.items():
        STATIC[f"hist_logn{L}_{lv}"] = (f"{lk} 로그 검사 수 ({lko})", "검출 이력", "log(1 + 검사 수)")
for lv, lko in (("sido", "시도"), ("sgg", "시군구(해외 나라)"), ("p2", "품목 2단계 전국"), ("p3", "품목 3단계 전국")):
    STATIC[f"woe_{lv}"] = (f"WOE ({lko})", "검출 이력", "5년 검출군 비율과 불검출군 비율의 로그 차이")
for lv, lko in _LV.items():
    STATIC[f"hist_unc1y_{lv}_k100"] = (f"1년 검출률 불확실성 ({lko})", "검출 이력", "√(검출률 × (1 − 검출률) ÷ (검사 수 + 101))")
STATIC.update({
    "food_aw": ("식품 수분활성도", "식품 특성", "품목 3단계 대표 수분활성도(식품 고정표 v2)"),
    "food_ph": ("식품 pH", "식품 특성", "품목 3단계 대표 pH"),
    "food_na": ("식품 염도", "식품 특성", "품목 3단계 대표 염도"),
    "soil_ph": ("토양 pH", "토양", "예측 기준일 전 3년 토양검정 pH 시군구 중앙값(해외는 나라 값)"),
    "soil_om": ("토양 유기물", "토양", "예측 기준일 전 3년 토양검정 유기물 시군구 중앙값(해외 없음)"),
    "soil_vldpha": ("토양 유효인산", "토양", "예측 기준일 전 3년 토양검정 유효인산 시군구 중앙값(해외 없음)"),
    "eco_ratio": ("친환경 인증 면적 비율", "지역 지표", "최근 5개 자료연도 평균(해외 없음)"),
    "gw_pass_rate": ("지하수 정기수질검사 적합률", "지역 지표", "최근 5개 자료연도 평균(해외 없음)"),
    "L1": ("축사 밀도", "축사 밀도", "10km²당 전체 농장 수(국내 자료 있는 시군구·해외 나라)"),
})
STATIC_ORDER_FAMILY = ("단기 기상", "습도·이슬점", "생장식 지수", "생장 범위", "검출 이력", "식품 특성", "토양", "지역 지표", "축사 밀도")

# 범주형 이름은 짧게(11-19 2차 검수: 표 칸에는 짧은 이름만, 범주 구성은 표 아래 ※ 에 한 번 — MAP.md).
#   범주 구성(시료 표에서 셈): 시도 = 국내 시도 16 + 해외 전체 'OV' 1 = 17, 시군구 = 국내 시군구 256 + 해외 나라 95 = 351,
#   품목 2단계 52·3단계 221, 값 표기 범주 = 단일값 346,075·하위중앙 2·결측 330,073(결측 = 수분활성도 값 없음,
#   모델 원핫 aw_label_결측), 경로 2, 계절 4.
CAT_KO = {"p2": "품목 2단계", "p3": "품목 3단계", "sido": "시도", "sgg": "시군구(해외는 나라)",
          "src_route": "경로", "season": "계절", "aw_label": "식품 수분활성도 값 표기 범주", "y": "검출 여부"}
CAT_N = {"p2": 52, "p3": 221, "sido": 17, "sgg": 351, "src_route": 2, "season": 4, "aw_label": 3}
# 60일 합계 4개: 676,150행 모두 '60일 평균 × 60'과 같은 값(window 60일 모두 값 있음 — verify 에서 다시 셈) →
#   η·Point-biserial 이 60일 평균 변수와 같음. VIF·η 개수·η 표에서는 평균 변수만 셈(11-19 2차 검수).
SUM_COLS = ("rain__sum", "sunshine__sum", "solar_rad__sum", "gr1_sum")


def var_label(col: str) -> str:
    if "__" in col:
        ch, st = col.split("__")
        return f"{channel_ko(ch)} ({STAT_KO[st]})"
    return STATIC[col][0]


def var_family(col: str) -> str:
    if "__" in col:
        return channel_family(col.split("__")[0])
    return STATIC[col][1]


def var_group_t410(col: str) -> str:
    """t4_10 표의 변수군 이름(기상 시계열은 기온·강수·바람·일조·일사·지중온도·토양수분·대기질로 나눔) — 11-19 2차 검수:
    본문 문장(VIF·η 상위 변수 계열)의 변수군 이름을 t4_10 과 맞추는 데 씀."""
    if "__" in col:
        ch = col.split("__")[0]
        if ch in SPI_KO:
            return "표준강수지수"
        if ch.endswith("_anom7"):
            return "이동평균 차감"
        return WEATHER_GROUP[ch]
    return STATIC[col][1]


def var_group_label(col: str) -> str:
    """그림 축 묶음 이름: 시계열 = 채널 이름, 정적 = 변수군."""
    if "__" in col:
        return channel_ko(col.split("__")[0])
    return STATIC[col][1]


def ordered_numeric() -> list[str]:
    out = []
    for ch in CHANNELS:
        out += [f"{ch}__{s}" for s in STATS]
        if ch in CUM:
            out.append(f"{ch}__sum")
    fam = {}
    for c, (_, f, _) in STATIC.items():
        fam.setdefault(f, []).append(c)
    for f in STATIC_ORDER_FAMILY:
        out += fam[f]
    return out

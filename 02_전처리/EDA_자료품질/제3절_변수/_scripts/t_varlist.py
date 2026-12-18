# 제3절 4. 최종 예측변수 - 구성 표(T3-23), 전체 목록 194행(T3-24), 변수 약어(T3-21).
# 컬럼 목록·순서 = 최종 모델(2차: 13구조 1위 + 식품 갱신) columns_refit.json 그대로. 이름·뜻은 코드·계획서·변수 설명 문서·DB 코멘트 문구,
# 근거가 없는 것은 '설명 없음 - 확인 필요'. 11-19 검수 반영: 시료 출처 표기·내부 ID(입력 위치·계획서 묶음 ID)는 추적 파일로만,
# 칸·칼럼·묶음 → 개·컬럼·구분, Listeria spp. 검출확률·칸별 출처, 계산 단위.
# 11-19 2차 검수 반영: 범주 수 = 시료 범주 + 처음 보는 범주 1, 칸 안 다른 문서·DB 코멘트 괄호 지움, 단위 문구 '설명 없음 - 확인 필요' 하나로,
# γ_T·µmax 7행 = '최종 모델 계산식'(엑셀 D6 √ 확인 전 보류 - '상태' 컬럼), 축사 KOR 결측, T3-21 을 이력 약어(T3-21)·그 밖 약어와 기호(T3-21b)로 나눔.
# 11-19 3차 검수 반영: '변수 뜻'의 코드 꼴(대괄호 색인·캐럿) → 한글 풀이(식은 T3-25 에만), logn 환산, ov_struct_na 에 이동평균 차감 10채널,
# soil_ph 해외 값 이름(ph_mean) 뺌·rg_soilph_opt_dist 단위 = soil_ph 와 같음, ℃·음수 '-'·'깊이 설명 없음 - 확인 필요', γ_T·µmax 7행 상태 =
# 식 확정·출처 표기만 연구원 확인 전(나머지 '확정'), T3-21 p2·p3 비고 = 범주 수(DB 테이블 이름 뺌)·k100 기준 설정, T3-23 자리표시 {키} 꼴.
import sys, csv, json
sys.stdout.reconfigure(encoding="utf-8")
SRC = "../_src/"
OUT = "../tables/"
cols = json.load(open(SRC + "final_lstm/columns_refit.json", encoding="utf-8"))["columns"]
ap = json.load(open(SRC + "final_lstm/applied_params_refit.json", encoding="utf-8"))
assert len(cols) == 194 and ap["dims"] == {"W": 60, "C": 60, "S": 130}
NA = "설명 없음 - 확인 필요"

KO = {"avg_temp": ("평균기온", "℃", "기온"), "max_temp": ("최고기온", "℃", "기온"), "min_temp": ("최저기온", "℃", "기온"),
      "rain": ("강수량", "mm", "강수"), "avg_wind": ("평균풍속", "m/s", "바람"), "max_wind": ("최대풍속", "m/s", "바람"),
      "sunshine": ("일조시간", "시간", "일조·일사"), "solar_rad": ("일사량", "MJ/m²", "일조·일사"),
      "soil_t5": ("지중온도 5cm", "℃", "지중온도"), "soil_t10": ("지중온도 10cm", "℃", "지중온도"),
      "soil_t20": ("지중온도 20cm", "℃", "지중온도"), "soil_t30": ("지중온도 30cm", "℃", "지중온도"),
      "soil_t_nas": ("지중온도(NAS, 깊이 설명 없음 - 확인 필요)", "℃", "지중온도"), "soil_moist": ("토양수분", "%", "토양수분"),
      "no2": ("이산화질소", "ppm", "대기질"), "co": ("일산화탄소", "ppm", "대기질"), "so2": ("아황산가스", "ppm", "대기질"),
      "wind_dir_sin": ("최다풍향 sin", "(-1~1)", "바람"), "wind_dir_cos": ("최다풍향 cos", "(-1~1)", "바람")}
DOM = {"avg_temp": "kma_asos_daily_info.avg_ta(대체 nas temp)", "max_temp": "kma_asos_daily_info.max_ta(대체 nas hghst_artmp)",
       "min_temp": "kma_asos_daily_info.min_ta(대체 nas lowst_artmp)", "rain": "nas_agri_weather_daily_info.rn",
       "avg_wind": "kma_asos_daily_info.avg_ws(대체 nas wind)", "max_wind": "kma_asos_daily_info.max_ws(대체 nas max_wind)",
       "sunshine": "kma_asos_daily_info.sum_sshr", "solar_rad": "kma_asos_daily_info.sum_gsr(대체 nas srqty)",
       "soil_t5": "kma_asos_daily_info.avg_cm5_te", "soil_t10": "kma_asos_daily_info.avg_cm10_te",
       "soil_t20": "kma_asos_daily_info.avg_cm20_tes", "soil_t30": "kma_asos_daily_info.avg_cm30_te",
       "soil_t_nas": "nas_agri_weather_daily_info.soil_temp", "soil_moist": "nas_agri_weather_daily_info.soil_wt",
       "no2": "keco_airkorea_fine_dust_info.no2_value", "co": "keco_airkorea_fine_dust_info.co_value",
       "so2": "keco_airkorea_fine_dust_info.so2_value", "wind_dir_sin": "kma_asos_daily_info.max_ws1 → sin",
       "wind_dir_cos": "kma_asos_daily_info.max_ws1 → cos"}
OVS = {"avg_temp": "temperature_mean", "max_temp": "temperature_max", "min_temp": "temperature_min", "rain": "precipitation_sum",
       "avg_wind": "wind_speed_mean ÷ 3.6", "max_wind": "wind_speed_max ÷ 3.6(근사)", "sunshine": "sunshine_duration ÷ 3600(근사)",
       "solar_rad": "shortwave_radiation_sum", "soil_moist": "soil_moisture_mean × 100(근사)"}
WIN = "window [S, E] 60일, E = min(d, T + 10)"


def wx_src(v):
    o = f"해외 global_weather_info.{OVS[v]}" if v in OVS else "해외 결측(DB 에 없음 → '해외 구조적 결측')"
    return f"국내 api_data_info.{DOM[v]} - 시군구 대표 좌표 가까운 3곳 평균 / {o}"


rows = []


trace = []


HOLD_STATE = "식 확정(학습에 쓴 코드 식) - 출처 표기·주 문구만 연구원 확인 전"   # 11-19 3차: 식은 연구원 답과 상관없이 학습에 쓴 식
OK_STATE = "확정"


def add(name, place, big, mid, mean, unit, src, base, idv, state=OK_STATE):
    rows.append({"번호": len(rows) + 1, "변수명": name, "대분류": big, "중분류": mid, "변수 뜻": mean,
                 "단위": unit, "원천": src, "기준 날짜": base, "상태": state})
    trace.append({"번호": len(rows), "변수명": name, "코드 입력 위치": place, "계획서 묶음 ID": idv})


SEQ_BIG = "기상 시계열(60일 × 60채널)"
ST_BIG = "정적(130개)"
CAT_BIG = "범주(4개, 임베딩)"
STATIC = {
    "g_div50": ("예측 시차", "g ÷ 50, g = d − E = max(0, h − 10)(window 끝 다음 날부터 d 까지 날 수)", "일 ÷ 50", "시료 기준일 d·예측 간격 h", "d, h", "시간 칼럼"),
    "src_route01": ("국내·해외 구분", "국내 0·해외 1(src_route)", "0/1", "식품안전정보원 제공 시료 자료의 src_route 컬럼(해외 행 중 시료 좌표가 국내인 78건을 국내로 옮긴 뒤 값)", "시료", "범주 5"),
    "ov_struct_na": ("결측 표시", "해외 구조적 결측: 해외 행 1·국내 행 0 - 해외에 늘 없는 변수(지중온도 5·대기질 3·풍향 2 와 그 이동평균 차감 10채널, 하루 전 이슬점, 생장 범위 지중온도 6)의 결측을 한 변수로 표시",
                     "0/1", "시료 자료 src_route(src_route01 과 같음)", "시료", "결측 표시"),
    "t3": ("단기 기상", "앞 3일(R−3 ~ R−1) 평균기온", "℃", "시군구·나라 일별 기상(avg_temp)", "R − 1 끝, R = min(d, E + 1)", "WX5"),
    "trange7": ("단기 기상", "앞 7일(R−7 ~ R−1) 일교차(최고기온 − 최저기온) 평균", "℃", "시군구·나라 일별 기상(max_temp·min_temp)", "R − 1 끝", "WX5"),
    "rain_lag2": ("단기 기상", "2일 전(R−2) 강수량", "mm", "시군구·나라 일별 기상(rain)", "R − 2", "WX5"),
    "rain_mean25": ("단기 기상", "앞 25일(R−25 ~ R−1) 평균 강수량", "mm", "시군구·나라 일별 기상(rain)", "R − 1 끝", "WX5"),
    "wind_lag2": ("단기 기상", "2일 전(R−2) 평균풍속", "m/s", "시군구·나라 일별 기상(avg_wind)", "R − 2", "WX5"),
    "solar_23": ("단기 기상", "2·3일 전(R−3·R−2) 일사량 평균", "MJ/m²", "시군구·나라 일별 기상(solar_rad)", "R − 2 끝", "WX5"),
    "rh1": ("습도·이슬점", "하루 전(R−1) 상대습도", "%", "국내 kma_asos_daily_info.avg_rhm(빈 날 nas hum) 3곳 평균 / 해외 global_weather_info.relative_humidity_mean", "R − 1", "WX6"),
    "td1": ("습도·이슬점", "하루 전(R−1) 이슬점", "℃", "국내 kma_asos_daily_info.avg_td 3곳 평균 / 해외 결측(DB 에 없음)", "R − 1", "WX6"),
    "food_aw": ("식품 특성", "품목 3단계 대표 수분활성도(채우는 순서: 3단계 자기값 → 하위 코드 중앙값 → 2단계 값 → 결측)", NA,
                "ba_data.t_aw_cl.aw(2026-11-12 갱신본, aw_source 거르지 않음)", "고정(품목 3단계)", "FD1"),
    "food_ph": ("식품 특성", "품목 3단계 대표 식품 pH(같은 채우는 순서)", "pH", "ba_data.t_aw_cl.ph(DB 코멘트 '식품pH')", "고정(품목 3단계)", "FD1"),
    "food_na": ("식품 특성", "품목 3단계 대표 염도(같은 채우는 순서)", NA, "ba_data.t_aw_cl.na(DB 코멘트 '염도')", "고정(품목 3단계)", "FD1"),
    "soil_ph": ("토양", "토양 산도: 국내 = 그 시군구 토양검정일 ∈ [T−1095, T−1] 기록의 산도 중앙값, 해외 = 나라별 토양 pH 값", NA,
                "국내 api_data_info.soil_ph_info.acid / 해외 api_data_info.global_soil_ph.ph_mean", "T(검정일 [T−1095, T−1])", "SO1"),
    "soil_om": ("토양", "토양 유기물: 그 시군구 토양검정일 ∈ [T−1095, T−1] 기록 중앙값(해외 결측)", NA,
                "api_data_info.soil_ph_info.om", "T(검정일 [T−1095, T−1])", "SO1"),
    "soil_vldpha": ("토양", "토양 유효인산: 그 시군구 토양검정일 ∈ [T−1095, T−1] 기록 중앙값(해외 결측)", NA,
                    "api_data_info.soil_ph_info.vldpha", "T(검정일 [T−1095, T−1])", "SO1"),
    "eco_ratio": ("지역 지표", "친환경 인증 면적 비율 (유기 + 무농약 인증면적) ÷ 경지면적의 최근 5개 자료연도 평균(해외 결측)", "비율(0~1)",
                  "'친환경인증 시도별통계(농산물)'(국립농산물품질관리원) ÷ KOSIS '농업면적조사'를 옮긴 파일(국가데이터처, 공공데이터포털 15086653)의 시군 논·밭 면적(광역시 자치구 없음) - 계산 단위: 시군구 값 147곳·광역시 전체 비율 70곳·일반시 전체 비율 39곳", "T−1 까지 사용 가능한 자료연도 y*, [y*−4, y*]", "X1"),
    "gw_pass_rate": ("지역 지표", "지하수 정기수질검사 적합률(적합 ÷ 검사)의 최근 5개 자료연도 평균(해외 결측)", "비율(0~1)",
                     "국토교통부·한국수자원공사 '지하수조사연보'(국가지하수정보센터, 2014~2025년판 = 2013~2024년 자료)의 '지하수 수질검사 현황'(시군구별 적합·검사 건수) - 3,072행 중 513행은 옛 행정단위 값", "T−1 까지 사용 가능한 자료연도 y*, [y*−4, y*]", "X2"),
    "L1": ("축사 밀도", "10km²당 전체 농장 수(국내 자료 있는 33개 시군구, 해외 값 있는 75개 나라, 그 밖 결측 - 목록에 없는 해외 나라 코드 KOR 117건도 결측)", "농장 수/10km²",
           "축사 농장 수 목록(국내 33개 시군구·해외 94개 나라 - 그중 농장 수 0 인 19개 나라는 결측, 목록에 없는 해외 나라 코드 KOR 도 결측, 원 출처 설명 없음 - 확인 필요) ÷ 면적(국내 국토교통부 지적통계 2025, 해외 FAOSTAT Land area 2024)", "고정(한 시점 목록)", "L1"),
    "rg_aw_lim": ("생장 범위(식품)", "품목 3단계 대표 aw 가 생장 한계 범위(0.90 ≤ aw ≤ 0.997) 안이면 1", "0/1", "식품 특성 표 food_aw", "고정(품목 3단계)", "WX4"),
    "rg_aw_opt_dist": ("생장 범위(식품)", "|aw − 0.97|(최적값 0.97 과의 차이)", "aw 차이", "식품 특성 표 food_aw", "고정(품목 3단계)", "WX4"),
    "rg_ph_lim": ("생장 범위(식품)", "품목 3단계 대표 식품 pH 가 생장 한계 범위(4.0 ≤ pH ≤ 9.6) 안이면 1", "0/1", "식품 특성 표 food_ph", "고정(품목 3단계)", "WX4"),
    "rg_ph_opt_dist": ("생장 범위(식품)", "|pH − 7.0|(최적값 7.0 과의 차이)", "pH 차이", "식품 특성 표 food_ph", "고정(품목 3단계)", "WX4"),
    "rg_soilph_opt": ("생장 범위(토양 pH)", "soil_ph 가 토양 pH 최적 범위(6.5 ≤ pH ≤ 7.0) 안이면 1", "0/1", "soil_ph(토양 산도)", "T", "WX4"),
    "rg_soilph_lim": ("생장 범위(토양 pH)", "soil_ph 가 토양 pH 한계 범위(5.0 ≤ pH ≤ 8.0) 안이면 1", "0/1", "soil_ph(토양 산도)", "T", "WX4"),
    "rg_soilph_opt_dist": ("생장 범위(토양 pH)", "soil_ph 와 최적 범위(6.5~7.0) 사이 거리(범위 안이면 0, 단위는 soil_ph 와 같음)", NA, "soil_ph(토양 산도)", "T", "WX4"),
}
RGW = {"rg_tmax_opt": ("최고기온이 생장 최적 온도 범위(30 ≤ 최고기온 ≤ 37℃) 안인 날의 비율", "비율(0~1)"),
       "rg_tavg_opt_dist": ("평균기온과 생장 최적 온도 범위(30~37℃) 사이 거리(범위 안이면 0)의 평균", "℃"),
       "rg_t_out_lim": ("기온이 생장 한계 범위(-2~45℃) 밖으로 나간 날(최저기온 < -2 또는 최고기온 > 45)의 비율", "비율(0~1)"),
       "rg_soilt_opt": ("5cm 지중온도가 토양 온도 최적 범위(8~15℃) 안인 날의 비율", "비율(0~1)"),
       "rg_soilt_lim": ("5cm 지중온도가 토양 온도 한계 범위(8~30℃) 안인 날의 비율", "비율(0~1)"),
       "rg_soilt_opt_dist": ("5cm 지중온도와 최적 범위(8~15℃) 사이 거리의 평균", "℃")}
GR = {"gr1": ("온도 생장 적합도 γ_T(θ)(최종 모델 계산식, 모수 Silva et al., 2020)", "지수(0~1)"),
      "gr2_mu": ("최대 성장 속도 µmax = 0.409·γ_T·γ_pH·γ_aw(최종 모델 계산식, 모수 Silva et al., 2020, µopt 0.409 = 연구원 자료 비고란 값)", NA),
      "gr2_pscotta": ("성장 확률 P, Scott A 균주(Tienungoon et al., 2000)", "확률(0~1)"),
      "gr2_pl5": ("성장 확률 P, L5 균주(Tienungoon et al., 2000)", "확률(0~1)"),
      "gr3": ("Listeria spp. 검출확률(2일 전 강수 로지스틱식, 자연환경 토양 303개 위치, Ivanek et al., 2009)", "확률(0~1)")}
STAT = {"mean": "window 60일 평균", "mean10": "최근 10일(E−9 ~ E) 평균", "sum": "window 합", "npos": "γ_T > 0 인 날 수", "max": "window 최댓값"}
HIS = {"rate5y": ("5년 스무딩 검출률 (s + 100·p0) ÷ (n + 100)", "비율(0~1)", "HIS1"),
       "rate1y": ("1년 스무딩 검출률 (s + 100·p0) ÷ (n + 100)", "비율(0~1)", "HIS1"),
       "logn5y": ("5년 로그 검사 수 ln(1 + n)(기간 시작이 2015-04-07 앞이면 n 을 기간 일수 ÷ 실제 일수 배로 환산)", "ln(1 + 건)", "HIS2"),
       "logn1y": ("1년 로그 검사 수 ln(1 + n)(기간 시작이 2015-04-07 앞이면 n 을 기간 일수 ÷ 실제 일수 배로 환산)", "ln(1 + 건)", "HIS2"),
       "unc1y": ("1년 검출률 불확실성 √(m(1 − m) ÷ (n + 101))", "비율(0~1)", "HIS4")}
LEV = {"p3": "품목 3단계 전국", "sgg": "시군구(해외 나라) 전 품목", "u": "품목 3단계 × 시군구(해외 나라)"}
WOE = {"sido": "시도(해외는 'OV' 범주 하나)", "sgg": "시군구(해외 나라)", "p2": "품목 2단계 전국", "p3": "품목 3단계 전국"}
AWL = {"단일값": "원문 숫자 하나", "중앙": "원문 범위의 가운데 값", "이상": "원문 '이상' 경계값", "이하": "원문 '이하' 경계값",
       "초과": "원문 '초과' 경계값", "미만": "원문 '미만' 경계값", "하위중앙": "하위 코드 값의 중앙값", "결측": "수분활성도 값 없음"}
SEA = {"봄": "3~5월", "여름": "6~8월", "가을": "9~11월", "겨울": "12~2월"}
pre = json.load(open(SRC + "final_lstm/dl_preprocessor.json", encoding="utf-8"))
NV = {c: len(pre["vocab"][c]) for c in ("sido", "sgg", "p2", "p3")}
CS = dict(zip(ap["cat_columns"], ap["cat_sizes"])); ED = dict(zip(ap["cat_columns"], ap["emb_dims"]))
assert NV == {"sido": 17, "sgg": 351, "p2": 52, "p3": 221} and all(CS[c] == NV[c] + 1 for c in NV)
CAT = {"sido": ("지역", "시도 코드(국내 16 + 해외 'OV')", f"범주 {NV['sido']}개 + 처음 보는 범주 1개, 임베딩 {ED['sido']}차원",
               "시료 자료의 법정동 코드·주소로 정한 시군구 코드 앞 2자리(해외 'OV')"),
       "sgg": ("지역", "시군구 코드(국내 256) + 해외 'OV'+나라 alpha-3 결합 코드(95개)", f"범주 {NV['sgg']}개 + 처음 보는 범주 1개, 임베딩 {ED['sgg']}차원",
               "시료 자료의 법정동 코드·주소로 정한 현재 시군구(국내)·시료 나라 코드(해외)"),
       "p2": ("품목", "품목 2단계 코드('코드없음' 포함)", f"범주 {NV['p2']}개 + 처음 보는 범주 1개, 임베딩 {ED['p2']}차원",
              "식품안전정보원 제공 시료 자료의 train_prdlst_code 컬럼"),
       "p3": ("품목", "품목 3단계 코드('코드없음' 포함)", f"범주 {NV['p3']}개 + 처음 보는 범주 1개, 임베딩 {ED['p3']}차원",
              "식품안전정보원 제공 시료 자료의 train_prdlst_code_2 컬럼")}


def base_name(n):
    return n[:-4] if n.endswith("__na") else n


for c in cols:
    place, n = c.split(":", 1)
    if place == "x_seq":
        if n.endswith("__na"):
            b = base_name(n)
            v = b.replace("_anom7", "")
            what = f"{KO[v][0]} 이동평균 차감" if b.endswith("_anom7") else (KO[v][0] if v in KO else b.upper())
            add(n, place, SEQ_BIG, "결측 표시", f"{what} 그날 값이 결측이면 1", "0/1", f"{b} 와 같음", WIN, "결측 표시")
        elif n.endswith("_anom7"):
            v = n[:-6]
            add(n, place, SEQ_BIG, "이동평균 차감", f"{KO[v][0]} 그날 값 − 앞 7일(t−7 ~ t−1) 값 있는 날 평균", KO[v][1],
                "시군구·나라 일별 기상(국내 시군구·해외 나라)", WIN, "WX2")
        elif n in ("spi3", "spi6"):
            m = n[-1]
            add(n, place, SEQ_BIG, "표준강수지수", f"SPI{m}: 최근 {m}개월 누적 강수를 평년과 비교해 표준화한 값", "표준화 값(단위 없음)",
                "국내 관측 구간 = 기상청 SPI 일자료 66지점 가까운 3곳 평균, 국내 예보 구간 = ASOS 일강수(sum_rn) 가까운 3곳 평균으로 계산, 해외 = 나라 일강수로 계산(감마 적합 2015-01-01 ~ 2026-06-30)",
                WIN, "WX1")
        else:
            ko, unit, grp = KO[n]
            add(n, place, SEQ_BIG, grp, f"{ko} 일별 값", unit, wx_src(n), WIN, "WEATHER")
    elif place == "x_static":
        if n.endswith("__na"):
            b = base_name(n)
            add(n, place, ST_BIG, "결측 표시", f"{b} 값이 결측이면 1", "0/1", f"{b} 와 같음", "원 변수와 같음", "결측 표시")
        elif n in STATIC:
            mid, mean, unit, src, base, idv = STATIC[n]
            add(n, place, ST_BIG, mid, mean, unit, src, base, idv)
        elif n.startswith("rg_") and n.rsplit("_", 1)[0] in RGW:
            b, st = n.rsplit("_", 1)
            mean, unit = RGW[b]
            add(n, place, ST_BIG, "생장 범위(기상)", f"{mean} - {STAT[st]}", unit,
                "시군구·나라 일별 기상(" + ("soil_t5" if "soilt" in b else ("max_temp·min_temp" if "out_lim" in b else ("max_temp" if "tmax" in b else "avg_temp"))) + ")",
                WIN, "WX4")
        elif n.startswith("gr"):
            key = "gr1" if n.startswith("gr1") else ("gr3" if n.startswith("gr3") else n.rsplit("_", 1)[0])
            st = n.rsplit("_", 1)[1]
            mean, unit = GR[key]
            if st in ("npos",):
                unit = "일"
            if st == "sum":
                unit = "지수 합"
            src = ("시군구·나라 일별 기상 avg_temp" if key == "gr1" else ("시군구·나라 일별 기상 rain(2일 전)" if key == "gr3"
                   else "시군구·나라 일별 기상 avg_temp + 식품 특성 표 food_aw·food_ph"))
            add(n, place, ST_BIG, "생장식 지수", f"{mean} - {STAT[st]}", unit, src + " - 계수 = 식품 전공 연구원 정리 자료 값 그대로", WIN, "WX3",
                HOLD_STATE if key in ("gr1", "gr2_mu") else OK_STATE)
        elif n.startswith("hist_"):
            parts = n.split("_")           # hist, rate5y, p3, k100
            m, lv = parts[1], parts[2]
            mean, unit, idv = HIS[m]
            add(n, place, ST_BIG, "검출 이력", f"{LEV[lv]} - {mean}", unit, "식품안전정보원 제공 시료 자료(judge_result·mnfctur_de) 중 d ≤ C 인 시료",
                "C = T 직전 06-30" + (", 5년 [C−1825, C]" if "5y" in m else ", 1년 [C−364, C]"), idv)
        elif n.startswith("woe_"):
            lv = n[4:]
            add(n, place, ST_BIG, "검출 이력", f"{WOE[lv]} 범주의 5년 WOE ln((s+0.5)/(s_all+0.5)) − ln((n−s+0.5)/(n_all−s_all+0.5))", "로그 비",
                "식품안전정보원 제공 시료 자료(judge_result·mnfctur_de) 중 d ≤ C 인 시료", "C = T 직전 06-30, 5년 [C−1825, C]", "HIS3")
        elif n.startswith("aw_label_"):
            k = n[len("aw_label_"):]
            add(n, place, ST_BIG, "식품 특성", f"수분활성도 값 표기가 '{k}'({AWL[k]})이면 1(원핫)", "0/1", "식품 특성 표 aw_label", "고정(품목 3단계)", "FD1")
        elif n.startswith("season_"):
            k = n[len("season_"):]
            add(n, place, ST_BIG, "계절", f"d 의 달이 {k}({SEA[k]})이면 1(원핫, 남반구 보정 없음)", "0/1", "시료 기준일 d", "d 의 달", "WX7")
        else:
            raise SystemExit("모르는 컬럼 " + c)
    else:
        mid, mean, note, src = CAT[n]
        add(n, place, CAT_BIG, mid, f"{mean} - {note}", "범주", src, "시료", "범주 5")
assert len(rows) == 194
import re as _re
for _r in rows:   # 보고서로 옮기는 6컬럼(번호·변수명·대분류·중분류·변수 뜻·단위)에 코드 꼴·옛 표기가 남지 않게
    _t = " ".join(str(_r[k]) for k in ("변수 뜻", "단위"))
    assert not _re.search(r"\w\[", _t) and "^" not in _t and "°C" not in _t and "ph_mean" not in _t, (_r["변수명"], _t)   # 코드 색인(이름[..])만 막음 - 구간 [a, b] 는 둠
    assert not _re.search(r"(^|[\s(<≤~,])−\d", _t), (_r["변수명"], _t)
assert sum(1 for _r in rows if _r["상태"] == HOLD_STATE) == 7 and all(_r["상태"] in (HOLD_STATE, OK_STATE) for _r in rows)
with open(OUT + "T3-24_입력변수_전체목록_194.csv", "w", encoding="utf-8-sig", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    wr.writeheader(); wr.writerows(rows)
import os
os.makedirs("../_trace", exist_ok=True)
with open("../_trace/T3-24_변수별_코드입력위치_계획서ID.csv", "w", encoding="utf-8-sig", newline="") as f:  # 추적용(보고서 표 아님)
    wr = csv.DictWriter(f, fieldnames=list(trace[0].keys()))
    wr.writeheader(); wr.writerows(trace)

# ---------------- T3-23 구성 표
from collections import Counter, OrderedDict
cnt = Counter((r["대분류"], r["중분류"]) for r in rows)
def n_(big, mid):
    return cnt[(big, mid)]
comp = [
    (SEQ_BIG, "기온", "avg_temp·max_temp·min_temp", n_(SEQ_BIG, "기온"), "시군구·나라 일별 기온 60일"),
    (SEQ_BIG, "강수", "rain", n_(SEQ_BIG, "강수"), "일강수량"),
    (SEQ_BIG, "바람", "avg_wind·max_wind·wind_dir_sin·wind_dir_cos", n_(SEQ_BIG, "바람"), "평균·최대풍속, 최다풍향 sin·cos"),
    (SEQ_BIG, "일조·일사", "sunshine·solar_rad", n_(SEQ_BIG, "일조·일사"), "일조시간·일사량"),
    (SEQ_BIG, "지중온도", "soil_t5·soil_t10·soil_t20·soil_t30·soil_t_nas", n_(SEQ_BIG, "지중온도"), "지중온도(해외 결측)"),
    (SEQ_BIG, "토양수분", "soil_moist", n_(SEQ_BIG, "토양수분"), "토양수분"),
    (SEQ_BIG, "대기질", "no2·co·so2", n_(SEQ_BIG, "대기질"), "에어코리아 일평균 농도(해외 결측)"),
    (SEQ_BIG, "이동평균 차감", "{변수}_anom7", n_(SEQ_BIG, "이동평균 차감"), "그날 값 − 앞 7일 평균"),
    (SEQ_BIG, "표준강수지수", "spi3·spi6", n_(SEQ_BIG, "표준강수지수"), "최근 3·6개월 누적 강수의 표준화 값"),
    (SEQ_BIG, "결측 표시", "{채널}__na", n_(SEQ_BIG, "결측 표시"), "기상 9변수·그 차감·SPI 2 의 그날 결측 표시"),
    (ST_BIG, "예측 시차", "g_div50", n_(ST_BIG, "예측 시차"), "g ÷ 50(g = window 끝 다음 날부터 d 까지 날 수)"),
    (ST_BIG, "국내·해외 구분", "src_route01", n_(ST_BIG, "국내·해외 구분"), "국내 0·해외 1"),
    (ST_BIG, "생장식 지수", "gr1_{요약}·gr2_mu_{요약}·gr2_pscotta_{요약}·gr2_pl5_{요약}·gr3_{요약}", n_(ST_BIG, "생장식 지수"), "온도 생장 적합도·최대 성장 속도·성장 확률·Listeria spp. 검출확률의 window 요약"),
    (ST_BIG, "생장 범위(기상)", "rg_tmax_opt_{요약}·rg_tavg_opt_dist_{요약}·rg_t_out_lim_{요약}·rg_soilt_opt_{요약}·rg_soilt_lim_{요약}·rg_soilt_opt_dist_{요약}", n_(ST_BIG, "생장 범위(기상)"), "기온·지중온도가 최적·한계 범위 안인 날 비율과 거리"),
    (ST_BIG, "생장 범위(토양 pH)", "rg_soilph_opt·rg_soilph_lim·rg_soilph_opt_dist", n_(ST_BIG, "생장 범위(토양 pH)"), "토양 pH 최적·한계 범위"),
    (ST_BIG, "생장 범위(식품)", "rg_aw_lim·rg_aw_opt_dist·rg_ph_lim·rg_ph_opt_dist", n_(ST_BIG, "생장 범위(식품)"), "식품 aw·pH 한계 범위와 최적값 차이"),
    (ST_BIG, "단기 기상", "t3·trange7·rain_lag2·rain_mean25·wind_lag2·solar_23", n_(ST_BIG, "단기 기상"), "기준점 R 앞 단기 기상"),
    (ST_BIG, "습도·이슬점", "rh1·td1", n_(ST_BIG, "습도·이슬점"), "하루 전 상대습도·이슬점"),
    (ST_BIG, "계절", "season_{계절}", n_(ST_BIG, "계절"), "d 의 달 계절 원핫(봄·여름·가을·겨울)"),
    (ST_BIG, "검출 이력", "hist_rate{기간}_{수준}_k100·hist_logn{기간}_{수준}·hist_unc1y_{수준}_k100·woe_{범주}", n_(ST_BIG, "검출 이력"), "5년·1년 스무딩 검출률 6, 로그 검사 수 6, 1년 불확실성 3, WOE 4"),
    (ST_BIG, "식품 특성", "food_aw·aw_label_{표기}·food_ph·food_na", n_(ST_BIG, "식품 특성"), "품목 3단계 대표 수분활성도(값 표기 원핫 8)·pH·염도"),
    (ST_BIG, "토양", "soil_ph·soil_om·soil_vldpha", n_(ST_BIG, "토양"), "앞 3년 토양검정 중앙값(해외 pH 만)"),
    (ST_BIG, "지역 지표", "eco_ratio·gw_pass_rate", n_(ST_BIG, "지역 지표"), "친환경 인증 면적 비율·지하수 적합률(최근 5개 자료연도 평균)"),
    (ST_BIG, "축사 밀도", "L1", n_(ST_BIG, "축사 밀도"), "10km²당 전체 농장 수"),
    (ST_BIG, "결측 표시", "ov_struct_na·{변수}__na", n_(ST_BIG, "결측 표시"), "해외 구조적 결측 1 + 정적 변수 결측 표시 44"),
    (CAT_BIG, "지역", "sido·sgg", n_(CAT_BIG, "지역"),
     f"시도 {NV['sido']}개·시군구(나라) {NV['sgg']}개 범주(각 + 처음 보는 범주 1개) 임베딩 {ED['sido']}·{ED['sgg']}차원"),
    (CAT_BIG, "품목", "p2·p3", n_(CAT_BIG, "품목"),
     f"품목 2단계 {NV['p2']}개·3단계 {NV['p3']}개 범주(각 + 처음 보는 범주 1개) 임베딩 {ED['p2']}·{ED['p3']}차원"),
]
tot = sum(r[3] for r in comp)
assert tot == 194, tot
by_big = Counter()
for r in comp:
    by_big[r[0]] += r[3]
assert by_big[SEQ_BIG] == 60 and by_big[ST_BIG] == 130 and by_big[CAT_BIG] == 4, by_big
out = [{"대분류": a, "소분류": b, "변수 구성": c, "변수 수": d, "설명": e} for a, b, c, d, e in comp]
out.append({"대분류": "합계", "소분류": "", "변수 구성": "", "변수 수": tot, "설명": "기상 시계열 60 + 정적 130 + 범주 4"})
with open(OUT + "T3-23_입력변수_구성_194.csv", "w", encoding="utf-8-sig", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(out[0].keys())); wr.writeheader(); wr.writerows(out)
print("저장 T3-23·T3-24", by_big)

# ---------------- T3-21 변수 약어(3. 사. 검출 이력 약어만 - [A] '변수 약어 설명' 꼴) / T3-21b 그 밖 약어·기호(4. 최종 예측변수, T3-24 앞)
HDR = ["약어", "의미", "식·내용", "비고"]
abbr = [("hist", "검출 이력(history)", "과거 검사·검출 집계 변수 앞머리", "C = T 직전 06-30, d ≤ C 시료"),
        ("rate", "스무딩 검출률", "(s + k·p0) ÷ (n + k)", "k = 100(k100)"),
        ("logn", "로그 검사 수", "ln(1 + n)(기간 시작이 2015-04-07 앞이면 n 을 기간 일수 ÷ 실제 일수 배로 환산)", ""),
        ("unc", "검출률 불확실성", "√(m(1 − m) ÷ (n + k + 1))", "1년만"),
        ("woe", "WOE(Weight of Evidence)", "검출군 비율과 불검출군 비율의 로그 차이", "5년"),
        ("5y·1y", "기간 5년·1년", "[C−1825, C]·[C−364, C]", ""),
        ("p2·p3", "품목 2단계·3단계", "시료 자료의 품목 코드(2단계 train_prdlst_code·3단계 train_prdlst_code_2 컬럼)", "범주 52개·221개('코드없음' 포함)"),
        ("sgg", "시군구(해외 나라)", "국내 5자리 시군구 코드, 해외 'OV' + alpha-3", ""),
        ("u", "품목×지역", "품목 3단계 × 시군구(해외는 나라)", ""),
        ("sido", "시도", "국내 시군구 코드 앞 2자리, 해외 'OV'", ""),
        ("k100", "스무딩 상수 k = 100", "1차 베이스라인에 검출 이력 변수만 추가한 설정으로 k = 10·30·50·100·200 을 비교해 100 으로 정함", "")]
abbr_b = [("gr1·gr2·gr3", "생장식 지수(변수군)", "gr1 온도 생장 적합도, gr2 µmax·성장 확률, gr3 Listeria spp. 검출확률", ""),
          ("mu·pscotta·pl5", "µmax·Scott A 균주 P·L5 균주 P", "gr2 안의 세 식", ""),
          ("mean·mean10·sum·npos·max", "window 요약", "60일 평균·최근 10일 평균·합·γ_T > 0 날 수·최댓값", ""),
          ("rg", "생장 범위(range)", "최적·한계 범위 안 여부와 거리", ""),
          ("opt·lim·dist·out_lim", "최적·한계·거리·한계 밖", "", ""),
          ("tmax·tavg·t·soilt·soilph", "최고기온·평균기온·기온·5cm 지중온도·토양 pH", "", ""),
          ("anom7", "이동평균 차감(7일)", "그날 값 − 앞 7일 평균", "N = 7"),
          ("spi3·spi6", "표준강수지수 3·6개월", "", ""),
          ("t3·trange7", "앞 3일 평균기온·앞 7일 일교차 평균", "", "단기 기상"),
          ("rain_lag2·rain_mean25·wind_lag2·solar_23", "2일 전 강수·앞 25일 평균 강수·2일 전 평균풍속·2·3일 전 일사량 평균", "", "단기 기상"),
          ("rh1·td1", "하루 전 상대습도·이슬점", "", ""),
          ("food_aw·food_ph·food_na", "식품 수분활성도·pH·염도", "품목 3단계 대표값", ""),
          ("aw_label", "수분활성도 값 표기", "단일값·중앙·이상·이하·초과·미만·하위중앙·결측", ""),
          ("soil_ph·soil_om·soil_vldpha", "토양 산도·유기물·유효인산", "앞 3년 토양검정 중앙값", ""),
          ("eco_ratio·gw_pass_rate", "친환경 인증 면적 비율·지하수 정기수질검사 적합률", "최근 5개 자료연도 중 값 있는 해의 평균", ""),
          ("L1", "축사 밀도", "10km²당 전체 농장 수", ""),
          ("__na", "결측 표시", "그 변수가 결측이면 1", ""),
          ("ov_struct_na", "해외 구조적 결측", "해외 행 1·국내 행 0", ""),
          ("g_div50", "예측 시차 g ÷ 50", "g = d − E", ""),
          ("src_route01", "국내·해외 0/1", "해외 = 1", ""),
          ("S·E·R·T·d·h·C", "window 시작·끝, 단기 기상 기준점, 예측 기준일, 시료 기준일, 예측 간격, 이력 기준일",
           "T = d − h, E = min(d, T + 10), S = E − 59, R = min(d, E + 1)", "")]
assert not any(_re.search(r"ba_data|t_prdlst_cl|2차 준비", " ".join(r)) for r in abbr + abbr_b)
for name, data in (("T3-21_변수_약어_검출이력.csv", abbr), ("T3-21b_변수_약어_기호_최종변수.csv", abbr_b)):
    with open(OUT + name, "w", encoding="utf-8-sig", newline="") as f:
        wr = csv.writer(f); wr.writerow(HDR); wr.writerows(data)
    print("저장", name, len(data))

# 제3절 1. 환경 예측 변수 표 - 기상·대기 원천 구성(T3-01 본문 6컬럼 = [A] 4컬럼 + 변수명·단위), 원천 상세(T3-01b, 근거·부록 후보),
# 국내 관측소 연계 현황(T3-02, 대기오염 측정소 좌표 포함 - 옛 T3-07 을 합침).
# 값은 점검 파일·코드·DB 코멘트 문구 그대로 옮김(새로 계산하는 값은 시료 기준 결측 수뿐 - 시료 표 + 0-4_v2 합본 표 + 토양 표).
# 11-19 2차 검수 반영: T3-01 을 [A] 꼴 6컬럼으로 줄이고 DB 원천·컬럼 설명은 T3-01b 로, '(보정 없음)' 지움(단위 환산만 적음),
# 해외에 없는 변수의 자료 형태 = '국내 시군구 × 일(해외 없음)', T3-02 의 max_ws1 원천 이름·좌표 원천 짧게(상세는 MAP 주).
# 11-19 3차 검수 반영: T3-01 '모델 입력자료 구성 시 활용' = 코드 이름 대신 한글 이름(gr1·rg_*·t3 등은 T3-24 에만), rh·td 원천변수 =
# 코드 표기(lst/kweather.py EXTRA_VARIABLES '평균 상대습도'·'평균 이슬점온도'), ℃·음수 '-'·'깊이 설명 없음 - 확인 필요',
# 머리의 '대체' → '기본 값이 빈 날 쓰는 원천', '평균 거리 90%' → '평균 거리 90% 분위수'.
import sys, csv, json
sys.stdout.reconfigure(encoding="utf-8")
SRC = "../_src/"
OUT = "../tables/"


def w(name, rows, cols=None):
    cols = cols or list(rows[0].keys())
    with open(OUT + name, "w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        wr.writerows(rows)
    print("저장", name, len(rows))


chk = {r["칼럼"]: r for r in csv.DictReader(open(SRC + "srv/results/s0/0-4_v2/점검_변수별.csv", encoding="utf-8-sig"))}
ov = json.load(open(SRC + "srv/results/s0/0-4_weather_overseas/해외_기상_칼럼설명.json", encoding="utf-8"))
dbc = json.load(open(SRC + "db_comments.json", encoding="utf-8"))


def comment(table, col):
    t = dbc.get(table)
    if not t:
        return None
    for c in t["columns"]:
        if c["name"] == col:
            return c["comment"]
    return None


# 03_시군구_기상.py VARIABLES 의 한글 이름·단위(코드 문구 그대로) + 습도·이슬점(부록 A-2 - 새 파일)
KO = {"avg_temp": ("평균기온", "℃"), "max_temp": ("최고기온", "℃"), "min_temp": ("최저기온", "℃"), "rain": ("강수량", "mm"),
      "avg_wind": ("평균풍속", "m/s"), "max_wind": ("최대풍속", "m/s"), "sunshine": ("일조시간", "시간"),
      "solar_rad": ("일사량", "MJ/m²"), "soil_t5": ("지중온도 5cm", "℃"), "soil_t10": ("지중온도 10cm", "℃"),
      "soil_t20": ("지중온도 20cm", "℃"), "soil_t30": ("지중온도 30cm", "℃"),
      "soil_t_nas": ("지중온도(NAS, 깊이 설명 없음 - 확인 필요)", "℃"), "soil_moist": ("토양수분", "%"), "no2": ("이산화질소", "ppm"),
      "co": ("일산화탄소", "ppm"), "so2": ("아황산가스", "ppm"), "wind_dir_sin": ("최다풍향 sin", "(-1~1)"),
      "wind_dir_cos": ("최다풍향 cos", "(-1~1)"), "rh": ("평균 상대습도", "%"), "td": ("평균 이슬점온도", "℃")}
GROUP = {"avg_temp": "기온", "max_temp": "기온", "min_temp": "기온", "rain": "강수", "avg_wind": "바람", "max_wind": "바람",
         "wind_dir_sin": "바람", "wind_dir_cos": "바람", "sunshine": "일조·일사", "solar_rad": "일조·일사",
         "soil_t5": "지중온도", "soil_t10": "지중온도", "soil_t20": "지중온도", "soil_t30": "지중온도", "soil_t_nas": "지중온도",
         "soil_moist": "토양수분", "no2": "대기질", "co": "대기질", "so2": "대기질", "rh": "습도·이슬점", "td": "습도·이슬점"}
NET_TABLE = {"ASOS": "api_data_info.kma_asos_daily_info", "NAS": "api_data_info.nas_agri_weather_daily_info",
             "AIR": "api_data_info.keco_airkorea_fine_dust_info"}
USE = {  # 모델에서 쓰는 곳(columns_refit.json·wxfeat.py 근거) - 보고서 본문 칸이라 코드 이름 없이 한글 이름만(코드 이름은 T3-24)
    "avg_temp": "시계열 입력(60일 일별 값)·이동평균 차감 입력, 생장식 지수(온도 생장 적합도·최대 성장 속도·성장 확률), 생장 범위(평균기온과 최적 범위의 거리), 단기 기상(앞 3일 평균기온)",
    "max_temp": "시계열 입력·이동평균 차감 입력, 생장 범위(최고기온 최적 범위 안 날 비율·기온 한계 범위 밖 날 비율), 단기 기상(앞 7일 일교차 평균)",
    "min_temp": "시계열 입력·이동평균 차감 입력, 생장 범위(기온 한계 범위 밖 날 비율), 단기 기상(앞 7일 일교차 평균)",
    "rain": "시계열 입력·이동평균 차감 입력, 생장식 지수(Listeria spp. 검출확률 - 2일 전 강수량), 단기 기상(2일 전 강수량·앞 25일 평균 강수량), 해외 표준강수지수 계산",
    "avg_wind": "시계열 입력·이동평균 차감 입력, 단기 기상(2일 전 평균풍속)",
    "max_wind": "시계열 입력·이동평균 차감 입력", "sunshine": "시계열 입력·이동평균 차감 입력",
    "solar_rad": "시계열 입력·이동평균 차감 입력, 단기 기상(2·3일 전 일사량 평균)",
    "soil_t5": "시계열 입력·이동평균 차감 입력, 생장 범위(5cm 지중온도 최적·한계 범위 안 날 비율, 최적 범위와의 거리)",
    "soil_t10": "시계열 입력·이동평균 차감 입력", "soil_t20": "시계열 입력·이동평균 차감 입력", "soil_t30": "시계열 입력·이동평균 차감 입력",
    "soil_t_nas": "시계열 입력·이동평균 차감 입력", "soil_moist": "시계열 입력·이동평균 차감 입력",
    "no2": "시계열 입력·이동평균 차감 입력", "co": "시계열 입력·이동평균 차감 입력", "so2": "시계열 입력·이동평균 차감 입력",
    "wind_dir_sin": "시계열 입력·이동평균 차감 입력", "wind_dir_cos": "시계열 입력·이동평균 차감 입력",
    "rh": "정적 입력(하루 전 상대습도 1개) - 시계열 입력으로는 넣지 않음", "td": "정적 입력(하루 전 이슬점 1개) - 시계열 입력으로는 넣지 않음"}
FIX = {  # 0-4_v2/점검.json '2/29 채움'·'원자료 바꾼 칸(raw_overrides)', s0_4_weather_domestic.py 머리 4)
    "rain": "2016·2020·2024년 2월 29일(기존 시군구 표에서 256 시군구 모두 빈 값) = 같은 날 ASOS sum_rn(빈 값 = 무강수 0mm) 가까운 3곳 평균으로 채움",
    "soil_t_nas": "2016·2020·2024년 2월 29일(256 시군구 모두 빈 값) = 2월 28일 값 + ASOS soil_t10(지중온도 10cm)의 2월 28일 → 29일 변화(둘 다 시군구 값 기준, 하나라도 비면 결측)",
    "soil_moist": "2016·2020·2024년 2월 29일(256 시군구 모두 빈 값) = 2월 28일 값",
    "td": "ASOS 지점 295 의 2025-06-14 avg_td 79.7(같은 날 avg_ta 21.0 보다 큼) 1개 값만 결측으로 바꾼 뒤 3곳 평균",
}
OV_COL = {"avg_temp": "temperature_mean", "max_temp": "temperature_max", "min_temp": "temperature_min", "rain": "precipitation_sum",
          "avg_wind": "wind_speed_mean", "max_wind": "wind_speed_max", "sunshine": "sunshine_duration",
          "solar_rad": "shortwave_radiation_sum", "soil_moist": "soil_moisture_mean", "rh": "relative_humidity_mean"}
OV_CONV = {"avg_wind": " ÷ 3.6(km/h → m/s)", "max_wind": " ÷ 3.6(km/h → m/s)", "sunshine": " ÷ 3,600(초 → 시간)",
           "soil_moist": " × 100"}  # 해외_기상_보고.json conversion(0.277778·0.000277778·100) 그대로, 단위 설명 = s0_4_weather_overseas.py 머리
OV_APPROX = {k for k, d in ov.items() if d.get("approx")}
rows, rows_b = [], []
for v in ["avg_temp", "max_temp", "min_temp", "rain", "avg_wind", "max_wind", "wind_dir_sin", "wind_dir_cos", "sunshine", "solar_rad",
          "soil_t5", "soil_t10", "soil_t20", "soil_t30", "soil_t_nas", "soil_moist", "no2", "co", "so2", "rh", "td"]:
    c = chk[v]
    prim = c["기본"]
    ptab, pcol = prim.rsplit(".", 1)
    pcm = comment(ptab, pcol)
    fb = c["대체"]
    fb_txt, fb_cm = "없음", "-"
    if fb and fb != "없음":
        ftab, fcol = fb.rsplit(".", 1)
        fb_txt, fb_cm = fb, (comment(ftab, fcol) or "없음")
    if v in ("wind_dir_sin", "wind_dir_cos"):
        prim_txt = "api_data_info.kma_asos_daily_info.max_ws1 → 관측소·날짜마다 sin·cos 로 바꾼 뒤 3곳 평균"
        p_cm = "없음(코드 주석 '최다풍향, 도')"
    else:
        prim_txt, p_cm = prim, (pcm if pcm else "없음")
    okey = "avg_rhm" if v == "rh" else ("avg_td" if v == "td" else v)
    if v in OV_COL:
        ov_txt = f"api_data_info.global_weather_info.{OV_COL[v]}" + OV_CONV.get(v, "")
        ov_cm = comment("api_data_info.global_weather_info", OV_COL[v]) or "없음"
        form = "일별 값(국내 시군구 × 일, 해외 나라 × 일)"
    else:
        ov_txt, ov_cm = "없음(DB 에 없는 변수 - 해외 행은 늘 결측, '해외 구조적 결측'으로 표시)", "-"
        form = "일별 값(국내 시군구 × 일, 해외 없음)"
    rows.append({"구분": GROUP[v], "원천변수": KO[v][0], "변수명": v, "단위": KO[v][1], "자료 형태": form,
                 "모델 입력자료 구성 시 활용": USE[v]})
    rows_b.append({"변수명": v, "국내 원천(기본)": prim_txt, "국내 원천(기본 값이 빈 날 쓰는 원천)": fb_txt,
                   "2월 29일 채움·원자료 수정": FIX.get(v, "없음"), "해외 원천(나라 단위)": ov_txt,
                   "DB 컬럼 설명(기본 / 빈 날 쓰는 원천 / 해외)": f"{p_cm} / {fb_cm} / {ov_cm}",
                   "비고": ("해외 값은 자료 설명에 '근사'로 표시됨(이유 기록 없음 - 확인 필요)" if okey in OV_APPROX else "")})
assert {r["변수명"] for r in rows_b if r["비고"]} == {"max_wind", "sunshine", "soil_moist"}, OV_APPROX
w("T3-01_기상대기_원천자료_구성.csv", rows)
w("T3-01b_기상대기_원천_상세.csv", rows_b)

STN = {  # 03_시군구_기상.py 머리 설명(관측소 좌표) - 상세(테이블·컬럼·고르는 규칙)는 MAP §3 T3-02 주
    "kma": "종관기상 관측소 정보 lat·lon(위치 이력 반영)",
    "nas": "농업기상 관측소 정보 instl_la·instl_lo",
    "keco": "에어코리아 측정소 정보 dm_x·dm_y",
}
rows2 = []
for v in ["avg_temp", "max_temp", "min_temp", "rain", "avg_wind", "max_wind", "wind_dir_sin", "wind_dir_cos", "sunshine", "solar_rad",
          "soil_t5", "soil_t10", "soil_t20", "soil_t30", "soil_t_nas", "soil_moist", "no2", "co", "so2", "rh", "td"]:
    c = chk[v]
    base = c["기본"].replace("api_data_info.", "")
    if v in ("wind_dir_sin", "wind_dir_cos"):
        base = "kma_asos_daily_info.max_ws1(→ sin·cos)"   # 점검 파일 안 이름(max_ws1_sin·_cos)은 DB 컬럼 이름이 아님
    stn = STN["kma" if base.startswith("kma") else ("nas" if base.startswith("nas") else "keco")]
    rows2.append({"변수명": v, "원천변수": KO[v][0], "기본 원천 컬럼": base, "관측소 좌표 원천": stn,
                  "값 있는 관측소 수": c["기본 값 있는 관측소 수"], "날마다 관측소 수 최소": c["기본 날마다 관측소 수 최소"],
                  "날마다 관측소 수 중앙값": c["기본 날마다 관측소 수 중앙값"],
                  "기본 값이 빈 날 쓰는 원천 값이 들어간 시군구×날짜 수": c["대체 칼럼 값이 들어간 칸"],
                  "고른 관측소까지 평균 거리 중앙값(km)": c["고른 관측소까지 평균 거리 중앙값(km)"],
                  "평균 거리 90% 분위수(km)": c["고른 관측소까지 평균 거리 90%(km)"], "평균 거리 최대(km)": c["고른 관측소까지 평균 거리 최대(km)"],
                  "2015-01-01 이후 결측 시군구×날짜 수(2월 29일 채움 뒤)": c["2015-01-01 이후 결측 칸"], "값 있는 첫 날": c["값 있는 첫 날"],
                  "값 있는 마지막 날": c["값 있는 마지막 날"]})
w("T3-02_국내_기상대기_관측소_연계현황.csv", rows2)
zero_min = sorted(r["변수명"] for r in rows2 if str(r["날마다 관측소 수 최소"]) == "0")
assert zero_min == ["rain", "soil_moist", "soil_t_nas"], zero_min   # 관측소 수 0 인 날 = 2016·2020·2024-02-29(원자료로 확인 - MAP §7)
print("대기오염 3변수(옛 T3-07)는 T3-01·T3-02 행으로 합침 - 좌표 없는 측정소 19곳(점검.json 관측망 AIR no_coord_stations)은 계산에서 뺌")
import re as _re
_code = _re.compile(r"(gr[123]|rg_|t3|trange7|rain_lag2|rain_mean25|wind_lag2|solar_23|rh1|td1|SPI)")
assert not [r["변수명"] for r in rows if _code.search(r["모델 입력자료 구성 시 활용"])], "활용 칸에 코드 이름"
assert not any("°C" in str(v) or "−" in str(v) for r in rows + rows2 for v in r.values()), "°C·− 남음"

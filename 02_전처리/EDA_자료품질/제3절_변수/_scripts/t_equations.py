# 제3절 수식 목록(T3-25, 조립 보조 - 보고서 표로 쓰지 않음) - 아플라톡신 [A] 제3절 수식 개체(hp:equation script, 예: 'r_g (T)=[a(T-T _{rm min} )] ^{2} ...',
# '{ N_s} over { 100}', 'sum _{ d=1} ^{100 }', 'exp (- { D - t_i} over {365 })', 'TIMES')와 같은 한글 수식 문법으로 쓴 초안.
# 여러 글자 낱말(min·max·opt·logit 등)은 'rm 낱말 it' 로 써 그 낱말만 바로 선 글꼴(따옴표 글자는 기울어지고, rm 만 쓰면 뒤 글자까지 바뀜 - 한글에서 렌더 확인함).
# 식 내용은 엑셀(식품 연구원)·계획서 부록 A-3·코드 그대로 - 조립 때 한글 수식 편집기에서 모양만 확인.
# 11-19 검수 반영: 위치 = 리스테리아 새 번호(1. → 가. → 1)), [A] 위치는 따로, 평균 분모 = 값 있는 날 수 N, logn 환산, E16 은 수식 아닌 글,
# Listeria spp. 검출확률 이름, 감마 분포 모수 근사식(사람 이름 붙은 방법 이름 안 씀), E02~E05 는 연구원 확인 전 '보류'.
# 11-19 2차 검수 반영: 여러 글자 낱말 rain·rg·tmax·km 도 'rm 낱말 it'(E08·E10·E22), γ_T·µmax 이름 = '최종 모델 계산식'(연구원 자체개발 표기 보류),
# E18 의 2015-04-07 = 제외 규칙 적용 전 원 시료 파일의 첫 시료 기준일(계산 상수).
# 11-19 3차 검수 반영: E10·E11 의 기온 기호 T → θ(θ_max,t = 그날 최고기온, θ_t = 그날 평균기온 - T(예측 기준일)·T_max(생장 최고 온도)와
# 겹치지 않게), 거리 d_t → dist_t(d = 시료 기준일과 겹치지 않게), E02~E05 상태 = 식 확정(학습에 쓴 코드 식)·출처 표기만 연구원 확인 전,
# 일반 글자 식의 대괄호 색인(rain[t − 2]·x[t−7 ~ t−1]) → 한글 풀이.
import sys, csv
sys.stdout.reconfigure(encoding="utf-8")
Q = chr(34)  # 따옴표


def q(w):
    return Q + w + Q


def rm(w):
    return "rm " + w + " it"


MIN, MAX, OPT, LOGIT = rm("min"), rm("max"), rm("opt"), rm(q("logit"))  # logit 안의 it 가 글꼴 바꿈 낱말로 읽혀 따옴표로 감쌈
HOLD = "초안(한글 렌더 확인) - 식은 학습에 쓴 코드 식으로 확정, 출처 표기·주 문구만 연구원 확인 전([확인 필요] 1·2)"
OK = "초안(한글 렌더 확인)"
E = [
    ("1. 가. 2)", "1.(1)나)", "window 경계", "T = d − h, E = min(d, T + 10), S = E − W + 1(W = 60), g = d − E = max(0, h − 10)",
     f"T = d - h ,~~ E = {MIN} (d,~ T + 10) ,~~ S = E - W + 1 ,~~ g = d - E = {MAX} (0,~ h - 10)", OK, "계획서 1-1, lst/windows.py"),
    ("3. 가.", "3.(1)", "온도 생장 적합도 γ_T(θ)(최종 모델 계산식, 모수 Silva et al., 2020)",
     "γ_T(θ) = (θ − Tmax)(θ − Tmin)² ÷ {(Topt − Tmin)[(Topt − Tmin)(θ − Topt) − (Topt − Tmax)(Topt + Tmin − 2θ)]}, Tmin < θ < Tmax 밖 0",
     f"gamma _{{T}} ( theta ) = {{( theta - T _{{{MAX}}} )( theta - T _{{{MIN}}} ) ^{{2}}}} over {{( T _{{{OPT}}} - T _{{{MIN}}} ) LEFT [ ( T _{{{OPT}}} - T _{{{MIN}}} )( theta - T _{{{OPT}}} ) - ( T _{{{OPT}}} - T _{{{MAX}}} )( T _{{{OPT}}} + T _{{{MIN}}} - 2 theta ) RIGHT ]}}",
     HOLD, "엑셀 D6(√ 표기는 [확인 필요] 1), 계획서 부록 A-3, lst/wxfeat.gamma_T"),
    ("3. 가.", "3.(1)", "pH 적합도 γ_pH", "γ_pH = (pH − pHmax)(pH − pHmin) ÷ [(pHopt − pHmin)(pH − pHopt) − (pHopt − pHmax)(pHmin − pH)], 범위 밖 0",
     f"gamma _{{pH}} = {{( pH - pH _{{{MAX}}} )( pH - pH _{{{MIN}}} )}} over {{( pH _{{{OPT}}} - pH _{{{MIN}}} )( pH - pH _{{{OPT}}} ) - ( pH _{{{OPT}}} - pH _{{{MAX}}} )( pH _{{{MIN}}} - pH )}}",
     HOLD, "엑셀 D6, lst/wxfeat.gamma_pH"),
    ("3. 가.", "3.(1)", "수분활성도 적합도 γ_aw", "γ_aw = γ_T 와 같은 형태(awmin 0.894, awopt 0.995, awmax 1.00)",
     f"gamma _{{aw}} = {{( a _{{w}} - a _{{w,{MAX}}} )( a _{{w}} - a _{{w,{MIN}}} ) ^{{2}}}} over {{( a _{{w,{OPT}}} - a _{{w,{MIN}}} ) LEFT [ ( a _{{w,{OPT}}} - a _{{w,{MIN}}} )( a _{{w}} - a _{{w,{OPT}}} ) - ( a _{{w,{OPT}}} - a _{{w,{MAX}}} )( a _{{w,{OPT}}} + a _{{w,{MIN}}} - 2 a _{{w}} ) RIGHT ]}}",
     HOLD, "엑셀 D6, lst/wxfeat.gamma_aw"),
    ("3. 가.", "3.(1)", "최대 성장 속도 µmax(최종 모델 계산식, µopt 0.409: 연구원 자료 비고란 값)", "µmax = µopt · γ_T(θ) · γ_pH · γ_aw, µopt = 0.409",
     f"mu _{{{MAX}}} = mu _{{{OPT}}} cdot gamma _{{T}} ( theta ) cdot gamma _{{pH}} cdot gamma _{{aw}} ,~~ mu _{{{OPT}}} = 0.409",
     HOLD, "계획서 부록 A-3, lst/wxfeat.mu_max(엑셀 D6·M6 의 √ 표기와 다름 - [확인 필요] 1)"),
    ("3. 나.", "3.(2)", "성장 확률(Tienungoon et al., 2000)",
     "logit P = b0 + b1·ln(θ − Tmin) + b2·ln²(θ − Tmin) + b3·ln{1 − exp(0.536(θ − 48))} + b4·ln(aw − awmin) + b5·v + b6·v², 젖산 항 0",
     f"{LOGIT} ~P = b _{{0}} + b _{{1}} ln ( theta - T _{{{MIN}}} ) + b _{{2}} ln ^{{2}} ( theta - T _{{{MIN}}} ) + b _{{3}} ln LEFT {{ 1 - e ^{{0.536 ( theta - 48 )}} RIGHT }} + b _{{4}} ln ( a _{{w}} - a _{{w,{MIN}}} ) + b _{{5}} v + b _{{6}} v ^{{2}}",
     OK, "엑셀 D15(젖산 항 b7 은 0), lst/wxfeat.tien_P"),
    ("3. 나.", "3.(2)", "v·확률 변환", "v = ln{1 − 10의 (pHmin − pH)제곱}, P = 1 ÷ {1 + exp(−logit P)}, 로그 안이 0 이하면 P = 0",
     f"v = ln ( 1 - 10 ^{{pH _{{{MIN}}} - pH}} ) ,~~ P = {{1}} over {{1 + e ^{{- {LOGIT} ~P}}}}", OK, "엑셀 D15·M15, lst/wxfeat.tien_P"),
    ("3. 나.", "3.(2)", "Listeria spp. 검출확률(자연환경 토양 303개 위치, Ivanek et al., 2009)", "logit P = -1.79 + 0.13 × (날 t 의 2일 전 강수량 rain_t−2), P = 1 ÷ {1 + exp(−logit P)}",
     f"{LOGIT} ~P = - 1.79 + 0.13 TIMES {rm('rain')} _{{t-2}} ,~~ P = {{1}} over {{1 + e ^{{- {LOGIT} ~P}}}}", OK, "엑셀 C41·D41·E41·F41, lst/wxfeat.ivanek_P"),
    ("3. 가.·나.", "3.(1)·(2)", "window 요약",
     "mean = window 60일 중 값 있는 날의 평균(분모 N_W = 값 있는 날 수), mean10 = 최근 10일(E−9 ~ E) 중 값 있는 날의 평균(분모 N_10), sum = 값 있는 날의 합, npos = 값 있는 날 중 γ_T > 0 인 날 수, max = 최댓값 - Σ 는 값 있는 날만 합산함",
     f"{rm('mean')} = {{1}} over {{N _{{W}}}} sum _{{t=S}} ^{{E}} x _{{t}} ,~~ {rm('mean10')} = {{1}} over {{N _{{10}}}} sum _{{t=E-9}} ^{{E}} x _{{t}} ,~~ {rm('npos')} = sum _{{t=S}} ^{{E}} I ( gamma _{{T}} ( theta _{{t}} ) > 0 )",
     OK, "계획서 부록 A-3(결측인 날은 제외하고 셈)"),
    ("3. 다.", "3.(3)", "생장 범위 날 비율(예: rg_tmax_opt_mean)", "rg_tmax_opt_mean = window 중 값 있는 날(N_W) 가운데 30 ≤ θ_max,t(날 t 의 최고기온) ≤ 37 인 날의 비율",
     f"{rm('rg')} _{{{rm('tmax')},{OPT}}} = {{1}} over {{N _{{W}}}} sum _{{t=S}} ^{{E}} I ( 30 <= theta _{{{MAX},t}} <= 37 )", OK, "생장범위_정의.csv, lst/wxfeat.rg_weather_daily"),
    ("3. 다.", "3.(3)", "생장 범위 거리(예: rg_tavg_opt_dist)",
     "dist_t = max(30 − θ_t, 0, θ_t − 37)(θ_t = 날 t 의 평균기온 - 30 미만이면 30 − θ_t, 37 초과면 θ_t − 37, 그 밖 0), 값 있는 날의 window 평균",
     f"{rm('dist')} _{{t}} = {MAX} ( 30 - theta _{{t}} ,~ 0 ,~ theta _{{t}} - 37 )", OK, "생장범위_정의.csv"),
    ("3. 라.", "3.(4)·(5)", "단기 기상 기준점", "R = min(d, E + 1) - 단기 기상·습도·이슬점은 R − 1 끝",
     f"R = {MIN} ( d ,~ E + 1 )", OK, "계획서 §5, lst/wxfeat.short_bounds"),
    ("3. 라.", "3.(4)·(5)", "표준강수지수", "직전 n개월(n = 3·6) 누적 강수 X 를 달력일 ±15일 범위의 감마 분포(감마 분포 모수 근사식)로 H(x) = q + (1 − q)·G(x; α, β), SPI = Φ⁻¹(H)",
     "H(x) = q + (1 - q) G (x ; alpha , beta ) ,~~ SPI = PHI ^{-1} ( H(x) )", OK, "lst/spi.py 머리 설명"),
    ("3. 라.", "3.(4)·(5)", "감마 분포 모수 근사식", "A = ln(mean(x)) − mean(ln x), α = (1 + √(1 + 4A/3)) ÷ (4A), β = mean(x) ÷ α(x = 양수 누적 강수)",
     "A = ln ( bar {x} ) - bar { ln x } ,~~ alpha = {1 + sqrt {1 + 4A/3}} over {4A} ,~~ beta = { bar {x}} over {alpha}", OK,
     "lst/spi.py 머리 설명(근사식 이름은 코드·계획서 표기 그대로 확인 가능)"),
    ("3. 마.", "(없음)", "이동평균 차감", "a_t = x_t − (t−7 ~ t−1 중 값 있는 날의 x 평균), 분모 N_7 = 앞 7일 중 값 있는 날 수(Σ 도 값 있는 날만)",
     "a _{t} = x _{t} - {1} over {N _{7}} sum _{i=1} ^{7} x _{t-i}", OK, "lst/windows.py(값 있는 날만 평균)"),
    ("3. 사.", "3.(8)", "이력 기준일", "C = T 직전 06-30(T 가 07-01 ~ 12-31 이면 그해, 01-01 ~ 06-30 이면 전해), 집계 = d ≤ C",
     "", "수식 개체로 쓰지 않음 - 본문 글로 씀(렌더하면 'T직전06−30' 으로 붙고 하이픈이 빼기 기호로 바뀜)", "계획서 §5-1, lst/history.c_from_T"),
    ("3. 사.", "3.(8)", "스무딩 검출률", "rate = (s + k·p0) ÷ (n + k), k = 100",
     rm(q("rate")) + " = {s + k TIMES p _{0}} over {n + k} ,~~ k = 100", OK, "계획서 부록 A-3 HIS1"),
    ("3. 사.", "3.(8)", "로그 검사 수",
     "logn = ln(1 + n × L ÷ L_obs), L = 기간 일수(5년 1,826·1년 365), L_obs = C − 2015-04-07 + 1 - 기간 시작(C − L + 1)이 2015-04-07(제외 규칙 적용 전 원 시료 파일의 첫 시료 기준일, 계산 상수)보다 앞일 때만, 아니면 L ÷ L_obs = 1(그냥 ln(1 + n))",
     rm(q("logn")) + " = ln ( 1 + n TIMES {L} over {L _{obs}} )", OK, "계획서 부록 A-3 HIS2, lst/history.py 머리 (b)"),
    ("3. 사.", "3.(8)", "WOE", "WOE = ln((s + 0.5) ÷ (s_all + 0.5)) − ln((n − s + 0.5) ÷ (n_all − s_all + 0.5))",
     rm(q("WOE")) + " = ln {s + 0.5} over {s _{all} + 0.5} - ln {n - s + 0.5} over {n _{all} - s _{all} + 0.5}", OK, "계획서 부록 A-3 HIS3"),
    ("3. 사.", "3.(8)", "1년 검출률 불확실성", "unc = √(m(1 − m) ÷ (n + k + 1)), m = 1년 원 검출률(n = 0 이면 p0)",
     rm(q("unc")) + " = sqrt { {m(1-m)} over {n + k + 1} }", OK, "계획서 부록 A-3 HIS4"),
    ("3. 아.", "(없음)", "친환경 인증 면적 비율",
     "eco = (유기 인증면적 + 무농약 인증면적) ÷ 경지면적 - 계산 단위(시군구·광역시 전체·일반시 전체)별, [y* − 4, y*] 값 있는 해 평균",
     rm(q("eco")) + " = {A _{유기} + A _{무농약}} over {A _{경지}}", OK, "계획서 §5 X1, lst/static_feats.eco_indicator, 원자료 '비율_계산단위'"),
    ("3. 아.", "(없음)", "축사 밀도", "L1 = 전체 농장 수 ÷ 면적(km²) × 10", "L1 = {N _{농장}} over {A ( " + rm("km") + " ^{2} )} TIMES 10", OK, "계획서 부록 A-4"),
]
HDR = ["번호", "위치(리스테리아 번호)", "[A] 위치", "식 이름", "식(일반 글자)", "한글 수식 스크립트(초안 - [A] 문법)", "상태",
       "근거(조립 보조 - 보고서에 옮기지 않음)"]
with open("../tables/T3-25_수식목록_한글수식스크립트.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(HDR)
    for i, r in enumerate(E, 1):
        assert len(r) == 7
        w.writerow([f"E{i:02d}"] + list(r))
print("저장 T3-25", len(E))
import re as _re
_ok = [r for r in E if _re.search(r"\w\[", r[3]) or "e^(" in r[3]
       or (r[2].startswith("생장 범위") and (_re.search(r"(^|[^\w])T _\{", r[4]) or _re.search(r"(^|[^\w])d _\{", r[4])))]
assert not _ok, [r[2] for r in _ok]

# 제3절 1.(3)·3. 표 - 토양(T3-08), 생장식 원문·계수(T3-13, 근거용), 생장식 지수 16개(T3-14), 생장 범위 19개(T3-15),
# 단기 기상·습도·이슬점 8개(T3-16), 표준강수지수(T3-03), 이동평균 차감(T3-17), 계절(T3-18), 검출 이력(T3-19·T3-20),
# 외부 지표(T3-22). 식·계수·임계치는 엑셀·정의 CSV·코드 문구 그대로(고치지 않음), 건수는 점검 파일 값 그대로.
# 11-19 검수 반영: 칸별 출처(식 = 연구원 자체개발, 모수 = Silva), Listeria spp. 검출확률 이름, 입력 원천 행마다,
# 거리 변수 요약, 계산 단위(친환경·지하수), 용어(칼럼·칸·묶음·판 → 컬럼·개·구분·설정).
# 11-19 2차 검수 반영: 머리글의 다른 문서 표기·칸 안 출처 괄호 지움(이름·넣은 이유·뜻), 단위 문구 '설명 없음 - 확인 필요' 하나로,
# γ_T·µmax 행은 '최종 모델 계산식'(연구원 자체개발 식 표기는 엑셀 D6 √ 확인 전 보류) + '상태' 컬럼, 모든 행이 같은 칸은 주로 제외하고
# 이어지는 같은 값은 첫 행만 적음(조립 때 세로 병합), '자료 시작' = 원 시료 파일 첫 기준일(계산 상수), 친환경 0 채움·지하수 값 있는 해·
# 축사 KOR 결측, 해외 SPI3 결측 330개.
# 11-19 3차 검수 반영: T3-19 변수명 = 최종 모델 컬럼 이름(rate·unc 에 _k100, columns_refit.json 과 assert), γ_T·µmax 행 '상태' =
# 식은 학습에 쓴 코드 식으로 확정·출처 표기만 연구원 확인 전(나머지 행 '확정'), 성장 확률식 logit P 로 통일, 대괄호 색인·캐럿 표기 →
# 한글 풀이·exp(), ℃·음수 '-'·'pH', soil_ph 해외 값 이름(ph_mean) → '나라별 토양 pH 값', rg_soilph_opt_dist 거리 단위 = soil_ph 와 같음,
# T3-03 'A ≤ 0' 풀이·'90% 분위수', T3-17 대괄호 색인, T3-22 국내 결측 이유(_src/x_missing_reason.json - chk_x_missing.py).
from pathlib import Path
import sys, csv, json
from collections import Counter, defaultdict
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


def term(t):
    """정의 CSV 등 내부 문서 문구의 용어만 보고서 용어로(뜻은 바꾸지 않음)."""
    return (t.replace("입력 칼럼", "입력 컬럼").replace("칼럼", "컬럼").replace("남은 한 칸만으로", "남은 하나만으로")
            .replace("결측(null)", "결측"))


st2 = json.load(open(SRC + "srv/results/s0/0-6_static_v2/점검.json", encoding="utf-8"))
soilchk = {r["지표"] + "|" + r["항목"] + "|" + r["대상"]: r["값"]
           for r in csv.DictReader(open(SRC + "srv/데이터/중간/시군구_토양_점검.csv", encoding="utf-8-sig"))}
dbc = json.load(open(SRC + "db_comments.json", encoding="utf-8"))


def comment(table, col):
    for c in dbc.get(table, {}).get("columns", []):
        if c["name"] == col:
            return c["comment"]
    return None


# ---------------- T3-08 토양
so = st2["SO1"]
rows = []
for col, raw, nm in (("soil_ph", "acid", "산도"), ("soil_om", "om", "유기물"), ("soil_vldpha", "vldpha", "유효인산")):
    m = so[col]["missing"]; rg = so[col]["range"]
    key = f"{col} ({raw} {nm})"
    rows.append({
        "변수명": col, "이름": comment("api_data_info.soil_ph_info", raw), "단위": "설명 없음 - 확인 필요",
        "국내 원천": f"api_data_info.soil_ph_info.{raw} - 원자료 {int(soilchk['토양 기록 수||전체']):,}건, 토양검정일(exam_day) {soilchk['exam_day 범위||전체']}",
        "시군구 배정": "기록마다 법정동코드(legal_dong_code)를 국내 시료와 같은 시군구 배정 규칙으로 현재 시군구(256곳)에 매김, 못 정한 기록 45건(법정동코드 2개) 제외",
        "값 계산": "시군구마다 날짜 t 의 값 = 토양검정일 ∈ [t−1095일, t−1일] 인 그 시군구 기록 값의 중앙값(당일 검정 제외, 기록 0건이면 결측) - 모델은 t = T(예측 기준일) 값을 씀",
        "해외": "api_data_info.global_soil_ph.ph_mean 나라 값" if col == "soil_ph" else "결측(해외 자료 없음)",
        "시료 결측(676,150건 중, 시료마다 정한 예측 간격 h 의 T 기준)": f"{m['nan']:,}(국내 {m['nan_domestic']:,}·해외 {m['nan_overseas']:,}), 검출 시료 중 {m['nan_pos']:,}",
        "시료 값 범위 최소/중앙/최대": f"{rg['min']:g} / {rg['p50']:g} / {rg['max']:g}",
        "시군구×날짜 결측 비율(%, 2018-01-01 이후)": soilchk.get(f"결측 칸 비율(%)|{key}|2018-01-01 이후", ""),
    })
w("T3-08_토양_변수_구성.csv", rows)

# ---------------- T3-13 생장식 엑셀 원문·계수 대조(근거용 - 보고서 표로 쓰지 않음)
gx = json.load(open(SRC + "growth_xlsx_check.json", encoding="utf-8"))
import openpyxl
wb = openpyxl.load_workbook(str(ROOT / '데이터/외부_수집/식품특성/예측인자 공식 및 임계치.xlsx'), read_only=True)
ws = wb["(완료) 리스테리아 모노사이토제네스"]
cell = lambda a: str(ws[a].value or "")
import unicodedata as _u


def readable(t):
    """읽기용: 수학 기울임 글자(U+1D400~1D7FF)만 보통 글자로, 보이지 않는 곱셈·함수 기호(U+2062·U+2061) 제거.
    위첨자(²)·아래첨자(₀)·℃ 등 다른 글자는 그대로 둠 - 글자 뜻은 바꾸지 않음. 줄바꿈은 공백 하나로."""
    t = "".join(_u.normalize("NFKC", ch) if 0x1D400 <= ord(ch) <= 0x1D7FF else ch for ch in t)
    t = t.replace(chr(0x2062), "").replace(chr(0x2061), "")
    return " ".join(t.split())


def raw1(t):
    """원문: 줄바꿈만 공백으로(그 밖 글자는 그대로, 자르지 않음)."""
    return t.replace("\r\n", " ").replace("\n", " ")


H_RAW = "엑셀 원문(셀 전체, 줄바꿈만 공백으로 바꿈)"
H_READ = "엑셀 원문 읽기용(수학 글꼴·보이지 않는 기호만 정리, 셀 전체)"
H_SRC = "출처(같은 행 엑셀 reference 셀 또는 비고란)"
rows = []
FORM = [
    ("µmax 식 - 엑셀 식 셀 첫 줄 '자체개발'(온도·pH·aw 모수 = Silva et al., 2020 의 F6·F26·F19, µopt 0.409 = 비고 M6)", "D6",
     "같은 행 reference I6 = " + raw1(cell("I6")) + " - F6·F26·F19 모수의 출처(식 셀 D6 은 '자체개발')"),
    ("µmax 숫자 대입 예시 - 엑셀 비고란 M6(= M19·M26)", "M6", "비고란 - 문헌 표기 없음"),
    ("성장 확률 P(엑셀 C15 'P(생장확률)', Tienungoon et al., 2000)", "D15", "같은 행 reference I15 = " + raw1(cell("I15"))),
    ("Listeria spp. 검출확률(엑셀 C41 'Listeria spp. 검출확률', E41 '자연환경 토양 (303개 위치)', H41 'Listeria spp. (자연 오염, L. monocytogenes 6% 포함)')",
     "D41", "같은 행 reference I41 = " + raw1(cell("I41"))),
]
for nm, c, src in FORM:
    rows.append({"구분": "식(엑셀 원문 그대로)", "식 이름": nm, "엑셀 셀": c, H_RAW: raw1(cell(c)), H_READ: readable(cell(c)),
                 "계수 이름": "", "엑셀 값": "", "모델 계산에 쓴 값(최종 코드 상수)": "", "같음": "", H_SRC: src})
CELLREF = {"F6": "I6", "F26": "I26", "F19": "I19", "F15": "I15", "F21": "I21", "F28": "I28", "D15": "I15", "M15": "I15", "F41": "I41"}
for r in gx["rows"]:
    c = r["cell_new"]
    if c == "M6":
        src = "비고 M6 의 숫자 대입 예시 값 - 문헌 표기 없음(같은 행 reference I6 = Silva et al., 2020 은 F6 모수의 출처)"
    elif c == "D6":
        src = "식 셀 D6('자체개발') 안의 값 - 같은 행 reference I6 = Silva et al., 2020 은 F6 모수의 출처"
    else:
        src = raw1(cell(CELLREF[c])) if CELLREF.get(c) else ""
    rows.append({"구분": "계수", "식 이름": "", "엑셀 셀": c, H_RAW: raw1(cell(c)), H_READ: readable(cell(c)),
                 "계수 이름": (r["strain"] + " " if r["strain"] else "") + r["name"], "엑셀 값": r["new_xlsx"],
                 "모델 계산에 쓴 값(최종 코드 상수)": r["code"], "같음": "예" if r["same_new_code"] else "아니오", H_SRC: src})
# 연구원 문구(엑셀 원문 그대로) - 적용범위·주의·결론(검수 11-19: [확인 필요]·각주 근거)
NOTE = [("K15", "Tienungoon et al., 2000 - 모델 형성 range"), ("M15", "Tienungoon et al., 2000 - 비고(적용범위)"),
        ("L15", "Tienungoon et al., 2000 - 모델 연계 가능성 및 의의(③ 추후 보완 필요 사항 포함)"),
        ("K6", "Silva et al., 2020 - 모델 형성 range"), ("L6", "Silva et al., 2020 - 모델 연계 가능성 및 의의(③ 포함)"),
        ("K41", "Ivanek et al., 2009 - 모델 형성 range"), ("L41", "Ivanek et al., 2009 - 모델 연계 가능성 및 의의(③ 포함)"),
        ("C47", "결론(B47 '🔴결론')")]
for c, nm in NOTE:
    rows.append({"구분": "연구원 문구(엑셀 원문 그대로)", "식 이름": nm, "엑셀 셀": c, H_RAW: raw1(cell(c)), H_READ: readable(cell(c)),
                 "계수 이름": "", "엑셀 값": "", "모델 계산에 쓴 값(최종 코드 상수)": "", "같음": "", H_SRC: ""})
w("T3-13_생장식_엑셀원문과_계수대조.csv", rows)
assert all(r["same_new_code"] for r in gx["rows"])
assert all(len(r[H_RAW]) >= len(" ".join(cell(r["엑셀 셀"]).split())) - 5 for r in rows), "원문이 잘림"

# ---------------- T3-14 생장식 지수 16개(같은 값이 이어지는 칸은 첫 행만 적음 - 조립 때 세로 병합, window·입력 원천 상세는 MAP 주)
SUM4 = {"mean": "window 60일 평균", "mean10": "최근 10일(E−9 ~ E) 평균", "sum": "window 합", "npos": "값 있는 날 중 γ_T(θ) > 0 인 날 수",
        "max": "window 최댓값"}
HOLD = "식 확정(학습에 쓴 코드 식) - 출처 표기·주 문구만 연구원 확인 전"   # 11-19 3차: 식은 연구원 답과 상관없이 학습에 쓴 식
OKS = "확정"
F_GT = ("γ_T(θ) = (θ−Tmax)(θ−Tmin)² ÷ {(Topt−Tmin)[(Topt−Tmin)(θ−Topt) − (Topt−Tmax)(Topt+Tmin−2θ)]}, "
        "Tmin < θ < Tmax 밖 0 (Tmin -1.273·Topt 37.26·Tmax 45.12)")
F_MU = ("µmax = µopt·γ_T(θ)·γ_pH(pH)·γ_aw(aw), µopt 0.409 - γ_pH = (pH−pHmax)(pH−pHmin) ÷ [(pHopt−pHmin)(pH−pHopt) − (pHopt−pHmax)(pHmin−pH)] "
        "(4.303·7.085·9.483), γ_aw = γ_T 와 같은 형태(awmin 0.894·awopt 0.995·awmax 1.00), 범위 밖 0")
F_TI = ("logit P = b0 + b1·ln(θ−Tmin) + b2·ln²(θ−Tmin) + b3·ln{1 − exp(0.536(θ−48))} + b4·ln(aw−awmin) + b5·v + b6·v², "
        "v = ln{1 − 10의 (pHmin−pH)제곱}, P = 1 ÷ {1 + exp(−logit P)}, 젖산 항 0, 로그 안이 0 이하면 P = 0 (Scott A 계수)")
MISS_TAP = "그날 θ·aw·pH 중 하나라도 결측 → 그날 결측(식품 특성 표 결측 품목은 모든 날 결측)"
GROUPS = [
    ("gr1", ("mean", "mean10", "sum", "npos"), "gr1 온도 생장 적합도 γ_T(최종 모델 계산식, 모수: Silva et al., 2020)", F_GT, "θ",
     "그날 θ 결측 → 그날 결측, 요약은 결측 날 제외하고(값 있는 날 0 이면 결측)", "일평균기온", HOLD),
    ("gr2_mu", ("mean", "mean10", "max"), "gr2 최대 성장 속도 µmax(최종 모델 계산식, 모수: Silva et al., 2020, µopt 0.409: 연구원 자료 비고란 값)",
     F_MU, "θ·aw·pH", MISS_TAP, "일평균기온 + 식품 aw·pH", HOLD),
    ("gr2_pscotta", ("mean", "mean10", "max"), "gr2 성장 확률 P - Scott A 균주(Tienungoon et al., 2000)", F_TI, "θ·aw·pH",
     MISS_TAP, "일평균기온 + 식품 aw·pH", OKS),
    ("gr2_pl5", ("mean", "mean10", "max"), "gr2 성장 확률 P - L5 균주(Tienungoon et al., 2000)", "같은 식, L5 계수", "θ·aw·pH",
     MISS_TAP, "일평균기온 + 식품 aw·pH", OKS),
    ("gr3", ("mean", "mean10", "max"), "gr3 Listeria spp. 검출확률(자연환경 토양 303개 위치, Ivanek et al., 2009)",
     "logit P = -1.79 + 0.13 × (날 t 의 2일 전 강수량, mm), P = 1 ÷ {1 + exp(−logit P)}", "날 t 의 2일 전 강수량",
     "그날의 2일 전 강수량이 결측 → 그날 결측", "일강수량", OKS),
]
rows = []
prev = {}
for key, stats, nm, f, inp, miss_rule, src, state in GROUPS:
    for st in stats:
        full = {"구분": nm, "날마다 계산하는 값": f, "입력": inp, "결측 규칙": miss_rule, "입력 원천": src}
        row = {"변수명": f"{key}_{st}"}
        for k, v in full.items():          # 바로 위 행과 같은 값이면 비움(조립 때 세로 병합)
            row[k] = "" if prev.get(k) == v else v
        row["window 요약"] = SUM4[st]
        row["상태"] = state
        prev = full
        rows.append(row)
w("T3-14_생장식지수_16개_구성.csv", rows, ["변수명", "구분", "날마다 계산하는 값", "입력", "window 요약", "결측 규칙", "입력 원천", "상태"])
assert len(rows) == 16 and sum(1 for r in rows if r["상태"] == HOLD) == 7 and sum(1 for r in rows if r["상태"] == OKS) == 9
# 상태 칸은 세로 병합하지 않음(모든 행에 값) - MAP §0 병합 규칙의 예외

# ---------------- T3-15 생장 범위 19개
import re as _re


def disp(t):
    """보고서 표기만 맞춤(뜻은 그대로): °C → ℃, 음수 기호 '−숫자'(앞이 연산 자리가 아닌 것) → '-숫자', 식품 pH 의 'ph' → 'pH'."""
    t = t.replace("°C", "℃")
    t = _re.sub(r"(^|[\s(<≤~,])−(\d)", r"\1-\2", t)
    t = _re.sub(r"(?<![A-Za-z_])ph(?![A-Za-z_])", "pH", t)
    return t.replace("식품 pH(pH)", "식품 pH")


defs = {r["칸 이름"]: r for r in csv.DictReader(open(SRC + "srv/데이터/데이터셋/생장범위/생장범위_정의.csv", encoding="utf-8-sig"))}
DIST = {"rg_tavg_opt_dist", "rg_soilt_opt_dist"}
rows = []
for base in ("rg_tmax_opt", "rg_tavg_opt_dist", "rg_t_out_lim", "rg_soilt_opt", "rg_soilt_lim", "rg_soilt_opt_dist"):
    d = defs[base]
    for s, sn in (("mean", "window 60일"), ("mean10", "최근 10일(E−9 ~ E)")):
        if base in DIST:
            summ = f"날마다 거리(℃)를 계산한 뒤 {sn} 평균 거리(℃), 결측 날 제외"
        else:
            summ = f"날마다 0/1 을 계산한 뒤 {sn} 평균(결측 날 제외) = 그 조건에 든 날의 비율"
        rows.append({"변수명": f"{base}_{s}", "구분": "기상(12개)", "뜻": disp(term(d["뜻"])), "입력 컬럼": disp(d["입력 칼럼"]),
                     "범위 값": disp(d["범위 값"]), "계산": disp(d["계산"]), "요약": summ,
                     "근거(보고서에 옮기지 않음)": d["근거(그림)"], "결측": term(d["결측 규칙"])})
for base in ("rg_soilph_opt", "rg_soilph_lim", "rg_soilph_opt_dist"):
    d = defs[base]
    rows.append({"변수명": base, "구분": "토양 pH(3개)", "뜻": disp(term(d["뜻"])).replace("사이의 거리(pH)", "사이의 거리(soil_ph 와 같은 단위)"),
                 "입력 컬럼": "soil_ph(국내 = 그 시군구 토양검정일 [T−1095, T−1] 기록의 산도 중앙값, 해외 = 나라별 토양 pH 값)",
                 "범위 값": disp(d["범위 값"]), "계산": disp(d["계산"]), "요약": "하루 값(T 기준)", "근거(보고서에 옮기지 않음)": d["근거(그림)"],
                 "결측": term(d["결측 규칙"])})
FOOD_IN = {"rg_aw_lim": "food_aw(품목 3단계 수분활성도 대표값 - 식품 특성 표)", "rg_aw_opt_dist": "food_aw(품목 3단계 수분활성도 대표값 - 식품 특성 표)",
           "rg_ph_lim": "food_ph(품목 3단계 식품 pH 대표값 - 식품 특성 표)", "rg_ph_opt_dist": "food_ph(품목 3단계 식품 pH 대표값 - 식품 특성 표)"}
for base in ("rg_aw_lim", "rg_aw_opt_dist", "rg_ph_lim", "rg_ph_opt_dist"):
    d = defs[base]
    rows.append({"변수명": base, "구분": "식품(4개)", "뜻": disp(term(d["뜻"])),
                 "입력 컬럼": FOOD_IN[base], "범위 값": disp(d["범위 값"]), "계산": disp(d["계산"]),
                 "요약": "품목 3단계 고정값", "근거(보고서에 옮기지 않음)": d["근거(그림)"], "결측": term(d["결측 규칙"])})
w("T3-15_생장범위_19개_정의.csv", rows)
assert all("(null)" not in r["결측"] for r in rows)
assert not [r["변수명"] for r in rows if any(("°C" in str(v) or "ph_mean" in str(v) or _re.search(r"(^|[\s(<≤~,])−\d", str(v))
                                         or _re.search(r"(?<![A-Za-z_])ph(?![A-Za-z_])", str(v))) for k, v in r.items() if not k.startswith("근거"))]
assert all(defs[b]["값의 원래 출처"] == "그림에 출처 없음" for b in defs if b.startswith("rg_")), "원 문헌 표기 바뀜 - MAP T3-15 주 확인"
print("rg_na_lim(염도 한계 ≤16%)은 만들지 않음:", defs["rg_na_lim (만들지 않음)"]["선택 사항·참고"][:80])

# ---------------- T3-16 단기 기상·습도·이슬점 8개(근거 문헌 = 계획서 부록 A-10 대상 목록의 변수별 문헌)
rows = [  # 기준점 R·결측 규칙은 모든 행이 같아 MAP 주로 뺌. 계산 = 코드 꼴(대괄호 색인) 대신 한글 풀이
    {"변수명": "t3", "이름": "앞 3일 평균기온", "계산": "R−3 ~ R−1 의 평균기온 평균", "단위": "℃", "근거 문헌": "Murphy et al. (2023)"},
    {"변수명": "rain_lag2", "이름": "2일 전 강수량", "계산": "R−2 날의 강수량", "단위": "mm", "근거 문헌": "Ivanek et al. (2009)"},
    {"변수명": "wind_lag2", "이름": "2일 전 평균풍속", "계산": "R−2 날의 평균풍속", "단위": "m/s", "근거 문헌": "Pang (2017)"},
    {"변수명": "rain_mean25", "이름": "앞 25일 평균 강수량", "계산": "R−25 ~ R−1 의 강수량 평균", "단위": "mm", "근거 문헌": "Pang (2017)"},
    {"변수명": "solar_23", "이름": "2·3일 전 일사량 평균", "계산": "R−3·R−2 두 날 일사량의 평균", "단위": "MJ/m²", "근거 문헌": "Weller et al. (2020)"},
    {"변수명": "trange7", "이름": "앞 7일 일교차 평균", "계산": "R−7 ~ R−1 의 날마다 (최고기온 − 최저기온) 평균", "단위": "℃", "근거 문헌": "Chandler-Khayd et al. (2023)"},
    {"변수명": "rh1", "이름": "하루 전 상대습도",
     "계산": "R−1 날의 상대습도(국내 = 종관기상 평균 상대습도, 빈 날은 농업기상 습도 - 기상 변수와 같은 가까운 3곳 평균 / 해외 = 나라 일 평균 상대습도)",
     "단위": "%", "근거 문헌": "Murphy et al. (2023)"},
    {"변수명": "td1", "이름": "하루 전 이슬점", "계산": "R−1 날의 이슬점(국내 = 종관기상 평균 이슬점온도 가까운 3곳 평균, 해외 = DB 에 없어 결측)",
     "단위": "℃", "근거 문헌": "Murphy et al. (2023)"},
]
assert not any("[" in r["계산"] or "°C" in r["단위"] for r in rows)
w("T3-16_단기기상_습도이슬점_8개.csv", rows)

# ---------------- T3-03 표준강수지수
spi = json.load(open(SRC + "srv/results/s0/0-4_spi/점검.json", encoding="utf-8"))
k = spi["기상청 SPI"]; dch = spi["대조"]
GAMMA = ("직전 3·6개월(달력, 그날 포함) 누적 강수 → 그 달력일 앞뒤 15일(±15일) 날들의 누적 강수를 모아 감마 분포 적합"
         "(감마 분포 모수 근사식, 강수 0 인 날의 비율은 따로) → 표준정규 값. 감마 적합 기간 2015-01-01 ~ 2026-06-30 고정")
rows = [
    {"변수명": "spi3·spi6", "구간": "국내 관측 구간(S ~ T−1)",
     "원천": "기상청 표준강수지수(SPI) 일자료(66지점 = ASOS 지점, 2014-01-01 ~ 2026-10-06)",
     "계산": "시군구 대표 좌표에서 가까운 3지점 평균(기상 변수와 같은 가까운 3곳 규칙, 기상청 값은 원값 그대로)",
     "점검 수치": f"고른 지점까지 평균 거리 중앙값 {k['spi3']['고른 지점까지 평균 거리 중앙값(km)']}km·90% 분위수 {k['spi3']['고른 지점까지 평균 거리 90%(km)']}km·최대 {k['spi3']['고른 지점까지 평균 거리 최대(km)']}km"},
    {"변수명": "spi3·spi6", "구간": "국내 예보 구간(T ~ E)",
     "원천": f"ASOS 일강수(api_data_info.kma_asos_daily_info.sum_rn, 빈 값 = 무강수 0mm, 관측소 {spi['국내 우리 식']['ASOS']['관측소 수']}곳) 가까운 3곳 평균",
     "계산": GAMMA + ", 시군구마다 적합, T 에서 관측 구간에 이어 붙임",
     "점검 수치": f"같은 지점에서 직접 계산한 값 ↔ 기상청 값 상관 spi3 r = {dch['지점 spi3']['전체']['r']:.3f}(MAE {dch['지점 spi3']['전체']['mae']:.3f}), spi6 r = {dch['지점 spi6']['전체']['r']:.3f}(MAE {dch['지점 spi6']['전체']['mae']:.3f})"},
    {"변수명": "spi3·spi6", "구간": "해외(관측·예보 구간 모두)",
     "원천": "api_data_info.global_weather_info.precipitation_sum(나라 일강수)",
     "계산": GAMMA + ", 나라마다 적합",
     "점검 수치": (f"값 있는 첫 날 spi3 {spi['해외 우리 식']['spi3']['값 있는 첫 날']}·spi6 {spi['해외 우리 식']['spi6']['값 있는 첫 날']}. "
                 f"첫 값 날짜 뒤 결측 spi3 {spi['해외 우리 식']['spi3']['첫 값 날짜 이후 결측 칸']}개(나라 × 날짜 - 감마 분포를 맞출 수 없는 나라 × 달력일 "
                 f"{spi['해외 우리 식']['spi3']['감마 묶음 상태(단위 × 달력일)']['degenerate']}개: 양수 누적 강수 2개 미만이거나 감마 근사식의 A = ln(평균) − 평균(ln) 이 0 이하)·"
                 f"spi6 {spi['해외 우리 식']['spi6']['첫 값 날짜 이후 결측 칸']}개, DB {spi['해외 우리 식']['나라']}개 나라 기준")},
]
for r in rows:
    r["모델 입력"] = "시계열 입력 spi3·spi6(60일 일별 값) + 결측 표시 spi3__na·spi6__na"
w("T3-03_표준강수지수_원천과_계산.csv", rows)

# ---------------- T3-17 이동평균 차감
rows = [{"변수명(채널)": "{변수}_anom7 (기상 19변수마다 1채널, 19채널 - {변수} = 기상 변수 이름)",
         "식": "a_t = x_t − (t−7 ~ t−1 중 값 있는 날의 x 평균), 앞 7일이 다 결측이거나 x_t 가 결측이면 결측(t 는 제외하고 앞 7일)",
         "N 고른 방법": ("2차 모델에 앞서 1차 window·라이브러리 기본 설정으로 값을 고르는 단계(2차 준비)에서 1차 베이스라인(CatBoost)과 "
                         "1차 입력 LSTM(window 60일)에 이동평균 차감 변수만 추가한 설정으로 N = 5·7·15·30일 비교 → CatBoost·LSTM 모두 7일 1위"
                         "(검증 구간 가중 PR-AUC CatBoost 0.0273·LSTM 0.0279)"),
         "모델 입력": "시계열 입력 19개(window 60일 일별 차감값) + 결측 표시 9개(avg_temp·max_temp·min_temp·rain·avg_wind·max_wind·sunshine·solar_rad·soil_moist 의 _anom7__na)",
         "넣은 이유": "계절 차이를 제외하고 최근 변화를 보려고",
         "값 시작": "국내 값·차감은 2015-01-01 부터(그 전 결측, 차감 평균에서도 그 전 날은 결측)"}]
w("T3-17_이동평균차감_19채널.csv", rows)

# ---------------- T3-18 계절
sz = st2["WX7_season"]["rows"]
tot = sum(sz.values())
rows = [{"계절": s, "기간": p, "모델 입력 변수": f"season_{s}(0/1 원핫)", "시료 수(d 의 달 기준)": sz[s], "비율(%)": round(sz[s] / tot * 100, 2)}
        for s, p in (("봄", "3월 ~ 5월"), ("여름", "6월 ~ 8월"), ("가을", "9월 ~ 11월"), ("겨울", "12월 ~ 2월"))]
w("T3-18_계절_기간.csv", rows)
print("계절: 시료 기준일 d 의 달, 남반구 보정 없음(코드 static_feats.season)")

# ---------------- T3-19 검출 이력 집계 단위 / T3-20 지표 식(변수명 = 최종 모델 columns_refit.json 이름 그대로)
MODEL_COLS = {c.split(":", 1)[1] for c in json.load(open(SRC + "final_lstm/columns_refit.json", encoding="utf-8"))["columns"]}


def HV(lv):
    names = [f"hist_rate5y_{lv}_k100", f"hist_rate1y_{lv}_k100", f"hist_logn5y_{lv}", f"hist_logn1y_{lv}", f"hist_unc1y_{lv}_k100"]
    assert all(n in MODEL_COLS for n in names), [n for n in names if n not in MODEL_COLS]
    return "·".join(names)


rows = [
    {"구분": "품목 이력", "집계 단위(수준)": "품목 3단계 전국", "접미사": "p3", "국내": "적용", "해외": "적용(국내·해외 전체 시료로 집계)", "변수명": HV("p3")},
    {"구분": "지역 이력", "집계 단위(수준)": "시군구 전 품목(해외는 나라 전 품목)", "접미사": "sgg", "국내": "시군구", "해외": "나라('OV'+alpha-3)", "변수명": HV("sgg")},
    {"구분": "품목×지역 이력", "집계 단위(수준)": "품목 3단계 × 시군구(해외는 나라)", "접미사": "u", "국내": "시군구 × 3단계", "해외": "나라 × 3단계", "변수명": HV("u")},
    {"구분": "WOE 범주", "집계 단위(수준)": "시도(해외는 'OV' 범주 하나)", "접미사": "sido", "국내": "시도", "해외": "'OV' 범주 하나", "변수명": "woe_sido"},
    {"구분": "WOE 범주", "집계 단위(수준)": "시군구(해외는 나라)", "접미사": "sgg", "국내": "시군구", "해외": "나라", "변수명": "woe_sgg"},
    {"구분": "WOE 범주", "집계 단위(수준)": "품목 2단계 전국", "접미사": "p2", "국내": "적용", "해외": "적용", "변수명": "woe_p2"},
    {"구분": "WOE 범주", "집계 단위(수준)": "품목 3단계 전국", "접미사": "p3", "국내": "적용", "해외": "적용", "변수명": "woe_p3"},
]
assert all(n in MODEL_COLS for r in rows for n in r["변수명"].split("·")), "T3-19 변수명이 모델 컬럼에 없음"
w("T3-19_검출이력_집계단위.csv", rows)
rows = [
    {"지표": "스무딩 검출률", "변수명": "hist_rate5y_{p3,sgg,u}_k100 · hist_rate1y_{p3,sgg,u}_k100(6개)", "식": "(s + k·p0) ÷ (n + k), k = 100",
     "기호": "s = 기간 안 그 집계 단위 검출 수, n = 검사 수, p0 = 같은 기간 전체 검출률", "기간": "5년 = [C−1825, C](1,826일), 1년 = [C−364, C](365일)"},
    {"지표": "로그 검사 수", "변수명": "hist_logn5y_{p3,sgg,u} · hist_logn1y_{p3,sgg,u}(6개)",
     "식": "ln(1 + n) - 기간 시작이 2015-04-07(제외 규칙 적용 전 원 시료 파일의 첫 시료 기준일, 계산 상수)보다 앞이면 n × 기간 일수 ÷ 실제 일수로 환산한 뒤 ln(1 + 환산값)",
     "기호": "n = 기간 안 검사 수, 기간 일수 = 1,826(5년)·365(1년), 실제 일수 = C − 2015-04-07 + 1", "기간": "5년·1년"},
    {"지표": "WOE", "변수명": "woe_sido·woe_sgg·woe_p2·woe_p3(4개)", "식": "ln((s + 0.5) ÷ (s_all + 0.5)) − ln((n − s + 0.5) ÷ (n_all − s_all + 0.5))",
     "기호": "s_all·n_all = 같은 기간 전체 검출·검사 수", "기간": "5년"},
    {"지표": "1년 검출률 불확실성", "변수명": "hist_unc1y_{p3,sgg,u}_k100(3개)", "식": "√(m(1 − m) ÷ (n + k + 1)), k = 100",
     "기호": "m = 1년 원 검출률(n = 0 이면 p0)", "기간": "1년"},
]
# 기준일 C·결측 규칙은 모든 행이 같아 MAP 주로 뺌(C = T 직전 06-30, 기간 전체가 2015-04-07 전이거나 n_all = 0 이면 결측)
w("T3-20_검출이력_지표식.csv", rows)

# ---------------- T3-22 외부 지표(계산 단위 = 원자료 parquet 칼럼 '비율_계산단위'·'값_단위' 그대로 셈)
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[4]   # 묶음 뿌리(리스테리아 폴더)
XP = SRC + "srv/데이터/데이터셋/외부_지표/"
eco = pq.read_table(XP + "친환경_인증비율.parquet", columns=["sgg_code", "비율_계산단위"]).to_pylist()
eu = defaultdict(set)
for r in eco:
    eu[r["sgg_code"]].add(r["비율_계산단위"])
assert all(len(v) == 1 for v in eu.values()) and len(eu) == 256
ecnt = Counter(next(iter(v)) for v in eu.values())
gw = pq.read_table(XP + "지하수_정기수질검사.parquet", columns=["sgg_code", "값_단위"]).to_pylist()
gcnt = Counter(r["값_단위"] for r in gw)
g_old = gcnt["옛 단위(여러 시군구 공통)"] + gcnt["옛 단위 여러 개의 합"]
g_old_sgg = len({r["sgg_code"] for r in gw if r["값_단위"] and r["값_단위"].startswith("옛")})
assert (ecnt["시군구"], ecnt["광역시"], ecnt["시"]) == (147, 70, 39), ecnt
assert len(gw) == 3072 and g_old == 513, gcnt
x1 = st2["X1_eco_ratio"]; x2 = st2["X2_gw_pass_rate"]; l1 = st2["L1"]
n_ov_l1 = l1["overseas_units"]; n_ov_zero = l1["overseas_farm_total_0"]


def miss(m, ov_note=""):
    return f"{m['nan']:,}(국내 {m['nan_domestic']:,}·해외 {m['nan_overseas']:,}{ov_note}), 검출 시료 중 {m['nan_pos']:,}"


# 친환경 0 채움(원자료 '0채움_여부' - 인증 통계에 줄이 없는 시군구의 인증면적을 0 으로 셈), 계산 단위 전체 0 채움
ez = pq.read_table(XP + "친환경_인증비율.parquet", columns=["sgg_code", "자료연도", "0채움_여부", "계산단위_전체_0채움", "계산단위_이름", "친환경_비율"]).to_pylist()
ez0 = [r for r in ez if r["0채움_여부"]]
ez0y = Counter(r["자료연도"] for r in ez0)
ezall = [r for r in ez if r["계산단위_전체_0채움"]]
assert len(ez0) == 48 and dict(ez0y) == {2020: 14, 2023: 18, 2024: 16}, (len(ez0), ez0y)
assert [(r["sgg_code"], r["자료연도"], r["친환경_비율"]) for r in ezall] == [("41370", 2023, 0.0)], ezall
# 축사: 시료 해외 나라 중 목록에 없는 KOR(점검.json L1 key_match) 시료 수
smp_ov = pq.read_table("../../../src/results/s0/0-1/apply/samples.parquet", columns=["sgg", "src_route"]).to_pylist()
nan_units = {u["unit"] for u in st2["L1"]["nan_units"]}
n_kor = sum(1 for r in smp_ov if r["src_route"] == "overseas" and r["sgg"] == "OVKOR")
n_zero19 = sum(1 for r in smp_ov if r["src_route"] == "overseas" and r["sgg"] in nan_units)
assert st2["L1"]["key_match"]["시료_해외_나라_중_목록에_없는_나라(NaN)"] == ["OVKOR"]
assert n_kor + n_zero19 == st2["L1"]["missing_rows"]["nan_overseas"], (n_kor, n_zero19)


ECO_SRC = ("'친환경인증 시도별통계(농산물)'(국립농산물품질관리원; 시군구 × 연도, 유기·무농약 면적 ha, 2016~2025) ÷ "
           "KOSIS '농업면적조사'를 옮긴 파일(국가데이터처, 공공데이터포털 15086653)의 시군 논·밭 면적(ha, 광역시 자치구 없음)")
GW_SRC = ("국토교통부·한국수자원공사 '지하수조사연보'(국가지하수정보센터, 2014~2025년판 = 2013~2024년 자료)의 "
          "'지하수 수질검사 현황'(지하수 이용시설의 정기 수질검사, 시군구별 적합·검사 건수)")
ECO_UNIT = (f"256 시군구 중 {ecnt['시군구']}곳 = 그 시군구 값, {ecnt['광역시']}곳 = 광역시 전체 비율(경지면적 자료에 광역시 자치구가 없음, 원자료에 줄이 없는 인천 옹진군 포함), "
            f"{ecnt['시']}곳 = 일반시 전체 비율(구가 있는 일반시의 구) - 원자료 컬럼 '비율_계산단위' 기준")
GW_UNIT = (f"{len(gw):,}행(256 시군구 × 12개 자료연도) 중 {gcnt['시군구']:,}행 = 그 시군구 값, {g_old}행 = 옛 행정단위 값({g_old_sgg}개 시군구 - "
           f"'옛 단위(여러 시군구 공통)' {gcnt['옛 단위(여러 시군구 공통)']}행·'옛 단위 여러 개의 합' {gcnt['옛 단위 여러 개의 합']}행), "
           f"{gcnt[None]}행 = 연보에 줄 없음(빈 값) - 원자료 컬럼 '값_단위' 기준")
# 국내 결측 이유(chk_x_missing.py 로 다시 셈 → _src/x_missing_reason.json)
xr = json.load(open(SRC + "x_missing_reason.json", encoding="utf-8"))
assert xr["eco"]["국내 결측"] == x1["missing"]["nan_domestic"] == xr["eco"]["T ≤ 2018-01-01 국내 시료"]
assert xr["eco"]["이유"] == {"y* 없음": x1["missing"]["nan_domestic"]} and xr["eco"]["첫 사용가능일"] == "2018-01-01"
assert xr["eco"]["검출"] == x1["missing"]["nan_pos_domestic"] and xr["gw"]["검출"] == x2["missing"]["nan_pos_domestic"]
assert xr["gw"]["국내 결측"] == x2["missing"]["nan_domestic"] and xr["gw"]["시군구별"] == {"50110": 730, "50130": 171, "47940": 14}
assert all(not st.split(":", 1)[1].startswith("값") for u in xr["gw"]["단위별"].values() for st in u["해마다"])
ECO_MISS = (f". 국내 결측 = 예측 기준일(T) ≤ 2018-01-01 인 국내 시료 전부(첫 자료연도 2016 의 사용가능일이 2018-01-01 이라 y* 가 없음, "
            f"검출 {xr['eco']['검출']})")
GW_MISS = (f". 국내 결측 = 제주시(50110) {xr['gw']['시군구별']['50110']}건·서귀포시(50130) {xr['gw']['시군구별']['50130']}건(y* 2013~2015)·"
           f"울릉군(47940) {xr['gw']['시군구별']['47940']}건(y* 2016·2017·2019·2020) - [y*−4, y*] 의 모든 해가 연보에 줄이 없거나 검사 0 "
           f"이거나 2013년 앞(자료 없음), 검출 {xr['gw']['검출']}")
rows = [
    {"변수명": "eco_ratio", "이름": "친환경 인증 면적 비율", "단위": "비율(0~1)",
     "식": "(유기 인증면적 + 무농약 인증면적) ÷ 경지면적, 자료연도마다 계산 단위별 값",
     "원천": ECO_SRC, "계산 단위": (ECO_UNIT + f". 인증 통계에 줄이 없는 시군구는 인증면적 0 으로 셈(원자료 '0채움_여부' {len(ez0)}행 - "
                                    + "·".join(f"{y}년 {ez0y[y]}" for y in sorted(ez0y))
                                    + f", 경기도 오산시 {ezall[0]['자료연도']}년은 계산 단위 전체가 0 으로 채워져 비율 0)"),
     "쓰는 값(T 기준)": "y* = 사용가능일 ≤ T−1 인 가장 큰 자료연도(사용가능일 = 자료연도 + 2년 1월 1일), [y*−4, y*] 중 값 있는 해의 비율 평균(값 있는 해가 없으면 결측, 빈 자료연도를 0 으로 채우지 않음)",
     "해외": "결측", "시료 결측(676,150건 중)": miss(x1["missing"]) + ECO_MISS,
     "넣은 이유": "과거 식품안전정보원 과제의 식품안전지수 지표"},
    {"변수명": "gw_pass_rate", "이름": "지하수 정기수질검사 적합률", "단위": "비율(0~1)",
     "식": "적합 건수 ÷ 검사 건수(검사 0 이면 결측)",
     "원천": GW_SRC, "계산 단위": GW_UNIT,
     "쓰는 값(T 기준)": "y* = 사용가능일 ≤ T−1 인 가장 큰 자료연도(사용가능일 = 원자료 파일 값 그대로 - 보고서 판권면 발행월 말일과 PDF 생성일 중 늦은 날), [y*−4, y*] 중 값 있는 해의 적합률 평균(값 있는 해가 없으면 결측 - 검사 0 인 13행·연보에 줄 없는 36행은 값 없음)",
     "해외": "결측", "시료 결측(676,150건 중)": miss(x2["missing"]) + GW_MISS,
     "넣은 이유": "과거 식품안전정보원 과제의 식품안전지수 지표"},
    {"변수명": "L1", "이름": "축사 밀도(10km²당 전체 농장 수)", "단위": "농장 수/10km²",
     "식": "전체 농장 수 ÷ 면적(km²) × 10 - 날짜와 무관한 고정값(한 시점 목록)",
     "원천": f"국내: 축사 농장 수 목록 {l1['domestic_units']}개 시군구(데이터기준일 2021-08-03 ~ 2026-07-10 - 원 출처 설명 없음 - 확인 필요) ÷ 국토교통부 지적통계 2025 시군구 면적(화성시 2026-02 신설 3개 구는 화성시 발표를 인용한 언론 보도 면적 - 공식 통계 아님) / 해외: 나라별 전체 농장 수 목록 {n_ov_l1}개 나라 ÷ FAOSTAT Land area 2024",
     "계산 단위": f"국내 {l1['domestic_units']}개 시군구·해외 {n_ov_l1 - n_ov_zero}개 나라(목록 {n_ov_l1}개 나라 중 농장 수 0 인 {n_ov_zero}개 나라는 결측, 시료 해외 나라 중 목록에 없는 KOR({n_kor}건)도 결측)",
     "쓰는 값(T 기준)": "고정값(자료 없는 시군구·나라 = 결측, 0 아님)",
     "해외": "나라 값", "시료 결측(676,150건 중)": miss(l1["missing_rows"], f" - 농장 수 0 인 {n_ov_zero}개 나라 {n_zero19:,}건·KOR {n_kor}건"),
     "넣은 이유": "Weller et al. (2020)"},
]
w("T3-22_외부지표_친환경_지하수_축사.csv", rows)
assert l1["range_units"]["n"] == l1["domestic_units"] + n_ov_l1 - n_ov_zero
assert x2["table"]["검사_0_행"] == 13 and x2["table"]["검사_결측_행"] == 36
print("X1 y*:", x1["y_star_rows"], "X2 y*:", x2["y_star_rows"], "계산단위", dict(ecnt), dict(gcnt))

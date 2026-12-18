# 2차 준비 비교 - 단계별 점수 엑셀 '전체 판' s2 행의 val 값 그대로.
# T3-26 = 이력 스무딩 k·이동평균 차감 N(부록 후보), T3-26b = 문헌 변수 9개(하나씩·함께, 근거용 - 원내 보고서에 둘지 결정 전).
# 11-19 2차 검수 반영: 문헌 변수 행을 T3-26b 로 나눔, 숫자 = 소수 4자리 고정 글자, '1차 베이스라인 대비' = 4자리로 반올림한 값끼리의 차이
# (선정 규칙과 같게 반올림 뒤 비교 - 표시값끼리 맞음), 양수에 '+'.
# 11-19 3차 검수 반영: N 비교 행에 기준 설정(1차 베이스라인 + 이동평균 차감 / 1차 입력 LSTM(window 60일) + 이동평균 차감)을 적음.
from pathlib import Path
import sys, csv, openpyxl

ROOT = Path(__file__).resolve().parents[4]   # 묶음 뿌리(리스테리아 폴더)
sys.stdout.reconfigure(encoding="utf-8")
wb = openpyxl.load_workbook(str(ROOT / '데이터/results/exports/단계별_val_test_지표_20261112.xlsx'), read_only=True, data_only=True)
v = {r[1]: r[3] for r in wb["전체 판"].iter_rows(values_only=True) if r[0] and str(r[0]).startswith("s2")}
base = round(v["2-0-CAT"], 4)


def f4(x):
    return f"{round(x, 4):.4f}"


def dif(x):
    d = round(round(x, 4) - base, 4)
    return ("+" if d > 0 else "") + f"{d:.4f}"


def save(name, rows):
    with open("../tables/" + name, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print("저장", name, len(rows))


rows = []
for k in (10, 30, 50, 100, 200):
    x = v[f"2-1-k{k:03d}"]
    rows.append({"비교": "이력 스무딩 상수 k(1차 베이스라인 + 검출 이력)", "설정": f"k = {k}", "검증 구간 가중 PR-AUC": f4(x),
                 "1차 베이스라인 대비": dif(x), "고름": "예" if k == 100 else ""})
BASE_N = {"T": "1차 베이스라인(CatBoost) + 이동평균 차감", "L": "1차 입력 LSTM(window 60일) + 이동평균 차감"}
for alg, key in (("CatBoost(트리)", "T"), ("LSTM", "L")):
    for n in (5, 7, 15, 30):
        x = v[f"2-1b-{key}-N{n:02d}"]
        rows.append({"비교": f"이동평균 차감 길이 N({BASE_N[key]})", "설정": f"N = {n}일", "검증 구간 가중 PR-AUC": f4(x),
                     "1차 베이스라인 대비": dif(x) if key == "T" else "", "고름": "예" if n == 7 else ""})
save("T3-26_2차준비_k_N_비교.csv", rows)
NAMES = [("2-R2", "앞 3일 평균기온 t3"), ("2-R3", "2일 전 강수량 rain_lag2"), ("2-R4", "2일 전 평균풍속 wind_lag2"),
         ("2-R5", "앞 25일 평균 강수량 rain_mean25"), ("2-R6", "2·3일 전 일사량 평균 solar_23"), ("2-R7", "앞 7일 일교차 평균 trange7"),
         ("2-R8", "하루 전 상대습도 rh1"), ("2-R9", "하루 전 이슬점 td1"), ("2-R10", "축사 밀도 L1"), ("2-R1", "9개 함께")]
rows = []
for key, nm in NAMES:
    rows.append({"비교": "문헌 변수(1차 베이스라인 + 하나씩·함께)", "설정": nm, "검증 구간 가중 PR-AUC": f4(v[key]),
                 "1차 베이스라인 대비": dif(v[key]), "쓰임": "비교만(2차에 모두 넣음)"})
save("T3-26b_2차준비_문헌변수_비교(근거).csv", rows)
print("기준(1차 베이스라인, 2-0-CAT)", f"{base:.4f}")

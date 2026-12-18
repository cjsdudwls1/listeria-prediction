# 1차 window 비교 설계 표(T3-04a) - 계획서 §6 1차·§3·1-2, 1차 1위 설정 cv_scores.json·columns_refit.json, 단계별 점수 엑셀 값 그대로.
# 11-19 검수 반영: 기호 행(d·h·T·E·S·g), 검증·평가 용어, 평가 쌍 수 = 자료가 다 들어오지 않은 달(해외 2026-06) 2,079쌍 뺀 수(최종 모델 test_scores.json incomplete).
# 11-19 2차 검수 반영: 작업 말·억지 번역 고침('인내' → patience, '채점 T' → 검증·평가 예측 기준일(T), '덜 찬 달' → 자료가 다 들어오지 않은 달).
# 11-19 3차 검수 반영: 트리·LSTM 입력 행의 코드 이름(sido·sgg·p2·p3·src_route·lag001~lagW·g÷50) → 한글 이름.
from pathlib import Path
import sys, csv, json
ROOT = Path(__file__).resolve().parents[4]   # 묶음 뿌리(리스테리아 폴더)
sys.stdout.reconfigure(encoding="utf-8")
cv = json.load(open(str(ROOT / '데이터/results/s1/1-1/1-CAT-W060-sum/cv_scores.json'), encoding="utf-8"))
tc = json.load(open(str(ROOT / '데이터/results/s1/1-1/1-CAT-W060-sum/columns_refit.json'), encoding="utf-8"))["columns"]
lc = json.load(open(str(ROOT / '데이터/results/s1/1-2/1-LSTM-W030/columns_refit.json'), encoding="utf-8"))["columns"]
ts = json.load(open("../_src/final_lstm/test_scores.json", encoding="utf-8"))
recs = json.load(open("../_src/s1_70.json", encoding="utf-8"))
b = [r for r in recs if r["_id"] == "1-CAT-W060-sum"][0]
f = cv["folds"]
inc = ts["incomplete"]
assert inc["months"] == [["overseas", "2026-06"]] and inc["n_pos"] == 0
rows = [
    {"항목": "기호", "내용": "d = 시료 기준일, h = 예측 간격(1~60일), T = d − h(예측 기준일), E = min(d, T + 10)(window 끝 - T ~ E 는 예보 구간(발표 당일 포함 11일)으로 보고 학습·검증·평가에서는 관측값을 넣음), "
                         "S = E − W + 1(window 시작, W = window 길이), g = d − E(window 끝 다음 날부터 d 까지 날 수)"},
    {"항목": "비교 설정 수", "내용": "트리 3종(CatBoost·XGBoost·LightGBM) × window 10~100일(10일 간격) × 기상 입력 2가지(요약값·일별 원값) = 60, LSTM × window 10개 = 10, 합 70"},
    {"항목": "학습 설정", "내용": "트리 = 라이브러리 기본 설정 그대로(반복 수·학습률 포함, 검증으로 고르는 값 없음), LSTM = 기본 구조 LSTM(64) → 정적·임베딩 연결 → Dense 64 → 출력, Adam 학습률 0.001·배치 1024·최대 20 에폭·조기 종료 patience 3"},
    {"항목": "트리 입력", "내용": f"범주 5개(시도·시군구·품목 2단계·품목 3단계·국내/해외 구분) + 예측 간격 h·예측 시차 g + 기상 19변수의 window 값 - 요약값 설정은 변수마다 window 끝 E 부터 거꾸로 10일 구간 평균 W/10개와 window 평균·표준편차·최소·최대·기울기(window 60일 설정 {len(tc)}개 변수), 일별 원값 설정은 window 날마다 원값 1개(변수마다 W개)"},
    {"항목": "LSTM 입력", "내용": f"기상 19변수 일별 시퀀스 + 결측 표시 9채널, 정적 입력 3개(예측 시차 g ÷ 50·국내/해외 구분·해외 구조적 결측), 범주 4개(시도·시군구·품목 2단계·품목 3단계) 임베딩(window 30일 설정 {len(lc)}개 변수)"},
    {"항목": "검증", "내용": f"시간순 3 fold - fold 1·2·3 학습 d ≤ 2022·2023·2024-06-30, 검증 예측 기준일(T) 2022-07-01 ~ 2023-05-01·2023-07-01 ~ 2024-05-01·2024-07-01 ~ 2025-05-01, (시료, h) 쌍 {f['fold1']['n_pairs']:,}·{f['fold2']['n_pairs']:,}·{f['fold3']['n_pairs']:,}(검출 쌍 {f['fold1']['n_pos']:,}·{f['fold2']['n_pos']:,}·{f['fold3']['n_pos']:,}), 합 {cv['n_pairs']:,}쌍(검출 {cv['n_pos']:,})"},
    {"항목": "평가(기록만 함, 선정에 쓰지 않음)", "내용": f"학습 d ≤ 2025-06-30 으로 다시 학습, 평가 예측 기준일(T) 2025-07-01 ~ 2026-05-01, {b['test 전체 쌍']:,}쌍(검출 {b['test TP'] + b['test FN']:,}) - 평가 예측 기준일 범위 쌍 {b['test 전체 쌍'] + inc['n_pairs']:,} 중 자료가 다 들어오지 않은 달(해외 2026-06 시료) {inc['n_pairs']:,}쌍 제외"},
    {"항목": "선정 기준", "내용": "검증 구간 가중 PR-AUC(h 1~20·21~40·41~60 구간 평균 PR-AUC 를 0.5·0.3·0.2 로 가중, 3 fold 평균) 1위, 소수 4자리 반올림 뒤 비교(같으면 학습 횟수 적은 설정 → 설정 이름 순)"},
    {"항목": "판정 기준값", "내용": "3 fold 검증 예측을 합쳐 Recall ≥ 0.8 인 값 중 Precision 최대 - 평가에 그대로 씀(표의 Recall·Precision·혼동행렬은 이 기준값에서 셈)"},
    {"항목": "결과", "내용": f"1위 CatBoost·요약값·window 60일(검증 {b['val 구간 가중 PR-AUC']:.4f}, 평가 {b['test 구간 가중 PR-AUC']:.4f}) → 1차 베이스라인, window 60일을 이후 모든 모델에 고정. LSTM 최고는 window 30일(검증 0.0267)"},
]
with open("../tables/T3-04a_1차_window비교_설계.csv", "w", encoding="utf-8-sig", newline="") as fo:
    w = csv.DictWriter(fo, fieldnames=["항목", "내용"]); w.writeheader(); w.writerows(rows)
print("저장 T3-04a", len(rows), len(tc), len(lc), b["test 전체 쌍"] + inc["n_pairs"])
import re as _re
assert not any(_re.search(r"(sido|sgg|p2|p3|src_route|lag0)", r["내용"]) for r in rows if r["항목"] in ("트리 입력", "LSTM 입력")), "입력 행에 코드 이름"

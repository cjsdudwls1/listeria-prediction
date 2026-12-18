# 1차(기상 + LIMS 70개 설정) window 선정 결과 표 - 단계별 점수 엑셀 '전체 판' 시트의 s1 행을 그대로 옮기고
# Accuracy·적용 검사 건수·검사 축소율만 혼동행렬로 계산함(아플라톡신 [A] 표 각주 정의: 적용 = TP+FP, 축소율 = TN/N×100).
# 11-19 검수 반영: 검증 순위 = 공식 순위(1-3_decision.json select_all.ranking - 소수 4자리 반올림 뒤 동점이면 학습 횟수 → 이름 순),
# 머리 용어 val/test → 검증/평가, [A] 표처럼 2단 머리(T3-04·T3-04b 첫 줄 = 상위 머리).
# 11-19 3차 검수 반영: T3-05b 머리 '70개 설정 중 검증 순위(공식 순위)' → '검증 순위(70개 설정 중)'(내부 말 '공식 순위' 뺌).
from pathlib import Path
import sys, csv, openpyxl, json

ROOT = Path(__file__).resolve().parents[4]   # 묶음 뿌리(리스테리아 폴더)
sys.stdout.reconfigure(encoding='utf-8')
XLSX = str(ROOT / '데이터/results/exports/단계별_val_test_지표_20261112.xlsx')
OUT = sys.argv[1]
wb = openpyxl.load_workbook(XLSX, read_only=True, data_only=True)
ws = wb["전체 판"]
rows = list(ws.iter_rows(values_only=True))
hdr = list(rows[0])
idx = {h: i for i, h in enumerate(hdr)}
ALG = {"CAT": "CatBoost", "LGB": "LightGBM", "XGB": "XGBoost", "LSTM": "LSTM"}
MODE = {"sum": "요약값", "raw": "일별 원값", None: "일별 시퀀스"}
recs = []
for r in rows[1:]:
    stage, name = r[0], r[1]
    if stage not in ("s1/1-1", "s1/1-2"):
        continue
    parts = name.split("-")          # 1-CAT-W060-sum / 1-LSTM-W030
    alg = parts[1]; W = int(parts[2][1:]); mode = parts[3] if len(parts) > 3 else None
    rec = {"알고리즘": ALG[alg], "window(일)": W, "기상 입력 방식": MODE[mode], "_id": name}
    for part in ("val", "test"):
        tp, fn, fp, tn = (r[idx[f"{k} {part}"]] for k in ("TP", "FN", "FP", "TN"))
        n = tp + fn + fp + tn
        rec.update({
            f"{part} 구간 가중 PR-AUC": r[idx[f"PR-AUC 구간 가중 {part}"]],
            f"{part} Accuracy": (tp + tn) / n,
            f"{part} Precision": r[idx[f"Precision {part}"]],
            f"{part} Recall": r[idx[f"Recall {part}"]],
            f"{part} F1": r[idx[f"F1 {part}"]],
            f"{part} F2": r[idx[f"F2 {part}"]],
            f"{part} TP": tp, f"{part} FN": fn, f"{part} FP": fp, f"{part} TN": tn,
            f"{part} 전체 쌍": n,
            f"{part} 모델 적용 검사 건수(TP+FP)": tp + fp,
            f"{part} 검사 축소율(%)": tn / n * 100.0,
        })
    rec["판정 기준값(val 에서 정함)"] = r[idx["threshold val"]]
    assert abs(r[idx["threshold val"]] - r[idx["threshold test"]]) < 1e-15
    recs.append(rec)
assert len(recs) == 70, len(recs)
# 공식 순위(1-3_decision.json select_all.ranking)
dec = json.load(open(f"{OUT}/../_src/s1/1-3_decision.json", encoding="utf-8"))
rank = {nm: i + 1 for i, nm in enumerate(dec["select_all"]["ranking"])}
assert set(rank) == {x["_id"] for x in recs} and dec["select_all"]["selected"] == "1-CAT-W060-sum"
order = {"CatBoost": 0, "XGBoost": 1, "LightGBM": 2, "LSTM": 3}
mo = {"요약값": 0, "일별 원값": 1, "일별 시퀀스": 2}
recs.sort(key=lambda x: (order[x["알고리즘"]], mo[x["기상 입력 방식"]], x["window(일)"]))
best = [x for x in recs if x["_id"] == dec["select_all"]["selected"]][0]
assert best is max(recs, key=lambda x: x["val 구간 가중 PR-AUC"])
for x in recs:
    x["검증 순위(70개 설정 중)"] = rank[x["_id"]]
    x["비고"] = "검증 1위 → 1차 베이스라인, 이후 모든 모델 window 60일 고정" if x is best else ""


def ko(k):
    """머리 이름: val → 검증, test → 평가(내부 recs·s1_70.json 키는 그대로)."""
    return (k.replace("val 에서 정함", "검증에서 정함").replace("val ", "검증 ").replace("test ", "평가 "))


cols = [c for c in recs[0].keys() if c != "_id"]


def w(path, rows, cols, top=None):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        if top:
            csv.writer(f).writerow(top)
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); wr.writeheader(); wr.writerows(rows)


w(f"{OUT}/T3-06_1차_70설정_전체_검증_평가.csv", [{ko(k): v for k, v in x.items()} for x in recs], [ko(c) for c in cols])
# [A] 꼴 표: 1위 알고리즘·입력 방식(CatBoost 요약값) W 10~100 - [A] 2단 머리(모델 성능 지표 / 혼동 행렬 / 운영 지표)
def fmt4(v): return round(v, 4)
A_COLS = ["구분", "{p} 구간 가중 PR-AUC", "Accuracy", "Precision", "Recall", "F1-score", "F2-score", "TP", "FN", "FP", "TN",
          "모델 적용 검사 건수(쌍)", "검사 축소율(%)"]
TOP = ["", "모델 성능 지표", "모델 성능 지표", "모델 성능 지표", "모델 성능 지표", "모델 성능 지표", "모델 성능 지표",
       "혼동 행렬(단위: (시료, h) 쌍)", "혼동 행렬(단위: (시료, h) 쌍)", "혼동 행렬(단위: (시료, h) 쌍)", "혼동 행렬(단위: (시료, h) 쌍)",
       "운영 지표", "운영 지표"]


def a_table(part, pname, note):
    out = []
    for x in recs:
        if x["알고리즘"] == "CatBoost" and x["기상 입력 방식"] == "요약값":
            r = {"구분": f"window {x['window(일)']}일", f"{pname} 구간 가중 PR-AUC": fmt4(x[f"{part} 구간 가중 PR-AUC"]),
                 "Accuracy": fmt4(x[f"{part} Accuracy"]), "Precision": fmt4(x[f"{part} Precision"]), "Recall": fmt4(x[f"{part} Recall"]),
                 "F1-score": fmt4(x[f"{part} F1"]), "F2-score": fmt4(x[f"{part} F2"]),
                 "TP": x[f"{part} TP"], "FN": x[f"{part} FN"], "FP": x[f"{part} FP"], "TN": x[f"{part} TN"],
                 "모델 적용 검사 건수(쌍)": x[f"{part} 모델 적용 검사 건수(TP+FP)"],
                 "검사 축소율(%)": round(x[f"{part} 검사 축소율(%)"], 2)}
            if note:
                r["비고"] = x["비고"]
            out.append(r)
    return out


cols_v = [c.format(p="검증") for c in A_COLS] + ["비고"]
w(f"{OUT}/T3-04_1차_window별_성능비교_CatBoost요약_검증.csv", a_table("val", "검증", True), cols_v, TOP + [""])
cols_t = [c.format(p="평가") for c in A_COLS]
w(f"{OUT}/T3-04b_1차_window별_성능비교_CatBoost요약_평가(기록).csv", a_table("test", "평가", False), cols_t, TOP)
a_rows = a_table("val", "검증", True)
# 행렬: window × (알고리즘·입력) 검증 PR-AUC
series = [("CatBoost", "요약값"), ("CatBoost", "일별 원값"), ("XGBoost", "요약값"), ("XGBoost", "일별 원값"),
          ("LightGBM", "요약값"), ("LightGBM", "일별 원값"), ("LSTM", "일별 시퀀스")]
m_rows = []
for W in range(10, 101, 10):
    row = {"window(일)": W}
    for a, md in series:
        v = [x for x in recs if x["알고리즘"] == a and x["기상 입력 방식"] == md and x["window(일)"] == W][0]
        row[f"{a} {md}"] = fmt4(v["val 구간 가중 PR-AUC"])
    m_rows.append(row)
w(f"{OUT}/T3-05_1차_window×알고리즘_검증PRAUC.csv", m_rows, list(m_rows[0].keys()))
# 알고리즘·입력별 최고 window(같은 알고리즘·입력 안에서 공식 순위가 가장 높은 설정)
b_rows = []
for a, md in series:
    xs = [x for x in recs if x["알고리즘"] == a and x["기상 입력 방식"] == md]
    b = min(xs, key=lambda x: x["검증 순위(70개 설정 중)"])
    b_rows.append({"알고리즘": a, "기상 입력 방식": md, "최고 window(일)": b["window(일)"],
                   "검증 구간 가중 PR-AUC": fmt4(b["val 구간 가중 PR-AUC"]), "평가 구간 가중 PR-AUC(기록)": fmt4(b["test 구간 가중 PR-AUC"]),
                   "검증 순위(70개 설정 중)": b["검증 순위(70개 설정 중)"]})
w(f"{OUT}/T3-05b_1차_알고리즘별_최고window.csv", b_rows, list(b_rows[0].keys()))
print("best", best["_id"], best["val 구간 가중 PR-AUC"], best["test 구간 가중 PR-AUC"])
for r in a_rows: print(r)
for r in b_rows: print(r)
json.dump(recs, open(f"{OUT}/../_src/s1_70.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

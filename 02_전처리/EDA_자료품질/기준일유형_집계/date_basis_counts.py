# -*- coding: utf-8 -*-
"""date_basis_counts.py — 검체 기준일 유형(date_basis)을 분할·국내/해외별로 집계(읽기만, 학습 없음).

공유 묶음을 만들 때 새로 쓴 스크립트임(원 작업 기록 아님). 보고서 v16 p20·[표 35]·p73 과 안내 M13 의 기준일 유형 건수를 묶음 안에서 확인하려고 만듦.
입력
  argv[1] = 검체 원 파일을 같은 DB 표(모델팀 표 staging_data.export_body_listeria 의 첫 적재분)에서 같은 규칙으로 다시 받은 사본
            (676,520행 × 25칼럼. 묶음에는 넣지 않음 — 업체·주소 등 식별 정보 칼럼이 있어서). 여기서는 lims_data_key·date_basis·judge_result·
            src_route·mnfctur_de 5칼럼만 읽음.
  데이터/results/s0/0-1/apply/samples.parquet  학습에 쓴 검체 표(행 처리 뒤 676,150건, 분할·국내/해외는 이 표 값)
  데이터/results/s0/0-1/apply/excluded_rows.parquet  행 처리에서 뺀 370건
실행(묶음 맨 위 리스테리아/ 에서): py -3 -X utf8 보고서_수치_근거/EDA_자료품질/기준일유형_집계/date_basis_counts.py <사본 경로>
출력(이 폴더): date_basis_counts.csv(분할 × 국내/해외 × 기준일 유형 건수·검출), date_basis_check.json(사본과 검체 표 대조)
분할(검체 기준일 d 기준, CODE/lst/folds.py SPLITS 와 같음): fold k 학습 = d ≤ 학습 끝, fold k 검증 = 학습 끝 + 2일 ~ 다음 학습 끝,
최종 학습 = d ≤ 2025-06-30, 평가 = 2025-07-02 ~ 2026-06-30, 학습 끝 다음 날(7월 1일) 검체는 그 분할의 학습·채점 어디에도 들지 않음.
"""
import json
import os
import sys

import pandas as pd
import pyarrow.parquet as pq

SRC = sys.argv[1]
ROOT = os.path.abspath(sys.argv[2] if len(sys.argv) > 2 else ".")
OUT = os.path.dirname(os.path.abspath(__file__))
APPLY_DIR = os.path.join(ROOT, "데이터/results/s0/0-1/apply")
raw = pq.read_table(SRC, columns=["lims_data_key", "date_basis", "judge_result", "src_route", "mnfctur_de"]).to_pandas()
smp = pq.read_table(os.path.join(APPLY_DIR, "samples.parquet"), columns=["lims_data_key", "y", "src_route", "d"]).to_pandas()
exc = pq.read_table(os.path.join(APPLY_DIR, "excluded_rows.parquet")).to_pandas()
smp["d"] = pd.to_datetime(smp["d"])
raw["mnfctur_de"] = pd.to_datetime(raw["mnfctur_de"])
m = smp.merge(raw, on="lims_data_key", how="left", suffixes=("", "_raw"), validate="one_to_one")
chk = {"사본 행": int(len(raw)), "사본 키 중복": int(raw.lims_data_key.duplicated().sum()),
       "검체 표 행": int(len(smp)), "제외 행": int(len(exc)),
       "검체 표 키가 모두 사본에 있음": bool(m["judge_result"].notna().all()),
       "사본 키 = 검체 표 키 + 제외 행 키": set(raw.lims_data_key) == set(smp.lims_data_key) | set(exc.lims_data_key),
       "기준일 d = 사본 mnfctur_de (676,150건 모두)": bool((m["d"] == m["mnfctur_de"]).all()),
       "y = (사본 judge_result == '검출') (676,150건 모두)": bool(((m["judge_result"] == "검출").astype(int) == m["y"]).all()),
       "국내/해외가 사본과 다른 검체(행 처리에서 좌표가 국내라 국내로 옮긴 검체)": int((m["src_route"] != m["src_route_raw"]).sum()),
       "기준일 유형 빈 값(검체 표)": int(m["date_basis"].isna().sum())}
raw_all = raw.assign(y=(raw.judge_result == "검출").astype(int))
chk["사본 전체(676,520) 기준일 유형별 건수·검출"] = {k: [int(len(v)), int(v.y.sum())] for k, v in raw_all.groupby("date_basis")}
chk["사본 전체(676,520) 국내/해외(사본 src_route) × 기준일 유형"] = {f"{a}|{b}": int(n) for (a, b), n in raw_all.groupby(["src_route", "date_basis"]).size().items()}
D = pd.Timestamp
parts = {"분석 대상 전체": m.d.notna()}
for k, (te, ve) in {"fold1": ("2022-06-30", "2023-06-30"), "fold2": ("2023-06-30", "2024-06-30"), "fold3": ("2024-06-30", "2025-06-30")}.items():
    parts[f"{k} 학습"] = m.d <= D(te)
    parts[f"{k} 검증"] = (m.d >= D(te) + pd.Timedelta(days=2)) & (m.d <= D(ve))
parts["최종 학습"] = m.d <= D("2025-06-30")
parts["평가"] = (m.d >= D("2025-07-02")) & (m.d <= D("2026-06-30"))
parts["학습 끝 다음 날(2025-07-01)"] = m.d == D("2025-07-01")
rows = []
for pn, mk in parts.items():
    sub = m[mk]
    for (r, b), g in sub.groupby(["src_route", "date_basis"]):
        rows.append({"분할": pn, "국내/해외": {"domestic": "국내", "overseas": "해외"}.get(r, r), "기준일 유형": b, "건수": int(len(g)), "검출": int(g.y.sum()),
                     "국내/해외 안 비율": round(len(g) / int((sub.src_route == r).sum()), 4)})
out = pd.DataFrame(rows)
out.to_csv(os.path.join(OUT, "date_basis_counts.csv"), index=False, encoding="utf-8-sig")
chk["분할별 검체 수"] = {k: int(v.sum()) for k, v in parts.items()}
json.dump(chk, open(os.path.join(OUT, "date_basis_check.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(chk, ensure_ascii=False, indent=1))
print(out.to_string())

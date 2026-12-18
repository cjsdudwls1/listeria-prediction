# 재현 SELECT 결과(r03 캐시, 같은 읽기 전용 스냅숏)에서 기준일 2026-07-01~09-30 행을 25열 원값 그대로 parquet 저장. numeric→double, 그 밖은 DB 형식대로
from pathlib import Path
import pickle, hashlib, datetime as dt, sys, json
import pyarrow as pa, pyarrow.parquet as pq
from collections import Counter
ROOT = Path(__file__).resolve().parents[1]   # 묶음 뿌리(리스테리아 폴더)
sys.path.insert(0, str(ROOT / 'q3pkg/src'))
from repro_sql import COLS
D = str(ROOT / 'q3pkg') + '/'   # 이 묶음에는 q3pkg 가 없음 — 당시 작업 폴더를 가리킴
c = pickle.load(open(D + "src/r03_cache.pkl", "rb")); R = c["R"]
rows = sorted((v for v in R.values() if dt.date(2026,7,1) <= v[18] <= dt.date(2026,9,30)), key=lambda v: v[0])
NUM = {"result_value_num", "judge_stdr_num"}; F = {"lat", "lon"}
schema = pa.schema([(cn, pa.float64() if cn in NUM | F else pa.date32() if cn == "mnfctur_de" else pa.string()) for cn in COLS])
data = {cn: [(None if r[i] is None else float(r[i])) if cn in NUM else r[i] for r in rows] for i, cn in enumerate(COLS)}
t = pa.table(data, schema=schema)
p = D + "리스테리아_test_2026Q3_규칙재현.parquet"
pq.write_table(t, p)
md5 = hashlib.md5(open(p, "rb").read()).hexdigest()
t2 = pq.read_table(p)
info = {"rows": t2.num_rows, "cols": t2.num_columns, "det": Counter(t2.column("judge_result").to_pylist()),
        "route": Counter(t2.column("src_route").to_pylist()),
        "route_det": Counter((a, b) for a, b in zip(t2.column("src_route").to_pylist(), t2.column("judge_result").to_pylist())),
        "month": Counter(d.strftime("%Y-%m") for d in t2.column("mnfctur_de").to_pylist()),
        "month_det": Counter(d.strftime("%Y-%m") for d, j in zip(t2.column("mnfctur_de").to_pylist(), t2.column("judge_result").to_pylist()) if j == "검출"),
        "load_batch": Counter(v[-1] for v in rows), "md5": md5, "schema": str(t2.schema)}
print(json.dumps(info, ensure_ascii=False, indent=1, default=str))
json.dump(info, open(D + "src/r05_save.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)

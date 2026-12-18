# 로컬 파일 읽기만: 국내 축사 현황 자료 '농장목록' 시트 행수·컬럼
from pathlib import Path
import openpyxl, json, sys

ROOT = Path(__file__).resolve().parents[4]   # 묶음 뿌리(리스테리아 폴더)
p = str(ROOT / '데이터/외부_수집/축사/축사 현황 데이터(8.24)_최종v2.xlsx')
wb = openpyxl.load_workbook(p, read_only=True, data_only=True)
out = {"sheets": wb.sheetnames}
ws = wb["농장목록"]
rows = list(ws.iter_rows(values_only=True))
out["header"] = [str(c) for c in rows[0]]
out["n_data_rows"] = sum(1 for r in rows[1:] if any(v is not None for v in r))
json.dump(out, open("s11_farm.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(out)

# 읽기 전용: 첫 적재분의 국내/해외(geo_route)·모델팀 표 포함 여부별 건수와 검출 수, 모델팀 표 src_route 와 일치 확인
import importlib.util, json
from pathlib import Path
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[3]   # 묶음 뿌리(리스테리아 폴더)
V = ROOT
spec = importlib.util.spec_from_file_location("ex", V / "04_본실험/코드/scripts/s0_db_extract.py")
ex = importlib.util.module_from_spec(spec); spec.loader.exec_module(ex)
ex.STATEMENT_TIMEOUT_MS = 600000
conn = ex.connect(dotenv_values(V / "데이터/.env")); cur = conn.cursor()
H, E = "staging_data.hazard_preprocessed_data", "staging_data.export_body_listeria"
cur.execute(f"""select (e.lims_data_key is not null) in_export, h.geo_route, (h.addr_source='검사기관') inst,
                       count(*), count(*) filter (where h.judge_result='검출')
                from {H} h left join {E} e on e.lims_data_key = h.lims_data_key
                where h.hazard_label='리스테리아' and h.load_batch is null group by 1,2,3 order by 1,2,3""")
rows = cur.fetchall()
cur.execute(f"""select count(*) filter (where h.geo_route = e.src_route), count(*) from {H} h join {E} e on e.lims_data_key = h.lims_data_key
                where h.hazard_label='리스테리아' and h.load_batch is null""")
same = cur.fetchone()
cur.execute(f"select min(mnfctur_de_or_fallback), max(mnfctur_de_or_fallback), count(*) from {H} where hazard_label='리스테리아' and load_batch='2026Q3'")
q3 = cur.fetchone()
conn.rollback(); conn.close()
out = {"rows(in_export, geo_route, 검사기관, 건수, 검출)": rows, "geo_route=src_route": same, "2026Q3 기준일 범위·건수": q3}
json.dump(out, open(Path(__file__).with_name("q4.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
for k, v in out.items(): print(k, v)

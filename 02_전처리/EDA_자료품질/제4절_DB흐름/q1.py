# 읽기 전용: 하자드 테이블(리스테리아) → 모델팀 표 → 시료 파일 → 분석 대상 건수 흐름. 접속 정보는 출력하지 않음
import importlib.util, json
from pathlib import Path
from dotenv import dotenv_values
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]   # 묶음 뿌리(리스테리아 폴더)

V = ROOT
spec = importlib.util.spec_from_file_location("ex", V / "04_본실험/코드/scripts/s0_db_extract.py")
ex = importlib.util.module_from_spec(spec); spec.loader.exec_module(ex)
ex.STATEMENT_TIMEOUT_MS = 300000
conn = ex.connect(dotenv_values(V / "데이터/.env"))
cur = conn.cursor()
def q(sql, a=None):
    cur.execute(sql, a); return cur.fetchall()
H, E = "staging_data.hazard_preprocessed_data", "staging_data.export_body_listeria"
out = {}
out["hazard_cols"] = [r[0] for r in q("select column_name from information_schema.columns where table_schema='staging_data' and table_name='hazard_preprocessed_data' order by ordinal_position")]
out["n_hazard"] = q(f"select count(*) from {H} where hazard_label='리스테리아'")[0][0]
out["n_hazard_keys"] = q(f"select count(distinct lims_data_key) from {H} where hazard_label='리스테리아'")[0][0]
out["n_export"] = q(f"select count(*) from {E}")[0][0]
out["export_cols"] = [r[0] for r in q("select column_name from information_schema.columns where table_schema='staging_data' and table_name='export_body_listeria' order by ordinal_position")]
out["judge_hazard"] = q(f"select judge_result, count(*) from {H} where hazard_label='리스테리아' group by 1 order by 2 desc")
out["n_hazard_not_in_export"] = q(f"select count(*) from {H} h where h.hazard_label='리스테리아' and not exists (select 1 from {E} e where e.lims_data_key=h.lims_data_key)")[0][0]
out["n_export_not_in_hazard"] = q(f"select count(*) from {E} e where not exists (select 1 from {H} h where h.hazard_label='리스테리아' and h.lims_data_key=e.lims_data_key)")[0][0]
json.dump(out, open(Path(__file__).with_name("q1.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
conn.rollback(); conn.close()
print({k: (v if not isinstance(v, list) or len(v) < 12 else f"{len(v)}개") for k, v in out.items()})

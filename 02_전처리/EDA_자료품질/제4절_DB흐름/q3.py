# 읽기 전용: 첫 적재분 중 모델팀 표에서 빠진 행(검사기관 주소 외 2,675건)의 특성
import importlib.util, json, collections
from pathlib import Path
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[3]   # 묶음 뿌리(리스테리아 폴더)
V = ROOT
spec = importlib.util.spec_from_file_location("ex", V / "04_본실험/코드/scripts/s0_db_extract.py")
ex = importlib.util.module_from_spec(spec); spec.loader.exec_module(ex)
ex.STATEMENT_TIMEOUT_MS = 600000
conn = ex.connect(dotenv_values(V / "데이터/.env")); cur = conn.cursor()
H, E = "staging_data.hazard_preprocessed_data", "staging_data.export_body_listeria"
base = f"from {H} h where h.hazard_label='리스테리아' and h.load_batch is null and not exists (select 1 from {E} e where e.lims_data_key=h.lims_data_key)"
out = {}
for col in ("addr_source", "geocode_status", "geo_match_level", "geo_route", "date_basis", "train_code_source", "anals_se"):
    cur.execute(f"select coalesce({col}::text,'(없음)'), count(*) {base} and coalesce(h.addr_source,'') <> '검사기관' group by 1 order by 2 desc limit 12")
    out[col] = cur.fetchall()
cur.execute(f"select count(*) filter (where h.legal_dong_code is null), count(*) filter (where h.lat is null or h.lon is null), count(*) filter (where h.mnfctur_de_or_fallback is null), count(*) filter (where h.train_prdlst_code is null), count(*) {base} and coalesce(h.addr_source,'') <> '검사기관'")
out["null_counts(법정동, 좌표, 기준일, 품목코드, 전체)"] = cur.fetchall()[0]
cur.execute(f"select coalesce(geocode_status::text,'(없음)'), count(*) from {H} h where h.hazard_label='리스테리아' and h.load_batch is null and exists (select 1 from {E} e where e.lims_data_key=h.lims_data_key) group by 1 order by 2 desc limit 8")
out["geocode_status_in_export"] = cur.fetchall()
cur.execute(f"select coalesce(geo_route::text,'(없음)'), count(*) from {H} h where h.hazard_label='리스테리아' and h.load_batch is null and h.addr_source='검사기관' group by 1 order by 2 desc limit 5")
out["검사기관행_geo_route"] = cur.fetchall()
conn.rollback(); conn.close()
json.dump(out, open(Path(__file__).with_name("q3.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
for k, v in out.items(): print(k, v)

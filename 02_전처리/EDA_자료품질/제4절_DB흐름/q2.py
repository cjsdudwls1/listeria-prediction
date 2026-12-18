# 읽기 전용: 하자드 테이블·모델팀 표의 키와 적재 차수를 내려받아, 우리 사본(10-12, 676,520건) 기준 흐름을 로컬에서 셈
import importlib.util, json, collections
from pathlib import Path
from dotenv import dotenv_values
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[3]   # 묶음 뿌리(리스테리아 폴더)

V = ROOT
spec = importlib.util.spec_from_file_location("ex", V / "04_본실험/코드/scripts/s0_db_extract.py")
ex = importlib.util.module_from_spec(spec); spec.loader.exec_module(ex)
ex.STATEMENT_TIMEOUT_MS = 600000
conn = ex.connect(dotenv_values(V / "데이터/.env"))
H, E = "staging_data.hazard_preprocessed_data", "staging_data.export_body_listeria"

def fetch(sql, name):
    rows = []
    with conn.cursor(name=name) as c:            # 서버측 커서(읽기 전용 트랜잭션 안)
        c.itersize = 50000
        c.execute(sql)
        for r in c:
            rows.append(r)
    return rows

hz = fetch(f"select lims_data_key, load_batch, addr_source, judge_result, date_basis, mnfctur_de_or_fallback, geo_route from {H} where hazard_label='리스테리아'", "hz")
exk = fetch(f"select lims_data_key from {E}", "ex")
conn.rollback(); conn.close()

A = ROOT / '데이터/results/s0/0-1/apply'
K = set(pq.read_table(A / "samples.parquet", columns=["lims_data_key"]).column(0).to_pylist()) | set(pq.read_table(A / "excluded_rows.parquet", columns=["lims_data_key"]).column(0).to_pylist())
H_by = {r[0]: r for r in hz}
EXK = set(r[0] for r in exk)
out = {"n_K": len(K), "K_in_hazard": sum(k in H_by for k in K), "K_in_export": sum(k in EXK for k in K)}
out["load_batch_all"] = collections.Counter(str(r[1]) for r in hz).most_common()
out["load_batch_K"] = collections.Counter(str(H_by[k][1]) for k in K if k in H_by).most_common()
B = set(str(H_by[k][1]) for k in K if k in H_by)
hzB = [r for r in hz if str(r[1]) in B]
out["n_hazard_B"] = len(hzB)
out["n_hazard_B_in_export"] = sum(r[0] in EXK for r in hzB)
notex = [r for r in hzB if r[0] not in EXK]
out["notexport_B_addr_source"] = collections.Counter(str(r[2]) for r in notex).most_common()
out["notexport_B_judge"] = collections.Counter(str(r[3]) for r in notex).most_common()
inexB = [r for r in hzB if r[0] in EXK]
extra = [r for r in inexB if r[0] not in K]
out["export_B_not_in_K"] = len(extra)
out["export_B_not_in_K_detail"] = collections.Counter((str(r[3]), str(r[4]), str(r[2]), str(r[6])) for r in extra).most_common(10)
out["export_B_not_in_K_dates"] = sorted(str(r[5]) for r in extra)[:5] + ["..."] + sorted(str(r[5]) for r in extra)[-5:]
out["hazard_B_judge"] = collections.Counter(str(r[3]) for r in hzB).most_common()
out["export_B_judge"] = collections.Counter(str(r[3]) for r in inexB).most_common()
json.dump(out, open(Path(__file__).with_name("q2.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
for k, v in out.items():
    print(k, v if not isinstance(v, list) or len(v) <= 15 else v[:15])

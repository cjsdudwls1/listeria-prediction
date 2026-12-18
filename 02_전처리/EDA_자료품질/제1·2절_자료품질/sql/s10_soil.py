# 읽기 전용: 토양검정 표(api_data_info.soil_ph_info) 전체 규모·날짜 범위(컬럼 먼저 확인)
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from dbc import connect, save
conn = connect(); cur = conn.cursor()
out = {}
cur.execute("select column_name, data_type from information_schema.columns where table_schema='api_data_info' and table_name='soil_ph_info' order by ordinal_position")
out["cols"] = cur.fetchall(); print(out["cols"], flush=True)
cur.execute("select obj_description('api_data_info.soil_ph_info'::regclass)"); out["comment"] = cur.fetchone()[0]
cur.execute("select count(*) from api_data_info.soil_ph_info"); out["n"] = cur.fetchone()[0]; print(out, flush=True)
dcols = [c for c, t in out["cols"] if 'date' in t or c.endswith('_de') or c.endswith('_dt') or 'ymd' in c or 'date' in c]
for c in dcols:
    cur.execute(f"select min({c}::text), max({c}::text), count(*) filter (where {c} is null) from api_data_info.soil_ph_info")
    out["range_" + c] = cur.fetchone(); print(c, out["range_" + c], flush=True)
conn.rollback(); conn.close()
save("s10_soil", out)

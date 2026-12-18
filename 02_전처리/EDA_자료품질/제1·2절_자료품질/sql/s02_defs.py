# 읽기 전용: 리스테리아 판정 view 정의, 등록표 구조·리스테리아 행, 병합·원천 테이블 컬럼
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from dbc import connect, save
conn = connect(); cur = conn.cursor()
out = {}
for v in ("m_lims_listeria_judge", "s_lims_listeria_judge", "t_lims_listeria_judge", "a_org_collect_insp_judge", "v_org_lims_union"):
    cur.execute("select pg_get_viewdef(%s::regclass, true)", (f"ba_data.{v}",))
    out["viewdef_" + v] = cur.fetchone()[0]
def cols(s, t):
    cur.execute("select column_name, data_type from information_schema.columns where table_schema=%s and table_name=%s order by ordinal_position", (s, t))
    return cur.fetchall()
for s, t in [("staging_data","lims_hazard_registry"),("staging_data","lims_hazard_merged"),("staging_data","s_lims_hazard_merged"),
             ("staging_data","a_lims_hazard_merged"),("staging_data","lims_hazard_merged_2026q3"),("staging_data","lims_hazard_merged_2026q3_t"),
             ("staging_data","stat_src_hazard"),("staging_ref","ref_registry"),
             ("ba_data","m_org_lims_data_info"),("ba_data","s_org_lims_data_info"),("ba_data","t_org_lims_data_info"),
             ("ba_data","a_org_collect_insp"),("ba_data","kc_org_lims_data_info"),("ba_data","k_org_lims_data_info")]:
    out[f"cols_{s}.{t}"] = cols(s, t)
cur.execute("select * from staging_data.lims_hazard_registry")
out["registry_cols"] = [d[0] for d in cur.description]
out["registry_rows"] = cur.fetchall()
cur.execute("select obj_description('staging_data.lims_hazard_registry'::regclass)")
out["registry_comment"] = cur.fetchone()[0]
conn.rollback(); conn.close()
save("s02_defs", out)
print(out["registry_cols"])
for r in out["registry_rows"]: print(r)
for k, v in out.items():
    if k.startswith("cols_"): print(k, [c[0] for c in v])

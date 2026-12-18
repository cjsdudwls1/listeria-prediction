# 읽기 전용: 키 형식·원천별 리스테리아 label 행수·병합 표 구성 탐색
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from dbc import connect, save
conn = connect(); cur = conn.cursor()
out = {}
def q(name, sql):
    cur.execute(sql); r = cur.fetchall(); out[name] = r; print(name, r if len(r) < 30 else r[:30]); return r
L = "'리스테리아'"
q("m_label", f"select count(*) from ba_data.m_org_lims_data_info where label={L}")
q("t_label", f"select count(*) from ba_data.t_org_lims_data_info where label={L}")
q("s_label", f"select count(*) from ba_data.s_org_lims_data_info where label={L}")
q("a_labels", "select label, count(*) from ba_data.a_org_collect_insp group by 1 order by 2 desc")
q("kc_labels", "select label, count(*) from ba_data.kc_org_lims_data_info group by 1 order by 2 desc")
q("k_labels", "select label, count(*) from ba_data.k_org_lims_data_info group by 1 order by 2 desc")
q("m_labels", "select label, count(*) from ba_data.m_org_lims_data_info group by 1 order by 2 desc")
q("t_labels", "select label, count(*) from ba_data.t_org_lims_data_info group by 1 order by 2 desc")
q("s_labels", "select label, count(*) from ba_data.s_org_lims_data_info group by 1 order by 2 desc")
q("merged_labels", "select hazard_label, count(*), sum(dup_count) from staging_data.lims_hazard_merged group by 1 order by 2 desc")
q("s_merged_labels", "select hazard_label, count(*), sum(dup_count) from staging_data.s_lims_hazard_merged group by 1 order by 2 desc")
q("a_merged_labels", "select label, count(*), sum(dup_count) from staging_data.a_lims_hazard_merged group by 1 order by 2 desc")
q("q3_labels", "select hazard_label, count(*), sum(dup_count) from staging_data.lims_hazard_merged_2026q3 group by 1 order by 2 desc")
q("q3t_labels", "select hazard_label, count(*), sum(dup_count) from staging_data.lims_hazard_merged_2026q3_t group by 1 order by 2 desc")
q("merged_key_sample", f"select lims_data_key from staging_data.lims_hazard_merged where hazard_label={L} limit 5")
q("hz_key_sample", f"select lims_data_key, geo_route, load_batch, cntc_sys_key2 from staging_data.hazard_preprocessed_data where hazard_label={L} and geo_route='overseas' limit 3")
q("hz_key_sample_dom", f"select lims_data_key, geo_route, load_batch from staging_data.hazard_preprocessed_data where hazard_label={L} and geo_route='domestic' limit 3")
q("m_key_sample", f"select lims_data_key from ba_data.m_org_lims_data_info where label={L} limit 3")
q("t_key_sample", f"select lims_data_key from ba_data.t_org_lims_data_info where label={L} limit 3")
q("s_key_sample", f"select lims_seq, rcept_no from ba_data.s_org_lims_data_info where label={L} limit 3")
q("merged_in_t", f"select count(*) from staging_data.lims_hazard_merged h where hazard_label={L} and exists (select 1 from ba_data.t_org_lims_data_info t where t.lims_data_key=h.lims_data_key)")
q("merged_in_m", f"select count(*) from staging_data.lims_hazard_merged h where hazard_label={L} and exists (select 1 from ba_data.m_org_lims_data_info t where t.lims_data_key=h.lims_data_key)")
q("ref_registry", "select * from staging_ref.ref_registry")
q("stat_src_hazard", "select * from staging_data.stat_src_hazard where \"위해요소\" like '%리스테리아%' or \"위해요소\" is null order by 1")
conn.rollback(); conn.close()
save("s04_probe", out)

# 읽기 전용: 식약처 '리스테리아 모노사이토제네스(자연치즈)' 4행이 병합 자료에 들어갔는지, 판정 view 행수와 병합 원본 행수 차이 확인
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from dbc import connect, save
conn = connect(); cur = conn.cursor(); out = {}
cur.execute("""select o.lims_data_key, o.prdlst_code ~ '^F|^H|^G03000|^G04000', ba_data.jz_judgeable(o.result_value::text), ba_data.jz_judge(o.result_value::text,'micro',NULL),
  exists (select 1 from staging_data.lims_hazard_merged m where m.lims_data_key=o.lims_data_key), o.reqest_de
  from ba_data.m_org_lims_data_info o where o.label='리스테리아' and o.expr_iem_nm like '%자연치즈%'""")
out["cheese"] = cur.fetchall(); print(out)
cur.execute("""select count(*) from ba_data.m_lims_listeria_judge v join ba_data.m_org_lims_data_info o using (lims_data_key)
  where coalesce(o.prdlst_code,'') !~ '^F|^H|^G03000|^G04000'""")
out["view_after_code_excl"] = cur.fetchone()[0]; print(out)
cur.execute("""select hazard_label, count(*) from staging_data.lims_hazard_merged where lims_data_key in
  (select lims_data_key from ba_data.m_org_lims_data_info where label='리스테리아' and expr_iem_nm like '%자연치즈%') group by 1""")
out["cheese_in_merged_any_label"] = cur.fetchall(); print(out)
conn.rollback(); conn.close(); save("s13_cheese", out)

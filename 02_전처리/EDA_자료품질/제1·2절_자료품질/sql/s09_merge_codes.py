# 읽기 전용: 병합 자료 원천별 집계([표 16])·검체 예시([표 12])·학습 자료 품목코드 처리([표 19])·토양검정 표 규모
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from dbc import connect, save
conn = connect(); cur = conn.cursor()
out = {}
def q(name, sql):
    cur.execute(sql); r = cur.fetchall(); out[name] = r
    print(name, r if len(r) < 40 else (len(r), r[:40]), flush=True); return r
H, E = "staging_data.hazard_preprocessed_data", "staging_data.export_body_listeria"
TR = f"from {H} h where h.hazard_label='리스테리아' and h.load_batch is null and exists (select 1 from {E} e where e.lims_data_key=h.lims_data_key)"
M = "staging_data.lims_hazard_merged"
# [표 16] 식약처 병합(통합망 키 분리)
# 원천별 병합 건수는 s05_membership.py(키 내려받아 로컬 대조)에서 셈 - EXISTS 대조는 시간 초과
q("s_merged", """select count(*), sum(dup_count), count(*) filter (where judge_result='검출'), max(dup_count), min(inspct_reqst_de), max(inspct_reqst_de)
   from staging_data.s_lims_hazard_merged where hazard_label='리스테리아'""")
q("q3_merged", """select count(*), sum(dup_count), count(*) filter (where judge_result='검출'), min(reqest_de), max(reqest_de)
   from staging_data.lims_hazard_merged_2026q3 where hazard_label='리스테리아'""")
q("m_merged_dup", f"select dup_count, count(*) from {M} where hazard_label='리스테리아' group by 1 order by 1")
# [표 12] 예시: 학습 자료에서 dup_count 5, 포대 수 5 인 검체 1건의 원본 행
cur.execute(f"select h.lims_data_key, h.dup_count, h.splore_cnt, h.expr_iem_cnt, h.judge_result {TR} and h.dup_count = 5 and h.splore_cnt = 5 and h.judge_result='검출' order by h.lims_data_key limit 3")
ex = cur.fetchall(); out["ex_candidates"] = ex; print(ex)
if ex:
    key = ex[0][0]
    q("ex_rep", f"select lims_data_key, splore_reqest_no, splore_sn, expr_iem_sn, inspct_instt_code, reqest_de from ba_data.m_org_lims_data_info where lims_data_key='{key}'")
    q("ex_rows", f"""select o.lims_data_key, o.expr_iem_nm, o.result_value, o.splore_sn from ba_data.m_org_lims_data_info o, ba_data.m_org_lims_data_info r
        where r.lims_data_key='{key}' and o.label='리스테리아' and o.splore_reqest_no=r.splore_reqest_no and o.inspct_instt_code=r.inspct_instt_code
        and coalesce(o.prdlst_code,'')=coalesce(r.prdlst_code,'') and coalesce(o.mnfctur_cmpny_nm,'')=coalesce(r.mnfctur_cmpny_nm,'')
        and coalesce(o.prduct_nm,'')=coalesce(r.prduct_nm,'') and coalesce(o.mnfctur_de, o.reqest_de)=coalesce(r.mnfctur_de, r.reqest_de)
        order by o.lims_data_key""")
# [표 19] 학습 자료의 원본 품목코드 앞 5자리 건수
q("tr_prefix5", f"select left(prdlst_code,5), count(*) {TR} and prdlst_code ~ '^C0' group by 1 order by 1")
q("tr_mapping", f"""select case when train_code_source is not null then 'src:'||train_code_source
                      when train_prdlst_code is null then '품목코드 없음(train null)'
                      when prdlst_code !~ '^C0[12]' then '개정 전 아님'
                      else '개정 전' end grp,
                 (mapped_prdlst_code = prdlst_code) same_mapped, count(*) {TR} group by 1,2 order by 1,2""")
q("tr_oldmap_detail", f"""select (left(mapped_prdlst_code,5) = left(train_prdlst_code,5)) agree, (mapped_prdlst_code ~ '^C03') m_new, count(*) {TR} and prdlst_code ~ '^C0[12]' group by 1,2""")
q("tr_null_train", f"select left(prdlst_code,5), train_prdlst_code_2, count(*) {TR} and train_prdlst_code is null group by 1,2")
q("tr_lv2_prefix", f"select prdlst_code, mapped_prdlst_code, train_prdlst_code, train_prdlst_code_2, count(*) {TR} and train_code_source is not null group by 1,2,3,4")
q("prdlst_code_mapping_cols", "select column_name from information_schema.columns where table_schema='staging_data' and table_name='prdlst_code_mapping' order by ordinal_position")
q("soil_cols", "select column_name, data_type from information_schema.columns where table_schema='api_data_info' and table_name='soil_ph_info' order by ordinal_position")
conn.rollback(); conn.close()
save("s09_merge_codes", out)

# 읽기 전용: 학습 자료 품목코드 처리 세부(원본 ≠ mapped 인 개정 전 아닌 행, C03 으로 안 간 개정 전 행), [표 12] 섞인 결과 예시
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from dbc import connect, save
conn = connect(); cur = conn.cursor(); out = {}
def q(name, sql):
    cur.execute(sql); r = cur.fetchall(); out[name] = r; print(name, r[:30], flush=True); return r
H, E = "staging_data.hazard_preprocessed_data", "staging_data.export_body_listeria"
TR = f"from {H} h where h.hazard_label='리스테리아' and h.load_batch is null and exists (select 1 from {E} e where e.lims_data_key=h.lims_data_key)"
q("nonold_diff", f"select length(prdlst_code), length(mapped_prdlst_code), (left(mapped_prdlst_code,14)=left(prdlst_code,14)), count(*) {TR} and prdlst_code !~ '^C0[12]' and mapped_prdlst_code <> prdlst_code group by 1,2,3 order by 4 desc")
q("nonold_diff_ex", f"select prdlst_code, mapped_prdlst_code, count(*) {TR} and prdlst_code !~ '^C0[12]' and mapped_prdlst_code <> prdlst_code and left(mapped_prdlst_code,14)<>left(prdlst_code,14) group by 1,2 order by 3 desc limit 10")
q("old_not_c03", f"select prdlst_code, mapped_prdlst_code, train_prdlst_code, train_code_source, count(*) {TR} and prdlst_code ~ '^C0[12]' and coalesce(mapped_prdlst_code,'') !~ '^C03' group by 1,2,3,4 order by 5 desc")
q("mixed_example", f"""select h.lims_data_key, h.dup_count {TR} and h.dup_count=5 and h.splore_cnt=5 and h.judge_result='검출'
   and h.lims_data_key like 'O%' order by h.reqest_de desc limit 40""")
cands = [r[0] for r in out["mixed_example"]]
ex = None
for key in cands:
    cur.execute("""select o.lims_data_key, o.expr_iem_nm, o.result_value from ba_data.m_org_lims_data_info o, ba_data.m_org_lims_data_info r
        where r.lims_data_key=%s and o.label='리스테리아' and o.splore_reqest_no=r.splore_reqest_no and o.inspct_instt_code=r.inspct_instt_code
        and coalesce(o.prdlst_code,'')=coalesce(r.prdlst_code,'') and coalesce(o.mnfctur_cmpny_nm,'')=coalesce(r.mnfctur_cmpny_nm,'')
        and coalesce(o.prduct_nm,'')=coalesce(r.prduct_nm,'') and coalesce(o.mnfctur_de, o.reqest_de)=coalesce(r.mnfctur_de, r.reqest_de) order by 1""", (key,))
    rows = cur.fetchall()
    if len(rows) == 5 and len({r[2] for r in rows}) > 1:
        ex = rows; break
out["mixed_rows"] = ex; print(ex)
conn.rollback(); conn.close(); save("s14_codes2", out)

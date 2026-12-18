# 읽기 전용: 학습 자료(하자드 테이블 첫 적재분 중 모델팀 표에 있는 676,520건) 기준 집계 - 품목코드 처리, 검체당 행수, 주소 출처, 기준일
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from dbc import connect, save
conn = connect(); cur = conn.cursor()
out = {}
def q(name, sql):
    cur.execute(sql); r = cur.fetchall(); out[name] = r
    print(name, r if len(r) < 40 else (len(r), r[:40])); return r
H, E = "staging_data.hazard_preprocessed_data", "staging_data.export_body_listeria"
TR = f"from {H} h where h.hazard_label='리스테리아' and h.load_batch is null and exists (select 1 from {E} e where e.lims_data_key=h.lims_data_key)"
FB = f"from {H} h where h.hazard_label='리스테리아' and h.load_batch is null"
Q3 = f"from {H} h where h.hazard_label='리스테리아' and h.load_batch='2026Q3'"
q("tr_n", f"select count(*), count(*) filter (where judge_result='검출') {TR}")
q("tr_train_code_source", f"select train_code_source, count(*) {TR} group by 1 order by 2 desc")
q("tr_code_sample", f"select prdlst_code, train_prdlst_code, train_prdlst_nm, train_prdlst_code_2, mapped_prdlst_code, train_code_source {TR} limit 5")
q("tr_codelen", f"select length(prdlst_code), length(train_prdlst_code), count(*) {TR} group by 1,2 order by 3 desc")
q("tr_old_new_pairs", f"select left(prdlst_code,5), left(train_prdlst_code,5), train_code_source, count(*) {TR} and prdlst_code ~ '^C0[12]' group by 1,2,3 order by 4 desc")
q("tr_new_group", f"select left(train_prdlst_code,5), train_prdlst_nm, (prdlst_code ~ '^C0[12]') old, count(*) {TR} and train_prdlst_code ~ '^C03' group by 1,2,3 order by 4 desc")
q("tr_prefix1", f"select left(prdlst_code,3), count(*) {TR} group by 1 order by 2 desc limit 30")
q("tr_dup", f"select dup_count, count(*) {TR} group by 1 order by 1")
q("tr_splore", f"select splore_cnt, count(*) {TR} group by 1 order by 1")
q("tr_item", f"select expr_iem_cnt, count(*) {TR} group by 1 order by 1")
q("tr_addr_source", f"select addr_source, count(*) {TR} group by 1 order by 2 desc")
q("tr_date_basis", f"select date_basis, geo_route, count(*) {TR} group by 1,2 order by 3 desc")
q("tr_date_range", f"select min(mnfctur_de_or_fallback), max(mnfctur_de_or_fallback) {TR}")
q("tr_aw", f"select aw_match_level, count(*) {TR} group by 1 order by 2 desc")
q("fb_addr_source", f"select addr_source, geo_route, count(*), count(*) filter (where judge_result='검출') {FB} group by 1,2 order by 3 desc")
q("fb_date_range", f"select min(mnfctur_de_or_fallback), max(mnfctur_de_or_fallback), min(reqest_de), max(reqest_de) {FB}")
q("q3_addr_source", f"select addr_source, count(*), count(*) filter (where judge_result='검출') {Q3} group by 1 order by 2 desc")
q("q3_in_export", f"select count(*), count(*) filter (where judge_result='검출') {Q3} and exists (select 1 from {E} e where e.lims_data_key=h.lims_data_key)")
q("q3_reqest", f"select min(reqest_de), max(reqest_de) {Q3}")
conn.rollback(); conn.close()
save("s08_train", out)

# 읽기 전용: 원천별 리스테리아 label 행 - 시험항목명 분포, 기준 날짜 범위·결측, 연도별, 비식품 제외, 판정 가능 여부, 날짜 컬럼 품질
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from dbc import connect, save
conn = connect(); cur = conn.cursor()
out = {}
def q(name, sql):
    cur.execute(sql); r = cur.fetchall(); out[name] = r
    print(name, r if len(r) < 25 else (len(r), r[:25])); return r
L = "'리스테리아'"
SRC = {  # 원천: (테이블, 시험항목 컬럼, 기준 날짜 컬럼, 품목코드 컬럼, 비식품 정규식)
 "m": ("ba_data.m_org_lims_data_info", "expr_iem_nm", "reqest_de", "prdlst_code", "^F|^H|^G03000|^G04000"),
 "t": ("ba_data.t_org_lims_data_info", "expr_iem_nm", "reqest_de", "prdlst_code", "^F|^H|^R|^Q|^P|^G03000|^G04000"),
 "s": ("ba_data.s_org_lims_data_info", "test_item", "inspct_reqst_de", "prdlst_cd", "^F|^H|^G03000|^G04000"),
}
for k, (tb, item, dcol, pc, rx) in SRC.items():
    w = f"from {tb} where label={L}"
    q(f"{k}_n", f"select count(*), count(*) filter (where {dcol} is null), min({dcol}), max({dcol}) {w}")
    q(f"{k}_items", f"select {item}, count(*) {w} group by 1 order by 2 desc")
    q(f"{k}_year", f"select extract(year from {dcol})::int, count(*) {w} group by 1 order by 1")
    q(f"{k}_codeexcl", f"select count(*) filter (where coalesce({pc},'') ~ '{rx}'), count(*) filter (where {pc} is null) {w}")
    q(f"{k}_codeexcl_prefix", f"select left({pc},1), count(*) {w} and coalesce({pc},'') ~ '{rx}' group by 1 order by 2 desc")
    q(f"{k}_judgeable", f"""select coalesce({pc},'') ~ '{rx}' excl, ba_data.jz_judgeable(result_value::text) ok, count(*) {w} group by 1,2 order by 1,2""")
# 날짜 컬럼 품질(위해요소 label 행 기준): 식약처 rcept_de·mnfctur_de·reqest_de, 수입 rcept_de·shipng_de·inspct_reqst_de
for k, tb, cols in [("m", "ba_data.m_org_lims_data_info", ["rcept_de", "mnfctur_de", "reqest_de"]),
                    ("s", "ba_data.s_org_lims_data_info", ["rcept_de", "shipng_de", "inspct_reqst_de"]),
                    ("t", "ba_data.t_org_lims_data_info", ["rcept_de", "mnfctur_de", "reqest_de"])]:
    for c in cols:
        q(f"date_{k}_{c}", f"""select count(*), count(*) filter (where {c} is null), min({c}), max({c}),
            count(*) filter (where {c} < '1990-01-01'), count(*) filter (where {c} > '2026-11-20'),
            percentile_disc(0.001) within group (order by {c}), percentile_disc(0.999) within group (order by {c})
            from {tb} where label={L}""")
    q(f"date_{k}_mnf_lowyears", f"select extract(year from {cols[1]})::int, count(*) from {tb} where label={L} and {cols[1]} < '2010-01-01' group by 1 order by 1")
    q(f"date_{k}_mnf_highyears", f"select extract(year from {cols[1]})::int, count(*) from {tb} where label={L} and {cols[1]} > '2026-11-20' group by 1 order by 1")
q("k_n", f"select count(*), count(*) filter (where mnfctur_de is null), min(mnfctur_de), max(mnfctur_de) from ba_data.k_org_lims_data_info where label={L}")
q("k_year", f"select extract(year from mnfctur_de)::int, count(*) from ba_data.k_org_lims_data_info where label={L} group by 1 order by 1")
q("k_values", f"select result_value, judge_result, count(*) from ba_data.k_org_lims_data_info where label={L} group by 1,2 order by 3 desc limit 10")
q("k_judgeable", f"select ba_data.jz_judgeable(result_value::text), count(*) from ba_data.k_org_lims_data_info where label={L} group by 1")
q("k_registry_in", "select count(*) from staging_data.lims_hazard_registry where src_table like '%k_org%'")
conn.rollback(); conn.close()
save("s06_source", out)

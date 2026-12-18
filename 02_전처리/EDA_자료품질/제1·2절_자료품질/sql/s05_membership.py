# 읽기 전용: 하자드 테이블(리스테리아)·병합 자료·모델팀 표의 키를 서버측 커서로 내려받아 로컬에서 대조(무거운 EXISTS 대신)
import sys, os, collections; sys.path.insert(0, os.path.dirname(__file__))
from dbc import connect, save
conn = connect()
def fetch(sql, name):
    rows = []
    with conn.cursor(name=name) as c:
        c.itersize = 50000; c.execute(sql)
        for r in c: rows.append(r)
    print(name, len(rows), flush=True); return rows
L = "'리스테리아'"
hz = fetch(f"select lims_data_key, load_batch, geo_route, judge_result, addr_source, dup_count, mnfctur_de_or_fallback, cntc_sys_key2, reqest_de from staging_data.hazard_preprocessed_data where hazard_label={L}", "hz")
mm = fetch(f"select lims_data_key, judge_result, dup_count, coalesce(mnfctur_de, shipng_de, reqest_de), reqest_de from staging_data.lims_hazard_merged where hazard_label={L}", "mm")
q3 = fetch(f"select lims_data_key, judge_result, dup_count, coalesce(mnfctur_de, shipng_de, reqest_de), reqest_de from staging_data.lims_hazard_merged_2026q3 where hazard_label={L}", "q3")
sm = fetch(f"select lims_seq::text, rcept_no, judge_result, dup_count, inspct_reqst_de from staging_data.s_lims_hazard_merged where hazard_label={L}", "sm")
tk = fetch(f"select lims_data_key, ba_data.jz_judgeable(result_value::text) from ba_data.t_org_lims_data_info where label={L}", "tk")
ek = fetch("select lims_data_key from staging_data.export_body_listeria", "ek")
conn.rollback(); conn.close()
MM = {r[0]: r for r in mm}; Q3 = {r[0]: r for r in q3}; SM = {r[0]: r for r in sm}; SMR = {r[1] for r in sm}
TK = {r[0] for r in tk}; EK = {r[0] for r in ek}
out = {}
C = collections.Counter
out["hz_by_src(load_batch,in_m,in_q3,in_s_seq,in_t,geo_route)->[n,검출]"] = [list(k) + v for k, v in sorted(
    {k: v for k, v in ((k, [0, 0]) for k in [])}.items())]
agg = collections.defaultdict(lambda: [0, 0])
for r in hz:
    k = (str(r[1]), r[0] in MM, r[0] in Q3, r[0] in SM, r[0] in TK, r[2])
    agg[k][0] += 1; agg[k][1] += (r[3] == '검출')
out["hz_by_src(load_batch,in_m,in_q3,in_s_seq,in_t,geo_route)->[n,검출]"] = [[*k, *v] for k, v in sorted(agg.items())]
out["hz_overseas_cntc_in_s_rcept"] = C((str(r[1]), r[7] in SMR) for r in hz if r[2] == 'overseas').most_common()
HZ = {r[0] for r in hz}
# 병합 자료 중 하자드 테이블에 없는 것
agg2 = collections.defaultdict(lambda: [0, 0, 0])
for r in mm:
    k = (r[0] in TK, r[0] in HZ, str(r[3])[:10] < '2015-01-01' if r[3] else None)
    agg2[k][0] += 1; agg2[k][1] += (r[1] == '검출'); agg2[k][2] += int(r[2])
out["mm(in_t,in_hz,date<2015)->[n,검출,sum_dup]"] = [[*k, *v] for k, v in sorted(agg2.items(), key=str)]
out["mm_totals"] = [len(mm), sum(int(r[2]) for r in mm), sum(r[1] == '검출' for r in mm)]
out["mm_m_only"] = [sum(1 for r in mm if r[0] not in TK), sum(int(r[2]) for r in mm if r[0] not in TK), sum(r[1] == '검출' for r in mm if r[0] not in TK)]
out["mm_t_only"] = [sum(1 for r in mm if r[0] in TK), sum(int(r[2]) for r in mm if r[0] in TK), sum(r[1] == '검출' for r in mm if r[0] in TK)]
out["mm_judge"] = C(str(r[1]) for r in mm).most_common()
out["mm_date_range_m"] = [min(str(r[3]) for r in mm if r[0] not in TK and r[3]), max(str(r[3]) for r in mm if r[0] not in TK and r[3]),
                          min(str(r[4]) for r in mm if r[0] not in TK), max(str(r[4]) for r in mm if r[0] not in TK)]
out["mm_not_in_hz_dates"] = C(str(r[3])[:4] for r in mm if r[0] not in HZ).most_common()
out["mm_not_in_hz_reqest_month"] = C(str(r[4])[:7] for r in mm if r[0] not in HZ).most_common(20)
out["q3_totals"] = [len(q3), sum(int(r[2]) for r in q3), sum(r[1] == '검출' for r in q3), sum(r[0] in MM for r in q3), sum(r[0] in HZ for r in q3)]
out["q3_reqest_range"] = [min(str(r[4]) for r in q3), max(str(r[4]) for r in q3)]
out["sm_totals"] = [len(sm), sum(int(r[3]) for r in sm), sum(r[2] == '검출' for r in sm), sum(r[0] in HZ for r in sm)]
out["t_keys"] = [len(TK), sum(1 for r in tk if r[1]), sum(k in MM for k in TK), sum(k in HZ for k in TK), sum(k in EK for k in TK)]
# 학습 자료(첫 적재분 ∩ 모델팀 표)
tr = [r for r in hz if r[1] is None and r[0] in EK]
out["train_n"] = [len(tr), sum(r[3] == '검출' for r in tr), sum(r[0] in TK for r in tr), sum(r[0] in MM for r in tr)]
fb = [r for r in hz if r[1] is None]
out["fb_not_in_mm"] = C((r[2], r[0] in Q3) for r in fb if r[0] not in MM).most_common()
save("s05_membership", out)
for k, v in out.items(): print(k, v, flush=True)

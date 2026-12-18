# 읽기 전용: 하자드 테이블 첫 적재분과 현재 병합 자료(lims_hazard_merged)의 키 차이 내역 - 원본(m_org) 존재·의뢰번호 대응, 통합망 91건 주소 출처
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
hz = fetch(f"select lims_data_key, load_batch, geo_route, addr_source, splore_reqest_no, inspct_instt_code from staging_data.hazard_preprocessed_data where hazard_label={L}", "hz")
mm = fetch(f"select lims_data_key, splore_reqest_no, inspct_instt_code, coalesce(mnfctur_de, shipng_de, reqest_de)::text, reqest_de::text, dup_count from staging_data.lims_hazard_merged where hazard_label={L}", "mm")
mo = fetch(f"select lims_data_key, splore_reqest_no, inspct_instt_code from ba_data.m_org_lims_data_info where label={L}", "mo")
tk = fetch(f"select lims_data_key from ba_data.t_org_lims_data_info where label={L}", "tk")
conn.rollback(); conn.close()
MM = {r[0]: r for r in mm}; HZ = {r[0]: r for r in hz}; MO = {r[0]: r for r in mo}; TK = {r[0] for r in tk}
out = {}
C = collections.Counter
hz_only = [r for r in hz if r[0] not in MM]
out["hz_not_in_mm"] = [len(hz_only), sum(r[0] in MO for r in hz_only), C(str(r[5])[:4] for r in hz_only).most_common(5)]
mm_only = [r for r in mm if r[0] not in HZ and r[0] not in TK]
def bucket(r):
    d = r[3]
    if d is None: return '기준일 없음'
    if d < '2015-01-01': return '기준일 2015-01-01 전'
    if d > '2026-09-30': return '기준일 2026-09-30 뒤'
    return '기간 안'
out["mm_not_in_hz_bucket"] = C(bucket(r) for r in mm_only).most_common()
# 기간 안인 병합 행이 하자드 테이블 행과 같은 (검사기관, 의뢰번호)를 가지는지
hz_req = {(r[5], r[4]) for r in hz}
inper = [r for r in mm_only if bucket(r) == '기간 안']
out["mm_inperiod_same_req_in_hz"] = [len(inper), sum((r[2], r[1]) in hz_req for r in inper), C(str(r[2])[:4] for r in inper).most_common(5)]
mm_req = {(r[2], r[1]) for r in mm}
out["hz_only_same_req_in_mm"] = [len(hz_only), sum((r[5], r[4]) in mm_req for r in hz_only)]
out["t91_addr_source"] = C((r[3], r[2]) for r in hz if r[0] in TK).most_common()
save("s12_keydiff", out)
for k, v in out.items(): print(k, v)

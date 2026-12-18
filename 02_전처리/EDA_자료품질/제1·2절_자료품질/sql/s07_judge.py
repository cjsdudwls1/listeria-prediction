# 읽기 전용: 리스테리아 결과값 표기 유형([표 11])·판정 순서별 행수([표 14]) - 원천별, 비식품 제외 후 label 행 기준
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from dbc import connect, save
conn = connect(); cur = conn.cursor()
out = {}
def q(name, sql):
    cur.execute(sql); r = cur.fetchall(); out[name] = r
    print(name, r if len(r) < 40 else (len(r), r[:40])); return r
NEG = r"([불붊붏붉블뷸]\s*[검겁]\s*[출춤츨츌축걸추불]|검출\s*한계|[음움옴]\s*[성섬식상]|미검출|합격|표준\s*이하|흡광도|집락없음)"
STEP2 = r"([불붊붏붉블뷸]\s*[검겁]\s*[출춤츨츌축걸추불]|검출\s*한계|검출\s*안\s*됨|검출되지\s*않음|미검출)"
SRC = {"m": ("ba_data.m_org_lims_data_info", "prdlst_code", "^F|^H|^G03000|^G04000"),
       "t": ("ba_data.t_org_lims_data_info", "prdlst_code", "^F|^H|^R|^Q|^P|^G03000|^G04000"),
       "s": ("ba_data.s_org_lims_data_info", "prdlst_cd", "^F|^H|^G03000|^G04000")}
for k, (tb, pc, rx) in SRC.items():
    base = f"""with b as (select result_value::text rv, ba_data.jz_norm(result_value::text) v0,
                  btrim(regexp_replace(ba_data.jz_norm(result_value::text), '\([^)]*\)', ' ', 'g')) v,
                  ba_data.jz_judgeable(result_value::text) ok, ba_data.jz_num(result_value::text,'micro') x,
                  ba_data.jz_judge(result_value::text,'micro',NULL) j
               from {tb} where label='리스테리아' and coalesce({pc},'') !~ '{rx}'),
        c as (select *, case when not ok then '0 판정 불가'
                          when v is null or v = '' then '9 빈 값(판정 가능)'
                          when v ~ '(부적합|양성|의심|장출)' or v ~* '(TNTC|positive)' then '1 양성 계열'
                          when regexp_replace(v, '{STEP2}', ' ', 'g') ~ '검출' then '2 검출 표기'
                          when v ~ '{NEG}' or v ~* 'negative' then '3 불검출·음성 표기'
                          when v ~ '[0-9]' then '4 숫자 표기'
                          else '5 기타 문자' end typ,
                     case when not ok then 0
                          when v is null or v = '' then -1
                          when v ~ '(부적합|양성|의심|장출)' or v ~* '(TNTC|positive)' then 1
                          when regexp_replace(v, '{STEP2}', ' ', 'g') ~ '검출' then 2
                          when x > 0 then 3 else 4 end step
              from b)"""
    q(f"{k}_types", base + " select typ, count(*), count(*) filter (where j='검출') from c group by 1 order by 1")
    q(f"{k}_type_examples", base + """ select typ, rv, cnt from (select typ, rv, count(*) cnt, row_number() over (partition by typ order by count(*) desc) rn
                                       from c group by 1,2) z where rn <= 6 order by typ, cnt desc""")
    q(f"{k}_steps", base + " select step, count(*), count(*) filter (where j='검출') from c group by 1 order by 1")
    q(f"{k}_step_examples", base + """ select step, rv, cnt from (select step, rv, count(*) cnt, row_number() over (partition by step order by count(*) desc) rn
                                       from c where step in (1,2,3) group by 1,2) z where rn <= 8 order by step, cnt desc""")
    q(f"{k}_n_distinct_items_norm", f"select count(distinct expr) from (select {'test_item' if k=='s' else 'expr_iem_nm'} expr from {tb} where label='리스테리아') z")
# 판정 view 행수와 판정 결과(제외 규칙 적용 전 view 그대로)
for v in ("m_lims_listeria_judge", "t_lims_listeria_judge", "s_lims_listeria_judge"):
    q(f"view_{v}", f"select judge_result, count(*) from ba_data.{v} group by 1 order by 1")
# 오타성 표기('볼검출' 등)와 학습 라벨 차이 점검용: 검출 판정 중 불검출류 오타 의심 값
q("m_typo_check", """select result_value, count(*) from ba_data.m_org_lims_data_info where label='리스테리아'
   and ba_data.jz_judge(result_value::text,'micro',NULL)='검출' and result_value ~ '(볼|불|뷸|붊)' group by 1 order by 2 desc limit 20""")
conn.rollback(); conn.close()
save("s07_judge", out)

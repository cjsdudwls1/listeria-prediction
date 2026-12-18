# 읽기 전용: 판정 표준 함수 정의(jz_*) 조회
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from dbc import connect, save
conn = connect(); cur = conn.cursor()
cur.execute("""select p.proname, pg_get_functiondef(p.oid) from pg_proc p join pg_namespace n on n.oid=p.pronamespace
 where n.nspname='ba_data' and p.proname like 'jz%' order by 1""")
r = cur.fetchall()
conn.rollback(); conn.close()
save("s03_funcs", r)
for n, d in r: print('=====', n); print(d)

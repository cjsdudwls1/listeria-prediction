# 읽기 전용: information_schema 로 원천·등록표·병합·판정 view 테이블 찾기
import sys; sys.path.insert(0, __import__('os').path.dirname(__file__))
from dbc import connect, save
conn = connect(); cur = conn.cursor()
cur.execute("""select table_schema, table_name, table_type from information_schema.tables
 where table_name ~ '(org_lims|collect_insp|hazard|registry|merged|judge|listeria|lims)' order by 1,2""")
t = cur.fetchall()
cur.execute("""select table_schema, table_name from information_schema.views
 where table_schema not in ('pg_catalog','information_schema') order by 1,2""")
v = cur.fetchall()
conn.rollback(); conn.close()
save("s01_schema", {"tables": t, "views": v})
for r in t: print(r)
print('--- views', len(v))
for r in v: print(r)

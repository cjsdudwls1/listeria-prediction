from pathlib import Path
import sys, psycopg
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[5]   # 묶음 뿌리(리스테리아 폴더)
sys.stdout.reconfigure(encoding="utf-8")
e = dotenv_values(str(ROOT / '.env'))
with psycopg.connect(host=e["DB_HOST"], port=e.get("DB_PORT") or 5432, dbname=e["DB_NAME"], user=e["DB_USER"],
                     password=e["DB_PASSWORD"], sslmode=e.get("DB_SSLMODE") or "prefer", connect_timeout=8,
                     options="-c default_transaction_read_only=on") as c:
    with c.cursor() as cur:
        for sch, tb in [("ba_data", "t_prdlst_cl"), ("ba_data_info", "korea_region_code"), ("ba_data_info", "nation_code")]:
            cur.execute("select column_name, data_type from information_schema.columns where table_schema=%s and table_name=%s order by ordinal_position", (sch, tb))
            print(sch, tb, cur.fetchall())
            cur.execute("select obj_description((quote_ident(%s)||'.'||quote_ident(%s))::regclass, 'pg_class')", (sch, tb))
            print("  comment:", cur.fetchone())

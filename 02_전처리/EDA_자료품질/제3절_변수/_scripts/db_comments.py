# 읽기 전용 SELECT 만 실행(카탈로그 코멘트 조회). 접속 정보는 출력하지 않음. 결과는 _src/db_comments.json 으로 저장.
from pathlib import Path
import sys, json, psycopg
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[4]   # 묶음 뿌리(리스테리아 폴더)
sys.stdout.reconfigure(encoding="utf-8")
e = dotenv_values(str(ROOT / '.env'))
TABLES = [("api_data_info", "kma_asos_daily_info"), ("api_data_info", "nas_agri_weather_daily_info"),
          ("api_data_info", "keco_airkorea_fine_dust_info"), ("api_data_info", "soil_ph_info"),
          ("api_data_info", "global_weather_info"), ("api_data_info", "global_soil_ph"),
          ("api_data_info", "kma_ground_obs_station_info"), ("api_data_info", "nas_agri_weather_obs_station"),
          ("api_data_info", "keco_airkorea_obs_station"), ("api_data_info", "kma_sigungu_point"),
          ("ba_data", "t_aw_cl"), ("ba_data", "t_prdlst_cl"), ("ba_data_info", "korea_region_code"),
          ("ba_data_info", "nation_code"), ("staging_data", "export_body_listeria")]
SQL_T = """select obj_description(c.oid, 'pg_class') from pg_class c join pg_namespace n on n.oid = c.relnamespace
           where n.nspname = %s and c.relname = %s"""
SQL_C = """select a.attname, format_type(a.atttypid, a.atttypmod), col_description(c.oid, a.attnum)
           from pg_attribute a join pg_class c on c.oid = a.attrelid join pg_namespace n on n.oid = c.relnamespace
           where n.nspname = %s and c.relname = %s and a.attnum > 0 and not a.attisdropped order by a.attnum"""
out = {}
try:
    with psycopg.connect(host=e["DB_HOST"], port=e.get("DB_PORT") or 5432, dbname=e["DB_NAME"], user=e["DB_USER"],
                         password=e["DB_PASSWORD"], sslmode=e.get("DB_SSLMODE") or "prefer", connect_timeout=8,
                         options="-c default_transaction_read_only=on -c statement_timeout=60000") as c:
        with c.cursor() as cur:
            for s, t in TABLES:
                key = f"{s}.{t}"
                try:
                    cur.execute(SQL_T, (s, t)); r = cur.fetchone()
                    cur.execute(SQL_C, (s, t)); cols = cur.fetchall()
                    out[key] = {"table_comment": r[0] if r else None,
                                "columns": [{"name": a, "type": b, "comment": cm} for a, b, cm in cols]}
                    print(key, "칼럼", len(cols))
                except Exception as ex:
                    print(key, "실패:", type(ex).__name__, str(ex).splitlines()[0][:150]); c.rollback()
except Exception as ex:
    print("접속 실패:", type(ex).__name__)
json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False, indent=1)

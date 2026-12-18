"""기상 원천 칼럼 코멘트 읽기(SELECT 만, 읽기 전용) — 변수 한글 이름의 출처."""
from pathlib import Path
import sys, json, psycopg
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[5]   # 묶음 뿌리(리스테리아 폴더)
sys.stdout.reconfigure(encoding="utf-8")
e = dotenv_values(str(ROOT / '.env'))
want = {
    ("api_data_info", "kma_asos_daily_info"): ["avg_ta", "max_ta", "min_ta", "avg_ws", "max_ws", "sum_sshr", "sum_gsr",
                                              "avg_cm5_te", "avg_cm10_te", "avg_cm20_tes", "avg_cm30_te", "max_ws1_sin",
                                              "max_ws1_cos", "avg_rhm", "avg_td"],
    ("api_data_info", "nas_agri_weather_daily_info"): ["rn", "soil_temp", "soil_wt", "temp", "hum", "srqty"],
    ("api_data_info", "keco_airkorea_fine_dust_info"): ["no2_value", "co_value", "so2_value"],
}
out = {}
with psycopg.connect(host=e["DB_HOST"], port=e.get("DB_PORT") or 5432, dbname=e["DB_NAME"], user=e["DB_USER"],
                     password=e["DB_PASSWORD"], sslmode=e.get("DB_SSLMODE") or "prefer", connect_timeout=8,
                     options="-c default_transaction_read_only=on") as c:
    with c.cursor() as cur:
        for (sch, tb), cols in want.items():
            cur.execute("""select a.attname, col_description(a.attrelid, a.attnum)
                           from pg_attribute a join pg_class t on t.oid=a.attrelid join pg_namespace n on n.oid=t.relnamespace
                           where n.nspname=%s and t.relname=%s and a.attnum>0 and not a.attisdropped""", (sch, tb))
            m = dict(cur.fetchall())
            cur.execute("select obj_description((quote_ident(%s)||'.'||quote_ident(%s))::regclass, 'pg_class')", (sch, tb))
            tc = cur.fetchone()[0]
            out[f"{sch}.{tb}"] = {"table_comment": tc, **{col: m.get(col, "<칼럼 없음>") for col in cols}}
print(json.dumps(out, ensure_ascii=False, indent=1))
json.dump(out, open(str(Path(__file__).resolve().parents[1]) + "/labels/weather_col_comments.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

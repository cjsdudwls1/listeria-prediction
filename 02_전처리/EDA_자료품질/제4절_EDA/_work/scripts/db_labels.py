"""코드 이름표 읽기(SELECT 만, 읽기 전용 트랜잭션) — t_prdlst_cl·korea_region_code·nation_code."""
from pathlib import Path
import sys, datetime, json, psycopg
import pandas as pd
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[5]   # 묶음 뿌리(리스테리아 폴더)
sys.stdout.reconfigure(encoding="utf-8")
OUT = str(Path(__file__).resolve().parents[1]) + "/labels"
e = dotenv_values(str(ROOT / '.env'))
Q = {
    "t_prdlst_cl": "select prdlst_cd, kor_nm, lv, hrnk_prdlst_cd, htrk_prdlst_cd, vald_begn_dt, vald_end_dt, use_yn from ba_data.t_prdlst_cl",
    "korea_region_code": "select legal_dong_code, legal_dong_nm, level, molit_use_yn, status, use_at from ba_data_info.korea_region_code",
    "nation_code": "select alpha_3, alpha_2, name_ko, name_en from ba_data_info.nation_code",
}
meta = {"queried_at": datetime.datetime.now().isoformat(timespec="seconds"), "tables": {}}
with psycopg.connect(host=e["DB_HOST"], port=e.get("DB_PORT") or 5432, dbname=e["DB_NAME"], user=e["DB_USER"],
                     password=e["DB_PASSWORD"], sslmode=e.get("DB_SSLMODE") or "prefer", connect_timeout=8,
                     options="-c default_transaction_read_only=on") as c:
    with c.cursor() as cur:
        for name, sql in Q.items():
            cur.execute(sql)
            cols = [d.name for d in cur.description]
            df = pd.DataFrame(cur.fetchall(), columns=cols)
            df.to_csv(f"{OUT}/{name}.csv", index=False, encoding="utf-8-sig")
            meta["tables"][name] = {"sql": sql, "rows": len(df)}
            print(name, df.shape)
json.dump(meta, open(f"{OUT}/labels_meta.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# -*- coding: utf-8 -*-
"""db_extract_q3.py — 3분기(기준일 2026-07-01 ~ 09-30) 시료 표(0-1)에 필요한 DB 원자료를 읽기 전용으로 받는다.

목적
  패키지 0-1 시료 규칙(단계0_코드사본/0-1/lst/samples.py `load_nation_sources` 247~269줄, INPUTS 56~67줄)이 읽는
  나라 코드 원천 2표는 패키지에 없다(03/데이터_출처표.md 101~102줄). 학습 때와 같은 표·칼럼·조건
  (01_소스코드/configs/s0_db_extract.json 1·2번 표)으로 지금 DB 에서 다시 받는다. 받는 방식(같은 트랜잭션 count 대조,
  numeric→float64, 로컬 정렬, 덮어쓰기 금지, json 메타) = 01_소스코드/scripts/s0_db_extract.py `fetch_table` 그대로
  (sec12/sql/dbc.py 가 불러 둔 같은 함수 — `dbc.ex.fetch_table`).
입력
  - DB(읽기 전용 세션, SELECT 만, TEMP·서버 객체 없음): sec12/sql/dbc.py connect() — 접속 정보는 출력·저장 안 함
  - 3분기 시료(확정 사항 1): q3pkg/리스테리아_test_2026Q3_규칙재현.parquet(19,270행) — 키 대조용
  - 패키지 samples.parquet·excluded_rows.parquet — 첫 적재분 키(676,150 + 370) 대조용
출력(q3pkg/q3/raw/, 이미 있으면 멈춤)
  - s_org_lims_data_info_listeria.parquet/.json        ← ba_data.s_org_lims_data_info (label='리스테리아')
  - hazard_preprocessed_data_nation.parquet/.json      ← ready_data.hazard_preprocessed_data (hazard_label='리스테리아') — 학습 때 표
  - hazard_preprocessed_data_nation_staging.parquet/.json ← staging_data.hazard_preprocessed_data (같은 칼럼·조건)
      — 규칙재현 parquet 의 원천 표(q3pkg/src/repro_sql.py). ready_data 에 3분기 키가 없을 때 쓰기 위해 함께 받음
  - nation_code_now.parquet/.json                      ← ba_data_info.nation_code (지금 값 — 패키지 추출본과 대조만, 시료 표엔 패키지 것을 씀)
  - db_extract_q3_report.json: 3분기·첫 적재분 키가 각 hazard 표에 있는 수, 두 hazard 표 값 차이, 해외 행 원천 칸 채움 수,
      cntc_sys_key2 → s_org 연결 수, 패키지 nation_code 와 지금 표 차이
확정 사항: (1) 3분기 원자료 = 규칙재현 parquet. 나머지(2~5)는 이 단계와 무관.
실행(이 PC): py -3 -X utf8 -E -P <리스테리아>/q3pkg/q3/db_extract_q3.py
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]   # 묶음 뿌리(리스테리아 폴더)

SQL_DIR = ROOT / 'sec12/sql'
Q3 = ROOT / 'q3pkg'
PKG = Q3 / "pkg" / "리스테리아_기술검증_제출패키지"
OUT = Q3 / "q3" / "raw"
Q3_RAW = Q3 / "리스테리아_test_2026Q3_규칙재현.parquet"
S01 = PKG / "03_학습검증평가데이터_분할정보" / "inputs_root" / "s0" / "0-1" / "apply"
NC_PKG = PKG / "03_학습검증평가데이터_분할정보" / "data_root" / "리스테리아ML2" / "data" / "추출_20261107" / "nation_code.parquet"
CHUNK = 100_000

sys.path.insert(0, str(SQL_DIR))
import pyarrow.parquet as pq  # noqa: E402

import dbc  # noqa: E402   connect() = s0_db_extract.connect(읽기 전용 세션 확인)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

NATION_COLS = ["lims_data_key", "hazard_label", "cntc_sys_key2", "prdctn_nation_code", "orgplce_nation_code",
               "import_nation_code"]
# configs/s0_db_extract.json 1·2·3번 표와 같은 칼럼·조건(표 이름만 staging 추가·nation_code 이름 바꿈)
SPECS = [
    {"name": "s_org_lims_data_info_listeria", "table": "ba_data.s_org_lims_data_info",
     "columns": ["lims_seq", "rcept_no", "label", "mnf_nation_cd", "mnf_nation_nm"], "where": "label = '리스테리아'",
     "plan": "부록 A-2 해외 나라 코드 1순위 mnf_nation_cd — configs/s0_db_extract.json 1번 표와 같음"},
    {"name": "hazard_preprocessed_data_nation", "table": "ready_data.hazard_preprocessed_data",
     "columns": NATION_COLS, "where": "hazard_label = '리스테리아'",
     "plan": "부록 A-2 2~4순위 + cntc_sys_key2 — configs/s0_db_extract.json 2번 표와 같음(학습 때 표)"},
    {"name": "hazard_preprocessed_data_nation_staging", "table": "staging_data.hazard_preprocessed_data",
     "columns": NATION_COLS, "where": "hazard_label = '리스테리아'",
     "plan": "같은 칼럼·조건, 규칙재현 parquet 의 원천 표(3분기 키가 ready_data 에 없을 때 대신 씀)"},
    {"name": "nation_code_now", "table": "ba_data_info.nation_code", "columns": None, "where": None,
     "plan": "지금 nation_code — 패키지 추출본(2026-11-07)과 대조만"},
]


def md5_file(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch_all() -> dict:
    for s in SPECS:
        for suf in (".parquet", ".json", ".parquet.part"):
            if (OUT / f"{s['name']}{suf}").exists():
                raise SystemExit(f"이미 있는 파일 — 덮지 않음: {s['name']}{suf}")
    ex = dbc.ex
    ex.CODE_MD5 = md5_file(Path(ex.__file__))         # fetch_table 메타 칸(s0_db_extract.main 이 정하는 값)
    spec_txt = json.dumps(SPECS, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ex.CONFIG_MD5 = hashlib.md5(spec_txt).hexdigest()
    (OUT / "db_extract_q3_specs.json").write_text(json.dumps(SPECS, ensure_ascii=False, indent=1), encoding="utf-8")
    conn = dbc.connect()
    metas = {}
    try:
        for s in SPECS:
            dbcols = [c for c, _ in ex.db_columns(conn, s["table"])]
            cols = dbcols if s["columns"] is None else s["columns"]
            miss = [c for c in cols if c not in dbcols]
            if miss:
                raise SystemExit(f"{s['table']}: DB 에 없는 칼럼 {miss}")
            m = ex.fetch_table(conn, s, cols, OUT, CHUNK)
            if not m["rows_match"]:
                raise SystemExit(f"{s['name']}: 행 수가 DB count 와 다름")
            print(f"받음 {s['name']}: {m['rows']:,}행 · md5 {m['parquet_md5']} · {m['seconds']}초", flush=True)
            metas[s["name"]] = {k: m[k] for k in ("table", "where", "rows", "db_count", "parquet_md5", "started_at")}
    finally:
        conn.rollback()
        conn.close()
    return metas


def col(t, c):
    return t.column(c).to_pylist()


def report(metas: dict) -> dict:
    q3 = pq.read_table(Q3_RAW, columns=["lims_data_key", "src_route"])
    q3k = col(q3, "lims_data_key")
    q3r = dict(zip(q3k, col(q3, "src_route")))
    first = set(col(pq.read_table(S01 / "samples.parquet", columns=["lims_data_key"]), "lims_data_key"))
    first |= set(col(pq.read_table(S01 / "excluded_rows.parquet", columns=["lims_data_key"]), "lims_data_key"))
    rep = {"fetched": metas, "q3_rows": len(q3k), "first_load_keys": len(first),
           "q3_keys_in_first_load": len(set(q3k) & first)}
    s_org = pq.read_table(OUT / "s_org_lims_data_info_listeria.parquet")
    rc = Counter(col(s_org, "rcept_no"))
    so_pairs = {(a, b) for a, b in zip(col(s_org, "rcept_no"), col(s_org, "mnf_nation_cd"))}
    multi = Counter(a for a, _ in so_pairs)
    rep["s_org"] = {"rows": s_org.num_rows, "rcept_no_unique": len(rc),
                    "rcept_no_with_2plus_nations": sum(1 for v in multi.values() if v > 1)}
    tabs = {}
    for name in ("hazard_preprocessed_data_nation", "hazard_preprocessed_data_nation_staging"):
        t = pq.read_table(OUT / f"{name}.parquet")
        keys = col(t, "lims_data_key")
        dup = sum(1 for v in Counter(keys).values() if v > 1)
        rows = {k: r for k, r in zip(keys, zip(*(col(t, c) for c in NATION_COLS[2:])))}
        tabs[name] = rows
        q3_in = [k for k in q3k if k in rows]
        ov_in = [k for k in q3_in if q3r[k] == "overseas"]
        fill = {c: sum(1 for k in ov_in if rows[k][i + 1] is not None)
                for i, c in enumerate(NATION_COLS[3:])}
        link = sum(1 for k in ov_in if rows[k][0] is not None and rows[k][0] in rc)
        rep[name] = {"rows": t.num_rows, "dup_keys": dup, "q3_keys_present": len(q3_in),
                     "q3_keys_missing": len(q3k) - len(q3_in),
                     "q3_missing_by_route": dict(Counter(q3r[k] for k in q3k if k not in rows)),
                     "q3_overseas_present": len(ov_in), "q3_overseas_filled": fill,
                     "q3_overseas_cntc_sys_key2_in_s_org": link,
                     "first_load_keys_present": len(first & rows.keys())}
    a, b = tabs["hazard_preprocessed_data_nation"], tabs["hazard_preprocessed_data_nation_staging"]
    common = a.keys() & b.keys()
    diff = Counter()
    for k in common:
        for i, c in enumerate(NATION_COLS[2:]):
            if a[k][i] != b[k][i]:
                diff[c] += 1
    rep["ready_vs_staging"] = {"common_keys": len(common), "only_ready": len(a.keys() - b.keys()),
                               "only_staging": len(b.keys() - a.keys()), "value_diff_by_col": dict(diff),
                               "q3_common": len(set(q3k) & common)}
    nc_pkg = pq.read_table(NC_PKG)
    nc_now = pq.read_table(OUT / "nation_code_now.parquet")
    try:
        same = (nc_pkg.column_names == nc_now.column_names
                and nc_pkg.sort_by([(c, "ascending") for c in nc_pkg.column_names]).equals(
                    nc_now.sort_by([(c, "ascending") for c in nc_now.column_names])))
    except Exception as e:   # 정렬 못 하는 칼럼 자료형 등 — 대조만 못 한 것으로 적음
        same = f"대조 못 함({type(e).__name__})"
    rep["nation_code"] = {"package_md5": md5_file(NC_PKG), "package_rows": nc_pkg.num_rows, "now_rows": nc_now.num_rows,
                          "same_columns": nc_pkg.column_names == nc_now.column_names, "same_table_sorted": same,
                          "note": "시료 표에는 패키지 nation_code(2026-11-07 추출본)를 씀 — 이 표는 대조만"}
    pick = ("hazard_preprocessed_data_nation" if rep["hazard_preprocessed_data_nation"]["q3_keys_missing"] == 0
            else "hazard_preprocessed_data_nation_staging"
            if rep["hazard_preprocessed_data_nation_staging"]["q3_keys_missing"] == 0 else None)
    rep["hazard_for_q3"] = pick
    rep["hazard_for_q3_note"] = ("3분기 시료 표(samples_q3.py --hazard)에 쓸 표: 학습 때 표(ready_data)가 3분기 키를 전부 가지면 그것,"
                                 " 아니면 staging_data(규칙재현 원천). 둘 다 모자라면 None — 결정 필요")
    return rep


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    metas = fetch_all()
    rep = report(metas)
    rep["seconds"] = round(time.time() - t0, 1)
    (OUT / "db_extract_q3_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str),
                                                   encoding="utf-8")
    print(json.dumps({k: v for k, v in rep.items() if k != "fetched"}, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())

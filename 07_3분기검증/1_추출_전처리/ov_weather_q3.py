# -*- coding: utf-8 -*-
"""ov_weather_q3.py — 해외 나라 일별 기상(1차 = DB 값만)·해외 SPI 를 use_end 2026-09-30 까지 다시 만들고 06-30 까지 대조.

목적
  패키지의 해외 기상 표·해외 SPI 표는 2026-06-30 에서 끝남(configs/s0_4_weather_overseas.json periods.use_end). 3분기 쌍은
  window 가 09-30 까지 가므로, 표가 없으면 lst/windows.py `_gather`("표 밖 날짜 = NaN")로 조용히 결측이 됨 → 늘려야 함.
  원천 추출본(03/data_root/데이터/추출_20261107/global_weather_info.parquet)은 09-30 까지 값이 있음.
따르는 코드(고치지 않고 불러 씀)
  - 해외 기상: 01_소스코드/scripts/s0_4_weather_overseas.py `main_db_only`(243~300줄)와 같은 순서 —
      ow.load_cfg → periods(use_end 만 바꾼 설정 사본, 메모리에서) → ow.read_gwi(nations 없음 = DB 나라 전부, 패키지 run_meta 와 같음)
      → ow.db_info → start = db_start 최솟값 → ow.db_only_table(gwi, targets, start, use_end) → 스크립트의 write_table
  - 해외 SPI: 01_소스코드/scripts/s0_4_spi.py `main` 의 '5) 해외'(303~311줄)·'6) 저장' 해외 부분 그대로 —
      DailyCube.from_long(sgg, date, rain) → cube.start == rain_start 확인 → sp.spi_from_rain(P, start, n, fit_start, fit_end, half)
      → 스크립트의 long_frame·write_parquet. 감마 적합 기간·묶음·months 는 configs/s0_4_spi.json 그대로(fit_end 2026-06-30 유지).
  - 국내 기상·SPI·토양은 다시 만들지 않음(패키지 표가 이미 10월까지) — 3분기 window 기간의 빈 칸 수만 셈.
입력: --pkg(패키지 뿌리) · --use-end(기본 2026-09-30)
출력(--out, 새 폴더): 해외_나라_일별_기상_1차_q3.parquet · SPI_해외_q3.parquet · ov_weather_q3_report.json
  (06-30 까지 패키지 표와 칸마다 같은지, 07-01 ~ use_end 변수별 값 있는 칸 수, 국내 표 3분기 window 빈 칸 수)
확정 사항: (5) 실행 = GPU 서버(CPU 만 씀). 이 단계는 시료·정답을 읽지 않음.
실행: <venv>/bin/python -X utf8 q3/ov_weather_q3.py --pkg <work>/pkg/리스테리아_기술검증_제출패키지 --out <work>/out/ov
로컬 실행(run_local.py 가 부름 — 2026-12-01 로컬용으로 맞춤, 서버 원본은 q3_server_backup/): --min-ram-gb 만 더함
  (lst.resources 가용 RAM 바닥값 15GiB → 이 값, 디스크 10GiB 그대로 — 계산 불변, 쓴 값은 보고서 resources 에 적음).
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import sys
import time
from pathlib import Path

WINDOW_FROM = "2026-03-07"   # 3분기 가장 이른 S(d 07-01·h 60 → 03-14) − 이동평균 7일


def _load_script(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def say(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def frame_diff(a, b, keys, tol: float = 1e-9) -> dict:
    """같은 열·같은 키 정렬 뒤 칸마다 비교(NaN = NaN 같음). 실수 칸은 바이트 같음(identical)과 |차이| ≤ tol(ok) 둘 다 적음
    (SPI 감마 계산은 배열 길이·라이브러리판에 따라 마지막 자리(1e-13 수준)가 다를 수 있음 — 로컬 시험에서 확인)."""
    import numpy as np

    a = a.sort_values(keys).reset_index(drop=True)
    b = b.sort_values(keys).reset_index(drop=True)
    out = {"rows": [len(a), len(b)], "columns_same": list(a.columns) == list(b.columns)}
    if len(a) != len(b):
        out["identical"] = out["ok"] = False
        return out
    diff, within = {}, True
    for c in a.columns:
        x, y = a[c].to_numpy(), b[c].to_numpy() if c in b.columns else None
        if y is None:
            diff[c] = "b 에 없음"
            within = False
            continue
        if x.dtype.kind == "f" or y.dtype.kind == "f":
            x, y = x.astype(np.float64), y.astype(np.float64)
            bad = ~((x == y) | (np.isnan(x) & np.isnan(y)))
            if bad.any():
                nan_mis = int((np.isnan(x) != np.isnan(y)).sum())
                both = bad & ~np.isnan(x) & ~np.isnan(y)
                mx = float(np.abs(x[both] - y[both]).max()) if both.any() else 0.0
                diff[c] = {"n": int(bad.sum()), "nan_mismatch": nan_mis, "max_abs": mx}
                within &= nan_mis == 0 and mx <= tol
        else:
            bad = np.array([not (p == q or (p is None and q is None) or (p != p and q != q)) for p, q in zip(x, y)])
            if bad.any():
                diff[c] = {"n": int(bad.sum())}
                within = False
    out["value_diff"] = diff
    out["identical"] = out["columns_same"] and not diff
    out[f"within_abs_{tol:g}"] = out["columns_same"] and within
    out["ok"] = out[f"within_abs_{tol:g}"]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pkg", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--use-end", default="2026-09-30")
    ap.add_argument("--min-ram-gb", type=float, help="가용 RAM 바닥값(GiB) — 주면 패키지 15 대신 이 값(로컬 16GB PC)")
    a = ap.parse_args(argv)
    pkg = Path(a.pkg).resolve()
    code = pkg / "01_소스코드"
    d03 = pkg / "03_학습검증평가데이터_분할정보"
    data_root, inputs_root = d03 / "data_root", d03 / "inputs_root"
    mw = _load_script(code / "scripts" / "s0_4_weather_overseas.py", "s0_4_weather_overseas_pkg")   # lst = 01_소스코드/lst
    ms = _load_script(code / "scripts" / "s0_4_spi.py", "s0_4_spi_pkg")
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq

    ow, cf = mw.ow, mw.cf
    sp, DailyCube, day = ms.sp, ms.DailyCube, ms.day
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"결과 폴더가 비어 있지 않음(덮어쓰기 금지): {out}")
    out.mkdir(parents=True, exist_ok=True)
    from lst.resources import check_resources   # 01_소스코드/lst(위 스크립트가 sys.path 에 넣음) — 패키지 스크립트와 같은 바닥값

    rs_mod = sys.modules[check_resources.__module__]
    floor = {"package_min_available_ram_gb": rs_mod.MIN_AVAILABLE_RAM_GB, "used_min_available_ram_gb": None,
             "min_free_disk_gb": rs_mod.MIN_FREE_DISK_GB}
    if a.min_ram_gb is not None:              # 로컬(16GB PC): 바닥값만 낮춤 — 계산 불변
        rs_mod.MIN_AVAILABLE_RAM_GB = a.min_ram_gb
        floor["used_min_available_ram_gb"] = a.min_ram_gb
    rep = {"use_end": a.use_end, "resources": {**check_resources(out), **floor}}

    # ---------------- 해외 기상(main_db_only 순서)
    cfg0 = ow.load_cfg(code / "configs" / "s0_4_weather_overseas.json")
    cfg = copy.deepcopy(dict(cfg0))
    cfg["periods"] = dict(cfg["periods"])
    rep["use_end_package"] = cfg["periods"]["use_end"]
    cfg["periods"]["use_end"] = a.use_end
    p = ow.periods_of(cfg)
    p.check()
    gwi_path = data_root / cfg["inputs"]["global_weather_info"]
    rep["global_weather_info_md5"] = cf.file_md5(gwi_path)
    gwi = ow.read_gwi(gwi_path)
    targets = sorted(gwi["alpha_3"].unique().tolist())
    info = ow.db_info(gwi)
    start = info["db_start"].min()
    rep["db_last_day_min_max"] = [str(info["db_end"].min().date()), str(info["db_end"].max().date())]
    rep["nations_db_end_before_use_end"] = sorted(info.index[info["db_end"] < pd.Timestamp(a.use_end)].tolist())
    say(f"DB 값만: 나라 {len(targets)}, 날짜 {start.date()} ~ {p.use_end}")
    t = ow.db_only_table(gwi, targets, start, p.use_end)
    desc = ow.column_descriptions_db_only()
    meta = {"description": "해외 나라 일자료표(단계 0-4, DB 값만) — 패키지 s0_4_weather_overseas.py --db-only 와 같은 함수, "
                           f"use_end 만 {rep['use_end_package']} → {a.use_end}(3분기 예측용)",
            "columns": desc, "mode": "db_only", "same_as_1st": True,
            "date_range": [str(start.date()), p.use_end.isoformat()]}
    f_ov = out / "해외_나라_일별_기상_1차_q3.parquet"
    mw.write_table(t, f_ov, {**meta, "table": "1차 — DB 값만(3분기용 연장)"})
    pkg_ov = inputs_root / "s0" / "0-4_weather_overseas" / "해외_나라_일별_기상_1차.parquet"
    old = pq.read_table(pkg_ov).to_pandas()
    new = pq.read_table(f_ov).to_pandas()
    cut = pd.Timestamp(rep["use_end_package"]).date()
    rep["overseas_weather_le_package_end"] = frame_diff(new[new["date"] <= cut], old, ["alpha_3", "date"])
    q = new[(new["date"] > cut)]
    rep["overseas_weather_after_package_end"] = {
        "rows": int(len(q)), "nations": int(q["alpha_3"].nunique()),
        "non_null_cells": {c: int(q[c].notna().sum()) for c in ow.CAL_VARS},
        "nations_all_nan_rain": sorted(q.groupby("alpha_3")["rain"].apply(lambda s: s.isna().all()).pipe(
            lambda s: s[s].index.tolist()))}
    say(f"해외 기상 06-30 까지: 바이트 같음 {rep['overseas_weather_le_package_end']['identical']} · "
        f"|차이| ≤ 1e-9 {rep['overseas_weather_le_package_end']['ok']}")

    # ---------------- 해외 SPI(s0_4_spi.py 5)·6) 해외 부분)
    scfg = cf.load_config(code / "configs" / "s0_4_spi.json", ms.SCHEMA)
    fit_start, fit_end, rain_start = day(scfg["fit_start"]), day(scfg["fit_end"]), day(scfg["rain_start"])
    half = scfg["pool_half_days"]
    var_of = {3: "spi3", 6: "spi6"}
    ovr = new[["alpha_3", "sgg", "date", "rain"]].copy()
    if (ovr["sgg"] != "OV" + ovr["alpha_3"]).any():
        raise ValueError("해외 표 sgg 가 'OV'+alpha_3 가 아닌 행")
    cube = DailyCube.from_long(ovr, "sgg", "date", ["rain"])
    if cube.start != rain_start:
        raise ValueError(f"해외 강수 첫 날 {np.datetime64(cube.start, 'D')} ≠ rain_start {scfg['rain_start']}")
    a3_of = dict(zip(ovr["sgg"], ovr["alpha_3"]))
    P_ov = cube.values[:, :, 0]
    ov = {n: sp.spi_from_rain(P_ov, cube.start, n, fit_start, fit_end, half) for n in scfg["months"]}
    fit_txt = f"감마 적합 기간 {scfg['fit_start']} ~ {scfg['fit_end']}"
    f_spi = out / "SPI_해외_q3.parquet"
    ms.write_parquet(f_spi, ms.long_frame("sgg", list(cube.units), cube.start,
                                          {var_of[n]: ov[n].spi for n in scfg["months"]}, extra={"alpha_3": a3_of}), {
        "description": "해외 SPI(관측·예보 같은 값) — 패키지 s0_4_spi.py 해외 부분과 같은 함수·설정, 입력 = 3분기용으로 늘린 "
                       f"해외 나라 일별 기상표 rain({a.use_end} 까지), {fit_txt}",
        "columns": {v: f"{v.upper()} 우리 식, {fit_txt}" for v in ("spi3", "spi6")}})
    spi_new = pq.read_table(f_spi).to_pandas()
    spi_old = pq.read_table(inputs_root / "s0" / "0-4_spi" / "SPI_해외_0-4.parquet").to_pandas()
    rep["spi_overseas_le_package_end"] = frame_diff(spi_new[spi_new["date"] <= cut], spi_old, ["sgg", "date"])
    qs = spi_new[spi_new["date"] > cut]
    rep["spi_overseas_after_package_end"] = {"rows": int(len(qs)),
                                             "non_null": {c: int(qs[c].notna().sum()) for c in ("spi3", "spi6")}}
    say(f"해외 SPI 06-30 까지: 바이트 같음 {rep['spi_overseas_le_package_end']['identical']} · "
        f"|차이| ≤ 1e-9 {rep['spi_overseas_le_package_end']['ok']}")

    # ---------------- 국내 표: 3분기 window 기간 빈 칸 수(다시 만들지 않음)
    lo, hi = pd.Timestamp(WINDOW_FROM).date(), pd.Timestamp(a.use_end).date()
    dom = {}
    for name, rel, ucol in (("domestic_weather", "s0/0-4_v2/시군구_일별_기상_0-4_합본.parquet", "sgg_code"),
                            ("spi_domestic_obs", "s0/0-4_spi/SPI_국내_관측_0-4.parquet", "sgg_code"),
                            ("spi_domestic_fc", "s0/0-4_spi/SPI_국내_예보_0-4.parquet", "sgg_code")):
        df = pq.read_table(inputs_root / rel).to_pandas()
        dmax = df["date"].max()
        w = df[(df["date"] >= lo) & (df["date"] <= hi)]
        vals = [c for c in df.columns if c not in (ucol, "date") and df[c].dtype.kind == "f"]
        dom[name] = {"date_max": str(dmax), "units": int(df[ucol].nunique()), "window_rows": int(len(w)),
                     "window_nan_cells": {c: int(w[c].isna().sum()) for c in vals}}
    rep["domestic_tables_window"] = {"window": [str(lo), str(hi)], **dom}
    rep["outputs_md5"] = {f.name: cf.file_md5(f) for f in (f_ov, f_spi)}
    (out / "ov_weather_q3_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str),
                                                   encoding="utf-8")
    ok = rep["overseas_weather_le_package_end"]["ok"] and rep["spi_overseas_le_package_end"]["ok"]
    print("결론:", "06-30 까지 패키지 해외 기상·SPI 와 칸마다 같음(|차이| ≤ 1e-9, 결측 위치 같음)" if ok
          else "06-30 까지 다른 칸이 있음 — 보고서 확인")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

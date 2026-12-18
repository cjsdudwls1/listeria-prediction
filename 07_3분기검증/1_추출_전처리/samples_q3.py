# -*- coding: utf-8 -*-
"""samples_q3.py — 3분기 시료 표(패키지 samples.parquet 과 같은 17칸)를 패키지 0-1 규칙 함수 그대로 만든다.

목적
  패키지 01_소스코드/단계0_코드사본/0-1 의 시료 규칙(RR1~RR8·운영 단위 칼럼)을 고치지 않고 불러 3분기 시료 표를 만든다.
  원래 스크립트(0-1/scripts/s0_1_samples.py)는 RR2 요약 csv·§3 기록값과 다르면 멈추고(176~188줄) 시군구를 미리 만든
  `시료_시군구.parquet` 에서만 읽으므로(155~160줄), 같은 함수를 같은 순서로 부르는 감싸개를 여기 둔다.
  흐름 = s0_1_samples.py `_run` 147~200줄 + `_apply` 236~254줄 순서 그대로:
    S.read_parquet → S.check_no_empty_strings → S.prepare_basic → (시군구) → S.rr2_mask → S.nation_maps·
    S.load_nation_sources → CountryPolygons.from_geojson → S.load_sgg02 → Region·load_mapping → S.coord_countries_for →
    S.apply_rr1 → S.build_samples(설정 nation_sources = configs/s0_1_samples.json) → Writer.parquet(d = date32)
  국내 시군구(3분기 행은 `시료_시군구.parquet` 에 없음) = 패키지 자료준비_코드/02_전처리/02_시군구_배정.py
    의 `assign_sgg`(221~240줄 load_mapping, 372줄 assign_sgg) 를 그대로 부름. 02 main() 이 시료 파일 국내 행 전부를 한 번에
    넘기므로(규칙 4c 의 '다른 시료' = 같이 넘긴 행) 기본은 첫 적재분 국내 행 + 3분기 국내 행을 함께 넘기고 3분기 행 결과만 씀
    (--no-ref-first 이면 3분기 행만 — 두 결과가 다른 행 수는 늘 기록). 못 정한 행 = RR2(02 규칙 5: 학습에서 제외)와 같은 처리,
    사유 = 02 `drop_reason`(A~D), 그 밖이면 '기타:<근거>' 로 적음(멈추지 않음 — 확정 사항 4 '사유별 기록').

모드
  --mode verify : 첫 적재분(서버 자료 뿌리의 listeria_data.parquet 676,520행)에 같은 함수를 돌려 패키지
      samples.parquet(676,150행)·excluded_rows.parquet(370행)·12_incomplete_months.json 과 키·값 대조.
      (A) 시군구 = 서버 `시료_시군구.parquet`(원래 스크립트와 같은 입력) → 대조
      (B) 시군구 = 02 규칙으로 다시 배정(3분기와 같은 경로) → `시료_시군구.parquet` sgg_code·RR2 행과 대조 + 표 대조
      원래 스크립트의 멈춤 점검(RR2 요약 csv·§3 기록값)도 그대로 돌려 결과를 적음.
  --mode q3     : 3분기 시료(규칙재현 parquet 19,270행) → <out>/samples_q3.parquet(17칸) + 제외 행·사유·셈.
입력(경로 인자, 서버에서 읽기만): --raw(시료 25칸) · --first-raw(첫 적재분 listeria_data.parquet) · --sgg-file(시료_시군구.parquet) ·
  --xlsx(시군구_코드_대응표.xlsx) · --s-org · --hazard(나라 코드 원천 2표) · --pkg(패키지 뿌리: 02 규칙 파일·법정동 표·RR2 요약 csv·
  nation_code·나라 경계·0-1 설정·samples.parquet·dl_preprocessor.json)
출력(--out 아래 새 폴더, 덮어쓰기 금지)
  verify: verify_<A|B>/samples.parquet·excluded_rows.parquet·10_rr_table.csv … + verify_report.json
  q3    : samples_q3.parquet · excluded_rows_q3.parquet(lims_data_key·rule·detail) · 10_rr_table_q3.csv · 10_nation_source_usage_q3.csv ·
          10_rr4_rows_q3.csv · sgg_assign_q3.csv(3분기 국내 행 원래 코드 → sgg·근거) · sgg_unassigned_summary_q3.csv ·
          q3_report.json(행 수·월·경로·제외 사유별·새 범주 수·좌표 자료형 영향)
확정 사항: (1) 원자료 = 규칙재현 parquet · (3) 번호표에 없는 시군구·품목 코드는 여기서 빼지 않고 수만 기록(예측 때 0) ·
  (4) 덜 찬 달 규칙 안 씀(12_incomplete_months 는 만들지 않음), 시료 규칙에서 빠지는 행은 사유별 기록 · (5) 실행 = GPU 서버.
구현 세부(이 감싸개가 정한 것 — 보고에 적음)
  - 3분기 lat·lon 은 학습 시료 파일과 같은 float32 로 바꿔 씀(--coord-dtype, 학습 파일 lat·lon = float). float64 로 정한 좌표 나라와
    다른 해외 행 수를 기록.
  - 3분기 키가 첫 적재분 키와 겹치면 멈춤.
실행(서버, run_server.sh 가 부름): <venv>/bin/python -X utf8 q3/samples_q3.py --mode verify|q3 ...
로컬 실행(run_local.py 가 부름 — 2026-12-01 로컬용으로 맞춤, 서버 원본은 q3_server_backup/)
  - 시군구 대응표 xlsx 대신 --pair-lookup(local/data/sgg_pair_lookup.parquet = 학습 시료 (10자리 코드, 주소) 짝 → 패키지 시군구).
    02 의 대응표 자리(mapping)에는 짝 표의 needs_override 짝만 폐지코드_대응표 꼴 {(c10, 주소): 시군구} 로 넣음
    (local/scripts/x02_sgg.py (c): 이 mapping 으로 02 assign → 첫 적재분 국내 628,869행 패키지와 같음·RR2 361행 같음).
    verify (B)·apply_rr1(RR1)은 이 mapping 을 씀.
  - q3 국내 시군구: 첫 적재분 국내 행 + 3분기 국내 행 한 묶음을 02 assign 에 넘기되 대응표 자리 = 짝 표 mapping(needs_override
    155짝 — 첫 적재분에서 서버 xlsx 와 같은 결과, x02 (c)). 서버판(xlsx 한 묶음)과 같은 경로: 대응표가 맡던 3,016행이 코드를 갖고
    규칙 4c 도로명 색인에 들어감(빈 대응표로 돌리면 이 행들이 색인에서 빠져 새 짝 4c 결과가 서버와 달라질 수 있음 — 2026-12-01 고침).
    학습 짝은 짝 표의 시군구(None = 학습 때도 RR2) — 한 묶음 결과와 다른 학습 짝 행이 있으면 멈춤(서버는 한 묶음 결과를 쓰므로
    정의가 갈림 → 사용자 판단). 빈 대응표 한 묶음·3분기만 묶음과 다른 행 수는 참고로 기록.
  - 범위: verify 의 시군구 대조((A)·(B))는 짝 표·시료_시군구가 패키지 정답으로 만든 표라 처음부터 같음 — 3분기 새 짝 경로의
    증거가 아님. 새 짝 쪽 근거 = q3 보고 sgg_lookup_rule(빈 대응표 묶음과의 차이)·sgg_mapping_premise(대응표가 첫 적재분
    짝에만 걸린다는 전제 — 로컬은 xlsx 가 없어 미확인).
  - --min-ram-gb: 0-1 사본 lst.resources 의 가용 RAM 바닥값(15GiB)을 이 값으로 바꿔 검사(디스크 10GiB 는 그대로) —
    계산은 안 바뀜(패키지 검증용/run_low_ram.py 와 같은 방식). 쓴 값은 보고서 resources 에 적음.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from collections import Counter
from pathlib import Path


def _load_script(path: Path, name: str):
    """패키지 스크립트를 모듈로 불러옴(main 은 안 돔) — 그 스크립트가 자기 lst(0-1 사본)를 sys.path 에 넣음."""
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def say(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def md5_file(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def pkg_paths(pkg: Path) -> dict:
    code = pkg / "01_소스코드"
    d = pkg / "03_학습검증평가데이터_분할정보" / "data_root" / "리스테리아ML2" / "data"
    s01 = pkg / "03_학습검증평가데이터_분할정보" / "inputs_root" / "s0" / "0-1" / "apply"
    return {
        "script01": code / "단계0_코드사본" / "0-1" / "scripts" / "s0_1_samples.py",
        "config01": code / "단계0_코드사본" / "0-1" / "configs" / "s0_1_samples.json",
        "sgg02": code / "자료준비_코드" / "리스테리아ML2" / "notebook" / "02_시군구_배정.py",
        "krc": d / "raw" / "raw_korea_region_code.parquet",
        "rr2_summary": d / "중간" / "시군구_미배정_삭제행_요약.csv",
        "nation_code": d / "추출_20261107" / "nation_code.parquet",
        "ne": d / "외부_수집" / "축사" / "ne_10m_admin_0_countries_v5.1.2.geojson",
        "samples": s01 / "samples.parquet",
        "excluded": s01 / "excluded_rows.parquet",
        "incomplete": s01 / "12_incomplete_months.json",
        "rr_table": s01 / "10_rr_table.csv",
        "prep": pkg / "02_학습모델파일" / "3-0-LSTM" / "inputs_refit" / "dl_preprocessor.json",
    }


# ---------------------------------------------------------------- 표 대조(키 정렬 뒤 칼럼마다)
def compare_parquet(a: Path, b: Path, key: str = "lims_data_key") -> dict:
    import pyarrow.parquet as pq

    ta, tb = pq.read_table(a), pq.read_table(b)
    out = {"rows": [ta.num_rows, tb.num_rows], "columns_same": ta.column_names == tb.column_names,
           "schema_same": ta.schema.remove_metadata().equals(tb.schema.remove_metadata()),
           "md5_same": md5_file(a) == md5_file(b)}
    ka, kb = set(ta.column(key).to_pylist()), set(tb.column(key).to_pylist())
    out.update({"only_a": len(ka - kb), "only_b": len(kb - ka), "only_a_sample": sorted(ka - kb)[:5],
                "only_b_sample": sorted(kb - ka)[:5]})
    common = pa_filter_sort(ta, ka & kb, key), pa_filter_sort(tb, ka & kb, key)
    diff = {}
    for c in ta.column_names:
        if c not in tb.column_names:
            diff[c] = "b 에 없음"
            continue
        x, y = common[0].column(c), common[1].column(c)
        if x.type != y.type:
            x, y = x.cast("string"), y.cast("string")
        if x.equals(y):
            continue
        xs, ys = x.to_pylist(), y.to_pylist()
        n = sum(1 for p, q in zip(xs, ys) if not (p == q or (p != p and q != q)))
        if n:
            ex = next((k, p, q) for k, p, q in zip(common[0].column(key).to_pylist(), xs, ys)
                      if not (p == q or (p != p and q != q)))
            diff[c] = {"n": n, "example": [str(v) for v in ex]}
    out["value_diff"] = diff
    out["identical"] = (out["columns_same"] and not out["only_a"] and not out["only_b"] and not diff
                        and out["rows"][0] == out["rows"][1])
    return out


def pa_filter_sort(t, keys: set, key: str):
    import pyarrow as pa
    import pyarrow.compute as pc

    m = pc.is_in(t.column(key), value_set=pa.array(sorted(keys), type=t.column(key).type))
    return t.filter(m).sort_by([(key, "ascending")])


# ---------------------------------------------------------------- 02 규칙 배정
def assign_02(sgg02, region, mapping, c10: list, addr: list) -> tuple[list, list, dict]:
    codes, how, info = sgg02.assign_sgg(c10, addr, region=region, mapping=mapping, with_reason=True)
    bad = {c for c in codes if c is not None and c not in region.targets}
    if bad:
        raise AssertionError(f"02 규칙 대상 밖 코드: {sorted(bad)[:5]}")
    return codes, how, info


def drop_code(sgg02, region, c10, addr, how) -> str:
    try:
        return sgg02.drop_reason(region, c10, addr, how)
    except ValueError:
        return "기타:" + str(how)


def load_pair_lookup(path) -> tuple[dict, tuple]:
    """sgg_pair_lookup.parquet → ({(c10, 주소): 행}, 02 load_mapping 꼴 (unk, abol)). abol = needs_override 짝만
    (빈 대응표 규칙 결과와 패키지 시군구가 다른 짝 = 원래 대응표가 맡던 짝). local/scripts/x02_sgg.py mapping_from_lookup 과 같음."""
    import pyarrow.parquet as pq

    lk, abol = {}, {}
    for r in pq.read_table(path).to_pylist():
        k = (r["legal_dong_code"], r["addr"])
        if k in lk:
            raise ValueError("짝 표 키 중복")
        lk[k] = r
        if r["needs_override"]:
            if r["sgg_code"] is None:
                raise ValueError("None 으로 바꿔야 하는 짝 — 대응표 꼴로 못 담음")
            abol[k] = r["sgg_code"]
    return lk, ({}, abol)


# ---------------------------------------------------------------- 공통 조립(_run·_apply 순서)
class Ctx:
    def __init__(self, a):
        self.a = a
        self.P = pkg_paths(Path(a.pkg))
        self.m01 = _load_script(self.P["script01"], "s0_1_samples_pkg")      # lst = 0-1 사본
        # s0_1_samples.py 126줄과 같은 자원 바닥값(가용 RAM 15GB·디스크) — 무거운 읽기 전에, 결과 폴더(없으면 가장 가까운 상위)로
        chk = Path(a.out)
        while not chk.exists():
            chk = chk.parent
        rs = sys.modules[self.m01.check_resources.__module__]          # 0-1 사본 lst.resources
        self.ram_floor = {"package_min_available_ram_gb": rs.MIN_AVAILABLE_RAM_GB, "used_min_available_ram_gb": None,
                          "min_free_disk_gb": rs.MIN_FREE_DISK_GB}
        if a.min_ram_gb is not None:                                    # 로컬(16GB PC): 바닥값만 낮춤, 계산 불변
            rs.MIN_AVAILABLE_RAM_GB = a.min_ram_gb
            self.ram_floor["used_min_available_ram_gb"] = a.min_ram_gb
        self.resources = {**self.m01.check_resources(chk), **self.ram_floor}
        self.S, self.fd, self.C = self.m01.S, self.m01.fd, self.m01.C
        self.cfg = self.m01.load_apply_config(self.P["config01"])            # nation_sources 등(담당자 확인본)
        S = self.S
        self.nc = S.read_parquet(self.P["nation_code"])
        self.s_org = S.read_parquet(a.s_org)
        self.hazard = S.read_parquet(a.hazard)
        self.polys = self.m01.CountryPolygons.from_geojson(self.P["ne"])
        self.sgg02 = S.load_sgg02(self.P["sgg02"])
        self.region = self.sgg02.Region(str(self.P["krc"]))
        self.lookup = None
        if a.pair_lookup:                                                # 로컬: 짝 표 → 대응표 꼴(needs_override 짝)
            self.lookup, self.mapping = load_pair_lookup(a.pair_lookup)
        else:
            self.mapping = self.sgg02.load_mapping(str(a.xlsx))
        self.krc = S.read_parquet(self.P["krc"], columns=["legal_dong_code", "legal_dong_nm", "molit_use_yn", "level",
                                                          "lat", "lon"])

    def build(self, s, sgg_map, rr2, dom_sgg):
        S = self.S
        nsrc = S.load_nation_sources(s["lims_data_key"], self.hazard, self.s_org)
        ov0 = (s["src_route"] == "overseas").to_numpy()
        cc = S.coord_countries_for(s, ov0, self.polys)
        rr1 = S.apply_rr1(s, cc, self.sgg02, self.region, self.mapping, self.krc, dom_sgg)
        b = S.build_samples(s, cc, rr1, rr2, sgg_map, nsrc, self.cfg["nation_sources"], self.nc)
        return b, cc, rr1

    def write(self, out: Path, b, suffix: str = "") -> None:
        W = self.m01.Writer(out)
        W.parquet(f"samples{suffix}.parquet", b.table)
        W.parquet(f"excluded_rows{suffix}.parquet", b.excluded)
        W.csv(f"10_rr_table{suffix}.csv", b.rr_table)
        W.csv(f"10_nation_source_usage{suffix}.csv", b.nation_usage)
        W.csv(f"10_rr4_rows{suffix}.csv", b.rr4_rows)
        W.csv(f"10_rr7_by_year{suffix}.csv", b.rr7_by_year)
        W.csv(f"11_counts_after_rules{suffix}.csv", self.S.post_counts(b.table))


def new_dir(p: Path) -> Path:
    if p.exists() and any(p.iterdir()):
        raise FileExistsError(f"결과 폴더가 비어 있지 않음(덮어쓰기 금지): {p}")
    p.mkdir(parents=True, exist_ok=True)
    return p


# ---------------------------------------------------------------- verify
def run_verify(a) -> int:
    X = Ctx(a)                      # 패키지 0-1 스크립트를 먼저 불러 스레드 환경변수가 numpy 보다 앞서게
    import pandas as pd
    S, P = X.S, X.P
    out = new_dir(Path(a.out))
    rep = {"mode": "verify", "resources": X.resources, "inputs_md5": {k: md5_file(Path(v)) for k, v in
                                            (("raw", a.raw), ("sgg_file", a.sgg_file), ("xlsx", a.xlsx),
                                             ("pair_lookup", a.pair_lookup), ("s_org", a.s_org), ("hazard", a.hazard))
                                            if v},
           "sgg_mapping_source": "pair_lookup(needs_override 짝)" if X.lookup is not None else "xlsx"}
    say("첫 적재분 읽기·prepare_basic(s0_1_samples.py 150~153줄)")
    raw = S.read_parquet(a.raw)
    n_cols = raw.shape[1]
    S.check_no_empty_strings(raw, [c for c in raw.columns if raw[c].dtype == object])
    s = S.prepare_basic(raw)
    del raw
    sgg_t = S.read_parquet(a.sgg_file, columns=["lims_data_key", "sgg_code", "lat", "lon"])
    if sgg_t["lims_data_key"].duplicated().any() or sgg_t["sgg_code"].isna().any():
        raise ValueError("시료_시군구 키 중복·sgg_code 결측")
    sgg_map_A = sgg_t.set_index("lims_data_key")["sgg_code"]
    basic = S.basic_counts(s, n_cols, len(sgg_t))
    rep["basic_counts_match"] = bool(basic["match"].all())
    rr2 = S.rr2_mask(s, set(sgg_t["lims_data_key"]))
    rr2_t = S.rr2_check(s, rr2, pd.read_csv(P["rr2_summary"], encoding="utf-8-sig", dtype={"원래_시군구코드": str}))
    rep["rr2_vs_summary_match"] = bool(rr2_t["match"].all())
    keep0 = ~rr2
    t3 = S.split_count_table(s.loc[keep0, "d"], s.loc[keep0, "y"], s.loc[keep0, "src_route"], X.fd.RECORDED_COUNTS)
    rep["split_counts_match"] = bool(t3["match"].all())

    say("(B) 02 규칙으로 국내 시군구 다시 배정(3분기와 같은 경로)")
    dom = (s["src_route"] == "domestic").to_numpy()
    c10 = [None if v is None or v != v else str(v) for v in s.loc[dom, "legal_dong_code"].tolist()]
    addr = s.loc[dom, "addr"].tolist()
    codes, how, info = assign_02(X.sgg02, X.region, X.mapping, c10, addr)
    keys_dom = s.loc[dom, "lims_data_key"].to_numpy()
    sgg_B = pd.Series([c for c in codes if c is not None],
                      index=[k for k, c in zip(keys_dom, codes) if c is not None])
    a_al, b_al = sgg_map_A.sort_index(), sgg_B.sort_index()
    rep["sgg02_reassign"] = {
        "assign_info": info, "assigned": int(len(sgg_B)), "sgg_file_rows": int(len(sgg_map_A)),
        "same_keys": bool(a_al.index.equals(b_al.index)),
        "same_codes": bool(a_al.index.equals(b_al.index) and (a_al.to_numpy() == b_al.to_numpy()).all()),
        "unassigned_by_reason": dict(Counter(drop_code(X.sgg02, X.region, c, ad, hw)
                                             for c, ad, hw, cd in zip(c10, addr, how, codes) if cd is None))}
    rr2_B = S.rr2_mask(s, set(sgg_B.index))
    rep["sgg02_reassign"]["rr2_same"] = bool((rr2_B == rr2).all())

    for tag, smap, r2 in (("A", sgg_map_A, rr2), ("B", sgg_B, rr2_B)):
        say(f"({tag}) 시료 표 조립(build_samples) → 패키지 samples.parquet 대조")
        b, _, _ = X.build(s, smap, r2, sgg_t)
        d = new_dir(out / f"verify_{tag}")
        X.write(d, b)
        inc_t, inc = S.incomplete_months(b.table)
        pkg_inc = json.loads(P["incomplete"].read_text(encoding="utf-8"))["incomplete"]
        rep[f"verify_{tag}"] = {
            "samples": compare_parquet(d / "samples.parquet", P["samples"]),
            "excluded": compare_parquet(d / "excluded_rows.parquet", P["excluded"]),
            "incomplete_months_same": inc == pkg_inc,
            "rr_table_match_all_recorded": bool(b.rr_table["match"].dropna().astype(bool).all()),
            # 2026-12-01 로컬 실행 고침: 원래 s0_1_samples.py 는 rr_table match=False 를 멈춤이 아닌 '담당자 확인' 항목으로만
            # 넘김(07_handoff 229줄)이고 패키지 10_rr_table.csv 에도 RR5·OVKOR 두 줄이 False 로 들어 있음 → 통과 조건은
            # '패키지 10_rr_table.csv 와 칸·값까지 같음'으로 둠(match=False 기록값은 정보로만 남김)
            "rr_table_same_as_package": ((d / "10_rr_table.csv").read_bytes().replace(b"\r\n", b"\n")
                                         == P["rr_table"].read_bytes().replace(b"\r\n", b"\n"))}   # 줄바꿈(CRLF/LF)만 맞춤
        say(f"  samples 같음 = {rep[f'verify_{tag}']['samples']['identical']} · excluded 같음 = "
            f"{rep[f'verify_{tag}']['excluded']['identical']}")
    # 원래 스크립트(s0_1_samples.py)의 멈춤 점검도 통과 조건에 넣음(basic_counts·RR2 요약 csv·§3 split 셈·덜 찬 달·rr_table)
    gates = {"basic_counts_match": rep["basic_counts_match"], "rr2_vs_summary_match": rep["rr2_vs_summary_match"],
             "split_counts_match": rep["split_counts_match"],
             **{f"{k}_{t}": rep[f"verify_{t}"][k] for t in ("A", "B")
                for k in ("incomplete_months_same", "rr_table_same_as_package")}}
    rep["stop_checks"] = gates
    ok = all(rep[f"verify_{t}"]["samples"]["identical"] and rep[f"verify_{t}"]["excluded"]["identical"]
             for t in ("A", "B")) and rep["sgg02_reassign"]["same_codes"] and all(gates.values())
    rep["all_identical"] = ok
    if not all(gates.values()):
        say(f"멈춤 점검 실패: {[k for k, v in gates.items() if not v]}")
    rep["sgg_scope_note"] = (
        "verify 의 시군구 대조((A) 시료_시군구·(B) 짝 표 mapping)는 두 표를 패키지 samples·excluded 정답으로 만들었으므로"
        " 처음부터 같음 — 3분기 시군구 경로의 독립 증거가 아님. 독립 검증 = RR1·나라 원천·RR3~RR8·build_samples·멈춤 점검."
        " 3분기 시군구: 학습 짝 = 짝 표 고정, 새 짝 = 02 규칙(첫 적재분+3분기 한 묶음, 대응표 자리 = 짝 표 mapping) —"
        " 새 짝 근거는 q3_report.json sgg_lookup_rule·sgg_mapping_premise")
    (out / "verify_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("결론:", "첫 적재분에 같은 함수를 돌린 결과가 패키지 samples.parquet·excluded_rows.parquet 과 키·값까지 같음"
          if ok else "다른 곳이 있음 — verify_report.json 확인")
    return 0 if ok else 1


# ---------------------------------------------------------------- q3
def run_q3(a) -> int:
    X = Ctx(a)                      # 패키지 0-1 스크립트를 먼저 불러 스레드 환경변수가 numpy 보다 앞서게
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    S, P = X.S, X.P
    out = new_dir(Path(a.out))
    rep = {"mode": "q3", "resources": X.resources, "coord_dtype": a.coord_dtype, "ref_first": a.ref_first,
           "inputs_md5": {k: md5_file(Path(v)) for k, v in (("raw", a.raw), ("first_raw", a.first_raw),
                                                             ("sgg_file", a.sgg_file), ("xlsx", a.xlsx),
                                                             ("pair_lookup", a.pair_lookup),
                                                             ("s_org", a.s_org), ("hazard", a.hazard)) if v},
           "sgg_rule": ("학습 짝 = 짝 표 시군구(한 묶음 02 결과와 다르면 멈춤) · 새 짝 = 02 규칙(대응표 자리 = 짝 표 mapping"
                        "(needs_override 짝), 참고 행 = 첫 적재분 국내 행 한 묶음 — 서버판 xlsx 한 묶음과 같은 경로)"
                        if X.lookup is not None else "02 규칙(대응표 xlsx, 첫 적재분 국내 행 한 묶음)")}
    say("3분기 시료 읽기·prepare_basic")
    raw = S.read_parquet(a.raw)
    rep["raw_rows"], rep["raw_cols"] = int(len(raw)), int(raw.shape[1])
    first_keys = set(pq.read_table(P["samples"], columns=["lims_data_key"]).column(0).to_pylist())
    first_keys |= set(pq.read_table(P["excluded"], columns=["lims_data_key"]).column(0).to_pylist())
    dup = set(raw["lims_data_key"]) & first_keys
    if dup:
        raise SystemExit(f"3분기 키가 첫 적재분 키와 겹침 {len(dup)}개(예: {sorted(dup)[:3]}) — 멈춤")
    lat64 = raw["lat"].astype(np.float64).to_numpy().copy()
    lon64 = raw["lon"].astype(np.float64).to_numpy().copy()
    if a.coord_dtype == "float32":
        raw["lat"] = raw["lat"].astype(np.float32)
        raw["lon"] = raw["lon"].astype(np.float32)
    S.check_no_empty_strings(raw, [c for c in raw.columns if raw[c].dtype == object])
    s = S.prepare_basic(raw)
    del raw
    dd = s["d"].to_numpy().astype("datetime64[D]")
    rep["d_range"] = [str(dd.min()), str(dd.max())]
    rep["d_outside_q3"] = int(((dd < np.datetime64("2026-07-01")) | (dd > np.datetime64("2026-09-30"))).sum())

    say("국내 시군구: 02 규칙(assign_sgg)")
    dom = (s["src_route"] == "domestic").to_numpy()
    c10_q = [None if v is None or v != v else str(v) for v in s.loc[dom, "legal_dong_code"].tolist()]
    addr_q = s.loc[dom, "addr"].tolist()
    keys_q = s.loc[dom, "lims_data_key"].to_numpy()
    EMPTY = ({}, {})
    # 대응표 자리: 서버 = xlsx, 로컬 = 짝 표 mapping(needs_override 짝 — 첫 적재분에서 xlsx 와 같은 결과). 빈 대응표를 쓰면
    # 대응표가 맡던 첫 적재분 3,016행이 None 이라 규칙 4c 도로명 색인에서 빠져 새 짝 결과가 서버와 달라질 수 있음.
    mp_rule = X.mapping
    codes_only, how_only, _ = assign_02(X.sgg02, X.region, mp_rule, c10_q, addr_q)
    c10_f = addr_f = None
    if a.ref_first:
        fr = S.read_parquet(a.first_raw, columns=["lims_data_key", "src_route", "legal_dong_code", "addr"])
        fr = fr[fr["src_route"] == "domestic"]
        c10_f = [None if v is None or v != v else str(v) for v in fr["legal_dong_code"].tolist()]
        addr_f = fr["addr"].tolist()
        del fr
        codes_all, how_all, info = assign_02(X.sgg02, X.region, mp_rule, c10_f + c10_q, addr_f + addr_q)
        codes, how = codes_all[len(c10_f):], how_all[len(c10_f):]
        del codes_all, how_all
        rep["sgg02_ref_rows_first_load"] = int(len(c10_f))
    else:
        codes, how, info = codes_only, how_only, None
    rep["sgg02_assign_info"] = info
    # 대응표 전제(02 assign 은 (코드, 주소)가 똑같을 때만 대응표 적용): 3분기 행 중 첫 적재분 짝이 아닌데 대응표 키에 걸린 행 수.
    # 서버(xlsx)에서는 직접 확인값, 로컬(짝 표 mapping)에서는 키가 학습 짝뿐이라 늘 0 → 원 xlsx 키 범위는 '전제 미확인'.
    unk_m, abol_m = X.mapping
    first_pairs = set(zip(c10_f, addr_f)) if c10_f is not None else None
    hit_new = sum(1 for c1, ad in zip(c10_q, addr_q)
                  if ((c1, ad) in abol_m or (ad, c1) in unk_m) and (first_pairs is None or (c1, ad) not in first_pairs))
    rep["sgg_mapping_premise"] = {
        "premise": "시군구 대응표(xlsx)는 첫 적재분 (코드, 주소) 짝에만 걸린다(3분기 새 짝에는 안 걸림)",
        "q3_rows_hit_mapping_outside_first_pairs": int(hit_new),
        "mapping_keys": {"unk": len(unk_m), "abol": len(abol_m)},
        "status": ("로컬 — 전제 미확인: 서버 xlsx·서버 02 실행 기록이 없어 원 xlsx 키 수·첫 적재분 밖 키 유무를 확인 못 함. "
                   "부분 근거: 패키지 손으로_만든_자료_재현방법.md 92줄 기록(대응표 = 시군구 000 행 1,488 + 폐지 코드 1,528 = 3,016행)"
                   " = 짝 표 needs_override 행 수 3,016(x02 (b))" if X.lookup is not None else
                   ("확인됨 — 3분기 새 짝에 걸린 대응표 키 없음" if hit_new == 0 else
                    "전제 깨짐 — 3분기 새 짝에 대응표 키가 걸림(로컬판과 결과가 다를 수 있음)"))}
    how_reason = list(how)                                       # drop_reason 에 넘길 02 근거(원문 — 한 묶음 결과)
    if X.lookup is not None:                                     # 학습 짝 → 짝 표 시군구(한 묶음 02 결과와 같아야 함)
        in_lk = [(c1, ad) in X.lookup for c1, ad in zip(c10_q, addr_q)]
        rule_codes = list(codes)

        def with_lookup(cs):
            return [X.lookup[(c1, ad)]["sgg_code"] if il else c for c, il, c1, ad in zip(cs, in_lk, c10_q, addr_q)]

        codes = with_lookup(rule_codes)
        codes_only = with_lookup(codes_only)
        how = ["학습 짝(짝 표): " + str(h) if il else h for h, il in zip(how, in_lk)]
        y_l = s.loc[dom, "y"].to_numpy()
        il_arr = np.array(in_lk, dtype=bool)
        # 참고: 빈 대응표({}, {})로 같은 묶음을 02 에 돌렸을 때(고치기 전 로컬 방식)와 다른 행 수
        emp = None
        if a.ref_first:
            emp_all, _, _ = assign_02(X.sgg02, X.region, EMPTY, c10_f + c10_q, addr_f + addr_q)
            emp = emp_all[len(c10_f):]
            del emp_all
        train_diff = int(sum(1 for r, c, il in zip(rule_codes, codes, in_lk) if il and r != c))
        rep["sgg_lookup_rule"] = {
            "rows_train_pair": int(il_arr.sum()), "rows_new_pair": int((~il_arr).sum()),
            "det_train_pair": int(y_l[il_arr].sum()), "det_new_pair": int(y_l[~il_arr].sum()),
            "distinct_new_pairs": len({(c1, ad) for c1, ad, il in zip(c10_q, addr_q, in_lk) if not il}),
            "train_pair_rows_needs_override": int(sum(1 for il, c1, ad in zip(in_lk, c10_q, addr_q)
                                                      if il and X.lookup[(c1, ad)]["needs_override"])),
            "train_pair_rows_dropped_in_lookup": int(sum(1 for il, c1, ad in zip(in_lk, c10_q, addr_q)
                                                         if il and X.lookup[(c1, ad)]["sgg_code"] is None)),
            "train_pair_rows_differ_lookup_vs_mapping_batch": train_diff,
            "new_pair_rows_unassigned": int(sum(1 for c, il in zip(codes, in_lk) if not il and c is None)),
            "new_pair_rows_by_rule": dict(Counter(str(h).split(":")[0] for h, il in zip(how_reason, in_lk) if not il)),
            # 고치기 전 로컬 방식(학습 짝 = 짝 표, 새 짝 = 빈 대응표 한 묶음)과 다른 행 — 새 짝 쪽 근거(0 이면 4c 색인 차이 영향 없음)
            "rows_differ_vs_old_local_empty_batch(참고)": (None if emp is None else int(
                sum(1 for x, y in zip(codes, with_lookup(emp)) if x != y))),
            "new_pair_rows_differ_vs_old_local_empty_batch(참고)": (None if emp is None else int(
                sum(1 for x, y, il in zip(codes, emp, in_lk) if not il and x != y))),
            # 빈 대응표 한 묶음 원 결과가 짝 표와 다른 학습 짝 행(= 대응표가 맡는 학습 짝 행, needs_override 와 같아야 함)
            "train_pair_rows_raw_empty_batch_differ_lookup(참고)": (None if emp is None else int(
                sum(1 for x, y, il in zip(codes, emp, in_lk) if il and x != y)))}
        say(f"  짝 표 배정: {rep['sgg_lookup_rule']}")
        if train_diff:
            msg = (f"학습 짝 {train_diff}행: 짝 표 시군구와 첫 적재분+3분기 한 묶음 02 결과가 다름 — 서버판은 한 묶음 결과를 쓰므로"
                   " 정의가 갈림(3분기 행이 4c 도로명 색인에 더해진 영향 등)")
            if a.ref_first:
                rep["stopped"] = msg
                (out / "q3_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str),
                                                    encoding="utf-8")
                raise SystemExit(msg + " — 멈춤, 사용자 판단 필요(q3_report.json sgg_lookup_rule)")
            say("  참고(--no-ref-first — 3분기만 묶음이라 서버와 다른 묶음): " + msg)
    rep["sgg02_q3_rows_differ_ref_vs_q3only"] = int(sum(1 for x, y in zip(codes, codes_only) if x != y))
    reason = [None if c is not None else drop_code(X.sgg02, X.region, c1, ad, hw)
              for c1, ad, hw, c in zip(c10_q, addr_q, how_reason, codes)]
    y_dom = s.loc[dom, "y"].to_numpy()
    sa = pd.DataFrame({"lims_data_key": keys_q, "legal_dong_code": c10_q, "원래_시군구코드": [None if c is None else c[:5] for c in c10_q],
                       "sgg_code": codes, "근거": how, "미배정_사유코드": reason})
    W = X.m01.Writer(out)
    W.csv("sgg_assign_q3.csv", sa)
    un = sa[sa["sgg_code"].isna()].assign(검출=y_dom[sa["sgg_code"].isna().to_numpy()])
    W.csv("sgg_unassigned_summary_q3.csv",
          un.groupby(["미배정_사유코드", "원래_시군구코드"], dropna=False).agg(행수=("lims_data_key", "size"),
                                                                     검출수=("검출", "sum")).reset_index())
    sgg_map = pd.Series([c for c in codes if c is not None], index=[k for k, c in zip(keys_q, codes) if c is not None])
    rep["sgg02_assigned"], rep["sgg02_unassigned"] = int(len(sgg_map)), int(dom.sum() - len(sgg_map))
    rep["sgg02_unassigned_by_reason"] = dict(Counter(r for r in reason if r is not None))
    rr2 = S.rr2_mask(s, set(sgg_map.index))

    say("시료 표 조립(build_samples)")
    sgg_t = S.read_parquet(a.sgg_file, columns=["lims_data_key", "sgg_code", "lat", "lon"])
    q_ref = pd.DataFrame({"lims_data_key": sgg_map.index, "sgg_code": sgg_map.to_numpy()}).merge(
        s[["lims_data_key", "lat", "lon"]], on="lims_data_key", how="left")
    dom_sgg = pd.concat([sgg_t, q_ref[sgg_t.columns]], ignore_index=True)   # RR1 점검 칸(가장 가까운 국내 시료 sgg)용
    b, cc, rr1 = X.build(s, sgg_map, rr2, dom_sgg)
    t = b.table
    # 좌표 자료형 영향(해외 행 좌표 나라: float32 vs float64)
    ov0 = (s["src_route"] == "overseas").to_numpy()
    if ov0.any():
        s64 = s[["lat", "lon"]].copy()
        s64["lat"], s64["lon"] = lat64, lon64
        cc64 = S.coord_countries_for(s64.assign(src_route=s["src_route"].to_numpy()), ov0, X.polys)
        rep["coord_country_differs_float32_vs_float64"] = int(
            (cc["coord_cc"].to_numpy()[ov0] != cc64["coord_cc"].to_numpy()[ov0]).sum())
    # 제외 행: 규칙 + 자세한 사유
    ex = b.excluded.copy()
    rmap = dict(zip(keys_q, reason))
    ex["detail"] = [rmap.get(k) if r == "RR2" else ("나라 코드·좌표·주소로 나라 못 정함" if r == "RR4" else
                    "W100·h60 최악 S 가 국내 기상 시작 전" if r == "RR8" else None)
                    for k, r in zip(ex["lims_data_key"], ex["rule"])]
    W.parquet("samples_q3.parquet", t)
    W.parquet("excluded_rows_q3.parquet", ex)
    W.csv("10_rr_table_q3.csv", b.rr_table)
    W.csv("10_nation_source_usage_q3.csv", b.nation_usage)
    W.csv("10_rr4_rows_q3.csv", b.rr4_rows)
    W.csv("04_rr1_coords_q3.csv", rr1.coord_table)
    # 셈
    td = t["d"].to_numpy().astype("datetime64[D]")
    ym = pd.Series(td).dt.strftime("%Y-%m").to_numpy()
    rep["samples_rows"] = int(len(t))
    rep["samples_by_route"] = {r: {"n": int((t["src_route"] == r).sum()), "pos": int(t.loc[t["src_route"] == r, "y"].sum())}
                               for r in ("domestic", "overseas")}
    rep["samples_by_month"] = {m: {"n": int((ym == m).sum()), "pos": int(t["y"].to_numpy()[ym == m].sum())}
                               for m in sorted(set(ym))}
    rep["excluded_by_rule"] = {r: {"n": int((ex["rule"] == r).sum()),
                                   "pos": int(s.set_index("lims_data_key").loc[ex.loc[ex["rule"] == r, "lims_data_key"], "y"].sum())}
                               for r in sorted(ex["rule"].unique())}
    rep["excluded_by_detail"] = {str(k): int(v) for k, v in ex["detail"].value_counts(dropna=False).items()}
    rep["rr1_moved"] = int(rr1.moved.sum())
    # 새 범주(확정 사항 3 — 빼지 않고 수만): 학습 시료 표 범주·저장 전처리기 번호표·학습에서 본 범주 기준
    pkg_s = pq.read_table(P["samples"], columns=["sido", "sgg", "p2", "p3"]).to_pandas()
    prep = json.loads(P["prep"].read_text(encoding="utf-8"))
    newc = {}
    for c in ("sido", "sgg", "p2", "p3"):
        v = t[c].astype(str)
        voc, seen = set(prep["vocab"][c]), set(prep["seen"][c])
        newc[c] = {"rows_not_in_package_samples": int((~v.isin(set(pkg_s[c].astype(str)))).sum()),
                   "rows_not_in_vocab": int((~v.isin(voc)).sum()),
                   "rows_in_vocab_not_seen": int((v.isin(voc) & ~v.isin(seen)).sum()),
                   "values_not_in_vocab": sorted(set(v[~v.isin(voc)]))[:50]}
    rep["new_categories"] = newc
    (out / "q3_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    say(f"3분기 시료 표 {len(t):,}행(국내 {rep['samples_by_route']['domestic']['n']:,} · 해외 "
        f"{rep['samples_by_route']['overseas']['n']:,}) · 제외 {len(ex):,}행 {rep['excluded_by_rule']}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", required=True, choices=("verify", "q3"))
    ap.add_argument("--pkg", required=True, help="패키지 뿌리(리스테리아_기술검증_제출패키지)")
    ap.add_argument("--raw", required=True, help="시료 25칸 parquet(verify = 첫 적재분, q3 = 규칙재현 parquet)")
    ap.add_argument("--first-raw", help="q3: 첫 적재분 listeria_data.parquet(02 규칙 4c 참고 행)")
    ap.add_argument("--sgg-file", required=True, help="시료_시군구.parquet(서버 자료 뿌리)")
    ap.add_argument("--xlsx", help="시군구_코드_대응표.xlsx(서버 자료 뿌리) — 로컬은 --pair-lookup")
    ap.add_argument("--pair-lookup", help="로컬: sgg_pair_lookup.parquet(학습 짝 → 시군구, x02_sgg.py) — --xlsx 대신")
    ap.add_argument("--min-ram-gb", type=float, help="가용 RAM 바닥값(GiB) — 주면 패키지 15 대신 이 값(로컬 16GB PC)")
    ap.add_argument("--s-org", required=True)
    ap.add_argument("--hazard", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--coord-dtype", default="float32", choices=("float32", "float64"))
    ap.add_argument("--no-ref-first", dest="ref_first", action="store_false")
    a = ap.parse_args(argv)
    if bool(a.xlsx) == bool(a.pair_lookup):
        ap.error("--xlsx 와 --pair-lookup 중 하나만")
    if a.mode == "q3" and a.ref_first and not a.first_raw:
        ap.error("--mode q3 는 --first-raw 필요(또는 --no-ref-first)")
    return run_verify(a) if a.mode == "verify" else run_q3(a)


if __name__ == "__main__":
    sys.exit(main())

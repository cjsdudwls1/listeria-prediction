# -*- coding: utf-8 -*-
"""theil_run.py — 최종 모델(5-LSTM-KO) 입력 변수 45개(최종 모델 permutation importance 와 같은 묶음)의 Theil's U.

U(검출 | 변수) = (H(검출) − H(검출 | 변수)) ÷ H(검출) — 프로젝트 코드 lst/theil.py(theils_u, 'Alone in the Woods'
노트북 셀을 옮긴 것: NaN 은 한 범주) 그대로 씀.
자료: refit 학습 기간 전체 시료(언더샘플링 전 — folds.make_train_rows(시료 표, refit), 시료마다 배정된 h 1개),
      값 = 표준화·결측 채움 전 원 단위(inputs.build_dl_raw, split = refit — 모델 학습 때와 같은 이력 모집단).
칼럼 → 변수 묶음: registry 그룹(GROUPS + EXTRA_GROUPS(KO1)) 중 입력에 있는 것 = importance.targets_final 의 그룹 대상과 같은
      규칙(단위 소속). 결측 표시(__na)·범주 임베딩(sido·sgg·p2·p3)·해외 여부·g 는 permutation importance 대상이 아니라 뺌.
칼럼 값: 시계열 채널(x_seq) = window(60일) 안 값 있는 날의 평균(모두 결측이면 결측), 고정 칼럼(x_static) = 그 값,
      원-핫 칼럼 묶음(계절 4·수분활성도 구간 8)은 원래 범주 하나로 되돌림(어느 칸이 1인지).
구간 나누기: 값 있는 서로 다른 값이 10개 이하면 값 그대로(범주), 넘으면 10분위(경계 = 0.1~0.9 분위수, 겹치는 경계는 하나로)
      — 결측은 따로 한 칸.
변수 대표값: 칼럼별 U 의 최댓값과 그 칼럼(칼럼 하나인 변수는 그 값).
쓰기: --out 아래만(theil_columns.csv·theil_groups.csv·theil_meta.json·MD5SUMS.txt).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load_common():
    import importlib.util

    sp = importlib.util.spec_from_file_location("r1118_common", HERE / "r1118_common.py")
    mod = importlib.util.module_from_spec(sp)
    sys.modules["r1118_common"] = mod
    sp.loader.exec_module(mod)
    return mod


cm = _load_common()
cm.drop_from_syspath(HERE)

N_BINS = 10


def parse_args(argv):
    ap = argparse.ArgumentParser(description="학습 자료 Theil's U(검출 | 변수)", allow_abbrev=False)
    cm.add_common_args(ap)
    ap.add_argument("--chunk", type=int, default=40000, help="원 단위 입력을 만들 행 묶음 크기")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    P = cm.resolve_paths(args)
    cm.bootstrap(P.code_root)

    import numpy as np
    import pandas as pd

    from lst import evaluate as ev
    from lst import folds as fd
    from lst import inputs as ip
    from lst import registry as rg
    from lst import runner as rn
    from lst import theil as th
    from lst import wiring as wr
    from lst.paths import resolve

    t_all = time.time()
    out = P.out
    out.mkdir(parents=True, exist_ok=True)
    meta = {"what": "학습 자료 Theil's U(검출 | 변수) — 45개 변수(최종 모델 permutation importance 묶음)", "started": cm.now(),
            "paths": cm.paths_info(P), "scripts": {"md5": cm.scripts_md5(HERE)}}
    spec, run_meta, meta["run"] = cm.check_run(P, args.expect_spec_md5, args.expect_code_md5)
    cfg = cm.load_cfg(P, spec, args.expect_config_md5)
    meta["inputs_md5"] = cm.check_input_md5(P, cfg, run_meta)
    samples = ev.SampleTable.read(resolve(P.inputs_root, cfg["samples"]))
    cm.log("자료 묶음(context) 읽기 …")
    w = cm.load_context(P, cfg)
    vs = wr.version_spec(spec)
    prep = ip.DLPreprocessor.load(P.vdir / "inputs_refit" / "dl_preprocessor.json")
    if prep.spec.to_dict() != vs.to_dict():
        cm.die("저장 전처리기의 판 설정이 지금 판 설정과 다름")

    # ---------------- 학습 행(언더샘플링 전 refit 학습 기간 전체 시료, 시료당 h 1개)
    known = samples.known_frame()
    rows = fd.make_train_rows(known, fd.SPLITS["refit"])
    rows = rn.add_bounds(rows.reset_index(drop=True), spec.W)
    y = rows["y"].to_numpy().astype(np.int64)
    n = len(rows)
    meta["data"] = {"n_rows": int(n), "n_pos": int(y.sum()), "pos_rate": float(y.mean()),
                    "n_overseas": int((rows["src_route"].astype(str) == "overseas").sum()),
                    "d_min": str(pd.Timestamp(rows["d"].min()).date()), "d_max": str(pd.Timestamp(rows["d"].max()).date()),
                    "h_min": int(rows["h"].min()), "h_max": int(rows["h"].max()),
                    "undersampled_refit_rows_for_reference": int(run_meta["timings"]["refit"]["train_rows"])}
    cm.log(f"학습 행 {n:,}(검출 {int(y.sum()):,}) — 원 단위 값 만들기 …")

    # ---------------- 칼럼 목록(값 칼럼만) → 그룹
    seq_cols, st_cols = list(prep.seq_cols), list(prep.st_cols)
    have_units = {c.unit for c in seq_cols + st_cols if c.unit is not None}
    groups = [g for g in list(rg.GROUPS) + list(rg.EXTRA_GROUPS) if have_units & set(g.units)]
    unit2group = {u: g.name for g in groups for u in g.units}
    if len(groups) != 45:
        cm.die(f"그룹 수 {len(groups)} ≠ 45")

    # ---------------- 원 단위 값(묶음마다) → 칼럼 값 표
    seq_names = [c.name for c in seq_cols]
    st_names = [c.name for c in st_cols]
    seq_mean = np.full((n, len(seq_cols)), np.nan, dtype=np.float64)
    st_val = np.full((n, len(st_cols)), np.nan, dtype=np.float64)
    t0 = time.time()
    for a in range(0, n, args.chunk):
        b = min(n, a + args.chunk)
        raw = ip.build_dl_raw(rows.iloc[a:b], w.ctx, prep.spec, split=fd.SPLITS["refit"])
        if raw.seq_names != seq_names or raw.static_names != st_names:
            cm.die("원 단위 입력 칼럼이 전처리기와 다름")
        if raw.keys is not None and not (np.asarray(raw.keys).astype(str) == rows["lims_data_key"].iloc[a:b].astype(str).to_numpy()).all():
            cm.die("원 단위 입력 행 순서가 학습 행과 다름")
        s = raw.seq.astype(np.float64)
        cnt = np.isfinite(s).sum(axis=1)
        tot = np.nansum(s, axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            seq_mean[a:b] = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
        st_val[a:b] = raw.static.astype(np.float64)
        del raw, s
        cm.log(f"  행 {b:,}/{n:,} ({time.time() - t0:.0f}초)")
    meta["seconds_raw"] = round(time.time() - t0, 1)

    # 원-핫 → 범주 하나
    col_vals, col_info = {}, []
    for j, c in enumerate(seq_cols):
        col_vals[c.name] = seq_mean[:, j]
        col_info.append({"column": c.name, "block": "x_seq", "value_rule": "window(60일) 안 값 있는 날의 평균",
                         "unit": c.unit, "group": unit2group.get(c.unit)})
    oh = {}
    for j, c in enumerate(st_cols):
        if getattr(c, "kind", None) == "onehot":
            oh.setdefault(c.source, []).append(j)
            continue
        col_vals[c.name] = st_val[:, j]
        col_info.append({"column": c.name, "block": "x_static", "value_rule": "값 그대로", "unit": c.unit,
                         "group": unit2group.get(c.unit)})
    for src, js in oh.items():
        units = {st_cols[j].unit for j in js}
        if len(units) != 1:
            cm.die(f"원-핫 {src} 칼럼의 단위가 여럿: {units}")
        M = st_val[:, js]
        lab = np.array([st_cols[j].name[len(src) + 1:] for j in js], dtype=object)
        cat = np.where(M.max(axis=1) > 0.5, lab[np.argmax(M, axis=1)], "(없음)").astype(object)
        col_vals[src] = cat
        col_info.append({"column": src, "block": "x_static", "value_rule": f"원-핫 {len(js)}칸을 범주 하나로",
                         "unit": next(iter(units)), "group": unit2group.get(next(iter(units)))})

    # ---------------- 칼럼별 U
    recs = []
    for r in col_info:
        v = col_vals[r["column"]]
        if v.dtype == object:
            codes = v
            nb = int(pd.Series(v).nunique(dropna=True))
            rule = "범주 그대로"
            miss = float(pd.isna(pd.Series(v)).mean())
        else:
            fin = np.isfinite(v)
            miss = float(1 - fin.mean())
            uniq = np.unique(v[fin])
            if uniq.size <= N_BINS:
                codes = np.where(fin, v, np.nan)
                nb, rule = int(uniq.size), f"서로 다른 값 {uniq.size}개 이하 — 값 그대로"
            else:
                edges = np.unique(np.quantile(v[fin], np.arange(1, N_BINS) / N_BINS))
                bins = np.searchsorted(edges, v, side="right").astype(np.float64)
                codes = np.where(fin, bins, np.nan)
                nb, rule = int(np.unique(bins[fin]).size), "10분위"
        u = th.theils_u(y, codes)
        recs.append({**r, "n_bins": nb, "bin_rule": rule, "share_missing": miss, "theil_u": float(u)})
    C = pd.DataFrame(recs)
    if C["group"].isna().any():
        extra = C.loc[C["group"].isna(), "column"].tolist()
        cm.log(f"그룹 없는 칼럼(제외): {extra}")
        meta["columns_without_group"] = extra
        C = C[C["group"].notna()].copy()

    # ---------------- 그룹 대표값(최댓값)
    G = []
    for g in groups:
        sub = C[C["group"] == g.name]
        if sub.empty:
            cm.die(f"그룹 {g.name} 에 칼럼 없음")
        i = sub["theil_u"].idxmax()
        G.append({"group_no": int(g.no), "group": g.name, "theil_u_max": float(sub.loc[i, "theil_u"]),
                  "column_at_max": sub.loc[i, "column"], "n_columns": int(len(sub)),
                  "columns": "|".join(sub["column"]), "theil_u_mean": float(sub["theil_u"].mean())})
    G = pd.DataFrame(G)
    G["rank"] = G["theil_u_max"].rank(ascending=False, method="min").astype(int)

    # 참고: 범주 입력(permutation importance 대상 밖)
    ref = {}
    for c in ("sido", "sgg", "p2", "p3", "src_route"):
        if c in rows.columns:
            ref[c] = float(th.theils_u(y, rows[c].astype(object).to_numpy()))
    ref["h"] = float(th.theils_u(y, rows["h"].to_numpy()))
    meta["reference_categorical_u"] = ref
    meta["entropy_y"] = float(th.entropy_counts(np.bincount(y)))
    meta["rules"] = {"n_bins": N_BINS, "theil": "lst/theil.py theils_u(y, x) — NaN 한 범주",
                     "representative": "칼럼별 U 최댓값과 그 칼럼"}
    cm.write_csv(C, out / "theil_columns.csv", overwrite=args.overwrite)
    cm.write_csv(G.sort_values("rank"), out / "theil_groups.csv", overwrite=args.overwrite)
    meta["seconds_total"] = round(time.time() - t_all, 1)
    meta["finished"] = cm.now()
    cm.write_json(out / "theil_meta.json", meta, overwrite=args.overwrite)
    cm.write_md5sums(out, ["theil_columns.csv", "theil_groups.csv", "theil_meta.json"], overwrite=args.overwrite)
    cm.log(G.sort_values("rank").head(15).to_string(index=False))
    cm.log(f"끝 {meta['seconds_total']:.0f}초")
    return 0


if __name__ == "__main__":
    cm.run_main(main)

# -*- coding: utf-8 -*-
"""score_q3.py — 3분기 예측(pred_q3.parquet)을 패키지 지표 정의 그대로 채점한다.

따르는 코드(패키지 01_소스코드/검증용/reproduce_metrics.py — 고치지 않고 함수를 불러 씀)
  - PR-AUC = trapz_pr(사다리꼴, sklearn precision_recall_curve(drop_intermediate=False) → auc), 같은 예측값은
    u_int(md5("lims_data_key|h") 앞 8바이트)·tie_scores 로 풀어 쌍마다 한 점(reproduce_metrics.py 63~86줄)
  - 구간 가중 = band_weighted: 0.5·평균(h 1~20) + 0.3·평균(h 21~40) + 0.2·평균(h 41~60), 검출 0건 h 는 그 구간에서 뺌(88~104줄)
  - 상위 q% 포착 = top_capture(107~111줄), Recall·Precision·F1·F2 = prf(132~140줄), h 별 혼동행렬 = add_threshold_cols(198~212줄)
  - 판정 기준값 = 02_학습모델파일/3-0-LSTM/test_scores.json report.threshold_metrics.threshold(= cv_scores.json threshold,
    0.0017671980573544068 — 교차검증 예측 합침 Recall ≥ 0.8 중 Precision 최대). 다시 정하지 않음.
  - 평가 때와 다른 점: 덜 찬 달 제외 없음(확정 사항 4), 공통 d 구간 점수(common_d)는 refit 채점 범위 전용이라 내지 않음.
입력: --pred(predict_q3.py 의 pred_q3.parquet) · --samples(samples_q3.parquet — 정답 y 는 여기서만 읽음) · --pkg
출력(--out, 새 폴더)
  - score_q3_요약.csv / score_q3.json: 전체·국내·해외·d 의 달별 — 쌍 수·검출 쌍·구간 가중 PR-AUC·구간별·통합(pooled)·배수(lift)·
    상위 q% 포착·기준값 판정 Recall·Precision·F1·F2·혼동행렬(통합 쌍) + h 별 혼동행렬 평균(소수, 팀 시트 방식)·Recall 구간 가중
  - score_q3_h별.csv: h 1~60 마다 쌍·검출·검출률·PR-AUC·배수·Recall·Precision·F1·F2·TP·FN·FP·TN·상위 q%
  - score_q3_검체별.csv: 검체마다 y·src_route·d·60개 h 중 기준값 이상 수·예측 최댓값·평균·h 1 예측
    + score_q3.json 의 '검체 단위 요약'(기준값 이상 h 수 구간별 검체·검출 수, '하나라도 이상'·'과반(31개 이상)' 혼동행렬)
확정 사항: (3) OOV 쌍도 그대로 채점(oov 쌍 수 따로 적음) · (4) 19,270 검체 중 시료 규칙 뒤 남은 행 × h 1~60 전부, 덜 찬 달 없음.
선택 입력(보고용, 2026-12-01 검수 반영)
  --q3-report    : samples_q3 의 q3_report.json → coverage 에 '원 N행 중 규칙 뒤 M행 × 60쌍, 제외 행 사유별 수'를 적음
  --check-report : predict_q3 check 모드의 predict_check_report.json → 장치(CPU/GPU)·check 최대 절대 차이 x 를 적고,
                   |예측 − 판정 기준값| ≤ x 인 쌍 수(서버 GPU 예측과 판정이 갈릴 수 있는 쌍)를 그룹별로 셈
실행: <venv>/bin/python -X utf8 q3/score_q3.py --pkg <패키지 뿌리> --pred <pred_q3.parquet> --samples <samples_q3.parquet> --out <폴더>
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pkg", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--samples", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--q3-report", help="samples_q3 q3_report.json(원 행 수·제외 사유별 수 — 보고용)")
    ap.add_argument("--check-report", help="predict_check_report.json(장치·check 최대 절대 차이 — 기준값 근처 쌍 셈)")
    a = ap.parse_args(argv)
    pkg = Path(a.pkg).resolve()
    rm = _load(pkg / "01_소스코드" / "검증용" / "reproduce_metrics.py", "reproduce_metrics_pkg")
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq

    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"결과 폴더가 비어 있지 않음(덮어쓰기 금지): {out}")
    out.mkdir(parents=True, exist_ok=True)
    ts = json.loads((pkg / "02_학습모델파일" / "3-0-LSTM" / "test_scores.json").read_text(encoding="utf-8"))
    thr = float(ts["report"]["threshold_metrics"]["threshold"])
    cv_thr = float(json.loads((pkg / "02_학습모델파일" / "3-0-LSTM" / "cv_scores.json").read_text(encoding="utf-8"))
                   ["threshold"]["threshold"])
    assert thr == cv_thr, "test_scores·cv_scores 기준값 다름"

    pred = pq.read_table(a.pred).to_pandas()
    smp = pq.read_table(a.samples, columns=["lims_data_key", "y", "src_route", "d"]).to_pandas()
    assert not pred.duplicated(["lims_data_key", "h"]).any(), "(key, h) 중복"
    df = pred.drop(columns=["src_route", "d"]).merge(smp, on="lims_data_key", how="left", validate="many_to_one")
    assert df["y"].notna().all(), "시료 표에 없는 키"
    n_s = smp["lims_data_key"].nunique()
    cnt_h = df.groupby("lims_data_key")["h"].nunique()
    full = {"samples_in_table": int(n_s), "samples_predicted": int(cnt_h.size),
            "samples_with_all_60_h": int((cnt_h == rm.H_MAX).sum()), "pairs": int(len(df))}
    if a.q3_report:
        qr = json.loads(Path(a.q3_report).read_text(encoding="utf-8"))
        full.update({"raw_rows": qr.get("raw_rows"), "samples_rows_after_rules": qr.get("samples_rows"),
                     "excluded_by_rule": qr.get("excluded_by_rule"), "excluded_by_detail": qr.get("excluded_by_detail"),
                     "note": f"원 {qr.get('raw_rows')}행 중 시료 규칙 뒤 {qr.get('samples_rows')}행 × h 1~60 = 예측·채점 대상"
                             " (빠진 행은 예측·채점에 없음)"})

    def part_score(d: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
        y = d["y"].to_numpy(np.int64)
        p = d["pred"].to_numpy(np.float64)
        h = d["h"].to_numpy(np.int64)
        u = rm.u_int(d["lims_data_key"].to_numpy(object), h)
        by_h = np.full(rm.H_MAX, np.nan)
        rows = []
        for k in range(1, rm.H_MAX + 1):
            m = h == k
            yk, pk, uk = y[m], p[m], u[m]
            by_h[k - 1] = rm.trapz_pr(yk, rm.tie_scores(pk, uk)) if m.any() else math.nan
            rows.append({"h": k, "n_pairs": int(m.sum()), "n_pos": int(yk.sum()), "pr_auc": by_h[k - 1],
                         **{f"top{q}": v for q, v in rm.top_capture(yk, pk, uk).items()}})
        hdf = pd.DataFrame(rows)
        hdf["pos_rate"] = [r["n_pos"] / r["n_pairs"] if r["n_pairs"] else math.nan for r in rows]
        hdf["lift"] = hdf["pr_auc"] / hdf["pos_rate"]
        hdf = rm.add_threshold_cols(hdf, d.reset_index(drop=True), thr)
        b = rm.band_means(by_h)
        pooled = rm.trapz_pr(y, rm.tie_scores(p, u))
        base = rm.band_weighted(np.where(np.isnan(by_h), np.nan, hdf["pos_rate"].to_numpy(np.float64)))
        prd = p >= thr
        tp, fn = int((prd & (y == 1)).sum()), int((~prd & (y == 1)).sum())
        fp, tn = int((prd & (y == 0)).sum()), int((~prd & (y == 0)).sum())
        r, pr, f1, f2 = rm.prf(tp, fp, fn)
        mean_cm = {f"{c}_mean_over_h": float(hdf[c].mean()) for c in ("tp", "fn", "fp", "tn")}
        rbh = hdf["recall"].to_numpy(np.float64)
        rep = {"n_pairs": int(len(y)), "n_pos": int(y.sum()), "n_samples": int(d["lims_data_key"].nunique()),
               "pr_auc_band_weighted": rm.band_weighted(by_h), "pr_auc_h01_20": b[0], "pr_auc_h21_40": b[1],
               "pr_auc_h41_60": b[2], "pr_auc_pooled": pooled,
               "lift_band_weighted": rm.band_weighted(by_h) / base if base and not math.isnan(base) else math.nan,
               "lift_pooled": pooled / y.mean() if y.sum() else math.nan,
               **{f"top{q}": v for q, v in rm.top_capture(y, p, u).items()},
               "threshold": thr, "recall": r, "precision": pr, "f1": f1, "f2": f2, "tp": tp, "fn": fn, "fp": fp, "tn": tn,
               "recall_band_weighted": rm.band_weighted(np.where(hdf["n_pos"].to_numpy() > 0, rbh, np.nan)),
               **mean_cm}
        return rep, hdf

    groups = {"전체": df}
    for r_ in ("domestic", "overseas"):
        groups[r_] = df[df["src_route"] == r_]
    ym = pd.to_datetime(df["d"]).dt.strftime("%Y-%m")
    for m_ in sorted(ym.unique()):
        groups[f"d_{m_}"] = df[ym == m_]
    oov_cols = [c for c in df.columns if c.startswith("oov_")]
    if oov_cols:
        any_oov = df[oov_cols].any(axis=1)
        groups["번호표_0_있는_쌍"] = df[any_oov]
        groups["번호표_0_없는_쌍"] = df[~any_oov]
    summ, hall = {}, []
    for g, d in groups.items():
        if len(d) == 0:
            continue
        rep, hdf = part_score(d)
        summ[g] = rep
        hall.append(hdf.assign(group=g))
    hcat = pd.concat(hall, ignore_index=True)
    cols = ["group", "h", "n_pairs", "n_pos", "pos_rate", "pr_auc", "lift", "threshold", "recall", "precision", "f1", "f2",
            "tp", "fn", "fp", "tn", "top1", "top5", "top10", "top20"]
    hcat[cols].to_csv(out / "score_q3_h별.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([{"group": g, **v} for g, v in summ.items()]).to_csv(out / "score_q3_요약.csv", index=False,
                                                                      encoding="utf-8-sig")
    # 검체 단위 요약
    df["_flag"] = df["pred"] >= thr
    ps = df.groupby("lims_data_key").agg(y=("y", "first"), src_route=("src_route", "first"), d=("d", "first"),
                                         n_h=("h", "size"), n_h_flag=("_flag", "sum"), pred_max=("pred", "max"),
                                         pred_mean=("pred", "mean")).reset_index()
    h1 = df[df["h"] == 1].set_index("lims_data_key")["pred"]
    ps["pred_h1"] = ps["lims_data_key"].map(h1)
    ps.to_csv(out / "score_q3_검체별.csv", index=False, encoding="utf-8-sig")
    bins = [-1, 0, 10, 20, 30, 40, 50, 59, 60]
    lab = ["0", "1-10", "11-20", "21-30", "31-40", "41-50", "51-59", "60"]
    cut = pd.cut(ps["n_h_flag"], bins=bins, labels=lab)
    dist = ps.groupby(cut, observed=False).agg(n_samples=("y", "size"), n_pos=("y", "sum")).reset_index()

    def cm(flag):
        y = ps["y"].to_numpy(np.int64)
        tp, fn = int((flag & (y == 1)).sum()), int((~flag & (y == 1)).sum())
        fp, tn = int((flag & (y == 0)).sum()), int((~flag & (y == 0)).sum())
        r, p, f1, f2 = rm.prf(tp, fp, fn)
        return {"tp": tp, "fn": fn, "fp": fp, "tn": tn, "recall": r, "precision": p, "f1": f1, "f2": f2}

    sample_level = {"rule_note": "검체마다 60개 h 예측 중 기준값 이상인 h 수로 셈(보조 요약 — 패키지 주 지표는 쌍 단위)",
                    "n_h_flag_distribution": dist.astype({"n_samples": int, "n_pos": int}).to_dict("records"),
                    "any_h_flag": cm(ps["n_h_flag"].to_numpy() >= 1),
                    "majority_31plus_h_flag": cm(ps["n_h_flag"].to_numpy() >= 31)}
    near = None
    if a.check_report:
        cr = json.loads(Path(a.check_report).read_text(encoding="utf-8"))
        x = float(cr["max_abs_diff"])
        dist_thr = (df["pred"] - thr).abs()
        near = {"device": cr.get("device"), "check_max_abs_diff": x, "check_max_rel_diff": cr.get("max_rel_diff"),
                "check_pass": cr.get("pass"),
                "pairs_within_threshold_pm_x": {g: int((dist_thr.loc[d.index] <= x).sum()) for g, d in groups.items()
                                                if len(d)},
                "pos_pairs_within_threshold_pm_x": int(((dist_thr <= x) & (df["y"] == 1)).sum()),
                "note": "CPU 예측은 서버(GPU) 결과와 바이트까지 같지 않음 — check 허용 범위 안에서만 같음. 기준값 ± x 안의 쌍은 "
                        "서버 예측과 판정(Recall·Precision·F2·혼동행렬)이 갈릴 수 있음"}
    res = {"threshold": thr, "coverage": full, "summary": summ, "sample_level": sample_level, "cpu_vs_gpu_near_threshold": near,
           "oov_pairs": {c: int(df[c].sum()) for c in oov_cols},
           "note": "덜 찬 달 제외 없음(확정 사항 4) · 공통 d 구간 점수는 refit 채점 범위 전용이라 뺌"}
    (out / "score_q3.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    a_ = summ["전체"]
    print(f"3분기 {a_['n_samples']:,}검체 · {a_['n_pairs']:,}쌍(검출 쌍 {a_['n_pos']:,}) · 구간 가중 PR-AUC "
          f"{a_['pr_auc_band_weighted']:.4f} · 통합 {a_['pr_auc_pooled']:.4f} · 기준값 {thr:.7f} Recall {a_['recall']:.4f} "
          f"Precision {a_['precision']:.4f} F2 {a_['f2']:.4f}")
    if near:
        print(f"장치 {near['device']} · check 최대 절대 차이 {near['check_max_abs_diff']:.3e} · 기준값 ± 그 차이 안 쌍 "
              f"{near['pairs_within_threshold_pm_x'].get('전체')}(검출 쌍 {near['pos_pairs_within_threshold_pm_x']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

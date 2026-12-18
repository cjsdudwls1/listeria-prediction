# -*- coding: utf-8 -*-
"""metrics_validation.py — 판마다 검증(fold1~3) 예측으로 쌍·검체 단위 지표 2행을 만든다.

기준 = report_1118/assets/appx_verify/bundle/analysis/final_metrics.py(그 bundle 의 code 를 lst 로 씀).
바꾼 것: 판 폴더(예측 parquet 위치)와 그 판 cv_scores.json 의 threshold.threshold 를 인자로 받음, 검증(fold1~3)만,
판 여럿을 한 표로(맨 앞 '판' 칸). load_split·ranking·confusion·point 규칙은 그대로 옮김(같은 식·같은 순서):
  - ROC-AUC·PR-AUC(구간 가중)·PR-AUC(예측 일수 통합): fold 마다 계산 → 3 fold 평균
  - 혼동행렬: 3 fold 이어 붙여 합침. 쌍 단위 = 쌍 개수, 검체 단위 = 가중치 1/(그 fold 안 그 검체의 쌍 수)
메모리: fold 마다 읽어 y·판정·가중치·검체 키만 남김(이어 붙인 배열로 원래와 같은 합 — 결과 같음).

쓰는 법(서버 python3 + 학습 때와 같은 판 pandas·sklearn — 로컬 py 3.14 는 pandas 가 dateutil 없이 깨져 있음):
  python3 -I -B metrics_validation.py --pylib <pylib> --bundle-code <…/bundle/code> --apply <results/s0/0-1/apply> --runs runs_metrics.json
      --out <…/metrics_validation.csv>
  runs_metrics.json = [{"run": "판 이름", "pred_dir": "예측 폴더", "cv_scores": "판 폴더 cv_scores.json",
                        "check_cv_scores": "재채점 cv_scores(repredict.py 의 check_cv_scores.json — 점검용)"}, …]
  점검(다르면 멈춤): fold 별 구간 가중 PR-AUC = 재채점 fold_band_weighted(1e-12), 쌍 TP·FP = 재채점 threshold tp·fp
  (재채점 threshold 가 기록값과 같을 때). 2차 사슬 부스팅 판(threshold_source 'thr_preds')은 혼동행렬을 공통 N 예측
  (pred_thr_<fold>)으로 — threshold 를 정한 예측과 같게, 순위 지표는 교차 N 예측(pred_<fold> — CV 점수와 같은 예측).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

COLS = ["구분", "단위", "TP", "FN", "FP", "TN", "N", "Accuracy", "Precision", "Recall", "F1", "F4", "검사축소율(%)",
        "ROC-AUC", "PR-AUC(구간 가중)", "PR-AUC(예측 일수 통합)", "판정 기준값", "쌍 수", "검체 수", "검출 검체 수"]
FOLDS = ("fold1", "fold2", "fold3")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle-code", required=True)
    ap.add_argument("--pylib", default=None, help="학습 때와 같은 판 패키지 폴더(서버 — sys.path 앞)")
    ap.add_argument("--apply", required=True, help="s0/0-1/apply(samples.parquet·12_incomplete_months.json)")
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default=None, help="이 판들만(쉼표) — 기존 표의 다른 판 행은 그대로 둠")
    a = ap.parse_args(argv)
    if a.pylib:
        sys.path.insert(0, str(Path(a.pylib).resolve()))
    sys.path.insert(0, str(Path(a.bundle_code).resolve()))
    import numpy as np
    import pandas as pd
    from sklearn.metrics import roc_auc_score

    from lst import folds as fd
    from lst import metrics as mt
    from lst.evaluate import load_incomplete
    from lst.hassign import u_tie_many

    def point(tp, fn, fp, tn) -> dict:
        n = tp + fn + fp + tn
        p = tp / (tp + fp) if tp + fp else float("nan")
        r = tp / (tp + fn) if tp + fn else float("nan")
        return {"TP": tp, "FN": fn, "FP": fp, "TN": tn, "N": n, "Accuracy": (tp + tn) / n, "Precision": p,
                "Recall": r, "F1": 2 * p * r / (p + r) if p + r else float("nan"),
                "F4": 17 * p * r / (16 * p + r) if p + r else float("nan"),
                "검사축소율(%)": (1 - (tp + fp + fn) / n) * 100}

    def confusion(y, jp, w=None) -> dict:
        cells = (jp & (y == 1), ~jp & (y == 1), jp & (y == 0), ~jp & (y == 0))
        if w is None:
            return point(*(int(m.sum()) for m in cells))
        return point(*(float(w[m].sum()) for m in cells))

    def load_split(vdir: Path, split: str, samples: pd.DataFrame, incomplete: set, prefix: str = "") -> pd.DataFrame:
        p = pd.read_parquet(vdir / f"pred_{prefix}{split}.parquet", columns=["lims_data_key", "h", "fold", "pred"])
        if (p["fold"].astype(str) != split).any():
            raise SystemExit(f"pred_{split}: fold 칸이 {split} 가 아닌 행")
        p["lims_data_key"] = p["lims_data_key"].astype(str)
        p["h"] = p["h"].astype(np.int64)
        if p.duplicated(["lims_data_key", "h"]).any():
            raise SystemExit(f"pred_{split}: (lims_data_key, h) 중복")
        t = p.merge(samples, on="lims_data_key", how="left", validate="many_to_one")
        if t["y"].isna().any():
            raise SystemExit(f"pred_{split}: 검체 표에 없는 키 {int(t['y'].isna().sum()):,}개")
        sp = fd.SPLITS[split]
        d = t["d_days"].to_numpy(np.int64)
        T = d - t["h"].to_numpy(np.int64)
        if not ((T >= sp.score_start) & (T <= sp.score_end)).all() or (d <= sp.train_end).any():
            raise SystemExit(f"pred_{split}: 채점 범위 밖 쌍")
        n_expect = len(fd.scoring_pairs(samples["d_days"].to_numpy(np.int64), sp))
        if len(t) != n_expect:
            raise SystemExit(f"pred_{split}: 쌍 {len(t):,} ≠ 채점 쌍 {n_expect:,}")
        if split == "refit" and incomplete:
            bad = fd.incomplete_pair_mask(d, t["src_route"].to_numpy(), incomplete)
            t = t.loc[~bad].reset_index(drop=True)
        t["y"] = t["y"].astype(np.int64)
        t["u"] = u_tie_many(t["lims_data_key"].tolist(), t["h"].tolist())
        return t

    def ranking(t: pd.DataFrame) -> dict:
        y = t["y"].to_numpy(np.int64)
        s = t["pred"].to_numpy(np.float64)
        h = t["h"].to_numpy(np.int64)
        u = t["u"].to_numpy()
        return {"ROC-AUC": float(roc_auc_score(y, s)), "PR-AUC(구간 가중)": float(mt.pr_auc_band_weighted(y, s, h, u)),
                "PR-AUC(예측 일수 통합)": float(mt.pr_auc_pooled(y, s, u))}

    apply = Path(a.apply)
    sm = pd.read_parquet(apply / "samples.parquet", columns=["lims_data_key", "y", "d", "src_route"])
    sm["lims_data_key"] = sm["lims_data_key"].astype(str)
    sm["y"] = sm["y"].astype(np.int64)
    sm["src_route"] = sm["src_route"].astype(str)
    sm["d_days"] = fd.day_ints(sm["d"])
    sm = sm.drop(columns="d")
    inc = load_incomplete(apply / "12_incomplete_months.json")
    runs = json.loads(Path(a.runs).read_text(encoding="utf-8"))
    only = set(x.strip() for x in a.only.split(",")) if a.only else None
    out = Path(a.out)
    rows = []
    for r in runs:
        if only is not None and r["run"] not in only:
            continue
        vdir = Path(r["pred_dir"])
        cvs = json.loads(Path(r["cv_scores"]).read_text(encoding="utf-8"))
        thr = float(cvs["threshold"]["threshold"])
        # 2차 사슬 부스팅 판: threshold 는 공통 N 예측(pred_thr_<fold>)으로 정해짐(threshold_source 'thr_preds') →
        # 혼동행렬은 그 예측으로, 순위 지표는 CV 점수와 같은 교차 N 예측(pred_<fold>)으로.
        conf_thr = cvs.get("threshold_source") == "thr_preds"
        chk = json.loads(Path(r["check_cv_scores"]).read_text(encoding="utf-8")) if r.get("check_cv_scores") else None
        rk, ys, jps, ws = {}, [], [], []
        n_samples = n_pos_samples = 0
        for i, sp in enumerate(FOLDS):
            t = load_split(vdir, sp, sm, inc)
            rk[sp] = ranking(t)
            if chk is not None and abs(rk[sp]["PR-AUC(구간 가중)"] - float(chk["fold_band_weighted"][sp])) > 1e-12:
                raise SystemExit(f"{r['run']} {sp}: 구간 가중 PR-AUC {rk[sp]['PR-AUC(구간 가중)']} ≠ 재채점 "
                                 f"{chk['fold_band_weighted'][sp]} — 지표 코드와 학습 코드 규칙이 다름")
            if conf_thr:
                tc = load_split(vdir, sp, sm, inc, prefix="thr_")
                if not (tc["lims_data_key"].to_numpy(object) == t["lims_data_key"].to_numpy(object)).all() or                         not (tc["h"].to_numpy() == t["h"].to_numpy()).all():
                    raise SystemExit(f"{r['run']} {sp}: pred_thr 와 pred 의 쌍 순서가 다름")
                del t
                t = tc
            y = t["y"].to_numpy(np.int64)
            jp = t["pred"].to_numpy(np.float64) >= thr
            g = pd.DataFrame({"k": t["lims_data_key"].to_numpy(object), "y": y})
            cnt = g.groupby("k")["y"].transform("size").to_numpy(np.float64)   # = 원래 groupby(["g","k"]) (g 고정)
            first = g.drop_duplicates("k")
            n_samples += int(len(first))
            n_pos_samples += int(first["y"].sum())
            ys.append(y)
            jps.append(jp)
            ws.append(1.0 / cnt)
            del t, g, first
        rank = {k: float(np.mean([rk[sp][k] for sp in FOLDS])) for k in rk[FOLDS[0]]}
        y = np.concatenate(ys)
        jp = np.concatenate(jps)
        w = np.concatenate(ws)
        common = {"판정 기준값": thr, "쌍 수": int(len(y)), "검체 수": n_samples, "검출 검체 수": n_pos_samples, **rank}
        for unit, m in (("쌍", confusion(y, jp)), ("검체", confusion(y, jp, w))):
            rows.append({"판": r["run"], "구분": "검증", "단위": unit, **m, **common})
        pair = rows[-2]
        consist = {"threshold_source": cvs.get("threshold_source"), "confusion_preds": "pred_thr_<fold>" if conf_thr
                   else "pred_<fold>", "cv_scores_tp_fp": [cvs["threshold"]["tp"], cvs["threshold"]["fp"]],
                   "pair_tp_fp": [pair["TP"], pair["FP"]]}
        if chk is not None and float(chk["threshold"]["threshold"]) == thr:
            if [pair["TP"], pair["FP"]] != [chk["threshold"]["tp"], chk["threshold"]["fp"]]:
                raise SystemExit(f"{r['run']}: 쌍 TP·FP {pair['TP']}·{pair['FP']} ≠ 재채점 threshold tp·fp "
                                 f"{chk['threshold']['tp']}·{chk['threshold']['fp']}")
            consist["pair_tp_fp_equal_rescored"] = True
        else:
            consist["pair_tp_fp_equal_rescored"] = None   # 재채점 threshold 가 기록값과 다름(딥러닝 '차이') — 대조 안 함
        print(f"{r['run']}: 검체 TP {rows[-1]['TP']:.1f} FN {rows[-1]['FN']:.1f} FP {rows[-1]['FP']:.1f} "
              f"TN {rows[-1]['TN']:.1f} N {rows[-1]['N']:.0f} ROC {rank['ROC-AUC']:.4f} "
              f"PR통합 {rank['PR-AUC(예측 일수 통합)']:.4f} PR구간 {rank['PR-AUC(구간 가중)']:.4f}", flush=True)
        (out.parent / "metrics_by_fold").mkdir(parents=True, exist_ok=True)
        (out.parent / "metrics_by_fold" / f"{r['run']}.json").write_text(
            json.dumps({"threshold": thr, "split 별 순위 지표": rk, "점검": consist}, ensure_ascii=False, indent=1),
            encoding="utf-8")
        del ys, jps, ws, y, jp, w
    table = pd.DataFrame(rows)[["판"] + COLS] if rows else pd.DataFrame(columns=["판"] + COLS)
    if only is not None and out.is_file():
        old = pd.read_csv(out, encoding="utf-8-sig")
        old = old[~old["판"].isin(only)]
        order = [r["run"] for r in runs]
        table = pd.concat([old, table], ignore_index=True)
        table["_o"] = table["판"].map({n: i for i, n in enumerate(order)})
        table["_u"] = table["단위"].map({"쌍": 0, "검체": 1})
        table = table.sort_values(["_o", "_u"], kind="stable").drop(columns=["_o", "_u"])
    table.to_csv(out, index=False, encoding="utf-8-sig", float_format="%.10g")
    return 0


if __name__ == "__main__":
    sys.exit(main())

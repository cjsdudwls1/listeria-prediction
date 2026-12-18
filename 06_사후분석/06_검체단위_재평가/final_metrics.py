from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "04_본실험" / "코드"))
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from lst import folds as fd
from lst import metrics as mt
from lst.evaluate import load_incomplete
from lst.hassign import u_tie_many
COLS = ["구분", "단위", "TP", "FN", "FP", "TN", "N", "Accuracy", "Precision", "Recall", "F1", "F4", "검사축소율(%)",
        "ROC-AUC", "PR-AUC(구간 가중)", "PR-AUC(예측 일수 통합)", "판정 기준값", "쌍 수", "검체 수", "검출 검체 수"]
def point(tp, fn, fp, tn) -> dict:
    n = tp + fn + fp + tn
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    return {"TP": tp, "FN": fn, "FP": fp, "TN": tn, "N": n, "Accuracy": (tp + tn) / n, "Precision": p, "Recall": r,
            "F1": 2 * p * r / (p + r) if p + r else float("nan"),
            "F4": 17 * p * r / (16 * p + r) if p + r else float("nan"),
            "검사축소율(%)": (1 - (tp + fp + fn) / n) * 100}
def confusion(y, jp, w=None) -> dict:
    cells = (jp & (y == 1), ~jp & (y == 1), jp & (y == 0), ~jp & (y == 0))
    if w is None:
        return point(*(int(m.sum()) for m in cells))
    return point(*(float(w[m].sum()) for m in cells))
def load_split(vdir: Path, split: str, samples: pd.DataFrame, incomplete: set) -> pd.DataFrame:
    p = pd.read_parquet((vdir / "예측" if (vdir / "예측").is_dir() else vdir) / f"pred_{split}.parquet", columns=["lims_data_key", "h", "fold", "pred"])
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
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(Path(__file__).resolve().parents[2] / "데이터" / "results"), help="단계 결과 뿌리(검체 표)")
    ap.add_argument("--pred", default=None, help="예측 폴더(기본: 05_최종모델/개별보고서_3-0-LSTM)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    res_root = Path(a.results)
    vdir = Path(a.pred) if a.pred else Path(__file__).resolve().parents[2] / "05_최종모델" / "개별보고서_3-0-LSTM"
    apply = res_root / "s0" / "0-1" / "apply"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    thr = float(json.loads((vdir / "cv_scores.json").read_text(encoding="utf-8"))["threshold"]["threshold"])
    sm = pd.read_parquet(apply / "samples.parquet", columns=["lims_data_key", "y", "d", "src_route"])
    sm["lims_data_key"] = sm["lims_data_key"].astype(str)
    sm["y"] = sm["y"].astype(np.int64)
    sm["src_route"] = sm["src_route"].astype(str)
    sm["d_days"] = fd.day_ints(sm["d"])
    sm = sm.drop(columns="d")
    inc = load_incomplete(apply / "12_incomplete_months.json")
    res, rows = {"threshold": thr, "incomplete": sorted(map(list, inc))}, []
    for part, splits in (("검증", list(fd.CV_FOLDS)), ("평가", ["refit"])):
        parts = [load_split(vdir, sp, sm, inc) for sp in splits]
        rk = {sp: ranking(t) for sp, t in zip(splits, parts)}
        rank = {k: float(np.mean([rk[sp][k] for sp in splits])) for k in rk[splits[0]]}
        y = np.concatenate([t["y"].to_numpy(np.int64) for t in parts])
        jp = np.concatenate([t["pred"].to_numpy(np.float64) for t in parts]) >= thr
        grp = np.concatenate([np.full(len(t), i) for i, t in enumerate(parts)])
        key = np.concatenate([t["lims_data_key"].to_numpy(object) for t in parts])
        g = pd.DataFrame({"g": grp, "k": key, "y": y})
        cnt = g.groupby(["g", "k"])["y"].transform("size").to_numpy(np.float64)
        first = g.drop_duplicates(["g", "k"])
        common = {"판정 기준값": thr, "쌍 수": int(len(y)), "검체 수": int(len(first)),
                  "검출 검체 수": int(first["y"].sum()), **rank}
        for unit, m in (("쌍", confusion(y, jp)), ("검체", confusion(y, jp, 1.0 / cnt))):
            rows.append({"구분": part, "단위": unit, **m, **common})
        res[part] = {"쌍 단위": rows[-2], "검체 단위": rows[-1], "split 별 순위 지표": rk}
    table = pd.DataFrame(rows)[COLS]
    table.to_csv(out / "final_metrics.csv", index=False, encoding="utf-8-sig", float_format="%.10g")
    (out / "final_metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(table.to_string(index=False))
    return 0
if __name__ == "__main__":
    sys.exit(main())

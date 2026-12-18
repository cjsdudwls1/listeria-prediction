# -*- coding: utf-8 -*-
"""저장된 최종 모델로 다시 예측하고, 저장된 예측·점수와 같은지 봄(재학습 없음).

    python 재예측.py --model 3-0-LSTM  --out <출력 폴더>                  # 전체(검증 3 + 평가), GPU 권장
    python 재예측.py --model 5-LSTM-KO --out <출력 폴더> --sample 3000     # 쌍 3,000개씩만, CPU 로도 됨

출력: pred_<split>.parquet(검체·예측 시차 h·확률), 대조.json
"""
from __future__ import annotations

import argparse
import time

import model_common as cm

SPLITS = ("fold1", "fold2", "fold3", "refit")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cm.add_common_args(ap)
    ap.add_argument("--splits", default=",".join(SPLITS), help="fold1,fold2,fold3(검증),refit(평가)")
    ap.add_argument("--sample", type=int, default=0, help="split 마다 무작위 N 쌍만(0 = 전부)")
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = ap.parse_args()
    P = cm.resolve_paths(args)
    cm.bootstrap()

    import numpy as np
    import pandas as pd
    import torch

    from lst import evaluate as ev
    from lst import folds as fd
    from lst import models_dl as md
    from lst import runner as rn
    from lst import wiring as wr
    from lst.paths import resolve

    spec, run_meta, info = cm.check_run(P)
    cfg = cm.load_cfg(P)
    cm.check_input_md5(P, cfg, run_meta)
    dev = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    samples = ev.SampleTable.read(resolve(P.inputs_root, cfg["samples"]))
    cm.log(f"{spec.name}: 자료 읽기 …")
    w = cm.load_context(P, cfg)
    vs = wr.version_spec(spec)
    rep = {"모델": info, "장치": dev, "환경": cm.env_info(), "예측 대조": {}}
    preds = {}
    for split in args.splits.split(","):
        t0 = time.time()
        asm = cm.make_asm(w, vs, P.vdir, split)
        model = cm.load_model(P.vdir, split, dev)
        md.set_determinism(int(cfg["seed"]))
        if args.sample:
            got = []
            for h, idx in fd.iter_scoring_pairs_by_h(samples.d_days, fd.SPLITS[split]):
                got.append(np.column_stack([idx, np.full(idx.size, h)]))
            a = np.concatenate(got)
            a = a[np.sort(np.random.default_rng(42).choice(len(a), min(args.sample, len(a)), replace=False))]
            m = samples.meta().iloc[a[:, 0]].copy()
            m["h"] = a[:, 1].astype(np.int16)
            m = rn.add_bounds(m, spec.W)
            pred = pd.DataFrame({"lims_data_key": m["lims_data_key"].to_numpy(), "h": m["h"].to_numpy(),
                                 "fold": split, "pred": model.predict_proba(asm.transform(m))})
        else:
            pred = rn.predict_pairs(model, asm, samples, split, spec.W)
        cm.write_parquet(pred, P.out / f"pred_{split}.parquet", args.overwrite)
        saved = pd.read_parquet(P.vdir / "예측" / f"pred_{split}.parquet", columns=["lims_data_key", "h", "pred"])
        j = pred.merge(saved, on=["lims_data_key", "h"], suffixes=("", "_저장"), how="left", validate="one_to_one")
        d = (j["pred"] - j["pred_저장"]).abs()
        if d.isna().any():
            cm.die(f"{split}: 저장 예측에 없는 쌍 {int(d.isna().sum())}개")
        rep["예측 대조"][split] = {"쌍": len(j), "최대 차이": float(d.max()), "최대 상대 차이": float((d / j["pred_저장"]).max())}
        cm.log(f"{split}: {len(j):,}쌍, 저장 예측과 최대 차이 {d.max():.3g}({time.time() - t0:.0f}초)")
        preds[split] = pred
    if not args.sample and all(f in preds for f in ev.CV_FOLDS):
        cv = ev.score_cv({f: preds[f] for f in ev.CV_FOLDS}, samples)
        rep["검증 구간가중 PR-AUC"] = {"기록": info["cv"], "다시": cv["cv_band_weighted"]}
    if not args.sample and "refit" in preds:
        permit = ev.report_permit(cm.MODELS[P.model]["permit"], "저장 모델 재예측 대조")
        path = resolve(P.inputs_root, cfg["samples"])
        t = ev.score_test(preds["refit"], samples, ev.TestTruth.load(path, permit), info["threshold"],
                          ev.load_incomplete(resolve(P.inputs_root, cfg["incomplete_months"])))
        rep["평가 구간가중 PR-AUC"] = {"기록": info["test"], "다시": t["report"]["pr_auc_band_weighted"]}
    cm.write_json(P.out / "대조.json", rep, args.overwrite)
    for k in ("검증 구간가중 PR-AUC", "평가 구간가중 PR-AUC"):
        if k in rep:
            cm.log(k, rep[k])
    return 0


if __name__ == "__main__":
    cm.run_main(main)

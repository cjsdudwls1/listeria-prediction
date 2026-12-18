# -*- coding: utf-8 -*-
"""predict_run.py — '2차: 13구조 1위 + 식품 갱신' 판의 저장 모델로 채점 쌍 전부를 다시 예측하고(재학습 없음),
프로젝트 채점 코드로 다시 채점해 판 폴더의 cv_scores.json · test_scores.json · h_metrics.csv 와 대조한다.

쓰는 법(서버 — 보통 run_all.sh 가 부름):
  <작업 폴더>/venv/bin/python -I -B <작업 폴더>/report_1118/scripts/predict_run.py \\
      --vdir <작업 폴더>/results/s3/3-0-D-food2/3-0-LSTM \\
      --splits fold1,fold2,fold3,refit --out <작업 폴더>/report_1118/predict --device cuda
  (--code-root·--config·--inputs-root·--data-root 는 판 폴더에서 정해짐 — r1118_common.resolve_paths)

출력(--out 아래만, 판 폴더에는 쓰지 않음):
  pred_<split>.parquet     lims_data_key·h·fold·pred(원래 pred 파일과 같은 칸 — lst/runner.py:584-585, 976)
  done_<split>.json        split 끝 표시(서명·쌍 수·pred 파일 md5) — --resume 으로 다시 돌릴 때 맞으면 그 split 은 건너뜀.
                           서명 = 판 설정·코드·모델·전처리기 md5, 장치·씨앗·스레드, 이 스크립트·r1118_common.py md5
                           (스크립트를 고치면 다시 예측함), 환경(torch·CUDA·cuDNN·NVIDIA 드라이버·numpy·pandas 판 — 바뀌면
                           다시 예측해 두 환경의 예측이 한 대조에 섞이지 않게). info 에 그 split 을 예측한 환경(env·gpu)을 남김
                           (이어 쓴 split 도 verify_report.json predict.<split> 에 그대로). 예측 중 GPU 메모리 부족이 있었던
                           split 은 맞아도 다시 예측
  check/cv_scores.json     다시 채점한 CV(fold1~3 이 다 있을 때) — 원래 저장과 같은 꼴
  check/test_scores.json   다시 채점한 test(refit 이 있을 때, 보고 허가 '3-0', 덜 찬 달 쌍 제외, threshold = 기록값)
  check/h_metrics.csv      다시 만든 h 별 표(원래 쓰기와 같은 꼴)
  verify_report.json       대조 결과(텍스트 같음·최대 차이·통과 여부)·split 별 쌍 수·예측 시간·서명(모델·전처리기 md5)·
                           GPU 메모리 부족 횟수·최대 메모리·그 split 을 예측한 환경·파일 md5·입력 파일별 md5·스크립트 md5·
                           test 정답 열람 기록·판 기록(run: 판 설정·코드·설정 파일 md5, 대조 기준·모델·전처리기·run_meta.json
                           md5 와 보고 수치 — 보고한 판 값과 대조함)·지금 환경(env: torch·드라이버 판 등)
  MD5SUMS.txt              위 파일 md5(내려받은 뒤 대조용)
판정: 점수 json 텍스트가 같으면 바이트 일치, 아니면 모든 숫자 칸 차이 ≤ --tol(기본 1e-9, 상한 1e-6)이면 통과.
  채점 전에 --out 의 pred 파일마다 끝 표시(done_<split>.json)의 서명이 지금 판·스크립트와 같고 md5 가 맞는지 보고, 아니면 멈춤.
종료 코드: 0 통과 · 3 대조 불일치 · 4 대조할 수 있는 split 묶음이 없음 · 2 점검 실패로 멈춤 · 1 예외.
  불일치(3)이고 예측 중 GPU 메모리 부족이 없었으면 다시 돌려도 같은 값(재예측은 결정적) — 로그 끝의 최대 차이·넘은 곳·
  split 별 n_unique_pred 를 보고 사용자가 정함.
진행 기록: split 마다 h 10개를 끝낼 때마다 로그 한 줄(예측 중 멈춘 것과 도는 것을 가릴 수 있게).

재현 길(원래 실행과 같음):
  - 코드 = 학습 당시 사본(_code, code_md5 대조), 설정 = _code/configs/s3_0_D_food2x.json(md5 대조),
    입력 = 같은 설정 context(입력 md5 15개를 run_meta 와 대조), 대조 기준(판 폴더 cv_scores.json·test_scores.json·
    h_metrics.csv)·저장 모델·전처리기·run_meta.json md5 와 보고 수치(CV·test·판정 기준값) = 보고한 판 값(r1118_common
    REF_MD5·MODEL_MD5·PREP_MD5·RUN_META_MD5·REPORT_NUMBERS — 다르면 멈춤)
  - split 마다 DLInputs(ctx, version_spec(spec), split) + 저장 전처리기(lst/stage3.py:401-409 와 같은 방법),
    DLClassifier.load(model_<split>), 결정적 설정 set_determinism(42)·torch 스레드 4(학습 때 n_jobs — models_dl.py:862-870),
    GPU 메모리 상한 0.4(scripts/s3_0.py:128-130)
  - 예측 = runner.predict_pairs(h 1~60 마다 평가 쌍 입력을 메모리에서 만들어 8,192행 묶음 — lst/runner.py:528-586)
  - 채점 = evaluate.score_cv · score_test · h_metrics_cv · h_metrics_test(원래 _run_todo·report_stage 와 같은 인자 —
    lst/runner.py:842-851, 1790-1806), 예측은 저장한 parquet 을 다시 읽어 채점(원래와 같은 길)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load_common():
    """r1118_common.py 를 파일 경로로 부름 — 스크립트 폴더를 import 경로(sys.path)에 넣지 않음(그 폴더에 json.py·
    hashlib.py 같은 파일이 있어도 표준 모듈을 가리지 못하게). 표준 라이브러리만 부르는 모듈(스레드 설정 전 numpy 없음)."""
    import importlib.util

    sp = importlib.util.spec_from_file_location("r1118_common", HERE / "r1118_common.py")
    if sp is None or sp.loader is None:
        raise ImportError(f"r1118_common.py 를 못 부름: {HERE / 'r1118_common.py'}")
    mod = importlib.util.module_from_spec(sp)
    sys.modules["r1118_common"] = mod
    sp.loader.exec_module(mod)
    return mod


cm = _load_common()
cm.drop_from_syspath(HERE)                     # -I 없이 부를 때 파이썬이 넣은 스크립트 폴더도 뺌

SPLITS_ALL = ("fold1", "fold2", "fold3", "refit")
ENV_SIG_KEYS = ("torch", "torch_cuda", "cudnn", "nvidia_driver", "numpy", "pandas")   # split 끝 표시 서명에 넣는 환경


def parse_args(argv):
    ap = argparse.ArgumentParser(description="저장 모델 재예측·재채점 대조(재학습 없음)", allow_abbrev=False)
    cm.add_common_args(ap)
    ap.add_argument("--splits", default=",".join(SPLITS_ALL), help="예측할 split(쉼표) — fold1,fold2,fold3,refit")
    ap.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto",
                    help="auto = CUDA 가 있으면 cuda(원래 실행 장치). cpu 면 마지막 자리가 다를 수 있음")
    ap.add_argument("--gpu-fraction", type=float, default=0.4, help="이 프로세스 GPU 메모리 상한(0.4 이하)")
    ap.add_argument("--min-free-gib", type=float, default=4.0, help="시작 때 GPU 여유가 이보다 적으면 멈춤")
    ap.add_argument("--tol", type=float, default=1e-9, help="점수 숫자 칸 허용 차이(0 초과 1e-6 이하)")
    ap.add_argument("--score-only", action="store_true", help="예측은 건너뛰고 --out 의 pred 파일로 채점·대조만")
    ap.add_argument("--resume", action="store_true",
                    help="split 끝 표시(done_<split>.json)의 서명·쌍 수와 pred 파일 md5 가 맞으면 그 split 은 다시 예측하지 "
                         "않음(채점·대조는 늘 네 split 모두 다시). --overwrite 와 같이 씀")
    return ap.parse_args(argv)


def done_path(out: Path, split: str) -> Path:
    return out / f"done_{split}.json"


def reusable(out: Path, split: str, sig: dict, n_meta: int, rn):
    """앞 실행이 끝낸 split 이면 끝 표시 dict, 아니면 None. 서명(판 설정·코드·모델·전처리기 md5, 장치·씨앗·스레드,
    스크립트 md5, 환경 판)과 쌍 수가 같고 pred 파일 md5 가 끝 표시와 같아야 함. 예측 중 GPU 메모리 부족이 있었던 split
    (info.cuda_num_ooms_during > 0 — 예측 묶음이 줄어 마지막 자리가 달라질 수 있음)은 쓰지 않고 다시 예측."""
    dp, pp = done_path(out, split), rn.pred_path(out, split)
    if not (dp.is_file() and pp.is_file()):
        return None
    d = rn.read_json(dp)
    if d.get("sig") != sig or d.get("n_pairs") != n_meta or d.get("file_md5") != cm.file_md5(pp):
        return None
    n_oom = int((d.get("info") or {}).get("cuda_num_ooms_during") or 0)
    if n_oom > 0:
        cm.log(f"{split}: 앞 예측 중 GPU 메모리 부족 {n_oom}번 — 끝 표시를 쓰지 않고 다시 예측")
        return None
    return d


def main(argv=None) -> int:
    args = parse_args(argv)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    if not splits or len(set(splits)) != len(splits) or any(s not in SPLITS_ALL for s in splits):
        cm.die(f"--splits 는 {SPLITS_ALL} 중에서 겹치지 않게: {args.splits!r}")
    if args.resume and not args.overwrite:         # 끝 표시가 안 맞는 split 은 pred 파일을 바꿔 써야 함
        cm.die("--resume 은 --overwrite 와 같이 씀")
    if not 0 < args.tol <= cm.PRED_TOL_MAX:        # 느슨한 허용 차이로 '통과'를 만들지 않게(SHAP 앞 확인도 같은 상한)
        cm.die(f"--tol 은 0 초과 {cm.PRED_TOL_MAX} 이하: {args.tol}")
    P = cm.resolve_paths(args)
    cm.bootstrap(P.code_root)

    import gc

    import numpy as np
    import pandas as pd
    import torch

    from lst import evaluate as ev
    from lst import models_dl as md
    from lst import resources as rs
    from lst import runner as rn
    from lst import wiring as wr
    from lst.paths import resolve

    t_all = time.time()
    out = P.out
    out.mkdir(parents=True, exist_ok=True)
    chk = out / "check"
    report_path = out / "verify_report.json"
    if not args.overwrite:                         # 긴 계산 전에 덮어쓰기 막기
        later = [report_path, out / "MD5SUMS.txt", chk / "cv_scores.json", chk / "test_scores.json",
                 chk / "h_metrics.csv"] + ([] if args.score_only else [rn.pred_path(out, s) for s in splits])
        have = [cm.tilde(p) for p in later if p.exists()]
        if have:
            cm.die(f"이미 있는 출력(바꿔 쓰려면 --overwrite): {have}")
    scripts = cm.scripts_md5(HERE)
    rep = {"what": "저장 모델 재예측·재채점 대조(재학습 없음)", "started": cm.now(), "paths": cm.paths_info(P),
           "scripts": {"dir": cm.tilde(HERE), "md5": scripts},
           "args": {"splits": splits, "device": args.device, "gpu_fraction": args.gpu_fraction,
                    "min_free_gib": args.min_free_gib, "tol": args.tol, "score_only": args.score_only,
                    "resume": args.resume}}
    if args.tol != 1e-9:
        cm.log(f"[주의] 허용 차이 --tol {args.tol}(기본 1e-9 와 다름) — verify_report.json args.tol 에 남김")
    rs.check_resources(out)                        # 가용 RAM 15GB·디스크 10GB 바닥(lst/resources.py:115-126)

    spec, run_meta, rep["run"] = cm.check_run(P, args.expect_spec_md5, args.expect_code_md5)
    cfg = cm.load_cfg(P, spec, args.expect_config_md5)
    rep["run"]["config_md5"] = cm.file_md5(P.config)    # 설정 파일 md5(load_cfg 가 기대값과 대조함)
    cm.log(f"판 {spec.name}: 판 설정 md5·code_md5·설정 파일 md5 대조 통과. 입력 파일 md5 대조 …")
    rep["inputs_md5"] = cm.check_input_md5(P, cfg, run_meta)
    samples_path = resolve(P.inputs_root, cfg["samples"])
    inc_path = resolve(P.inputs_root, cfg["incomplete_months"])
    samples = ev.SampleTable.read(samples_path)
    rep["env"] = cm.env_info()
    script_sig = {n: scripts.get(n) for n in ("predict_run.py", "r1118_common.py")}
    # 이어하기가 환경이 다른 split 을 한 대조에 섞지 않게 — 장치가 들어가는 끝 표시 서명(sig)에만 넣음(채점 전 sig_core 는 그대로)
    env_sig = {k: rep["env"].get(k) for k in ENV_SIG_KEYS}

    def sig_core(split):
        """끝 표시 서명 중 장치를 뺀 부분(이번 판·코드·모델·전처리기·스크립트) — 채점 전 pred 파일 대조에도 씀."""
        return {"spec_md5": rep["run"]["spec_md5"], "code_md5": rep["run"]["code_md5"],
                "model_md5": cm.file_md5(P.vdir / f"model_{split}"),
                "prep_md5": cm.file_md5(P.vdir / f"inputs_{split}" / "dl_preprocessor.json"),
                "seed": int(cfg["seed"]), "torch_threads": int(cfg["n_jobs"]), "script_md5": script_sig}

    def cuda_ooms():
        return int(torch.cuda.memory_stats().get("num_ooms", 0))

    # ------------------------------------------------------------ 1) 다시 예측
    rep["predict"] = {}
    if not args.score_only:
        use_cuda = args.device != "cpu" and torch.cuda.is_available()
        if args.device == "cuda" and not use_cuda:
            cm.die("--device cuda 인데 CUDA 를 쓸 수 없음")
        dev = "cuda" if use_cuda else "cpu"
        w = vs = None                                  # GPU 상한·자료 묶음은 처음 예측할 split 앞에서(원래와 같은 순서)
        for split in splits:
            n_meta = int(run_meta["timings"][split]["n_pairs"])
            sig = {**sig_core(split), "device": dev, "env": env_sig}
            d_old = reusable(out, split, sig, n_meta, rn) if args.resume else None
            if d_old is not None:
                rep["predict"][split] = {**d_old["info"], "sig": d_old["sig"],
                                         "reused_from_run_finished": d_old.get("finished")}
                cm.log(f"{split}: 앞 실행이 끝낸 예측을 그대로 씀(끝 표시 서명·쌍 수·md5 맞음) → "
                       f"{rn.pred_path(out, split).name}")
                continue
            if w is None:
                if use_cuda:
                    rep["gpu"] = cm.gpu_setup(args.gpu_fraction, args.min_free_gib)
                else:
                    cm.log("[주의] CPU 로 예측 — 원래 실행(GPU)과 마지막 자리가 다를 수 있음")
                t0 = time.time()
                cm.log("자료 묶음(context) 읽기 …")
                w = cm.load_context(P, cfg)
                vs = wr.version_spec(spec)
                rep["context_seconds"] = round(time.time() - t0, 1)
            t0 = time.time()
            if use_cuda:                                     # split 마다 최대 메모리·메모리 부족 횟수를 따로 잼
                torch.cuda.reset_peak_memory_stats()
                ooms0 = cuda_ooms()
            asm = cm.make_asm(w, vs, P.vdir, split)
            model = cm.load_model(P.vdir, split, dev, asm, spec)
            det = md.set_determinism(int(cfg["seed"]))       # 학습 때 _prepare_fit 와 같은 결정적 설정
            torch.set_num_threads(int(cfg["n_jobs"]))         # 학습 때 n_jobs 4
            fit_det = dict(model.fit_info.get("determinism") or {})
            det_diff = {k: [fit_det.get(k), det.get(k)] for k in sorted(set(fit_det) | set(det))
                        if fit_det.get(k) != det.get(k)}
            fit_dev = str(model.fit_info.get("device"))
            if det_diff or fit_dev.split(":")[0] != model.device.type:
                cm.log(f"[주의] {split}: 학습 때와 다른 설정 {det_diff}, 장치 {fit_dev} → {model.device}")
            t1 = time.time()
            cm.log(f"{split}: 평가 쌍 예측 시작(h 1~60, 장치 {model.device})")
            n_h = [0]

            def on_h(split=split, t1=t1, n_h=n_h):         # predict_pairs 가 h 하나를 시작할 때마다 부름(runner.py:562-563)
                rs.check_resources(out)                    # 가용 RAM·디스크 바닥(원래와 같은 호출)
                n_h[0] += 1
                if n_h[0] > 1 and (n_h[0] - 1) % 10 == 0:
                    cm.log(f"{split}: h {n_h[0] - 1}개 끝, {time.time() - t1:.0f}초")

            pred = rn.predict_pairs(model, asm, samples, split, spec.W, check=on_h)
            t2 = time.time()
            mem = {}
            if use_cuda:
                # models_dl._predict_loop 는 GPU 메모리 부족이면 묶음을 조용히 반으로 줄임(기록 없음) → 마지막 자리가
                # 달라질 수 있음. 대조가 어긋나면 이 횟수부터 봄. 최대 메모리는 MIN_FREE_MIB 바닥을 정할 근거.
                n_oom = cuda_ooms() - ooms0
                mem = {"cuda_num_ooms_during": n_oom,
                       "cuda_max_memory_reserved_gib": round(torch.cuda.max_memory_reserved() / 2 ** 30, 3),
                       "cuda_max_memory_allocated_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)}
                if n_oom:
                    cm.log(f"[주의] {split}: 예측 중 GPU 메모리 부족 {n_oom}번 — 예측 묶음이 줄었을 수 있음(공용 GPU 가 "
                           "찼음). 점수 대조가 어긋나면 이 때문일 수 있음")
            n_exp = samples.expected_pairs(split)
            if not len(pred) == n_exp == n_meta:
                cm.die(f"{split}: 예측 쌍 {len(pred)} ≠ 기대 {n_exp} · run_meta {n_meta}")
            p_out = rn.pred_path(out, split)
            cm.write_parquet(pred, p_out, overwrite=args.overwrite)
            pv = pred["pred"].to_numpy(dtype=np.float64)
            p_md5 = cm.file_md5(p_out)
            rep["predict"][split] = {
                "n_pairs": int(len(pred)), "n_pairs_run_meta": n_meta, "device": str(model.device),
                "pred_min": float(pv.min()), "pred_max": float(pv.max()), "pred_mean": float(pv.mean()),
                "n_unique_pred": int(np.unique(pv).size), "seconds_load": round(t1 - t0, 1),
                "seconds_predict_incl_inputs": round(t2 - t1, 1),
                "seconds_run_meta_eval_inputs_plus_predict": round(
                    float(run_meta["timings"][split]["shared_eval_input_seconds"])
                    + float(run_meta["timings"][split]["predict_seconds"]), 1),
                "determinism_diff_vs_fit": det_diff, **mem, "file": p_out.name, "file_md5": p_md5, "sig": sig,
                "env": env_sig, "gpu": (rep.get("gpu") or {}).get("gpu")}     # 이 split 을 예측한 환경(이어 쓸 때도 남음)
            # 끝 표시(작업용 — pred 파일을 쓴 바로 뒤라 늘 바꿔 씀). 다시 돌릴 때 --resume 이 이 서명·쌍 수·md5 를 대조
            cm.write_json(done_path(out, split), {"split": split, "sig": sig, "n_pairs": int(len(pred)),
                                                  "file": p_out.name, "file_md5": p_md5,
                                                  "info": rep["predict"][split], "finished": cm.now()}, overwrite=True)
            cm.log(f"{split}: 쌍 {len(pred):,} 예측 끝 {t2 - t1:.0f}초 → {p_out.name}")
            del asm, model, pred, pv
            gc.collect()
            if use_cuda:
                torch.cuda.empty_cache()
        del w, vs
        gc.collect()

    # ------------------------------------------------------------ 2) 다시 채점·대조
    have = [s for s in rn.SPLIT_ORDER if rn.pred_path(out, s).exists()]
    bad_files = {}
    for s in have:                                 # 다른 판·옛 스크립트·끝나지 않은 실행의 pred 파일이 섞이지 않게
        dp = done_path(out, s)
        if not dp.is_file():
            bad_files[s] = "끝 표시(done_<split>.json) 없음"
            continue
        d = rn.read_json(dp)
        core = sig_core(s)
        diff = [k for k in core if (d.get("sig") or {}).get(k) != core[k]]
        if diff:
            bad_files[s] = f"끝 표시 서명이 지금 판·스크립트와 다름 {diff}"
        elif d.get("file_md5") != cm.file_md5(rn.pred_path(out, s)):
            bad_files[s] = "pred 파일 md5 가 끝 표시와 다름"
    if bad_files:
        cm.die(f"채점할 pred 파일을 이번 판·스크립트로 만들었는지 확인 못 함 {bad_files} — 다시 예측(--overwrite)하거나 "
               "그 파일을 치울 것")
    rep["pred_files_checked"] = {s: "끝 표시 서명(판·코드·모델·전처리기·스크립트)·md5 맞음" for s in have}
    sc = {"pred_files": have}
    saved_cv = rn._load_scores(P.vdir / "cv_scores.json")
    thr = float(saved_cv["threshold"]["threshold"])        # 원래 보고 때와 같은 threshold(기록값 — runner.py:1801)
    hm_parts = []
    if all(f in have for f in ev.CV_FOLDS):
        cm.log("CV 다시 채점(fold1~3) …")
        preds_cv = rn.load_preds(out, ev.CV_FOLDS)
        cv = ev.score_cv(preds_cv, samples)
        sc["cv_scores"] = cm.compare_scores(cv, P.vdir / "cv_scores.json", args.tol)
        sc["cv_key_numbers"] = {
            "cv_band_weighted": {"기록": saved_cv["cv_band_weighted"], "다시": cv["cv_band_weighted"]},
            "fold_band_weighted": {f: {"기록": saved_cv["fold_band_weighted"][f], "다시": cv["fold_band_weighted"][f]}
                                   for f in ev.CV_FOLDS},
            "threshold": {"기록": thr, "다시": float(cv["threshold"]["threshold"])},
            "n_pairs": {"기록": saved_cv["n_pairs"], "다시": cv["n_pairs"]},
            "n_pos": {"기록": saved_cv["n_pos"], "다시": cv["n_pos"]}}
        cm.write_json(chk / "cv_scores.json", cv, overwrite=args.overwrite, scores=True)
        hm_parts.append(ev.h_metrics_cv(preds_cv, samples, thr))
        del preds_cv, cv
        gc.collect()
    else:
        sc["cv_scores"] = {"skipped": "fold1~3 예측 파일이 다 있지 않음"}
    if "refit" in have:
        cm.log("test 다시 채점(보고 허가 '3-0', 덜 찬 달 쌍 제외) …")
        permit = ev.report_permit(cm.PERMIT_STAGE, "report_1118 재예측 대조 — 저장 모델로 다시 낸 test 예측의 점수가 "
                                                   "판 기록과 같은지(재학습 없음)")
        rep["test_permit"] = cm.permit_info(permit)    # test 정답 열람 기록(단계·이유·시각)
        truth = ev.TestTruth.load(samples_path, permit)
        inc = ev.load_incomplete(inc_path)
        tp = rn.load_preds(out, ["refit"])["refit"]
        t = ev.score_test(tp, samples, truth, thr, inc)
        saved_t = rn._load_scores(P.vdir / "test_scores.json")
        sc["test_scores"] = cm.compare_scores(t, P.vdir / "test_scores.json", args.tol)
        sc["test_key_numbers"] = {
            k: {"기록": saved_t["report"][k], "다시": t["report"][k]}
            for k in ("pr_auc_band_weighted", "pr_auc_h01_20", "pr_auc_h21_40", "pr_auc_h41_60", "pr_auc_pooled",
                      "n_pairs", "n_pos")}
        sc["test_key_numbers"]["incomplete_n_pairs"] = {"기록": saved_t["incomplete"]["n_pairs"],
                                                        "다시": t["incomplete"]["n_pairs"]}
        cm.write_json(chk / "test_scores.json", t, overwrite=args.overwrite, scores=True)
        hm_parts.append(ev.h_metrics_test(tp, samples, truth, thr, inc))
        del tp, t, truth
        gc.collect()
    else:
        sc["test_scores"] = {"skipped": "pred_refit.parquet 없음"}
    if hm_parts:
        hm = pd.concat(hm_parts, ignore_index=True)        # 순서 = fold1~3 → test(runner.py:1803-1805)
        full = tuple(have) == tuple(rn.SPLIT_ORDER)
        sc["h_metrics"] = cm.compare_h_metrics(hm, P.vdir / "h_metrics.csv", args.tol, full_text=full)
        cm.write_csv(hm, chk / "h_metrics.csv", overwrite=args.overwrite, float_format="%.17g")
    rep["scores"] = sc

    checks = {k: v["pass"] for k, v in sc.items() if isinstance(v, dict) and "pass" in v}
    rep["checks"] = checks
    rep["pass"] = bool(checks) and all(checks.values())
    rep["seconds_total"] = round(time.time() - t_all, 1)
    rep["finished"] = cm.now()
    cm.write_json(report_path, rep, overwrite=args.overwrite)
    names = [rn.pred_path(out, s).name for s in have] + [p.relative_to(out).as_posix() for p in
                                                          (chk / "cv_scores.json", chk / "test_scores.json",
                                                           chk / "h_metrics.csv") if p.exists()]
    cm.write_md5sums(out, names + [report_path.name], overwrite=args.overwrite)

    for k in ("cv_scores", "test_scores", "h_metrics"):
        v = sc.get(k, {})
        if "pass" in v:
            cm.log(f"대조 {k}: 텍스트 같음 {v.get('text_equal')}, 최대 차이 {v.get('max_abs_diff')}, 통과 {v['pass']}")
    for k, v in sc.get("cv_key_numbers", {}).items():
        cm.log(f"  CV {k}: {v}")
    for k, v in sc.get("test_key_numbers", {}).items():
        cm.log(f"  test {k}: {v}")
    if not checks:
        cm.log("대조할 수 있는 split 묶음이 없음(fold1~3 전부 또는 refit 필요)")
        return 4
    cm.log(f"끝 — {'통과' if rep['pass'] else '불일치'}, {rep['seconds_total']:.0f}초 → {report_path.name}")
    if not rep["pass"]:
        for k in ("cv_scores", "test_scores", "h_metrics"):
            v = sc.get(k) or {}
            if v.get("pass") is False:
                head = (v.get("over_tol_head") or v.get("over_tol") or [])[:5]
                cm.log(f"  불일치 {k}: 최대 차이 {v.get('max_abs_diff')}, 넘은 곳(앞 5) {head}"
                       + (f", 문제 {v['problem']}" if v.get("problem") else ""))
        n_unique = {s: v.get("n_unique_pred") for s, v in rep["predict"].items()}
        cm.log(f"  split 별 서로 다른 예측값 수(n_unique_pred): {n_unique}")
        ooms = {s: v.get("cuda_num_ooms_during") for s, v in rep["predict"].items() if v.get("cuda_num_ooms_during")}
        if ooms:
            cm.log(f"[주의] 불일치 — 예측 중 GPU 메모리 부족 {ooms}. 같은 --resume 실행은 메모리 부족이 있던 split 만 다시 "
                   "예측하고 나머지는 같은 pred 파일로 다시 채점만 함. 예측부터 전부 다시 하려면 run_all.sh 를 FORCE=1 로 start"
                   "(또는 그 split 의 done_<split>.json 을 지우고 start)")
        else:
            cm.log("[주의] 불일치 — 예측 중 GPU 메모리 부족은 없음. 재예측은 결정적이라 다시 돌려도 같은 값이 나옴(다시 돌리지 "
                   "말 것) — 멈추고 사용자가 정함. 위 최대 차이·넘은 곳·n_unique_pred 와 verify_report.json(scores·predict·env)을 "
                   "같이 봄(원래 예측 파일은 판 폴더에 없어 예측 단위로는 비교 못 함)")
    return 0 if rep["pass"] else 3


if __name__ == "__main__":
    cm.run_main(main)

# -*- coding: utf-8 -*-
"""cand_predict.py — '2차' 13구조 후보 판 전부(결합 구조 2개 포함 — 보고 표에 13구조·11구조 중 어느 것을 쓸지는 sec6_calc 가
두 판 다 만듦)의 test 쌍을 저장 모델로 다시 예측(재학습 없음)하고,
판 기록(test_scores.json·h_metrics.csv test 행)과 대조한 뒤 [A] 후보 비교표 지표(sec6_lib 정의)를 낸다.

대상(판 폴더 = <작업 폴더>/results/s3/3-0-T·3-0-D, 학습 코드 = code_frozen/s3_20261109 — 판마다 run_meta code_md5
d2577c14… 로 확인, 단계 폴더 _code/code_md5.txt 와도 같음):
  tree  3-0-CAT·3-0-XGB·3-0-LGB(부스팅 — refit 은 공통 반복 수 N 예측)·3-0-RF·3-0-ET  — 같은 입력(TreeInputs 하나)
  lr    3-0-LR(표준화 입력 — refit train 행으로 표준화 통계를 다시 잡아 저장값과 대조)
  dl    3-0-GRU·3-0-TRF·3-0-LSTMA·3-0-TCN·3-0-CMB·3-0-CMBV(결합 구조 2개 — 같은 2차 딥러닝 입력, 결합-VAE 갈래는 평가 때
        표집 없음(μ 사용) — 코드 사본 models_dl._CombinedNet) + 대조용 3-0-LSTM(2차 1위, 식품 갱신 전 — 판 폴더 pred_refit 과
        예측값 직접 대조)
최종 판('2차: 13구조 1위 + 식품 갱신')은 다시 예측하지 않음 — --final-pred(report_1118/predict/pred_refit.parquet)를 주면
같은 지표 한 줄만 더함(판정 기준값 = 그 판 cv_scores.json).
보고 이름(cand_metrics.csv '보고 이름' — sec6_calc runs_final.json 의 label 과 같음): 후보는 model 묶음 M15c 의 모델 이름
(3-0-LSTM 도 'LSTM', 결합 2개 = '결합(정형 + 시계열)'·'결합(정형 + 시계열 + VAE)'), 최종 줄은 model 묶음 M19 단계 이름
'데이터 갱신 재학습(2차: 13구조 1위 + 식품 갱신)'.
스레드(--threads, 기본 8 = 학습 때 값): numpy 등 BLAS·OpenMP 환경변수(bootstrap), 트리 모델 예측 스레드(cap_tree_threads —
저장 모델의 n_jobs 가 --threads 보다 크면 낮춤, CatBoost 는 예측 thread_count 를 --threads 로), torch CPU 스레드
(min(설정 n_jobs, --threads)). 예측 값이 스레드 수와 무관한지는 판 기록 대조(아래 '채점')로 확인. 실행 중 최대 상주 메모리
(VmHWM)·프로세스 스레드 수 최대값(2초 표본)·걸린 시간을 verify_report.json 'proc' 에 남김(ProcPeak — /proc/self/status 읽기만).

재현 길(학습 때와 같음 — lst/runner.py _train_chain·_train_plain·eval_pairs_chain·predict_pairs_multi, lst/stage3.py
importance_nodes 의 저장 모델 다시 읽기):
  - 트리 묶음: TreeInputs(ctx, version_spec, 'refit') 한 개로 h 마다 입력을 만들어 5 모델이 함께 예측(같은 행 묶기 켬 —
    학습 때 묶음과 같은 설정, 값 같음), 부스팅은 n_iter.json selection.common_n 트리로 predict_proba_multi.
  - 로지스틱: TreeInputs(…, scale=True).fit(refit train 행) — 표준화 통계를 저장 inputs_refit/tree_inputs.json 과 대조.
  - 딥러닝: DLInputs(ctx, version_spec, 'refit') + 저장 전처리기(판 5개 md5 같음 — 대조) + DLClassifier.load,
    set_determinism(42)·torch 스레드 4(설정 n_jobs)·GPU 상한 0.4 이하, 묶음 예측 predict_pairs_multi.
  - 채점 = evaluate.score_test·h_metrics_test(보고 허가 '3-0', 덜 찬 달 쌍 제외, 판정 기준값 = 판 cv_scores.json 기록값).
출력(--out 아래만 — 기본 <작업 폴더>/report_1118/assets/srv/cand):
  <판>/pred_refit.parquet      lims_data_key·h·fold·pred(판 폴더 pred 파일과 같은 꼴)
  done_<묶음>.json             묶음 끝 표시(서명·파일 md5) — --resume 때 맞으면 그 묶음 예측을 건너뜀
  cand_metrics.csv             판마다 test 지표(쌍 = 덜 찬 달 뺀 test 쌍 — 판 test 점수와 같은 모집단): Recall·Precision·F1·F2·
                               MCC·PR-AUC(구간 가중·60일 통)·AUC·검사축소율·오탐률·검사축소율(Recall 0.85)·TP·FN·FP·TN·판정 기준값
  verify_report.json           판마다 대조 결과(test_scores 텍스트·최대 차이, h 별 표, LSTM 예측값 직접 대조), 시간·GPU 메모리
                               부족 횟수·환경·입력 md5·스크립트 md5·판 폴더 읽기 전용 대조
  MD5SUMS.txt
종료 코드: 0 통과 · 3 대조 불일치 · 2 점검 실패로 멈춤 · 1 예외.
주의: 후보 13개 가중치는 이 묶음에 없음(결과 표만 남김) — 다시 돌리려면 04_본실험 실행 셸로 그 단계를 다시 학습해야 함. 서버 GPU 길(지휘 11-19 결정 — 상한 0.4·nice 19·
CPU 스레드 8 이하). 트리·로지스틱 예측은 학습 때처럼 CPU, 딥러닝 7판은 학습 때와 같은 GPU 길(CPU 로 도는 길은 없앰).
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _lib_path(name: str) -> Path:
    """같은 폴더 → 위로 올라가며 06_사후분석/공통 에서 찾음(공통 모듈은 한 벌만 둠)."""
    p = HERE / f"{name}.py"
    if p.is_file():
        return p
    for up in HERE.parents:
        q = up / "공통" / f"{name}.py"
        if q.is_file():
            return q
    raise FileNotFoundError(f"{name}.py 를 못 찾음(06_사후분석/공통 확인)")


def _load(name: str):
    sp = importlib.util.spec_from_file_location(name, _lib_path(name))
    if sp is None or sp.loader is None:
        raise ImportError(f"{name}.py 를 못 부름")
    mod = importlib.util.module_from_spec(sp)
    sys.modules[name] = mod
    sp.loader.exec_module(mod)
    return mod


C = _load("srv_common")

CODE_MD5_S3 = "d2577c144b8f3e877b48aab0a660f8e5"
CFG_T = ("s3_0_T.json", "3f6de282d48c4fa90aa94534bd7dc541")
CFG_D = ("s3_0_D.json", "7766be7dff40abee4682dc7f52e00bd5")
TREE_RUNS = ("3-0-CAT", "3-0-XGB", "3-0-LGB", "3-0-RF", "3-0-ET")
LR_RUN = "3-0-LR"
DL_RUNS = ("3-0-GRU", "3-0-TRF", "3-0-LSTMA", "3-0-TCN", "3-0-CMB", "3-0-CMBV")
DL_CHECK = "3-0-LSTM"
STAGE_DIR = {**{n: "s3/3-0-T" for n in TREE_RUNS + (LR_RUN,)}, **{n: "s3/3-0-D" for n in DL_RUNS + (DL_CHECK,)}}
ALG = {"3-0-CAT": "CAT", "3-0-XGB": "XGB", "3-0-LGB": "LGB", "3-0-RF": "RF", "3-0-ET": "ET", "3-0-LR": "LR",
       "3-0-GRU": "GRU", "3-0-TRF": "TRF", "3-0-LSTMA": "LSTMA", "3-0-TCN": "TCN", "3-0-LSTM": "LSTM",
       "3-0-CMB": "CMB", "3-0-CMBV": "CMBV"}
LABEL = {"CAT": "CatBoost", "XGB": "XGBoost", "LGB": "LightGBM", "RF": "랜덤 포레스트", "ET": "ExtraTrees",
         "LR": "로지스틱 회귀", "GRU": "GRU", "TRF": "트랜스포머 인코더", "LSTMA": "LSTM + attention", "TCN": "TCN",
         "LSTM": "LSTM", "CMB": "결합(정형 + 시계열)", "CMBV": "결합(정형 + 시계열 + VAE)"}
#                                  후보 표 이름 = model 묶음 M15c 모델 이름(sec6_calc runs_final.json label 과 같음)
FINAL_LABEL = "데이터 갱신 재학습(2차: 13구조 1위 + 식품 갱신)"   # model 묶음 M19 단계 이름(sec6_calc 최종 줄과 같음)
COMPONENTS = ("weather", "spi", "food", "livestock", "soil", "eco", "gw", "missing")   # scripts/s3_0.py
PERMIT_STAGE = "3-0"
SPLIT = "refit"
GROUPS = ("tree", "lr", "dl")
SCRIPT_FILES = ("cand_predict.py", "srv_common.py", "sec6_lib.py")
FINAL_SPEC_MD5 = "0fbc4d9f40b5a0e7626e1610669d6e1d"   # '2차: 13구조 1위 + 식품 갱신' 판(r1118_common.SPEC_MD5)


def cap_tree_threads(model, n: int) -> dict:
    """저장 트리 모델의 '예측' 스레드를 n 이하로(이 프로세스 안 객체만 — 모델 파일·학습 결과는 그대로). 돌려줌 = 바꾼 기록.
    알고리즘별(서버 venv xgboost 3.3.0·lightgbm 4.7.0·catboost 1.2.10·scikit-learn 1.9.1 의 API — 11-19 확인):
      RF·ET  코드 사본 forest_proba_deterministic 의 joblib 스레드 수 = model.n_jobs_ → min(저장값, n)
             (나무 예측을 더하는 차례는 늘 나무 순서 — 값은 n_jobs 와 무관: 코드 사본 models_tree 구현 세부 11)
      XGB    estimator_.n_jobs(sklearn 쪽 — 예측 입력을 만들 때) + 학습한 booster 의 nthread 하나만 set_param
             (set_params 는 학습 인자 전부를 booster 에 다시 넘겨서 쓰지 않음)
      LGBM   estimator_.set_params(n_jobs=…) — predict 의 num_threads 기본값 = n_jobs(lightgbm LGBMModel.predict)
      CAT    predict_proba 의 thread_count 기본 -1(모델의 thread_count 를 쓰지 않고 CPU 수를 따름) → 이 객체의
             estimator_.predict_proba 에 thread_count=n 을 붙임(코드 사본 CatBoostModel._predict 가 이 메서드를 부름)
      LR     BLAS 스레드 = 환경변수(bootstrap 의 set_thread_env) — 여기서 바꿀 것 없음
    행마다 나무를 같은 차례로 더하는 예측이라 값은 스레드 수와 무관하다고 보고, 판 기록 대조(test_scores 텍스트·h 별 표)로 확인."""
    import functools

    n = int(n)
    if n < 1:
        C.die(f"스레드 수는 1 이상: {n}")
    algo = getattr(model, "algo", "?")
    est = getattr(model, "estimator_", None)
    rec = {"algo": algo, "threads": n, "saved_n_jobs": getattr(model, "n_jobs_", None)}
    if algo in ("RF", "ET"):
        before = int(model.n_jobs_ or 1)
        model.n_jobs_ = min(before, n)
        rec.update({"how": "n_jobs_(joblib 스레드)", "before": before, "after": model.n_jobs_})
    elif algo == "XGB":
        before = est.n_jobs
        if before is None or int(before) > n or int(before) < 1:
            est.n_jobs = n
            est.get_booster().set_param({"nthread": n})
        rec.update({"how": "estimator_.n_jobs + booster nthread", "before": before, "after": est.n_jobs})
    elif algo == "LGBM":
        before = est.n_jobs
        if before is None or int(before) > n or int(before) < 1:
            est.set_params(n_jobs=n)
        rec.update({"how": "estimator_.set_params(n_jobs)", "before": before, "after": est.n_jobs})
    elif algo == "CAT":
        est.predict_proba = functools.partial(type(est).predict_proba, est, thread_count=n)
        rec.update({"how": "predict_proba(thread_count=n) — 기본 -1(CPU 수) 대신", "before": -1, "after": n})
    elif algo == "LR":
        rec.update({"how": "BLAS 환경변수(set_thread_env)", "before": None, "after": n})
    else:
        C.die(f"모르는 트리 알고리즘 {algo!r} — 스레드를 낮출 수 없음")
    return rec


ProcPeak = C.ProcPeak        # srv_common 으로 옮김(chan_importance 도 같이 씀 — 11-19 5회차)


def parse_args(argv):
    ap = argparse.ArgumentParser(description="13구조 후보 test 다시 예측·대조·[A] 지표(재학습 없음)", allow_abbrev=False)
    ap.add_argument("--results-root", default=str(C.ROOT / "데이터" / "results"))
    ap.add_argument("--data-root", default=str(C.ROOT / "데이터"))
    ap.add_argument("--code-root", default=str(C.ROOT / "04_본실험" / "코드"))
    ap.add_argument("--out", default=str(C.OUT_ROOT / "07_후보13개_평가재예측" / "결과"))
    ap.add_argument("--groups", default=",".join(GROUPS), help="tree,lr,dl 중(쉼표)")
    ap.add_argument("--no-lstm-check", action="store_true", help="dl 묶음에서 3-0-LSTM 대조 예측을 뺌")
    ap.add_argument("--device", choices=("cuda",), default="cuda", help="딥러닝 장치(학습 때 cuda — CPU 길은 없앰)")
    ap.add_argument("--gpu-fraction", type=float, default=0.4, help="GPU 메모리 상한(0.4 이하)")
    ap.add_argument("--min-free-gib", type=float, default=16.0,
                    help="시작 때 GPU 여유가 이보다 적으면 멈춤(기본 = 상한 0.4 × 40 GiB — 공용 GPU 를 다투지 않게)")
    ap.add_argument("--threads", type=int, default=8, help="OMP 등 스레드(1~8 — 학습 때 8, 서버 규칙 8 이하)")
    ap.add_argument("--tol", type=float, default=1e-9, help="점수 대조 허용 차이(0 초과 1e-6 이하)")
    ap.add_argument("--final-pred", help="최종 판 pred_refit.parquet(report_1118/predict) — 지표 한 줄만 더함")
    ap.add_argument("--final-vdir", default=str(C.ROOT / "05_최종모델" / "개별보고서_3-0-LSTM"))
    ap.add_argument("--check-only", action="store_true", help="기록·md5 대조만 하고 끝(예측 없음 — 가벼움)")
    ap.add_argument("--resume", action="store_true", help="묶음 끝 표시가 맞으면 그 묶음 예측을 건너뜀(--overwrite 와 같이)")
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    peak = ProcPeak().start()            # 최대 상주 메모리·스레드 수·걸린 시간(verify_report 'proc')
    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    if not 1 <= args.threads <= 8:
        C.die("--threads 는 1~8(서버 규칙 — CPU 스레드 8 이하)")
    if not groups or any(g not in GROUPS for g in groups) or len(set(groups)) != len(groups):
        C.die(f"--groups 는 {GROUPS} 중에서 겹치지 않게: {args.groups!r}")
    if not 0 < args.tol <= C.PRED_TOL_MAX:
        C.die(f"--tol 은 0 초과 {C.PRED_TOL_MAX} 이하")
    if args.resume and not args.overwrite:
        C.die("--resume 은 --overwrite 와 같이")
    out = C.resolve_out(args.out)
    out.mkdir(parents=True, exist_ok=True)       # check_resources(디스크 여유)가 폴더를 봄 — assets/srv 아래(resolve_out 이 확인)
    lock = None if args.check_only else C.ensure_lock()      # 점검만은 쓰기·계산이 없어 잠금 없이(다른 실행 중에도 됨)
    inputs_root = C.check_readonly_path(args.results_root, "결과 뿌리")
    data_root = C.check_readonly_path(args.data_root, "자료 뿌리")
    code_root = C.check_readonly_path(args.code_root, "코드 사본")
    code = C.bootstrap(code_root, args.threads, CODE_MD5_S3)

    import gc
    import json

    import numpy as np
    import pandas as pd

    from lst import evaluate as ev
    from lst import folds as fd
    from lst import inputs as ip
    from lst import resources as rs
    from lst import runner as rn
    from lst import wiring as wr
    from lst.paths import resolve

    L = _load("sec6_lib")

    def jnorm(o):
        """JSON 한 번 거친 꼴(저장 json 과 견줄 때 tuple·numpy 값 차이를 없앰)."""
        return json.loads(json.dumps(o, ensure_ascii=False, default=float))

    t_all = time.time()
    rep = {"what": "13구조 후보 test 다시 예측·대조(재학습 없음)", "started": C.now(), "lock": lock,
           "args": {k: (C.tilde(v) if isinstance(v, str) else v) for k, v in vars(args).items()},
           "scripts_md5": C.scripts_md5(HERE, SCRIPT_FILES), "code_md5": code}
    names = []
    if "tree" in groups:
        names += list(TREE_RUNS)
    if "lr" in groups:
        names.append(LR_RUN)
    if "dl" in groups:
        names += list(DL_RUNS) + ([] if args.no_lstm_check else [DL_CHECK])

    # ---- 판 기록·설정·입력 대조
    cfg_t = C.load_stage_cfg(code_root, *CFG_T)
    cfg_d = C.load_stage_cfg(code_root, *CFG_D)
    for k in ("samples", "incomplete_months", "context", "seed"):
        if cfg_t[k] != cfg_d[k]:
            C.die(f"T·D 설정의 {k} 가 다름 — 자료 묶음을 하나로 읽을 수 없음")
    runs = {}
    for n in names:
        vdir = (inputs_root / STAGE_DIR[n] / n).resolve()
        spec, run_meta, done, info = C.check_run(vdir, code)
        if spec.name != n or spec.algorithm != ALG[n] or spec.W != 60:
            C.die(f"{n}: 판 설정이 예상과 다름(이름 {spec.name}, 알고리즘 {spec.algorithm}, W {spec.W})")
        cfg = cfg_d if spec.kind == "dl" else cfg_t
        if resolve(inputs_root, cfg["dirs"][f"3-0-{'D' if spec.kind == 'dl' else 'T'}"]).resolve() != vdir.parent:
            C.die(f"{n}: 설정이 가리키는 단계 폴더와 판 폴더가 다름")
        info["inputs_md5"] = C.check_input_md5(cfg, run_meta, data_root, inputs_root)
        cv = rn._load_scores(vdir / "cv_scores.json")
        info["threshold"] = float(cv["threshold"]["threshold"])
        info["cv_band_weighted"] = float(cv["cv_band_weighted"])
        info["model_md5"] = C.file_md5(vdir / "model_refit")
        info["n_pairs_run_meta"] = int(run_meta["timings"][SPLIT]["n_pairs"])
        if spec.kind == "tree" and rn.is_chain_boost(spec):
            nit = rn.load_n_iter(vdir)
            if nit is None:
                C.die(f"{n}: 부스팅 판인데 n_iter.json 없음")
            cn = int(nit["selection"]["common_n"])
            if cn != int(nit["summary"]["common_n"]):
                C.die(f"{n}: n_iter.json selection·summary 의 common_n 이 다름")
            info["common_n"] = cn
        runs[n] = {"vdir": vdir, "spec": spec, "run_meta": run_meta, "info": info}
        C.log(f"{n}: 판 설정·code_md5·입력 md5 대조 통과(판정 기준값 {info['threshold']}, "
              f"공통 N {info.get('common_n')})")
    rep["runs"] = {n: r["info"] for n, r in runs.items()}
    fp_before = C.ro_fingerprint([r["vdir"] for r in runs.values()])
    rep["ro_files"] = len(fp_before)
    if "dl" in groups:      # 딥러닝 판(결합 2개 포함)의 저장 전처리기가 모두 같은지 — 점검만에서도 봄(다르면 dl 묶음을 한 입력으로
        #                     같이 예측 못 함 — 실행 중 tree·lr 이 끝난 뒤에야 멈추지 않게 srv_run.sh check 에서 먼저 잡음)
        dl_names = [n for n in DL_RUNS + (DL_CHECK,) if n in runs]
        prep_md5 = {n: C.file_md5(runs[n]["vdir"] / f"inputs_{SPLIT}" / "dl_preprocessor.json") for n in dl_names}
        rep["dl_prep_md5"] = prep_md5
        if len(set(prep_md5.values())) != 1:
            C.die(f"딥러닝 판들의 저장 전처리기가 다름(한 입력으로 같이 예측 못 함): {prep_md5}")
        C.log(f"딥러닝 {len(dl_names)}판 저장 전처리기 md5 같음({next(iter(prep_md5.values()))})")
    if args.check_only:
        rep["proc"] = peak.stop()
        C.write_json(out / "check_only.json", rep, overwrite=True)
        C.log(f"점검만 끝 — 판 {len(runs)}개 대조 통과 → {C.tilde(out / 'check_only.json')}")
        return 0

    # ---- 자료
    rs.check_resources(out)
    samples_path = resolve(inputs_root, cfg_t["samples"])
    inc_path = resolve(inputs_root, cfg_t["incomplete_months"])
    samples = ev.SampleTable.read(samples_path)
    inc = ev.load_incomplete(inc_path)
    n_exp = samples.expected_pairs(SPLIT)
    rep["env"] = C.env_info()
    sig_env = {k: rep["env"].get(k) for k in ("torch", "torch_cuda", "cudnn", "nvidia_driver", "numpy", "pandas")}
    w = None

    def context():
        nonlocal w
        if w is None:
            t0 = time.time()
            C.log("자료 묶음(context) 읽기 …")
            w = wr.load(cfg_t["context"], data_root, inputs_root, COMPONENTS)
            rep["context_seconds"] = round(time.time() - t0, 1)
        return w

    def group_sig(gnames, extra):
        return {"code_md5": code, "scripts_md5": rep["scripts_md5"], "env": sig_env,
                "models": {n: runs[n]["info"]["model_md5"] for n in gnames}, **extra}

    def reusable(g, sig):
        dp = out / f"done_{g}.json"
        if not (args.resume and dp.is_file()):
            return None
        d = C.read_json(dp)
        if d.get("sig") != C.jsonable(sig):
            return None
        for n, m5 in (d.get("files") or {}).items():
            p = out / n / "pred_refit.parquet"
            if not p.is_file() or C.file_md5(p) != m5:
                return None
        return d

    def save_group(g, sig, preds: dict, info: dict):
        files = {}
        for n, df in preds.items():
            if not len(df) == n_exp == runs[n]["info"]["n_pairs_run_meta"]:
                C.die(f"{n}: 예측 쌍 {len(df)} ≠ 기대 {n_exp} · run_meta {runs[n]['info']['n_pairs_run_meta']}")
            p = C.write_parquet(df, out / n / "pred_refit.parquet", overwrite=args.overwrite)
            files[n] = C.file_md5(p)
        C.write_json(out / f"done_{g}.json", {"group": g, "sig": sig, "files": files, "info": info,
                                              "finished": C.now()}, overwrite=True)
        return files

    check = (lambda: rs.check_resources(out))
    rep["predict"] = {}

    # ---- 트리 묶음
    if "tree" in groups:
        from lst import models_tree as mtr

        sig = group_sig(TREE_RUNS, {"group": "tree"})
        d_old = reusable("tree", sig)
        if d_old:
            rep["predict"]["tree"] = {**d_old["info"], "reused": True}
            C.log("tree: 앞 실행의 예측을 그대로 씀(끝 표시 맞음)")
        else:
            ww = context()
            lead = runs[TREE_RUNS[0]]["spec"]
            vs = wr.version_spec(lead)
            asm = ip.TreeInputs(ww.ctx, vs, SPLIT)
            jobs, specs = {}, []
            for n in TREE_RUNS:
                r = runs[n]
                vs_i = wr.version_spec(r["spec"])
                cols_i = ip.TreeInputs(ww.ctx, vs_i, SPLIT).columns
                saved = rn.read_json(r["vdir"] / f"columns_{SPLIT}.json")["columns"]
                if list(cols_i) != list(saved) or list(asm.columns) != list(saved):
                    C.die(f"{n}: 저장 칼럼과 지금 조립 칼럼이 다름")
                ti = rn.read_json(r["vdir"] / f"inputs_{SPLIT}" / "tree_inputs.json")
                if ti.get("scale") or ti.get("scaler") is not None or ti.get("spec") != jnorm(vs_i.to_dict()):
                    C.die(f"{n}: 저장 tree_inputs.json 이 지금 판 설정·조립과 다름")
                model = mtr.TreeModel.load(r["vdir"] / f"model_{SPLIT}")
                rep.setdefault("threads_applied", {})[n] = cap_tree_threads(model, args.threads)
                if rn.is_chain_boost(r["spec"]):
                    jobs[n] = (model, "iters", [r["info"]["common_n"]])
                else:
                    jobs[n] = (model, "plain", None)
                specs.append(r["spec"])
            t0 = time.time()
            C.log(f"tree: test 쌍 예측 시작({', '.join(TREE_RUNS)} — 입력 한 번, 같은 행 묶기 {rn.row_dedupe_ok(specs)})")
            res = rn.eval_pairs_chain(jobs, asm, samples, SPLIT, lead.W, check=check,
                                      dedupe_rows=rn.row_dedupe_ok(specs), copy_inputs=len(jobs) > 1)
            preds = {}
            for n, (_, kind, arg) in jobs.items():
                preds[n] = res["iters"][n][int(arg[0])] if kind == "iters" else res["plain"][n]
            info = {"seconds": round(time.time() - t0, 1), "predict_seconds": res["seconds"],
                    "input_seconds": res["input_seconds"], "n_pairs": res["n_pairs"]}
            info["files"] = save_group("tree", sig, preds, info)
            rep["predict"]["tree"] = info
            C.log(f"tree: 끝 {info['seconds']:.0f}초")
            del asm, jobs, res, preds
            gc.collect()

    # ---- 로지스틱
    if "lr" in groups:
        from lst import models_tree as mtr

        sig = group_sig((LR_RUN,), {"group": "lr"})
        d_old = reusable("lr", sig)
        if d_old:
            rep["predict"]["lr"] = {**d_old["info"], "reused": True}
            C.log("lr: 앞 실행의 예측을 그대로 씀(끝 표시 맞음)")
        else:
            ww = context()
            r = runs[LR_RUN]
            vs = wr.version_spec(r["spec"])
            t0 = time.time()
            known = samples.known_frame()
            rows = rn.add_bounds(fd.make_train_rows(known, fd.SPLITS[SPLIT]), r["spec"].W)
            asm = ip.TreeInputs(ww.ctx, vs, SPLIT, scale=True).fit(rows)
            del rows, known
            ti = rn.read_json(r["vdir"] / f"inputs_{SPLIT}" / "tree_inputs.json")
            now_state = jnorm(asm.scaler.state())
            if not ti.get("scale") or ti.get("spec") != jnorm(vs.to_dict()) or ti.get("scaler") != now_state:
                C.die(f"{LR_RUN}: 표준화 통계(refit train)가 저장 inputs_{SPLIT}/tree_inputs.json 과 다름")
            saved = rn.read_json(r["vdir"] / f"columns_{SPLIT}.json")["columns"]
            if list(asm.columns) != list(saved):
                C.die(f"{LR_RUN}: 저장 칼럼과 지금 조립 칼럼이 다름")
            model = mtr.TreeModel.load(r["vdir"] / f"model_{SPLIT}")
            rep.setdefault("threads_applied", {})[LR_RUN] = cap_tree_threads(model, args.threads)
            C.log(f"lr: 표준화 통계 대조 통과({time.time() - t0:.0f}초) — test 쌍 예측 시작")
            preds, secs, t_in = rn.predict_pairs_multi({LR_RUN: model}, asm, samples, SPLIT, r["spec"].W, check=check,
                                                       dedupe_rows=False, copy_inputs=False)
            info = {"seconds": round(time.time() - t0, 1), "predict_seconds": secs, "input_seconds": t_in}
            info["files"] = save_group("lr", sig, preds, info)
            rep["predict"]["lr"] = info
            C.log(f"lr: 끝 {info['seconds']:.0f}초")
            del asm, preds
            gc.collect()

    # ---- 딥러닝
    if "dl" in groups:
        # dl_names·prep_md5 = 위 '판 기록·설정·입력 대조' 끝에서 잰 값(전처리기 md5 가 모두 같음을 이미 확인)
        sig = group_sig(dl_names, {"group": "dl", "device": args.device, "prep_md5": prep_md5})
        d_old = reusable("dl", sig)
        if d_old:
            rep["predict"]["dl"] = {**d_old["info"], "reused": True}
            C.log("dl: 앞 실행의 예측을 그대로 씀(끝 표시 맞음)")
        else:
            import torch

            from lst import models_dl as md

            if args.device == "cuda":
                rep["gpu"] = C.gpu_setup(args.gpu_fraction, args.min_free_gib)
            ww = context()
            lead = runs[dl_names[0]]
            vs = wr.version_spec(lead["spec"])
            asm = ip.DLInputs(ww.ctx, vs, SPLIT)
            asm.prep = ip.DLPreprocessor.load(lead["vdir"] / f"inputs_{SPLIT}" / "dl_preprocessor.json")
            pspec = {k: v for k, v in jnorm(asm.prep.spec.to_dict()).items() if k != "name"}
            models = {}
            for n in dl_names:
                r = runs[n]
                vs_i = {k: v for k, v in jnorm(wr.version_spec(r["spec"]).to_dict()).items() if k != "name"}
                if vs_i != pspec:
                    C.die(f"{n}: 판 설정(이름 뺀)이 저장 전처리기 설정과 다름")
                saved = rn.read_json(r["vdir"] / f"columns_{SPLIT}.json")["columns"]
                if list(asm.columns) != list(saved):
                    C.die(f"{n}: 저장 칼럼과 지금 전처리기 칼럼이 다름")
                ap_ = rn.read_json(r["vdir"] / f"applied_params_{SPLIT}.json")
                m = md.DLClassifier.load(r["vdir"] / f"model_{SPLIT}", device=args.device)
                dims = {"W": int(r["spec"].W), "C": len(asm.prep.seq_channel_names), "S": len(asm.prep.static_names)}
                n_params = int(sum(p.numel() for p in m.net.parameters()))
                bad = []
                if m.arch != r["spec"].algorithm or ap_.get("arch") != r["spec"].algorithm:
                    bad.append(f"구조 {m.arch}·{ap_.get('arch')}")
                if list(m.cat_sizes or []) != list(asm.cat_sizes or []):
                    bad.append(f"범주 크기 {m.cat_sizes}·{asm.cat_sizes}")
                if dict(m.dims) != dims:
                    bad.append(f"입력 모양 {m.dims}·{dims}")
                if n_params != ap_.get("n_params"):
                    bad.append(f"파라미터 수 {n_params} ≠ {ap_.get('n_params')}")
                if bad:
                    C.die(f"{n} 모델 점검 실패: " + "; ".join(bad))
                models[n] = m
            if args.device == "cuda":
                rs.limit_gpu_memory(args.gpu_fraction)      # 모델 읽기(resolve_device)가 0.4 로 다시 정하므로 인자 값으로
            det = md.set_determinism(int(cfg_d["seed"]))
            n_torch = min(int(cfg_d["n_jobs"]), args.threads)       # 학습 때 설정 n_jobs(4 — configs/s3_0_D.json) — --threads 가 작으면 그 값
            torch.set_num_threads(n_torch)
            rep.setdefault("threads_applied", {})["dl"] = {"how": "torch.set_num_threads", "config_n_jobs": int(cfg_d["n_jobs"]),
                                                           "after": n_torch}
            ooms0 = int(torch.cuda.memory_stats().get("num_ooms", 0)) if args.device == "cuda" else 0
            t0 = time.time()
            C.log(f"dl: test 쌍 예측 시작({', '.join(dl_names)} — 입력 한 번, 장치 {args.device})")
            preds, secs, t_in = rn.predict_pairs_multi(models, asm, samples, SPLIT, lead["spec"].W, check=check,
                                                       dedupe_rows=False, copy_inputs=False)
            info = {"seconds": round(time.time() - t0, 1), "predict_seconds": secs, "input_seconds": t_in,
                    "determinism": det, "device": args.device}
            if args.device == "cuda":
                info["cuda_num_ooms_during"] = int(torch.cuda.memory_stats().get("num_ooms", 0)) - ooms0
                info["cuda_max_memory_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2 ** 30, 3)
                if info["cuda_num_ooms_during"]:
                    C.log(f"[주의] dl: 예측 중 GPU 메모리 부족 {info['cuda_num_ooms_during']}번 — 예측 묶음이 줄었을 수 있음")
            info["files"] = save_group("dl", sig, preds, info)
            rep["predict"]["dl"] = info
            C.log(f"dl: 끝 {info['seconds']:.0f}초")
            del asm, models, preds
            gc.collect()

    # ---- 채점·대조·[A] 지표
    permit = ev.report_permit(PERMIT_STAGE, "report_assets 후보 비교표 — 13구조 후보 판 저장 모델로 다시 낸 test 예측이 판 "
                                            "기록과 같은지 대조하고 [A] 지표를 계산(재학습 없음)")
    rep["test_permit"] = {"stage": permit.stage, "reason": permit.reason, "at": C.now()}
    truth = ev.TestTruth.load(samples_path, permit)
    mt, ha = L.load_project_metrics(code_root)
    rep["scores"] = {}
    metric_rows = []

    def a_metrics(pred_df, thr, label, name, role):
        P = ev.prepare_pairs(pred_df, samples, SPLIT)
        y = truth.y_for(P.keys)
        bad = fd.incomplete_pair_mask(P.d_days, P.src_route, inc)
        keep = ~bad
        u = L.u_tie(ha, P.keys[keep], P.h[keep])
        r = L.scope_row(mt, y[keep], P.pred[keep], P.h[keep], u, thr)
        return {"판": name, "보고 이름": label, "역할": role, **r}

    for n in names:
        r = runs[n]
        p = out / n / "pred_refit.parquet"
        if not p.is_file():
            C.die(f"{n}: 예측 파일 없음({C.tilde(p)})")
        pred = pd.read_parquet(p)
        thr = r["info"]["threshold"]
        t = ev.score_test(pred, samples, truth, thr, inc)
        sc = {"test_scores": C.compare_scores(t, r["vdir"] / "test_scores.json", args.tol)}
        hm = ev.h_metrics_test(pred, samples, truth, thr, inc)
        sc["h_metrics_test"] = C.compare_h_metrics_rows(hm, r["vdir"] / "h_metrics.csv", "test", args.tol)
        sc["test_band_weighted"] = {"기록": rn._load_scores(r["vdir"] / "test_scores.json")["report"]["pr_auc_band_weighted"],
                                    "다시": t["report"]["pr_auc_band_weighted"]}
        if n == DL_CHECK:
            old = pd.read_parquet(r["vdir"] / "pred_refit.parquet")
            j = old.merge(pred, on=["lims_data_key", "h"], how="outer", suffixes=("_old", "_new"), indicator=True)
            both = j["_merge"] == "both"
            diff = (j.loc[both, "pred_old"] - j.loc[both, "pred_new"]).abs()
            sc["pred_direct"] = {"n_old": int(len(old)), "n_new": int(len(pred)), "n_both": int(both.sum()),
                                 "n_equal": int((diff == 0).sum()), "max_abs_diff": float(diff.max()) if len(diff) else None,
                                 "pass": bool(both.all() and (diff <= args.tol).all())}
        sc["pass"] = all(v.get("pass") for v in sc.values() if isinstance(v, dict) and "pass" in v)
        rep["scores"][n] = sc
        alg = ALG[n]
        metric_rows.append(a_metrics(pred, thr, LABEL[alg], n,
                                     "후보(13구조)" if n != DL_CHECK else "후보(13구조) — 2차 1위(식품 갱신 전)"))
        C.log(f"{n}: 대조 {'통과' if sc['pass'] else '불일치'} — test 구간 가중 기록 {sc['test_band_weighted']['기록']} · "
              f"다시 {sc['test_band_weighted']['다시']}, 텍스트 같음 {sc['test_scores']['text_equal']}")
        del pred, t, hm
        gc.collect()

    if args.final_pred:
        # 최종 판은 다른 코드(food2c)로 학습한 판 — 이 코드의 VariantSpec·채점 함수로 다시 재지 않고, 판 기록의 spec_md5 를
        # 보고 판 test 점수(구간 가중)를 sec6_lib(같은 lst/metrics.py)로 다시 내어 기록과 대조만 함
        fpath = C.check_readonly_path(args.final_pred, "최종 판 예측")
        fvdir = C.check_readonly_path(args.final_vdir, "최종 판 폴더")
        badf = [n for n in ("started.json", "done.json", "run_meta.json")
                if C.read_json(fvdir / n).get("spec_md5") != FINAL_SPEC_MD5]
        if badf:
            C.die(f"--final-vdir 기록 {badf} 의 spec_md5 가 최종 판 {FINAL_SPEC_MD5} 가 아님")
        fthr = float(rn._load_scores(fvdir / "cv_scores.json")["threshold"]["threshold"])
        frec = float(rn._load_scores(fvdir / "test_scores.json")["report"]["pr_auc_band_weighted"])
        fpred = pd.read_parquet(fpath)
        row = a_metrics(fpred, fthr, FINAL_LABEL, "최종", "최종")
        rep["final"] = {"pred": C.tilde(fpath), "pred_md5": C.file_md5(fpath), "threshold": fthr,
                        "test_band_weighted": {"기록": frec, "다시": row["pr_auc_band"]},
                        "pass": abs(frec - float(row["pr_auc_band"])) <= args.tol}
        metric_rows.insert(0, row)
        del fpred

    cols = {"recall": "Recall", "precision": "Precision", "f1": "F1 Score", "f2": "F2 Score", "mcc": "MCC",
            "pr_auc_band": "PR-AUC(구간 가중)", "pr_auc_pooled": "PR-AUC(60일 통)", "auc": "AUC", "reduction": "검사축소율",
            "fpr": "오탐률", "r_reduction": "검사축소율(Recall 0.85)", "r_threshold": "Recall 0.85 임계값",
            "r_recall": "Recall 0.85 지점 실제 Recall", "inspect_ratio": "검사 대상 비율", "recall_band": "Recall(구간 가중)",
            "threshold": "판정 기준값", "tp": "TP", "fn": "FN", "fp": "FP", "tn": "TN", "n_pairs": "쌍 수",
            "n_pos_pairs": "검출 쌍 수"}
    mdf = pd.DataFrame(metric_rows)
    mdf = mdf[["판", "보고 이름", "역할"] + [k for k in cols if k in mdf.columns]].rename(columns=cols)
    C.write_csv(mdf, out / "cand_metrics.csv", overwrite=args.overwrite)

    fp_after = C.ro_fingerprint([r["vdir"] for r in runs.values()])
    rep["ro_changed"] = C.ro_diff(fp_before, fp_after)
    checks = {n: v["pass"] for n, v in rep["scores"].items()}
    if "final" in rep:
        checks["최종"] = rep["final"]["pass"]
    rep["checks"] = checks
    rep["pass"] = bool(checks) and all(checks.values()) and not rep["ro_changed"]
    rep["seconds_total"] = round(time.time() - t_all, 1)
    rep["proc"] = peak.stop()
    C.log(f"자원: 최대 상주 메모리 {rep['proc']['vm_hwm_gib']} GiB, 스레드 수 최대 {rep['proc']['threads_max_sampled']}"
          f"({rep['proc']['sample_interval_s']}초 표본), {rep['proc']['seconds']}초")
    rep["finished"] = C.now()
    C.write_json(out / "verify_report.json", rep, overwrite=True)
    files = [f"{n}/pred_refit.parquet" for n in names] + ["cand_metrics.csv", "verify_report.json"]
    C.write_md5sums(out, files)
    if rep["ro_changed"]:
        C.log(f"[주의] 판 폴더 파일이 바뀜(읽기 전용 대조 실패): {rep['ro_changed'][:5]}")
    C.log(f"끝 — {'통과' if rep['pass'] else '불일치'}, {rep['seconds_total']:.0f}초 → {C.tilde(out)}")
    return 0 if rep["pass"] else 3


if __name__ == "__main__":
    C.run_main(main)

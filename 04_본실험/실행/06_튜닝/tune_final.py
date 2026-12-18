# -*- coding: utf-8 -*-
"""tune_final.py — 개별보고서 최종 모델(3-0-LSTM, 식품 특성 갱신판) 딥러닝 설정 튜닝 + 판정.

판정 규칙: 소수 4자리 반올림, 채택 = 검증(3 fold 평균 구간 가중 PR-AUC) > 0.0319 이고 test(구간 가중 PR-AUC) ≥ 0.0181.
(결과: 검증 0.0361 로 올랐지만 평가가 0.0151 로 떨어져 채택하지 않음)

무엇을 그대로 쓰는가(04_본실험/코드 를 import 만 함):
  대상 판 설정  = scripts/s3_0.py make_specs_fn + 대상 판 실행 설정(_code/configs/s3_0_D_food2x.json) → '3-0-LSTM'
                  (설정 md5·판 설정 md5·code_md5·입력 파일 md5 를 대상 판 기록과 대조 — 하나라도 다르면 멈춤)
  입력·모델     = lst/wiring.load(설정 context — 식품 고정표 v2) 의 make_inputs·make_model·fit_kwargs
  학습 행       = lst/folds.make_train_rows + runner.add_bounds(= runner._train_rows, 언더샘플링 없음)
  튜닝          = scripts/s8_d.tune_part(t000 + TPE 씨앗 42 19회, 묶음 (10,3,3,3), tuning.select_tuned)
                  + lst/tuning_dl.DLTrialScorer(시도·fold 기록 jsonl 이어하기) — 사슬 상태·실험 로그·MLflow 안 씀
  최종 판       = runner.run_group(3 fold + refit, 이 폴더 안의 따로 둔 실험 로그) + runner.report_stage(test 채점·h 별 표)
바꾸는 것: 시도마다 판 params 만({"dl": …} — 범위 = tuning_dl 그대로). 그 밖(자료·입력·h 규칙·에폭·조기 종료·평가 쌍·채점·
threshold 규칙·씨앗 42·n_jobs 4)은 대상 판과 같음.

명령(실행/06_튜닝/29_튜닝.sh 가 부름):
  check    대조만(GPU·학습 없음): 설정·code_md5·판 설정 md5·입력 md5(식품 갱신판) — check.json
  probe    fold1 하나: t000(지금 판 설정)·heavy(범위에서 학습 시간이 가장 긴 설정)·gpumax(범위에서 GPU 메모리를 가장 많이
           쓰는 설정 — 배치 2048·은닉 256·2층, 1 에폭만) 학습 → 학습·평가 입력·예측 시간, GPU 최대 메모리, 호스트 RAM
           (VmRSS·VmHWM·ru_maxrss — 학습 입력 전·후, 평가 입력 뒤) → RAM 계획(ram_plan: TRAIN_CACHE all/current·final
           에 필요한 GiB), t000 fold1 점수 대 대상 판 fold1 — probe/probe.json(튜닝 기록에는 안 씀)
  tune     probe 의 t000 fold1 차이 > 1e-4(판정 보류가 정해짐)면 시작 안 함 →
           probe 의 RAM 계획으로 TRAIN_CACHE 를 정함(auto) → t000 + 19 시도 → search/tune_LSTM.json 등(멈추면 같은 명령으로
           끝난 (시도, fold) 건너뛰고 이어 감)
  final    고른 설정이 있으면 3 fold + refit·test 채점(이 판에서만 test) → final/<판>/ · decision.json · summary_*.csv
           고른 설정이 없으면 학습 없이 decision.json('지금 최종 유지')
           환경 대조(t000 다시 학습 CV·probe fold1 대 지금 판)가 어긋나면 판정을 보류하고 decision.json 맨 위 warning 에 적음
           decision.json 이 이미 있으면 요약만 다시 만듦. 단계 표를 쓴 뒤 판정 전에 멈췄으면 그 표를 final/_superseded 로 옮기고 이어 감
  summary  기록만 읽어 summary_*.csv·summary.json 다시 만듦(학습 없음)
  status   진행 요약(학습 없음)
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import gc
import hashlib
import json
import math
import os
import sys
import time
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]   # 리스테리아 폴더

# ================================================================ 고정값(대상 판 기록 — 서버에서 잰 값)
PINS = {
    "variant": "3-0-LSTM",
    "variant_dir": "05_최종모델/개별보고서_3-0-LSTM",   # --vdir 기본값(리스테리아 폴더 기준)
    "config_rel": "configs/s3_0_D_food2x.json",        # --code-root 아래
    "config_md5": "bed4ecd73632f44bcf0f743a4c255ba4",
    "code_md5": "441a4e579cbc0867e2986f986e50dadb",
    "spec_md5": "0fbc4d9f40b5a0e7626e1610669d6e1d",
    "cv": 0.03192125898879967,
    "test": 0.01807816562068324,
    "food_key": "inputs:s0/0-6_static_v2/식품_고정표.parquet",
    "food_md5": "aa888a8374b6e20e9e075870a03d6213",
    "old_food_rel": "s0/0-6_static/식품_고정표.parquet",
}
FOLDS = ("fold1", "fold2", "fold3")
SPLITS = FOLDS + ("refit",)
FINAL_NAME = "3-0-LSTM-tuned"
LABEL = "LSTM"
PREP_TOL = 1e-9                     # 전처리기 통계 대조: 정확히 같지 않으면 이 상대 차이 안이어야(넘으면 멈춤)
HEAVY_RAW = {"lr": 1e-3, "batch_size": 256, "hidden": 256, "layers": 2, "dropout": 0.25, "pos_weight": 4.0,
             "loss": "focal", "focal_gamma": 2, "focal_alpha": 0.75}   # probe: 학습 시간 최악(배치 최소·폭 최대·2층·focal)
GPUMAX_RAW = {"lr": 1e-3, "batch_size": 2048, "hidden": 256, "layers": 2, "dropout": 0.25, "pos_weight": 4.0,
              "loss": "focal", "focal_gamma": 2, "focal_alpha": 0.75}  # probe: GPU 메모리 최악(배치 최대·폭 최대·2층) — 1 에폭만
PROBE_MODELS = ("t000", "heavy", "gpumax")
TUNE_BATCH_MAX = 11                 # 첫 묶음 = t000 다시 학습 1 + 시도 10 → 평가 예측 표가 한꺼번에 가장 많은 때
RAM_RESERVE_GIB = 15.0              # RAM 계획: 필요량 + 이만큼이 가용 RAM 안이어야 시작(남 몫·쪽 캐시 여유)
RULE_READ = ("판정 규칙: 소수 4자리 반올림(프로젝트 규칙 metrics.round4 — 사사오입) 뒤 비교. 채택 = "
             "검증(시간순 교차검증 3 fold 평균 구간 가중 PR-AUC) 반올림값 > 지금 최종 반올림값 이고 "
             "test(구간 가중 PR-AUC) 반올림값 ≥ 지금 최종 반올림값. 그 밖이면 지금 최종 유지")
NOTES = (
    "학습 행 = 시료마다 h 하나(해시) 그대로 — 불검출을 줄이지 않음(언더샘플링 없음). fold 마다 행 수·검출 수·전처리기 통계를 "
    "지금 판 기록과 대조(train_rows_check.jsonl)",
    "검출 쌍 가중치(pos_weight) 범위 1~4 는 예전 8-D 에서 '불검출 4배 고정(언더샘플링)'을 전제로 정한 범위(4 = 손실상 균형). "
    "이번 학습 행은 불검출이 검출의 약 330배라 4 도 균형과 거리가 멂 — 범위는 그대로 둠",
    "시도 단계에서는 test 를 보지 않음(test 는 최종 판에서만 — runner.report_stage)",
    "프로젝트 사슬 상태(logs/chain_state*.json)·실험 로그(logs/experiment_log.jsonl)·MLflow 에는 쓰지 않음",
    "예전 8-D 대비 n_jobs 4(8-D 8)·GPU 상한 0.4(8-D 0.25)·학습 seed 42(8-D 대상 5-LSTM 0)·언더샘플링 없음(8-D 불검출 4배 고정) "
    "— 모두 대상 판(3-0-LSTM) 실행 설정 그대로",
)
CUDA_CTX_GIB = 1.0                  # GPU 여유 바닥 덧셈: set_per_process_memory_fraction 은 캐싱 할당자만 묶고 CUDA 문맥
                                    # (약 0.5~1GiB)은 그 밖에서 더 씀 — run_tune.sh CUDA_CTX_MIB(1024)와 같은 값


class Stop(RuntimeError):
    """점검 실패 — 종료 코드 2."""


# ================================================================ 순수 함수(로컬 시험 — numpy·torch 없이)
def round4(x) -> float:
    """lst/metrics.round4 와 같은 식(사사오입, float 최단 10진 표현 기준). 서버에서 mt.round4 와 같은지 대조."""
    if x is None:
        return math.nan
    x = float(x)
    if math.isnan(x):
        return math.nan
    return float(Decimal(repr(x)).quantize(Decimal(1).scaleb(-4), rounding=ROUND_HALF_UP))


def file_md5(path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def mask(s) -> str:
    """홈 절대 경로 → '~'(기록·출력에 계정·홈 경로를 남기지 않게)."""
    s = str(s)
    home = os.path.expanduser("~")
    return s.replace(home, "~") if home and home not in ("~", "/") else s


def utc() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path) -> list:
    p = Path(path)
    if not p.exists():
        return []
    with open(p, "r", encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def _clean(o):
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if hasattr(o, "item") and callable(getattr(o, "item")):      # numpy 수
        try:
            return _clean(o.item())
        except Exception:
            return str(o)
    if isinstance(o, Path):
        return mask(o)
    return o


def write_json(path, obj, overwrite: bool = True) -> Path:
    p = Path(path)
    if p.exists() and not overwrite:
        raise FileExistsError(f"덮어쓰기 금지: {mask(p)}")
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_clean(obj), f, ensure_ascii=False, indent=1, allow_nan=False)
    os.replace(tmp, p)
    return p


def append_jsonl(path, rec) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(_clean(rec), ensure_ascii=False, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def write_csv(path, rows, cols) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(cols), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in cols})
    os.replace(tmp, p)
    return p


def check_config_file(path, pins=PINS) -> list:
    p = Path(path)
    if not p.is_file():
        return [f"실행 설정 없음: {mask(p)}"]
    got = file_md5(p)
    if got != pins["config_md5"]:
        return [f"실행 설정 md5 {got} ≠ 대상 판 실행 설정 {pins['config_md5']} — 다른 설정(옛 식품 표 등)으로는 돌리지 않음"]
    return []


def target_records(vdir) -> dict:
    """대상 판 기록(test 점수는 읽지 않음 — final 판정 때 따로)."""
    v = Path(vdir)
    out = {}
    for k in ("started", "done", "run_meta", "cv_scores", "spec"):
        p = v / f"{k}.json"
        if not p.is_file():
            raise Stop(f"대상 판 기록 없음: {k}.json")
        out[k] = read_json(p)
    return out


def check_target(rec: dict, pins=PINS) -> list:
    bad = []
    for k in ("started", "done", "run_meta"):
        if rec[k].get("code_md5") != pins["code_md5"]:
            print(f"[주의] 대상 판 {k}.json code_md5 {rec[k].get('code_md5')} ≠ {pins['code_md5']}")
    for k in ("started", "done", "run_meta"):
        if rec[k].get("spec_md5") != pins["spec_md5"]:
            bad.append(f"대상 판 {k}.json spec_md5 {rec[k].get('spec_md5')} ≠ {pins['spec_md5']}")
    if rec["done"].get("name") != pins["variant"]:
        bad.append(f"대상 판 이름 {rec['done'].get('name')} ≠ {pins['variant']}")
    cv = rec["cv_scores"].get("cv_band_weighted")
    if cv != pins["cv"] or rec["done"].get("cv_band_weighted") != pins["cv"]:
        bad.append(f"대상 판 CV(cv_scores {cv}·done {rec['done'].get('cv_band_weighted')}) ≠ 고정값 {pins['cv']}")
    if rec["done"].get("smoke") is not None or rec["run_meta"].get("smoke") is not None:
        bad.append("대상 판이 연기 시험 판")
    tm = rec["run_meta"].get("timings") or {}
    if set(tm) != set(SPLITS):
        bad.append(f"대상 판 run_meta timings split {sorted(tm)} ≠ {list(SPLITS)}")
    return bad


def _under(root, rel) -> Path:
    """lst/paths.resolve 와 같은 규칙(상대 경로만·'..' 금지)."""
    s = str(rel).replace("\\", "/")
    if not s or s.startswith(("/", "~")) or ":" in s.split("/")[0] or ".." in s.split("/"):
        raise Stop(f"설정 경로가 뿌리 아래 상대 경로가 아님: {rel!r}")
    return Path(root).joinpath(*s.split("/"))


def context_md5s(cfg: dict, inputs_root, data_root) -> dict:
    """stage_cli 가 run_meta 에 남긴 꼴 그대로: {samples·incomplete: md5} + wiring.input_md5s({'inputs:…'·'root:…'})."""
    out = {str(r): file_md5(_under(inputs_root, r)) for r in (cfg["samples"], cfg["incomplete_months"])}
    ctx = cfg["context"]
    out.update({f"inputs:{r}": file_md5(_under(inputs_root, r)) for r in (ctx.get("results") or {}).values()})
    out.update({f"root:{r}": file_md5(_under(data_root, r)) for r in (ctx.get("data") or {}).values()})
    return out


def preflight(e, pins=PINS) -> tuple:
    """학습 전 대조(순수 — 파일만 읽음): 실행 설정 md5 → 대상 판 기록 → 입력 파일 md5(식품 고정표 v2). 다르면 Stop."""
    bad = check_config_file(e.config, pins)
    if bad:
        raise Stop("; ".join(bad))
    e.rec = target_records(e.vdir)
    bad = check_target(e.rec, pins)
    if bad:
        raise Stop("; ".join(bad))
    cfg = read_json(e.config)
    md5s = context_md5s(cfg, e.inputs_root, e.data_root)
    bad = check_input_md5s(e.rec["run_meta"]["inputs_md5"], md5s, pins)
    if bad:
        raise Stop("입력 파일이 대상 판과 다름 — " + "; ".join(bad))
    return cfg, md5s


def check_input_md5s(expected: dict, actual: dict, pins=PINS) -> list:
    """지금 입력 파일 md5(actual) 대 대상 판 run_meta inputs_md5(expected). 식품 고정표는 갱신판(v2)이어야."""
    bad = []
    for k in sorted(set(expected) | set(actual)):
        if k not in actual:
            bad.append(f"대상 판 입력에 있던 파일을 이번 설정이 안 읽음: {k}")
        elif k not in expected:
            bad.append(f"대상 판 입력에 없던 파일: {k}")
        elif expected[k] != actual[k]:
            bad.append(f"입력 md5 다름: {k} — 대상 판 {expected[k]} / 지금 {actual[k]}")
    if actual.get(pins["food_key"]) != pins["food_md5"]:
        bad.append(f"식품 고정표가 갱신판이 아님: {pins['food_key']} md5 {actual.get(pins['food_key'])} ≠ {pins['food_md5']}")
    old = [k for k in actual if k.endswith(pins["old_food_rel"])]
    if old:
        bad.append(f"옛 식품 고정표를 읽음: {old}")
    return bad


def compare_json(a, b, tol: float = PREP_TOL, path: str = "") -> tuple:
    """(정확히 같음, 실수 최대 상대 차이, 구조 차이 목록)."""
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return False, math.inf, [f"{path}: 칸 다름 {sorted(set(a) ^ set(b))[:5]}"]
        ex, mx, pr = True, 0.0, []
        for k in a:
            e, m, p = compare_json(a[k], b[k], tol, f"{path}.{k}")
            ex, mx, pr = ex and e, max(mx, m), pr + p
        return ex, mx, pr
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return False, math.inf, [f"{path}: 길이 {len(a)} ≠ {len(b)}"]
        ex, mx, pr = True, 0.0, []
        for i, (x, y) in enumerate(zip(a, b)):
            e, m, p = compare_json(x, y, tol, f"{path}[{i}]")
            ex, mx, pr = ex and e, max(mx, m), pr + p
            if len(pr) > 5:
                break
        return ex, mx, pr
    if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        return (a == b), (0.0 if a == b else math.inf), ([] if a == b else [f"{path}: {a!r} ≠ {b!r}"])
    if a == b:
        return True, 0.0, []
    d = abs(float(a) - float(b)) / max(abs(float(a)), abs(float(b)), 1e-300)
    return False, d, ([] if d <= tol else [f"{path}: {a!r} ≠ {b!r}(상대 {d:.3g})"])


def final_prep_check(mine: dict, target: dict) -> tuple:
    """최종 판 전처리기 기록 대 대상 판: 기록 안의 판 이름(spec.name)만 이 판 이름(FINAL_NAME)이어야 하고, 그 칸을 대상 판
    이름으로 맞춘 뒤 나머지(통계·칼럼·번호표)는 compare_json 그대로."""
    m = json.loads(json.dumps(mine))
    name = (m.get("spec") or {}).get("name")
    if name != FINAL_NAME:
        return False, math.inf, [f"전처리기 spec.name {name!r} ≠ {FINAL_NAME!r}"]
    m["spec"]["name"] = PINS["variant"]
    return compare_json(m, target)


T000_TOL = 1e-4                     # = lst/tuning_dl.T000_ALERT_TOL(서버에서 같은지 대조)


def env_check(t000_check, probe_diff=None, tol: float = T000_TOL) -> dict:
    """이 환경에서 다시 학습한 t000(지금 판 설정)이 지금 판 기록과 같은지.
    보류(hold) = t000 다시 학습 대조 없음 · 차이 > tol(1e-4) · 4자리 반올림값이 달라짐(환경 차이만으로 판정 자리값이 바뀜).
    알림(warn) = 그 밖에 차이가 0 이 아님(t000 CV 또는 probe fold1). 같음 = 둘 다 0."""
    hold, warns = [], []
    chk = dict(t000_check) if t000_check else None
    if chk is None:
        hold.append("t000 다시 학습 대조(t000_check) 없음 — 이 환경이 지금 판을 재현하는지 모름")
    else:
        d = float(chk.get("abs_diff") or 0.0)
        r_new, r_tgt = round4(chk.get("retrained_cv")), round4(chk.get("target_cv"))
        if d > tol or bool(chk.get("alert")):
            hold.append(f"t000 다시 학습 CV {chk.get('retrained_cv')} 대 지금 판 CV {chk.get('target_cv')} — 차이 {d:.3g} > {tol}")
        elif not (r_new == r_tgt):
            hold.append(f"t000 다시 학습 CV 4자리 {r_new} ≠ 지금 판 4자리 {r_tgt}(차이 {d:.3g}) — 환경 차이만으로 판정 자리값이 바뀜")
        elif d != 0:
            warns.append(f"t000 다시 학습 CV 가 지금 판과 {d:.3g} 다름(1e-4 안·4자리 같음)")
    if probe_diff is not None and float(probe_diff) != 0:
        (hold if float(probe_diff) > tol else warns).append(f"probe t000 fold1 점수가 지금 판 fold1 과 {float(probe_diff):.3g} 다름")
    status = "보류" if hold else ("차이 작음(알림)" if warns else "같음")
    msg = None
    if hold or warns:
        msg = ("[환경 차이] " + "; ".join(hold + warns) + " — 지금 판 기록값(0.0319·0.0181)과 이 환경에서 새로 학습한 판을 "
               "비교하는 구조라, 환경 차이(라이브러리·스레드·GPU 메모리 오류로 배치 나눔 등)가 점수에 섞임. 담당자가 사용자에게 알릴 것"
               + (" — 판정 보류" if hold else ""))
    return {"status": status, "hold": bool(hold), "problems": hold, "notes": warns, "t000_check": chk,
            "probe_fold1_abs_diff": probe_diff, "tol": tol, "message": msg}


def decide(cur_cv: float, cur_test: float, tune_adopt: bool, new_cv=None, new_test=None, env=None) -> dict:
    """규칙 판정(4자리 반올림). env(env_check 결과)가 보류면 규칙 결과(rule_*)는 남기되 adopt_as_final = False·
    judgement 에 '환경 차이 확인 필요'. 경고는 맨 위 칸 warning(없으면 None)."""
    d = _decide_rule(cur_cv, cur_test, tune_adopt, new_cv, new_test)
    env = env or env_check(None)
    d.update({"rule_adopt": d["adopt_as_final"], "rule_judgement": d["judgement"], "env": env})
    if env["hold"]:
        d["adopt_as_final"] = False
        d["judgement"] = ("판정 보류 — 환경 차이 확인 필요(규칙상 '튜닝 판을 새 최종으로')" if d["rule_adopt"]
                          else "지금 최종 유지 — 환경 차이 확인 필요")
        d["reason"] = d["reason"] + " / 환경 대조 보류: " + "; ".join(env["problems"])
    return {"warning": env["message"], **d}


def _decide_rule(cur_cv: float, cur_test: float, tune_adopt: bool, new_cv=None, new_test=None) -> dict:
    c4, t4 = round4(cur_cv), round4(cur_test)
    base = {"interpretation": RULE_READ,
            "current": {"name": PINS["variant"], "cv": cur_cv, "cv_round4": c4, "test": cur_test, "test_round4": t4}}
    if not tune_adopt:
        return {**base, "new": None, "val_up": False, "test_same": None, "test_up": None, "case": "튜닝 설정 없음",
                "adopt_as_final": False, "judgement": "지금 최종 유지",
                "reason": "19 시도 중 CV 1위가 t000(지금 판 설정 = 지금 판 CV)보다 4자리 반올림으로 오르지 않음 — "
                          "최종 판 학습·test 채점 안 함"}
    n4, nt4 = round4(new_cv), round4(new_test)
    if any(math.isnan(v) for v in (c4, t4, n4, nt4)):
        return {**base, "new": {"cv": new_cv, "test": new_test}, "val_up": False, "test_same": None, "test_up": None,
                "case": "점수 없음(NaN)", "adopt_as_final": False, "judgement": "지금 최종 유지",
                "reason": "점수에 NaN — 판정 안 함(지금 최종 유지)"}
    val_up, test_same, test_up = n4 > c4, nt4 == t4, nt4 > t4
    if not val_up:
        case = "val 오르지 않음"
    elif test_up:
        case = "val·test 모두 오름"
    elif test_same:
        case = "val 만 오르고 test 변동 없음"
    else:
        case = "val 은 오르나 test 내림"
    adopt = bool(val_up and (test_same or test_up))
    return {**base, "new": {"name": FINAL_NAME, "cv": new_cv, "cv_round4": n4, "test": new_test, "test_round4": nt4},
            "val_up": val_up, "test_same": test_same, "test_up": test_up, "case": case, "adopt_as_final": adopt,
            "judgement": "튜닝 판을 새 최종으로" if adopt else "지금 최종 유지",
            "reason": (f"검증 {n4:.4f} vs {c4:.4f}, test {nt4:.4f} vs {t4:.4f} — {case}")}


TRIAL_COLS = ("trial", "batch", "cv", "cv_round4", "fold1", "fold2", "fold3", "selected", "lr", "batch_size", "hidden",
              "layers", "dropout", "pos_weight", "loss", "focal_gamma", "focal_alpha", "fit_seconds_mean",
              "epochs_run", "best_epoch", "oom_events", "note")
FINAL_COLS = ("row", "name", "cv", "cv_round4", "fold1", "fold2", "fold3", "cv_h01_20", "cv_h21_40", "cv_h41_60",
              "threshold", "cv_recall", "cv_precision", "test", "test_round4", "test_h01_20", "test_h21_40",
              "test_h41_60", "test_recall", "test_precision", "test_f2", "tp", "fn", "fp", "tn", "test_top1",
              "test_top5", "test_top10", "test_top20")


def _fold_info(folds, number):
    recs = [r for r in folds if r.get("event") == "fold" and int(r["number"]) == int(number)]
    by = {r["fold"]: r for r in recs}
    secs = [float(r["fit"]["seconds"]) for r in recs if r.get("fit")]
    ep = "/".join(str(by[f]["fit"].get("epochs_run")) if f in by else "-" for f in FOLDS)
    be = "/".join(str(by[f]["fit"].get("best_epoch")) if f in by else "-" for f in FOLDS)
    oom = sum(int(by[f]["fit"].get("oom_events") or 0) for f in by)
    return by, (round(sum(secs) / len(secs), 2) if secs else None), ep, be, oom


def trial_rows(search_dir, label: str = LABEL) -> list:
    d = Path(search_dir)
    trials = [r for r in read_jsonl(d / f"dl_trials_{label}.jsonl") if r.get("event") == "trial"]
    folds = read_jsonl(d / f"dl_folds_{label}.jsonl")
    t0p, tp = d / f"t000_{label}.json", d / f"tune_{label}.json"
    tune = read_json(tp) if tp.exists() else None
    sel_num = None
    if tune and tune.get("adopt") and tune["selection"].get("selected"):
        sel_num = int(tune["selection"]["selected"]["number"])
    rows = []
    if t0p.exists():
        t0 = read_json(t0p)
        rows.append({"trial": "t000", "cv": t0["cv"], "cv_round4": round4(t0["cv"]),
                     "selected": "기준", "note": "지금 판 설정·지금 판 CV(학습 없음)"})
    by, fs, ep, be, oom = _fold_info(folds, 0)
    if by:
        sc = {f: (by[f]["score"] if f in by else None) for f in FOLDS}
        cv = (sum(sc.values()) / 3) if all(v is not None for v in sc.values()) else None
        rows.append({"trial": "t000-재학습", "batch": 1, "cv": cv, "cv_round4": round4(cv), **sc,
                     "fit_seconds_mean": fs, "epochs_run": ep, "best_epoch": be, "oom_events": oom,
                     "note": "대조용 다시 학습(고르기엔 안 씀)"})
    for r in sorted(trials, key=lambda x: int(x["number"])):
        raw = r.get("raw") or {}
        fsc = (r.get("result") or {}).get("fold_scores") or {}
        by, fs, ep, be, oom = _fold_info(folds, r["number"])
        rows.append({"trial": f"t{int(r['number']):03d}", "batch": r.get("batch"), "cv": r["value"],
                     "cv_round4": round4(r["value"]), **{f: fsc.get(f) for f in FOLDS},
                     "selected": ("고름" if sel_num == int(r["number"]) else ""),
                     **{k: raw.get(k) for k in ("lr", "batch_size", "hidden", "layers", "dropout", "pos_weight", "loss",
                                                "focal_gamma", "focal_alpha")},
                     "fit_seconds_mean": fs, "epochs_run": ep, "best_epoch": be, "oom_events": oom})
    return rows


def final_row(label: str, name: str, cv: dict, test: dict | None) -> dict:
    r = {"row": label, "name": name, "cv": cv["cv_band_weighted"], "cv_round4": round4(cv["cv_band_weighted"]),
         **{f: cv["fold_band_weighted"][f] for f in FOLDS},
         **{f"cv_{b}": cv["cv_h_bands"][b] for b in ("h01_20", "h21_40", "h41_60")},
         "threshold": cv["threshold"]["threshold"], "cv_recall": cv["threshold"]["recall"],
         "cv_precision": cv["threshold"]["precision"]}
    if test:
        rep = test["report"]
        tm = rep["threshold_metrics"]
        r.update({"test": rep["pr_auc_band_weighted"], "test_round4": round4(rep["pr_auc_band_weighted"]),
                  **{f"test_{b}": rep[f"pr_auc_{b}"] for b in ("h01_20", "h21_40", "h41_60")},
                  "test_recall": tm["recall"], "test_precision": tm["precision"], "test_f2": tm["f2"],
                  "tp": tm["tp"], "fn": tm["fn"], "fp": tm["fp"], "tn": tm["tn"],
                  **{f"test_top{q}": (rep.get("top_q_capture") or {}).get(str(q)) for q in (1, 5, 10, 20)}})
    return r


def build_summary(out_dir, vdir, label: str = LABEL) -> dict:
    """기록만 읽어 summary_trials.csv·summary_final.csv·summary.json. 지금 판 test 는 최종 판 test 가 있을 때만 읽음."""
    out = Path(out_dir)
    v = Path(vdir)
    trials = trial_rows(out / "search", label)
    write_csv(out / "summary_trials.csv", trials, TRIAL_COLS)
    fdir = out / "final" / FINAL_NAME
    new_cv = read_json(fdir / "cv_scores.json") if (fdir / "done.json").exists() else None
    new_test = read_json(fdir / "test_scores.json") if (fdir / "test_scores.json").exists() else None
    cur_cv = read_json(v / "cv_scores.json")
    cur_test = read_json(v / "test_scores.json") if new_test is not None else None
    rows = [final_row("지금 최종", PINS["variant"], cur_cv, cur_test)]
    if new_cv is not None:
        rows.append(final_row("튜닝 최종 판", FINAL_NAME, new_cv, new_test))
    write_csv(out / "summary_final.csv", rows, FINAL_COLS)
    tp = out / "search" / f"tune_{label}.json"
    tune = read_json(tp) if tp.exists() else None
    dec = read_json(out / "decision.json") if (out / "decision.json").exists() else None
    s = {"utc": utc(), "trials": len([r for r in trials if r["trial"] not in ("t000", "t000-재학습")]),
         "tune": None if tune is None else {"adopt": tune["adopt"], "best_trial": tune["selection"]["best_trial"],
                                            "best_cv": tune["selection"]["best_cv"], "t000_cv": tune["t000"]["cv"],
                                            "t000_check": tune.get("t000_check"), "params": tune.get("params")},
         "final": rows, "decision": None if dec is None else {k: dec.get(k) for k in
                                                              ("warning", "judgement", "case", "reason", "adopt_as_final",
                                                               "rule_adopt", "rule_judgement")},
         "files": ["summary_trials.csv", "summary_final.csv", "decision.json",
                   f"final/{FINAL_NAME}/h_metrics.csv", f"final/{FINAL_NAME}/stage_table_report.csv"]}
    write_json(out / "summary.json", s)
    return s


def progress(out_dir, label: str = LABEL) -> dict:
    """진행 요약: 시도·fold 기록·묶음 통과·시간."""
    d = Path(out_dir) / "search"
    folds = read_jsonl(d / f"dl_folds_{label}.jsonl")
    trials = [r for r in read_jsonl(d / f"dl_trials_{label}.jsonl") if r.get("event") == "trial"]
    fr = [r for r in folds if r.get("event") == "fold"]
    ps = [r for r in folds if r.get("event") == "pass"]
    fit = [float(r["fit"]["seconds"]) for r in fr if r.get("fit")]
    pred = [float(r["predict_seconds"]) for r in fr if r.get("predict_seconds") is not None]
    ev_in = [float(r["eval_input_seconds"]) for r in ps if r.get("eval_input_seconds") is not None]
    total_fits = 3 * (19 + 1)                            # t000 다시 학습 3 + 시도 19 × 3
    left_fits = max(0, total_fits - len(fr))
    left_pass = max(0, 12 - len(ps))                      # 묶음 4 × fold 3
    eta = None
    if fit and ev_in:
        eta = left_fits * (sum(fit) / len(fit) + (sum(pred) / len(pred) if pred else 60.0)) + left_pass * (sum(ev_in) / len(ev_in))
    return {"fold_records": len(fr), "fold_records_total": total_fits, "trials_done": len(trials), "trials_total": 19,
            "passes_done": len(ps), "passes_total": 12,
            "fit_seconds_mean": round(sum(fit) / len(fit), 1) if fit else None,
            "fit_seconds_max": round(max(fit), 1) if fit else None,
            "predict_seconds_mean": round(sum(pred) / len(pred), 1) if pred else None,
            "eval_input_seconds_mean": round(sum(ev_in) / len(ev_in), 1) if ev_in else None,
            "eta_hours_rough": None if eta is None else round(eta / 3600, 2),
            "tune_done": (d / f"tune_{label}.json").exists(),
            "final_done": (Path(out_dir) / "final" / FINAL_NAME / "test_scores.json").exists(),
            "decision": (Path(out_dir) / "decision.json").exists()}


def estimate_from_probe(probe: dict, timings: dict) -> dict:
    """probe 실측(fold1) + 대상 판 run_meta timings → 시간 어림(시간 단위). 학습 시간은 train 행 수 비례로 다른 fold 에 늘림.
    낮음 = 모든 시도가 t000 만큼, 높음 = 모든 시도가 heavy 만큼(에폭 20 까지 간 것으로 늘림)."""
    f1 = timings["fold1"]
    rows = {s: timings[s]["train_rows"] for s in SPLITS}
    pairs = {s: timings[s]["n_pairs"] for s in SPLITS}
    m = probe["models"]
    t0 = m["t000"]["fit_seconds"]
    hv = m.get("heavy", {}).get("fit_seconds_per_epoch")
    hv20 = (hv * 20) if hv else t0
    ev1 = probe["eval_input_seconds"]
    tr1 = probe["train_input_seconds"]
    pr1 = max(v["predict_seconds"] for v in m.values())

    def scale_rows(x, s):
        return x * rows[s] / f1["train_rows"]

    def scale_pairs(x, s):
        return x * pairs[s] / f1["n_pairs"]

    out = {}
    for name, fit1 in (("low", t0), ("high", hv20)):
        fits = sum(scale_rows(fit1, f) for f in FOLDS) * 20            # t000 다시 학습 + 19 시도 = 20 × 3 fold
        preds = sum(scale_pairs(pr1, f) for f in FOLDS) * 20
        passes = sum(scale_pairs(ev1, f) for f in FOLDS) * 4            # 묶음 4 × fold 3
        tr_all = sum(scale_rows(tr1, f) for f in FOLDS)                 # 학습 입력: fold 마다 한 번(TRAIN_CACHE=all)
        tr_cur = tr_all * 4                                             # TRAIN_CACHE=current: 묶음마다 다시
        final = (scale_rows(fit1, "refit") + sum(scale_rows(fit1, f) for f in FOLDS)
                 + sum(scale_pairs(ev1 + pr1, s) for s in SPLITS) + sum(scale_rows(tr1, s) for s in SPLITS))
        out[name] = {"tune_hours_cache_all": round((fits + preds + passes + tr_all) / 3600, 2),
                     "tune_hours_cache_current": round((fits + preds + passes + tr_cur) / 3600, 2),
                     "final_hours": round(final / 3600, 2)}
    return out


# ---------------------------------------------------------------- 호스트 RAM(리눅스 /proc — 없으면 None)
def _proc_kb(path, key):
    try:
        with open(path, "r", encoding="ascii", errors="replace") as f:
            for line in f:
                if line.startswith(key + ":"):
                    return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        return None
    return None


def mem_available_gib():
    kb = _proc_kb("/proc/meminfo", "MemAvailable")
    return None if kb is None else round(kb / 2 ** 20, 3)


def mem_mark(reset: bool = False) -> dict:
    """이 프로세스 VmRSS(지금)·VmHWM(마지막 reset 뒤 최대)·ru_maxrss(실행 전체 최대), GiB. reset = /proc/self/clear_refs 에 5
    (VmHWM 을 지금 값으로 — 리눅스 4.0+). 안 되면 hwm_reset False(그 뒤 HWM 은 실행 전체 최대 — 계획이 더 크게 잡힘)."""
    rss, hwm = _proc_kb("/proc/self/status", "VmRSS"), _proc_kb("/proc/self/status", "VmHWM")
    try:
        import resource
        maxrss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss          # 리눅스 = KiB
    except Exception:
        maxrss = None
    r = {"vm_rss_gib": None if rss is None else round(rss / 2 ** 20, 3),
         "vm_hwm_gib": None if hwm is None else round(hwm / 2 ** 20, 3),
         "ru_maxrss_gib": None if maxrss is None else round(maxrss / 2 ** 20, 3),
         "mem_available_gib": mem_available_gib()}
    if reset:
        try:
            with open("/proc/self/clear_refs", "w", encoding="ascii") as f:
                f.write("5")
            r["hwm_reset"] = True
        except OSError:
            r["hwm_reset"] = False
    return r


def ram_plan(mem: dict, timings: dict, n_probe_pred_models: int, reserve_gib: float = RAM_RESERVE_GIB) -> dict:
    """probe 실측(fold1) → 단계별 필요 RAM(GiB). mem = probe 의 표시들:
      base        = 학습 입력 전 VmRSS(자료·식품표 등 읽은 뒤)
      after_train = 학습 입력(행 표·X) 뒤 VmRSS 와 그동안 VmHWM 중 큰 값
      before_pred = X 를 버린 뒤 VmRSS,  pred_peak = 평가 예측 동안 VmHWM,  pred_frame_gib = 예측 표 하나(fold1)
    fold1 학습 입력 = after_train − base 를 학습 행 수 비로, 평가 = (pred_peak − before_pred) 를 평가 쌍 비로 다른 split 에 늘림.
    평가 예측 표는 probe 가 n_probe_pred_models 개였으므로 첫 묶음(TUNE_BATCH_MAX 개)만큼 더함.
      tune all     = base + Σ fold 학습 입력 + max fold 평가(TRAIN_CACHE=all — 3 fold 학습 입력을 끝까지 들고 있음)
      tune current = base + max fold max(앞 fold + 이 fold 학습 입력, 이 fold 학습 입력 + 평가)
                     (DLTrialScorer.__call__ 의 지역 변수가 앞 fold 를 다음 fold 입력을 만들 때까지 붙잡음 — 최대 2 fold)
      final        = base + max split(학습 입력 + 평가), 모델 1개(runner.run_group 은 split 하나씩)"""
    need = ("base_gib", "after_train_gib", "before_pred_gib", "pred_peak_gib", "pred_frame_gib")
    if any(mem.get(k) is None for k in need):
        return {"ok": False, "why": f"RAM 실측 없음({[k for k in need if mem.get(k) is None]})"}
    rows = {s: float(timings[s]["train_rows"]) for s in SPLITS}
    pairs = {s: float(timings[s]["n_pairs"]) for s in SPLITS}
    base = float(mem["base_gib"])
    tr1 = max(0.0, float(mem["after_train_gib"]) - base)
    ev1 = max(0.0, float(mem["pred_peak_gib"]) - float(mem["before_pred_gib"]))
    pf1 = max(0.0, float(mem["pred_frame_gib"]))
    tr = {s: tr1 * rows[s] / rows["fold1"] for s in SPLITS}
    ev_tune = {f: (ev1 + max(0, TUNE_BATCH_MAX - int(n_probe_pred_models)) * pf1) * pairs[f] / pairs["fold1"] for f in FOLDS}
    ev_one = {s: max(0.0, ev1 - max(0, int(n_probe_pred_models) - 1) * pf1) * pairs[s] / pairs["fold1"] for s in SPLITS}
    prev = {"fold1": 0.0, "fold2": tr["fold1"], "fold3": tr["fold2"]}
    out = {"ok": True, "reserve_gib": reserve_gib, "base_gib": round(base, 2),
           "train_input_gib": {s: round(v, 2) for s, v in tr.items()},
           "eval_gib_tune_batch": {f: round(v, 2) for f, v in ev_tune.items()},
           "eval_gib_one_model": {s: round(v, 2) for s, v in ev_one.items()},
           "need_gib": {"tune_all": round(base + sum(tr[f] for f in FOLDS) + max(ev_tune.values()), 2),
                        "tune_current": round(base + max(max(prev[f] + tr[f], tr[f] + ev_tune[f]) for f in FOLDS), 2),
                        "final": round(base + max(tr[s] + ev_one[s] for s in SPLITS), 2)}}
    return out


def choose_cache(plan: dict, avail_gib, kind: str, mode: str) -> tuple:
    """(정한 TRAIN_CACHE 또는 None, 설명). kind = tune|final. 필요 + reserve ≤ 가용 이어야. auto(tune) = all 이 되면 all,
    아니면 current. final 은 TRAIN_CACHE 와 무관(run_group) — 필요량만 봄."""
    if not plan or not plan.get("ok"):
        return None, f"probe RAM 계획 없음({(plan or {}).get('why', 'probe.json ram_plan 없음')}) — start probe 를 다시"
    if avail_gib is None:
        return None, "가용 RAM(/proc/meminfo MemAvailable)을 못 읽음"
    rv, nd = float(plan["reserve_gib"]), plan["need_gib"]
    fits = lambda k: nd[k] + rv <= float(avail_gib)
    say = lambda k: f"{k} 필요 {nd[k]:.1f}GiB + 여유 {rv:.0f}GiB vs 가용 {float(avail_gib):.1f}GiB"
    if kind == "final":
        return ("n/a", say("final")) if fits("final") else (None, "RAM 부족: " + say("final"))
    if mode == "auto":
        if fits("tune_all"):
            return "all", say("tune_all")
        if fits("tune_current"):
            return "current", say("tune_all") + " 넘음 → current: " + say("tune_current")
        return None, "RAM 부족: " + say("tune_current")
    k = f"tune_{mode}"
    return (mode, say(k)) if fits(k) else (None, "RAM 부족: " + say(k) + (" — TRAIN_CACHE=current 또는 auto" if mode == "all" else ""))


# ================================================================ 서버 쪽(코드 사본 import — torch·optuna 필요)
class Env:
    pass


def _paths(args) -> Env:
    e = Env()
    e.code_root = Path(args.code_root).expanduser().resolve()
    e.inputs_root = Path(args.inputs_root).expanduser().resolve()
    e.data_root = Path(args.data_root).expanduser().resolve()
    e.out = Path(args.out).expanduser().resolve()
    e.vdir = Path(args.vdir).expanduser().resolve()
    e.config = (Path(args.config).expanduser().resolve() if args.config else e.code_root / PINS["config_rel"])
    for p, what in ((e.inputs_root, "결과 뿌리"), (e.data_root, "자료 뿌리"), (e.code_root, "코드"), (e.vdir, "판 폴더")):
        if e.out == p or p in e.out.parents:
            raise Stop(f"--out 이 {what} 아래 — 다른 폴더로 쓸 것")
    return e


def setup(args, *, need_context: bool) -> Env:
    """대조 전부 → (need_context 면) 입력 자료 읽기. 하나라도 다르면 Stop."""
    e = _paths(args)
    raw_cfg, md5s = preflight(e)                          # 학습·import 전에 설정·대상 판·입력 md5 대조
    sys.path.insert(0, str(e.code_root / "scripts"))
    sys.path.insert(0, str(e.code_root))
    from lst.resources import set_thread_env

    set_thread_env()                                      # numpy 를 부르기 전(스레드 8)
    from lst import config as cf
    from lst import paths as lp

    lp.unset_path_env()
    import lst as _lst

    if Path(_lst.__file__).resolve().parent != (e.code_root / "lst").resolve():
        raise Stop(f"import 한 lst 가 코드 사본이 아님: {mask(Path(_lst.__file__).resolve().parent)}")
    got = cf.code_md5(e.code_root)      # 04_본실험/코드 는 주석을 정리해 학습 당시 값과 다름 — 기록만 남기고 멈추지 않음
    if got != PINS["code_md5"]:
        print(f"[주의] code_md5 {got} ≠ 학습 당시 {PINS['code_md5']} — 점수 대조로 확인할 것")
    import s3_0  # noqa: E402  (코드 사본 scripts — 대상 판을 만든 스크립트)
    from lst import stage_cli as sc
    from lst import wiring as wr

    cfg = sc.load_cfg(e.config, s3_0.SCHEMA)
    if dict(cfg) != raw_cfg:
        raise Stop("load_cfg 결과가 설정 파일과 다름")
    if cfg["sub"] != "D" or cfg.get("add_ids") or "smoke" in cfg or "speed" in cfg:
        raise Stop("대상 판 실행 설정이 아님(sub D·add_ids 없음·smoke 없음·speed 없음이어야)")
    specs = s3_0.make_specs_fn(e.inputs_root)(cfg)
    by = {s.name: s for s in specs}
    if PINS["variant"] not in by:
        raise Stop(f"설정에서 {PINS['variant']} 판을 못 만듦")
    spec = by[PINS["variant"]]
    if spec.md5() != PINS["spec_md5"]:
        raise Stop(f"다시 만든 판 설정 md5 {spec.md5()} ≠ 대상 판 {PINS['spec_md5']}")
    if json.loads(json.dumps(spec.to_dict())) != e.rec["run_meta"]["config"] or dict(spec.params):
        raise Stop("다시 만든 판 설정이 대상 판 run_meta config 와 다르거나 params 가 비어 있지 않음")
    from lst.paths import resolve

    if PINS["variant"] not in e.vdir.name:
        raise Stop("설정 dirs[3-0-D] 가 대상 판 폴더가 아님")
    r_rel, d_rel = wr.context_paths(cfg["context"])       # 경로 목록이 wiring 과 같은지(md5 는 preflight 에서 잼)
    want = ({str(cfg["samples"]), str(cfg["incomplete_months"])} | {f"inputs:{x}" for x in r_rel}
            | {f"root:{x}" for x in d_rel})
    if want != set(md5s):
        raise Stop("입력 파일 목록이 wiring.context_paths 와 다름")
    from lst import metrics as mt

    for x in (PINS["cv"], PINS["test"], 0.03195, 0.01805):
        if mt.round4(x) != round4(x):
            raise Stop("round4 가 lst/metrics.round4 와 다름")
    from lst import tuning_dl as _tdl

    if float(_tdl.T000_ALERT_TOL) != T000_TOL:
        raise Stop(f"T000_TOL {T000_TOL} ≠ lst/tuning_dl.T000_ALERT_TOL {_tdl.T000_ALERT_TOL}")
    e.cfg, e.spec, e.md5s = cfg, spec, md5s
    e.n_jobs, e.seed = int(cfg["n_jobs"]), int(cfg["seed"])
    if (e.n_jobs, e.seed) != (4, 42) or e.rec["run_meta"]["threads"].get("n_jobs") != e.n_jobs:
        raise Stop(f"n_jobs·씨앗이 대상 판과 다름({e.n_jobs}, {e.seed})")
    e.checked = {"config": mask(e.config), "config_md5": PINS["config_md5"], "code_md5": got, "spec_md5": spec.md5(),
                 "inputs_md5": md5s, "food_table": {PINS["food_key"]: md5s[PINS["food_key"]]},
                 "target_cv": e.rec["cv_scores"]["cv_band_weighted"], "n_jobs": e.n_jobs, "seed": e.seed,
                 "threads_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                                                 "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
                 "script_md5": file_md5(__file__), "utc": utc()}
    if need_context:
        from lst import evaluate as ev

        e.samples_path = resolve(e.inputs_root, cfg["samples"])
        e.samples = ev.SampleTable.read(e.samples_path)
        w = wr.load(cfg["context"], e.data_root, e.inputs_root, s3_0.COMPONENTS, dl_kwargs={})
        e.make_inputs, e.make_model, e.fit_kwargs = w.make_inputs, w.make_model, w.fit_kwargs
    return e


def gpu_floor_gib(min_free_gib, frac, total_gib) -> float:
    """GPU 여유 바닥(GiB) = max(MIN_FREE, 상한 × 전체 + CUDA 문맥 CUDA_CTX_GIB)."""
    return max(float(min_free_gib), float(frac) * float(total_gib) + CUDA_CTX_GIB)


def gpu_setup(args) -> dict:
    import torch

    from lst import models_dl as md
    from lst.resources import GPU_MEMORY_FRACTION, limit_gpu_memory

    frac = float(args.gpu_fraction)
    if not (0 < frac <= GPU_MEMORY_FRACTION):
        raise Stop(f"--gpu-fraction 은 0 초과 {GPU_MEMORY_FRACTION} 이하")
    if not torch.cuda.is_available():
        raise Stop("CUDA 없음 — GPU 서버에서만(CPU 로 학습하지 않음)")
    free, total = torch.cuda.mem_get_info()
    # 우리 상한 + CUDA 문맥만큼은 비어 있어야(남과 겹쳐 OOM 나지 않게) — run_tune.sh gpu_check 와 같은 식
    floor = gpu_floor_gib(args.min_free_gib, frac, total / 2 ** 30)
    if free / 2 ** 30 < floor:
        raise Stop(f"GPU 여유 {free / 2 ** 30:.1f}GiB < 바닥 {floor:.1f}GiB(max(MIN_FREE, 상한 {frac} × 전체 + 문맥 "
                   f"{CUDA_CTX_GIB}GiB)) — 나중에 다시")
    limit_gpu_memory(frac)
    md.set_gpu_fraction(frac)
    return {"fraction": frac, "free_floor_gib": round(floor, 2), "free_gib_at_start": round(free / 2 ** 30, 2),
            "total_gib": round(total / 2 ** 30, 2),
            "torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "device": torch.cuda.get_device_name(0)}


def gpu_peak(reset: bool = False) -> dict:
    import torch

    r = {"max_allocated_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3),
         "max_reserved_gib": round(torch.cuda.max_memory_reserved() / 2 ** 30, 3)}
    if reset:
        torch.cuda.reset_peak_memory_stats()
    return r


def train_rows_fn(e: Env):
    from lst import folds as fd
    from lst import runner as rn

    known = e.samples.known_frame()

    def f(split):          # = runner._train_rows(smoke 없음) — 언더샘플링 없음
        return rn.add_bounds(fd.make_train_rows(known, fd.SPLITS[split]), e.spec.W)
    return f


def key_hash(rows) -> str:
    keys = rows["lims_data_key"].astype(str).tolist()
    hs = rows["h"].astype(int).tolist()
    h = hashlib.md5()
    for k, x in sorted(zip(keys, hs)):
        h.update(f"{k}|{x}\n".encode("utf-8"))
    return h.hexdigest()


class Verifier:
    """fold 학습 행·입력이 대상 판과 같은지(행 수·검출 수·전처리기 통계·칼럼·범주 크기) — 다르면 멈춤. 기록 jsonl."""

    def __init__(self, e: Env, log_path):
        self.e, self.log = e, Path(log_path)

    def check_fold(self, split, rows, asm, seconds=None) -> dict:
        from lst import config as cf

        tm = self.e.rec["run_meta"]["timings"][split]
        n, pos = int(len(rows)), int(rows["y"].astype(int).sum())
        bad = []
        if (n, pos) != (int(tm["train_rows"]), int(tm["train_pos"])):
            bad.append(f"{split}: 학습 행 {n}·검출 {pos} ≠ 대상 판 {tm['train_rows']}·{tm['train_pos']}")
        st = json.loads(json.dumps(cf.nan_to_null(asm.prep.state()), allow_nan=False))
        tgt = read_json(self.e.vdir / f"inputs_{split}" / "dl_preprocessor.json")
        exact, mx, pr = compare_json(st, tgt)
        bad += [f"{split} 전처리기 {x}" for x in pr]
        cols = read_json(self.e.vdir / f"columns_{split}.json")["columns"]
        if list(asm.columns) != list(cols):
            bad.append(f"{split}: 입력 칼럼이 대상 판과 다름")
        ap = read_json(self.e.vdir / f"applied_params_{split}.json")
        if list(asm.cat_sizes or []) != list(ap["cat_sizes"]):
            bad.append(f"{split}: 범주 크기 {asm.cat_sizes} ≠ {ap['cat_sizes']}")
        rec = {"split": split, "train_rows": n, "train_pos": pos, "neg_per_pos": round((n - pos) / max(pos, 1), 1),
               "key_hash": key_hash(rows), "prep_exact": exact, "prep_max_rel_diff": mx, "columns": len(cols),
               "train_input_seconds": seconds, "ok": not bad, "problems": bad, "utc": utc()}
        append_jsonl(self.log, rec)
        if bad:
            raise Stop("학습 행·입력이 대상 판과 다름: " + "; ".join(bad))
        return rec


def make_scorer(e: Env, cache_mode: str, fold_log, verify_log, gpu_log):
    from lst import tuning_dl as tdl
    from lst.resources import check_resources

    if cache_mode not in ("all", "current"):
        raise Stop(f"TRAIN_CACHE 를 정하지 못함: {cache_mode!r}")
    ver = Verifier(e, verify_log)

    class VerifyingScorer(tdl.DLTrialScorer):
        """DLTrialScorer 그대로 + (1) fold 학습 입력을 처음 만들 때마다 대상 판과 대조 (2) TRAIN_CACHE=current 면 다른 fold
        학습 입력을 캐시에서 버림(값은 같음, 묶음마다 다시 만듦) (3) 묶음마다 GPU 최대 메모리·RAM 기록.
        주의: current 여도 DLTrialScorer.__call__ 의 지역 변수(rows·asm·X·y)가 앞 fold 배열을 다음 fold 입력을 다 만들 때까지
        붙잡으므로 최대 2 fold 를 들고 있음(ram_plan 의 tune_current 가 이것으로 셈)."""

        def _fold_data(self, f):
            if f not in self._train:
                if cache_mode == "current" and self._train:
                    self._train.clear()
                    gc.collect()
                t0 = time.time()
                out = super()._fold_data(f)
                rows, asm, _X, _y = out
                ver.check_fold(f, rows, asm, seconds=round(time.time() - t0, 2))
                return out
            return self._train[f]

        def __call__(self, items, batch):
            gpu_peak(reset=True)
            t0 = time.time()
            r = super().__call__(items, batch)
            append_jsonl(gpu_log, {"batch": int(batch), "numbers": [int(n) for n, _ in items],
                                   "seconds": round(time.time() - t0, 1), **gpu_peak(), "ram": mem_mark(),
                                   "train_cache": cache_mode, "utc": utc()})
            return r

    return VerifyingScorer(spec=e.spec, samples=e.samples, make_inputs=e.make_inputs, make_model=e.make_model,
                           fit_kwargs=e.fit_kwargs, train_rows_fn=train_rows_fn(e), fold_log=fold_log, n_jobs=e.n_jobs,
                           seed=e.seed, check=lambda: check_resources(e.out), max_pairs_per_h=None)


# ---------------------------------------------------------------- 명령
def cmd_check(args) -> int:
    e = setup(args, need_context=False)
    write_json(e.out / "check.json", e.checked)
    print(f"대조 통과 — 설정 md5 {PINS['config_md5']} · code_md5 {PINS['code_md5']} · 판 설정 md5 {PINS['spec_md5']} · "
          f"입력 {len(e.md5s)}개 md5 = 대상 판 · 식품 고정표 v2 {PINS['food_md5']}")
    return 0


def cmd_probe(args) -> int:
    out = _paths(args).out / "probe"                      # 이미 있으면 자료를 읽기 전에 끝냄
    if (out / "probe.json").exists():
        print(f"probe 이미 있음 — {mask(out / 'probe.json')}(다시 재려면 probe/ 를 옮긴 뒤)")
        return 0
    e = setup(args, need_context=True)                    # 코드 사본을 sys.path 에 넣은 뒤에 lst import(아래)
    from lst import runner as rn
    from lst import tuning_dl as tdl
    from lst.resources import check_resources

    out.mkdir(parents=True, exist_ok=True)
    g = gpu_setup(args)
    names = [x.strip() for x in args.probe_models.split(",") if x.strip()]
    if not names or any(x not in PROBE_MODELS for x in names) or len(set(names)) != len(names) or "t000" not in names:
        raise Stop(f"--probe-models 는 {PROBE_MODELS} 중(쉼표, t000 은 꼭 — RAM 계획·환경 대조)")
    params = {"t000": {}, "heavy": tdl.dl_params(LABEL, HEAVY_RAW), "gpumax": tdl.dl_params(LABEL, GPUMAX_RAW)}
    f = "fold1"
    check_resources(e.out)
    mem = {"start": mem_mark(reset=True)}                 # 자료·식품표 등 읽은 뒤(학습 입력 전)
    t0 = time.time()
    rows = train_rows_fn(e)(f)
    y = rows["y"].to_numpy(dtype="int64")
    asm = e.make_inputs(e.spec, f).fit(rows)
    X = asm.transform(rows)
    t_train_in = round(time.time() - t0, 2)
    mem["after_train_input"] = mem_mark(reset=True)
    vrec = Verifier(e, out / "train_rows_check.jsonl").check_fold(f, rows, asm, seconds=t_train_in)
    import dataclasses

    models, res = {}, {}
    for n in names:
        sp = dataclasses.replace(e.spec, params=params[n])
        m = e.make_model(sp, asm)
        if n == "gpumax":
            m.max_epochs = 1                              # GPU 메모리 최대치만 — 1 에폭(점수는 쓰지 않음)
        kw = dict(e.fit_kwargs(sp, f, rows, X))
        gpu_peak(reset=True)
        t1 = time.time()
        m.fit(X, y, seed=e.seed, n_jobs=e.n_jobs, **kw)
        fs = round(time.time() - t1, 2)
        fi = dict(getattr(m, "fit_info", {}) or {})
        ep = fi.get("epochs_run") or 0
        res[n] = {"params": params[n], "fit_seconds": fs, "epochs_run": ep, "best_epoch": fi.get("best_epoch"),
                  "fit_seconds_per_epoch": round(fs / ep, 2) if ep else None,
                  "oom_events": len(fi.get("oom_events") or []), "gpu_fit": gpu_peak(), "applied": m.get_config()}
        models[n] = m
        print(f"probe {n}: 학습 {fs}초 · 에폭 {ep} · GPU 최대 {res[n]['gpu_fit']} · OOM 나눔 {res[n]['oom_events']}")
    mem["after_fits"] = mem_mark()
    del X
    gc.collect()
    mem["before_predict"] = mem_mark(reset=True)
    gpu_peak(reset=True)
    preds, pred_s, t_in = rn.predict_pairs_multi(models, asm, e.samples, f, e.spec.W,
                                                 check=lambda: check_resources(e.out), max_pairs_per_h=None,
                                                 seed=e.seed, dedupe_rows=False, copy_inputs=False)
    gp = gpu_peak()
    mem["after_predict"] = mem_mark()
    pf = max(frame_bytes(preds[n]) for n in names) / 2 ** 30
    tgt1 = e.rec["cv_scores"]["fold_band_weighted"][f]
    for n in names:
        sc = tdl.fold_score(preds[n], e.samples, f)
        res[n].update({"fold1_score": sc, "predict_seconds": pred_s[n]})
        if n == "t000":
            res[n]["target_fold1"] = tgt1
            res[n]["abs_diff_vs_target"] = abs(sc - tgt1)
        if n == "gpumax":
            res[n]["note"] = "1 에폭만 — GPU 메모리 최대치 재기용(점수는 쓰지 않음)"
    st, at, bp, ap_ = mem["start"], mem["after_train_input"], mem["before_predict"], mem["after_predict"]
    hwm_ok = bool(st.get("hwm_reset") and at.get("hwm_reset") and bp.get("hwm_reset"))
    mem_in = {"base_gib": st["vm_rss_gib"],
              # 학습 입력 동안 최대(VmHWM — 되돌리지 못했으면 실행 전체 최대라 더 크게 잡힘, 안전한 쪽)
              "after_train_gib": (None if at["vm_rss_gib"] is None else max(at["vm_rss_gib"], at["vm_hwm_gib"] or 0.0)),
              "before_pred_gib": bp["vm_rss_gib"],
              # VmHWM 을 못 되돌렸으면 실행 전체 최대(ru_maxrss)로 — 평가가 더 크게 잡힘(안전한 쪽)
              "pred_peak_gib": (ap_["vm_hwm_gib"] if hwm_ok else ap_["ru_maxrss_gib"]),
              "pred_frame_gib": round(pf, 4), "hwm_reset_ok": hwm_ok}
    timings = e.rec["run_meta"]["timings"]
    p = {"split": f, "train_rows_check": vrec, "train_input_seconds": t_train_in, "eval_input_seconds": t_in,
         "n_pairs": int(len(next(iter(preds.values())))), "gpu": g, "gpu_predict": gp, "models": res,
         "gpu_worst": {"fit_max_reserved_gib": max(r["gpu_fit"]["max_reserved_gib"] for r in res.values()),
                       "predict_max_reserved_gib": gp["max_reserved_gib"],
                       "note": "gpumax(배치 2048·은닉 256·2층)를 넣었을 때만 범위 최악값 — 없으면 상한을 낮추는 근거로 쓰지 말 것"},
         "memory": {"marks": mem, "plan_inputs": mem_in, "ru_maxrss_gib": ap_["ru_maxrss_gib"]},
         "ram_plan": ram_plan(mem_in, timings, len(names)),
         "target_timings_fold1": timings[f], "check": e.checked, "utc": utc()}
    p["ram_plan"]["recommend_at_probe"] = {k: choose_cache(p["ram_plan"], mem_available_gib(), k2, m2)
                                           for k, k2, m2 in (("tune", "tune", "auto"), ("final", "final", "auto"))}
    p["estimate_hours"] = estimate_from_probe({**p, "models": res}, timings)
    write_json(out / "probe.json", p, overwrite=False)
    d = res["t000"]["abs_diff_vs_target"]
    print(f"probe t000 fold1 {res['t000']['fold1_score']:.10f} 대 대상 판 {tgt1:.10f}(차이 {d:.3g})"
          + ("" if d == 0 else " — [알림] 대상 판과 바이트 같지 않음(환경 차이 — decision.json warning 에 들어감)"))
    print(f"probe RAM: 계획 {json.dumps(p['ram_plan'].get('need_gib'), ensure_ascii=False)} · 최대 RSS {ap_['ru_maxrss_gib']}GiB"
          f" · 권장 {p['ram_plan']['recommend_at_probe']['tune']}")
    print(f"probe 끝: 학습 입력 {t_train_in}초 · 평가 입력 {t_in}초 · 어림 {p['estimate_hours']}")
    return 0


def frame_bytes(df) -> float:
    try:
        return float(df.memory_usage(deep=True).sum())
    except Exception:
        return 0.0


def read_probe(out) -> dict | None:
    pj = Path(out) / "probe" / "probe.json"
    return read_json(pj) if pj.exists() else None


def probe_t000_diff(out):
    """probe 의 t000 fold1 점수 대 지금 판 fold1 차이(없으면 None)."""
    return (((read_probe(out) or {}).get("models") or {}).get("t000") or {}).get("abs_diff_vs_target")


def probe_gate(out, tol: float = T000_TOL) -> float:
    """tune 시작 전: probe 의 t000 fold1 차이가 tol(1e-4)을 넘으면 env_check 가 나중에 '판정 보류'로 끝날 것이 정해지므로
    공용 GPU 를 쓰기 전에 멈춤(원인 확인 뒤 probe/ 를 옮기고 다시 probe). 차이 기록이 없어도 멈춤."""
    d = probe_t000_diff(out)
    if d is None:
        raise Stop("probe 의 t000 fold1 차이(probe.json models.t000.abs_diff_vs_target) 없음 — start probe 먼저")
    if float(d) > tol:
        raise Stop(f"probe t000 fold1 점수가 지금 판과 {float(d):.3g} 다름(> {tol}) — 이대로면 판정 보류가 정해짐. "
                   "tune 을 시작하지 않음: 원인(라이브러리·GPU·스레드) 확인 뒤 담당자에게 알림")
    return float(d)


def supersede_partial_report(fdir) -> list:
    """final 이 report_stage(write_table — 덮어쓰기 금지 'x') 뒤·decision.json 전에 멈췄을 때 이어 하기:
    final/stage_table_report.csv·.notes.json 을 final/_superseded/report_<시각>/ 로 옮김(지우지 않음). 옮긴 이름 목록."""
    fdir = Path(fdir)
    if (fdir.parent / "decision.json").exists():
        return []
    names = [n for n in ("stage_table_report.csv", "stage_table_report.notes.json") if (fdir / n).exists()]
    if not names:
        return []
    dst = fdir / "_superseded" / ("report_" + _dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
    dst.mkdir(parents=True, exist_ok=False)
    for n in names:
        os.replace(fdir / n, dst / n)
    return names


def ram_gate(out, kind: str, mode: str) -> tuple:
    """probe 의 RAM 계획 + 지금 가용 RAM → (정한 TRAIN_CACHE, 설명). 모자라면 멈춤(학습 전)."""
    pr = read_probe(out)
    avail = mem_available_gib()
    got, why = choose_cache((pr or {}).get("ram_plan"), avail, kind, mode)
    if got is None:
        raise Stop(f"{kind} 시작 안 함 — {why}")
    return got, {"train_cache": got, "requested": mode, "why": why, "mem_available_gib": avail,
                 "need_gib": pr["ram_plan"]["need_gib"]}


def cmd_tune(args) -> int:
    out = Path(args.out).expanduser().resolve() / "search"
    if (out / f"tune_{LABEL}.json").exists():
        print("튜닝 이미 끝남 — search/tune_LSTM.json")
        return 0
    pd_ = probe_gate(out.parent)                          # probe t000 fold1 차이 > 1e-4 면 GPU 를 쓰기 전에 멈춤
    print(f"probe t000 fold1 차이 {pd_:.3g}(≤ {T000_TOL})")
    cache, ram = ram_gate(out.parent, "tune", args.train_cache)   # probe RAM 계획 — 자료를 읽기 전에(모자라면 멈춤)
    print(f"TRAIN_CACHE = {cache}: {ram['why']}")
    e = setup(args, need_context=True)                    # sys.path 에 코드 사본을 넣은 뒤에 s8_d
    import s8_d  # noqa: E402  (코드 사본 scripts — tune_part·DLPart 그대로)

    from lst import tuning_dl as tdl

    out.mkdir(parents=True, exist_ok=True)
    meta_p = out / "run_info.jsonl"
    g = gpu_setup(args)
    append_jsonl(meta_p, {"event": "start", "check": e.checked, "gpu": g, "ram": ram, "mem": mem_mark(),
                          "batches": list(tdl.DEFAULT_BATCHES), "space": tdl.search_space(LABEL), })
    part = s8_d.DLPart(label=LABEL, member={"name": PINS["variant"]}, src=e.spec, plan=None, seed=e.seed, base_params={})
    scorer = make_scorer(e, cache, out / f"dl_folds_{LABEL}.jsonl", out / "train_rows_check.jsonl",
                         out / "gpu_batches.jsonl")
    t0 = time.time()
    res = s8_d.tune_part(part, out, score_fn=scorer, base_cv=lambda: e.rec["cv_scores"]["cv_band_weighted"],
                         batches=list(tdl.DEFAULT_BATCHES))
    chk = res.get("t000_check")
    env = env_check(chk, probe_t000_diff(e.out))
    append_jsonl(meta_p, {"event": "end", "seconds": round(time.time() - t0, 1), "n_fits": scorer.n_fits,
                          "n_passes": scorer.n_passes, "adopt": res["adopt"], "t000_check": chk, "env": env,
                          "mem": mem_mark(), "utc": utc()})
    if env["message"]:
        print(f"[알림] {env['message']} — 고르기는 규칙대로 지금 판 CV 로 했음")
    sel = res["selection"]
    print(f"튜닝 끝: {sel['judgement']} — t000 {sel['baseline_cv']:.4f}, 1위 {sel['best_trial']} {sel['best_cv']:.4f}")
    build_summary(e.out, e.vdir)
    return 0


def cmd_final(args) -> int:
    import dataclasses

    pe = _paths(args)
    out = pe.out
    if (out / "decision.json").exists():
        d = read_json(out / "decision.json")
        build_summary(out, pe.vdir)                       # decision 뒤 요약이 실패했어도 같은 start final 로 다시 만듦
        print(f"판정 이미 있음: {d['judgement']} — {d['reason']}" + (f"\n{d['warning']}" if d.get("warning") else "")
              + "\n요약(summary_*.csv·summary.json) 다시 만듦")
        return 0
    tp = out / "search" / f"tune_{LABEL}.json"
    if not tp.exists():
        raise Stop("튜닝 결과 없음(search/tune_LSTM.json) — start tune 먼저")
    tune = read_json(tp)
    env = env_check(tune.get("t000_check"), probe_t000_diff(out))
    if not tune["adopt"]:
        e = setup(args, need_context=False)
        cur_test = read_json(e.vdir / "test_scores.json")["report"]["pr_auc_band_weighted"]
        if cur_test != PINS["test"]:
            raise Stop(f"지금 판 test {cur_test} ≠ 고정값 {PINS['test']}")
        dec = decide(PINS["cv"], cur_test, False, env=env)
        dec.update({"tune": {"best_trial": tune["selection"]["best_trial"], "best_cv": tune["selection"]["best_cv"],
                             "t000_cv": tune["t000"]["cv"], "t000_check": tune.get("t000_check")},
                    "utc": utc(), "script_md5": file_md5(__file__)})
        write_json(out / "decision.json", dec, overwrite=False)
        build_summary(out, e.vdir)
        print(f"판정: {dec['judgement']} — {dec['reason']}" + (f"\n{dec['warning']}" if dec["warning"] else ""))
        return 0
    _, ram = ram_gate(out, "final", "auto")               # probe RAM 계획(split 하나 + 평가) — 자료를 읽기 전에
    print(f"RAM: {ram['why']}")
    e = setup(args, need_context=True)                    # 코드 사본을 sys.path 에 넣은 뒤에 lst import
    # 지금 판 test 는 고정값 대조만(학습·report_stage 전에 — 어긋나면 write_table 전에 멈춰 이어 하기가 막히지 않게)
    cur_test = read_json(e.vdir / "test_scores.json")["report"]["pr_auc_band_weighted"]
    if cur_test != PINS["test"]:
        raise Stop(f"지금 판 test {cur_test} ≠ 고정값 {PINS['test']}")
    from lst import evaluate as ev
    from lst import runner as rn
    from lst import tuning_dl as tdl
    from lst.paths import resolve

    g = gpu_setup(args)
    params = dict(tune["params"])
    tdl.dl_params(LABEL, {**params["dl"]})                   # 점검(모르는 칸·범위)
    spec = dataclasses.replace(e.spec, name=FINAL_NAME, params=params)
    fdir = out / "final"
    fdir.mkdir(parents=True, exist_ok=True)
    elog = rn.ExperimentLog(fdir / "_private_experiment_log.jsonl")    # 프로젝트 실험 로그에 안 씀
    ctx = rn.RunContext(samples=e.samples, out_dir=fdir, code_root=e.code_root, input_md5s=e.md5s, exp_log=elog,
                        make_inputs=e.make_inputs, make_model=e.make_model, n_jobs=e.n_jobs, seed=e.seed, tracker=None,
                        experiment=e.cfg["experiment"], stage_run_id=None, code_reviewed=True, fit_kwargs=e.fit_kwargs,
                        log_pred_artifacts=False, smoke=None, require_7a_logged=False)
    append_jsonl(fdir / "run_info.jsonl", {"event": "start", "gpu": g, "ram": ram, "mem": mem_mark(), "params": params,
                                           "check": e.checked, "env": env})
    r = rn.run_group([spec], ctx)[0]
    vdir = fdir / FINAL_NAME
    # 사후 대조: 4 split 학습 행 수·검출 수·전처리기·칼럼이 대상 판과 같아야(언더샘플링 없음) — 다르면 test 를 보지 않고 멈춤
    meta = read_json(vdir / "run_meta.json")
    bad, recs = [], []
    for s in SPLITS:
        tm, tt = meta["timings"][s], e.rec["run_meta"]["timings"][s]
        if (tm["train_rows"], tm["train_pos"], tm["n_pairs"]) != (tt["train_rows"], tt["train_pos"], tt["n_pairs"]):
            bad.append(f"{s}: 행·검출·평가 쌍 {tm['train_rows']}·{tm['train_pos']}·{tm['n_pairs']} ≠ 대상 판")
        ex, mx, pr = final_prep_check(read_json(vdir / f"inputs_{s}" / "dl_preprocessor.json"),
                                      read_json(e.vdir / f"inputs_{s}" / "dl_preprocessor.json"))
        bad += [f"{s} 전처리기 {x}" for x in pr]
        if read_json(vdir / f"columns_{s}.json") != read_json(e.vdir / f"columns_{s}.json"):
            bad.append(f"{s}: 칼럼 다름")
        recs.append({"split": s, "train_rows": tm["train_rows"], "train_pos": tm["train_pos"], "n_pairs": tm["n_pairs"],
                     "prep_exact": ex, "prep_max_rel_diff": mx})
    write_json(fdir / "final_check.json", {"ok": not bad, "problems": bad, "splits": recs, "utc": utc()})
    if bad:
        raise Stop("최종 판 학습 행·입력이 대상 판과 다름 — test 안 봄: " + "; ".join(bad))
    cv_new = read_json(vdir / "cv_scores.json")["cv_band_weighted"]
    # test: 이 판에서만(보고 허가 — runner.report_stage, 따로 둔 실험 로그·MLflow 없음)
    permit = ev.report_permit(spec.stage, "튜닝 최종 판 test 보고(지시 11-19)")
    moved = supersede_partial_report(fdir)               # 앞 실행이 표를 쓴 뒤 decision 전에 멈췄으면 옮기고 이어 감
    if moved:
        print(f"앞 실행의 단계 표 {moved} → final/_superseded/ 로 옮기고 다시 씀")
        append_jsonl(fdir / "run_info.jsonl", {"event": "superseded_report", "files": moved, "utc": utc()})
    rn.report_stage(out_dir=fdir, stage=spec.stage, names=[FINAL_NAME], samples=e.samples, samples_path=e.samples_path,
                    permit=permit, incomplete=ev.load_incomplete(resolve(e.inputs_root, e.cfg["incomplete_months"])),
                    exp_log=elog, tracker=None, stage_run_id=None, base_rows=(), fold_recall=True,
                    extra_notes=("튜닝 최종 판(지시 11-19) — 프로젝트 실험 로그·MLflow 밖",))
    test_new = read_json(vdir / "test_scores.json")["report"]["pr_auc_band_weighted"]
    append_jsonl(fdir / "run_info.jsonl", {"event": "end", "mem": mem_mark(), "utc": utc()})
    dec = decide(PINS["cv"], cur_test, True, cv_new, test_new, env=env)
    dec.update({"tune": {"best_trial": tune["selection"]["best_trial"], "best_cv": tune["selection"]["best_cv"],
                         "t000_cv": tune["t000"]["cv"], "t000_check": tune.get("t000_check"), "params": params},
                "trial_vs_variant_cv": {"trial": tune["selection"]["best_cv"], "variant": cv_new,
                                        "abs_diff": abs(tune["selection"]["best_cv"] - cv_new)},
                "final_dir": f"final/{FINAL_NAME}", "final_status": r.get("status"),
                "utc": utc(), "script_md5": file_md5(__file__)})
    write_json(out / "decision.json", dec, overwrite=False)
    build_summary(out, e.vdir)
    print(f"판정: {dec['judgement']} — {dec['reason']}" + (f"\n{dec['warning']}" if dec["warning"] else ""))
    return 0


def cmd_summary(args) -> int:
    pe = _paths(args)                                     # --out 은 report_1118/tune 만(setup 없이 경로 검사만)
    s = build_summary(pe.out, pe.vdir)
    print(json.dumps(_clean(s["decision"] or s["tune"] or {}), ensure_ascii=False))
    return 0


def cmd_status(args) -> int:
    out = Path(args.out).expanduser().resolve()
    print(json.dumps(progress(out), ensure_ascii=False))
    pj = out / "probe" / "probe.json"
    if pj.exists():
        p = read_json(pj)
        print("probe:", json.dumps({"estimate_hours": p.get("estimate_hours"),
                                    "t000_diff": (p["models"].get("t000") or {}).get("abs_diff_vs_target")},
                                   ensure_ascii=False))
        print("probe RAM 계획:", json.dumps((p.get("ram_plan") or {}).get("need_gib"), ensure_ascii=False))
    if (out / "decision.json").exists():
        d = read_json(out / "decision.json")
        print("판정:", d["judgement"], "—", d["reason"])
        if d.get("warning"):
            print("경고:", d["warning"])
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("check", "probe", "tune", "final", "summary", "status"))
    ap.add_argument("--code-root", default=str(ROOT / "04_본실험" / "코드"))
    ap.add_argument("--inputs-root", default=str(ROOT / "데이터" / "results"))
    ap.add_argument("--data-root", default=str(ROOT / "데이터"))
    ap.add_argument("--vdir", default=str(ROOT / PINS["variant_dir"]), help="대상 판 폴더(읽기만)")
    ap.add_argument("--config", default=None, help="기본 = 대상 판 _code/configs/s3_0_D_food2x.json")
    ap.add_argument("--out", default=str(ROOT / "작업" / "튜닝"))
    ap.add_argument("--gpu-fraction", type=float, default=0.4)
    ap.add_argument("--min-free-gib", type=float, default=8.0)
    ap.add_argument("--train-cache", choices=("auto", "all", "current"), default="auto",
                    help="auto = probe RAM 계획으로(all 이 되면 all), all = DLTrialScorer 그대로(3 fold 학습 입력을 메모리에 둠), "
                         "current = 캐시에 지금 fold 만(최대 2 fold — 값 같음)")
    ap.add_argument("--probe-models", default="t000,heavy,gpumax")
    args = ap.parse_args(argv)
    fn = {"check": cmd_check, "probe": cmd_probe, "tune": cmd_tune, "final": cmd_final, "summary": cmd_summary,
          "status": cmd_status}[args.cmd]
    try:
        return fn(args)
    except Stop as ex:
        print(f"멈춤: {mask(ex)}")
        return 2


if __name__ == "__main__":
    sys.exit(main())

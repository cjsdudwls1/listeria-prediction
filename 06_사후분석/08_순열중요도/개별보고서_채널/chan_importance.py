# -*- coding: utf-8 -*-
"""chan_importance.py — 최종 판('2차: 13구조 1위 + 식품 갱신' LSTM) 채널 단위 치환 중요도. [A] 6절 XAI 의 '채널 단위 치환
중요도' 검산 자리(SHAP 채널 비중과 견줄 값). 재학습 없음.

정한 것(지휘 11-19 — MAP [확인 필요] 8·9 를 이 길로 닫음):
  대상   채널 11개 = channel_map.csv(SHAP 채널 표와 같은 파일, md5 고정) — 194 컬럼 전부: x_seq 채널 60(시퀀스 통째)·
         x_static 130(결측 표시·해외 여부 src_route01·해외 구조적 결측 ov_struct_na 포함)·x_cat 4(sido·sgg·p2·p3 범주 번호 —
         임베딩 입력). lst/importance 의 대상(등록부 그룹)은 x_cat·src_route01·ov_struct_na·g_div50 을 섞지 않으므로 이 스크립트가
         섞을 칸(sel)을 직접 만듦.
  섞기   한 채널의 모든 컬럼(x_seq 채널·x_static 컬럼·x_cat 코드)을 같은 행 순열로 함께 바꿈. 순열 단위 = 같은 (h, src_route)
         칸 안의 쌍끼리(lst/importance.h_block_cells·permute_rows 그대로 — 칸 안은 lims_data_key 문자열 순, rng.permutation).
         그래서 칸 안에서 값이 모두 같은 컬럼은 섞어도 바뀌지 않음 — 해외 여부 src_route01·해외 구조적 결측 ov_struct_na
         ('생산 지역·원산국' 채널), g_div50(코드 사본 registry 의 고정 컬럼 'g ÷ 50' — 같은 h 칸 안에서 값이 하나:
         '계절·예측 시차' 채널 5 컬럼 중 실제로 섞이는 것은 계절 4 컬럼뿐이고 예측 시차 부분의 중요도는 이 방식으로 잴 수
         없음) 등. 채점 뒤 chan_meta.json 'constant_in_cell' 에 컬럼 이름을 남김(x_static·x_cat 만 봄).
  반복   R = 5. 씨앗 = default_rng([2026, 4, 30000 + 채널 번호(1~11, 아래 CHANNELS 차례), r]) — rng 하나 = (채널, r) 하나,
         h 1 → 60 차례로 이어 씀(lst/importance 구현 세부 (a)·(h) 와 같은 방식, 4 = grp_importance test 부분과 같은 자리 값).
  자료   refit 모델 × 평가 쌍 전부(덜 찬 달 쌍 제외 — 판 test 점수 모집단 4,609,526쌍, 검출 14,280).
  지표   I = 섞기 전 − 섞은 뒤 구간 가중 PR-AUC. h 별 PR-AUC = lst/metrics.pr_auc(같은 u_tie 동점 풀기), 구간 가중 =
         lst/metrics.band_weighted — lst/evaluate.score_test 의 report pr_auc_band_weighted(= metrics.pr_auc_band_weighted =
         band_weighted(pr_auc_by_h))와 같은 함수(동점을 쌍마다 다른 점수로 푼 순위라 h 안 쌍 차례와 무관). 섞기 전 점수는
         h 마다 판 h_metrics.csv test 행(쌍 수·검출 수·PR-AUC)과 대조하고, 끝에서 섞기 전 예측 전부를 evaluate.score_test 에
         그대로 넣어 판 test 점수(0.01807816562068324)와 1e-9 안인지 대조 — 다르면 결과를 쓰지 않고 멈춤.
  결과   채널별 5회 I·평균 하락·성능 하락 비중(= 평균 하락 ÷ 양수 평균 하락의 합 — 평균 하락이 음수인 채널은 음수 비중)·순위.
계산 길: h 마다 입력(x_seq·x_static·x_cat)을 한 번 만들어 GPU 에 한 번 올리고(lst/importance._GPUInput — speed.gpu_importance
  '결과 불변' 길), 그 h 안에서 채널마다 5회 순열을 이어 붙인 한 번의 예측(행 5n) × 11 = 55회분 예측. GPU 에 못 올리면(메모리 부족)
  그 h 는 CPU 이어 붙이기(lst/importance._take_dict)로 — 값 같음. 섞기 전 예측 = lst/importance._HEval.base(판 predict 길).
중간 상태: h 하나가 끝날 때마다 <out>/state/hNN.npz(섞기 전 h 점수·섞은 뒤 점수(11 × 5)·섞기 전 예측·쌍 수·초·그 h 뒤 rng 상태
  md5·서명). 다시 돌리면 있는 h 는 계산 없이 rng 재생만 하고 다음 h 부터(같은 순열·같은 점수). 서명에 이 스크립트·srv_common.py·
  channel_map.csv md5 가 들어감 — 스크립트를 고치면 남은 상태로 이어 하지 못하고 멈춤(state 를 옮기고 처음부터).
  --h-to N: h N 까지만 계산하고 끝(합치지 않음 — probe 는 --h-to 1). 60 개 h 가 다 있으면 끝에서 합쳐 결과를 씀.
  실행마다 <out>/state/runs/<시각>.json: 계산·이어받은 h, h 당 초(입력·섞기 전 / 섞은 뒤), 최대 예약 GPU 메모리·메모리 부족
  횟수, GPU 에 못 올린 h, 최대 상주 메모리·프로세스 스레드 수 최대값(srv_common.ProcPeak — 'proc'), 길 대조(아래).
길 대조(h 1 을 계산할 때만 — probe): 섞은 뒤 예측 길(GPU 색인 _GPUInput.fetch_fn)은 섞기 전 대조(판 predict 길)를 거치지 않으므로
  (1) 채널마다 r = 1 순열 하나를 GPU 색인 길(n 행)과 CPU 이어 붙이기 길(_take_dict → 판 predict 길, n 행)로 함께 예측해 최대
  차이·h 1 PR-AUC 차이를, 5n 행 묶음 예측의 첫 블록과 n 행 GPU 예측의 최대 차이도, (2) 항등 순열(sel_take = base_take, 5n 행)
  GPU 색인 길 예측을 섞기 전 예측과 견주어 블록마다 최대 차이·PR-AUC 차이(길·묶음 구성 차이로 생기는 하락 크기)를 잼 →
  run json 'path_check'(멈추지 않음 — 예측 1e-6·PR-AUC 1e-9 넘으면 로그에 [주의]). 순열·rng·저장 점수는 바꾸지 않음.
출력(--out 아래만 — 기본 <작업 폴더>/report_1118/assets/srv/chan):
  chan_importance_records.csv · chan_importance_summary.csv · chan_meta.json · MD5SUMS.txt (+ state/)
  --check-only: 기록·md5·채널 표 대조만(잠금·GPU·계산 없음) → check_only.json
종료 코드: 0 끝 · 2 점검 실패로 멈춤 · 1 예외.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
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

# 최종 판 기록 값(grp_importance.py·report_1118/scripts/r1118_common.py 와 같은 값 — 11-18 서버에서 잰 값)
CODE_MD5 = "441a4e579cbc0867e2986f986e50dadb"
SPEC_MD5 = "0fbc4d9f40b5a0e7626e1610669d6e1d"
CONFIG = ("s3_0_D_food2x.json", "bed4ecd73632f44bcf0f743a4c255ba4")
REF_MD5 = {"cv_scores.json": "829968fa230a5de91ebaeca0cfcb37cf", "test_scores.json": "6e00ad358357845bd4b7efefaae5b154",
           "h_metrics.csv": "f116865c5f5c4b8b92dabd050b5f0a46"}
MODEL_REFIT_MD5 = "c6052b0f89258659a830093e6740b04f"
PREP_REFIT_MD5 = "50351a3a7e9f26ffe6c8181496edf79c"
RUN_META_MD5 = "e0a3e18b6ff0eb12f7cef66841cee4de"
REPORT_NUMBERS = {"cv_band_weighted": 0.03192125898879967, "test_pr_auc_band_weighted": 0.01807816562068324,
                  "threshold": 0.0018081426114138946}
COMPONENTS = ("weather", "spi", "food", "livestock", "soil", "eco", "gw", "missing")
PERMIT_STAGE = "3-0"

CHANNEL_MAP = "channel_map.csv"
CHANNEL_MAP_MD5 = "9553da1feff3c476af72c8c1b73e758b"      # tmp/shap_post/out/channel_map.csv(11-19 01:05, SHAP 채널 표)
CHANNELS = ("검사·검출 이력", "식품 분류·품목", "생산 지역·원산국", "계절·예측 시차", "기온·열환경", "습도·수분환경",
            "바람", "대기질", "토양환경", "리스테리아 생장 조건", "지역 외부 지표")   # shap_post/channel_table.py ORDER
N_COLUMNS = 194
R = 5                          # [A] '5회 반복'
PERM_SEED = 2026               # lst/importance.PERM_SEED(§8 perm_seed)
SEED_FOLD_NO = 4               # 씨앗 둘째 자리(평가 쌍 — grp_importance test 부분과 같은 자리 값)
SEED_CHANNEL_BASE = 30000      # 셋째 자리 = 30000 + 채널 번호(lst/importance 의 1000·5000·9000·20000·21000 과 겹치지 않음)
EXPECT_PAIRS = 4_609_526       # 판 test 점수 모집단(덜 찬 달 쌍 2,079 뺌)
EXPECT_POS = 14_280
BASE_TOL = 1e-9                # 섞기 전 점수 ↔ 판 기록(지휘 11-19)
SAME_TOL = 1e-12               # h 별 합(band_weighted) ↔ evaluate.score_test(같은 함수 — 차이 0 이어야 함)
SCRIPT_FILES = ("chan_importance.py", "srv_common.py", CHANNEL_MAP)
KEYS = ("x_seq", "x_static", "x_cat")


# ================================================================ 순수 함수(로컬 시험 — _work/local_tests/test_chan.py)
def read_channel_map(path) -> list[tuple[str, str]]:
    """channel_map.csv → [(컬럼, 채널)] 파일 차례 그대로. md5·컬럼 수·채널 이름 대조."""
    p = Path(path)
    got = C.file_md5(p)
    if got != CHANNEL_MAP_MD5:
        C.die(f"{p.name} md5 {got} ≠ 기대 {CHANNEL_MAP_MD5}")
    with open(p, encoding="utf-8-sig", newline="") as f:
        rows = [(r["column"], r["channel"]) for r in csv.DictReader(f)]
    cols = [c for c, _ in rows]
    if len(rows) != N_COLUMNS or len(set(cols)) != N_COLUMNS:
        C.die(f"채널 표 컬럼 {len(rows)}개(겹침 뺀 {len(set(cols))}) ≠ {N_COLUMNS}")
    if set(ch for _, ch in rows) != set(CHANNELS):
        C.die(f"채널 이름이 다름: {sorted(set(ch for _, ch in rows) ^ set(CHANNELS))}")
    return rows


def build_sel(cols_saved, seq_names, static_names, cat_names, cmap, np) -> dict:
    """채널 → {입력 키: 마지막 축 위치}. cols_saved(판 columns_refit.json) = 'x_seq:'+seq_names + 'x_static:'+static_names +
    'x_cat:'+cat_names 이고 채널 표 컬럼 차례와 같아야 함. 모든 컬럼이 채널 하나에만."""
    built = ([f"x_seq:{c}" for c in seq_names] + [f"x_static:{c}" for c in static_names]
             + [f"x_cat:{c}" for c in cat_names])
    if list(cols_saved) != built:
        C.die("판 columns_refit.json 과 전처리기 이름(x_seq·x_static·x_cat)이 다름")
    if [c for c, _ in cmap] != list(cols_saved):
        C.die("채널 표 컬럼 차례가 판 columns_refit.json 과 다름")
    pos = {"x_seq": {c: i for i, c in enumerate(seq_names)}, "x_static": {c: i for i, c in enumerate(static_names)},
           "x_cat": {c: i for i, c in enumerate(cat_names)}}
    sel = {ch: {} for ch in CHANNELS}
    for col, ch in cmap:
        key, _, name = col.partition(":")
        sel[ch].setdefault(key, []).append(pos[key][name])
    out = {}
    for ch in CHANNELS:
        if not sel[ch]:
            C.die(f"채널 {ch}: 컬럼 없음")
        out[ch] = {k: np.asarray(sorted(v), dtype=np.int64) for k, v in sel[ch].items()}
    n = sum(int(a.size) for d in out.values() for a in d.values())
    if n != N_COLUMNS:
        C.die(f"채널에 들어간 컬럼 {n} ≠ {N_COLUMNS}")
    return out


def channel_seed(ci: int, r: int) -> list[int]:
    """ci = CHANNELS 위치(0~10), r = 1~R."""
    return [PERM_SEED, SEED_FOLD_NO, SEED_CHANNEL_BASE + ci + 1, int(r)]


def make_rngs(np) -> dict:
    return {(ci, r): np.random.default_rng(channel_seed(ci, r)) for ci in range(len(CHANNELS)) for r in range(1, R + 1)}


def summarize(base: float, ph_band, np) -> tuple[list, list]:
    """ph_band = (채널 11, R) 섞은 뒤 구간 가중 PR-AUC → records(채널·r 마다 I)·summary(채널마다)."""
    ph_band = np.asarray(ph_band, dtype=np.float64)
    if ph_band.shape != (len(CHANNELS), R) or not np.isfinite(ph_band).all():
        C.die(f"섞은 뒤 점수 모양·값 이상: {ph_band.shape}")
    I = base - ph_band
    mean = I.mean(axis=1)
    pos_sum = float(mean[mean > 0].sum())
    order = sorted(range(len(CHANNELS)), key=lambda i: (-mean[i], i))
    rank = {ci: k + 1 for k, ci in enumerate(order)}
    recs, summ = [], []
    for ci, ch in enumerate(CHANNELS):
        for r in range(1, R + 1):
            recs.append({"채널 번호": ci + 1, "채널": ch, "r": r, "씨앗": "|".join(map(str, channel_seed(ci, r))),
                         "섞기 전 PR-AUC(구간 가중)": base, "섞은 뒤 PR-AUC(구간 가중)": float(ph_band[ci, r - 1]),
                         "하락": float(I[ci, r - 1])})
        row = {"채널 번호": ci + 1, "채널": ch}
        row.update({f"하락 r{r}": float(I[ci, r - 1]) for r in range(1, R + 1)})
        row.update({"평균 하락": float(mean[ci]),
                    "성능 하락 비중": (float(mean[ci]) / pos_sum) if pos_sum > 0 else math.nan,
                    "하락이 양수인 횟수": int((I[ci] > 0).sum()), "순위(평균 하락 큰 순)": rank[ci]})
        summ.append(row)
    return recs, summ


def run_sig(d: dict) -> str:
    return hashlib.md5(json.dumps(d, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


class Store:
    """<out>/state/hNN.npz — h 하나의 결과(원자적으로 씀, assets/srv 아래만 — srv_common._ready)."""

    def __init__(self, folder: Path, sig: str):
        self.dir, self.sig = Path(folder), sig

    def path(self, h: int) -> Path:
        return self.dir / f"h{int(h):02d}.npz"

    def load(self, h: int, np):
        p = self.path(h)
        if not p.exists():
            return None
        with np.load(p, allow_pickle=False) as z:
            d = {k: z[k] for k in z.files}
        if int(d["h"]) != int(h):
            C.die(f"{p.name}: 안의 h {int(d['h'])} ≠ {h}")
        if str(d["sig"]) != self.sig:
            C.die(f"{p.name}: 이어 하기 상태의 서명이 지금과 다름(판·코드·스크립트·채널 표·시료 중 무엇이 바뀜) — "
                  "state 폴더를 옮기고 처음부터")
        return d

    def save(self, h: int, np, **arrays) -> Path:
        p = self.path(h)
        tmp = C._ready(p, overwrite=True)
        with open(tmp, "wb") as fh:
            np.savez(fh, sig=np.array(self.sig), h=np.int64(h), **arrays)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, p)
        return p


def test_pairs(samples, inc, fd, np):
    """refit 채점 쌍(h 마다) 중 덜 찬 달 쌍을 뺀 시료 위치 — 판 test 점수 모집단(lst/evaluate.score_test 와 같은 제외)."""
    for h, idx in fd.iter_scoring_pairs_by_h(samples.d_days, fd.SPLITS["refit"]):
        if idx.size:
            bad = fd.incomplete_pair_mask(samples.d_days[idx], samples.src_route[idx], inc)
            idx = idx[~bad]
        yield h, idx


def const_in_cells(X: dict, cells, np) -> dict:
    """x_static·x_cat 컬럼마다 '모든 칸 안에서 값이 하나뿐'(섞어도 안 바뀜) 여부 — bool 배열."""
    out = {}
    for k in ("x_static", "x_cat"):
        if k not in X:
            continue
        a = X[k]
        ok = np.ones(a.shape[1], dtype=bool)
        for c in cells:
            if c.size:
                b = a[c]
                ok &= (b.max(axis=0) == b.min(axis=0))
        out[k] = ok
    return out


# ================================================================ 본체
def parse_args(argv):
    ap = argparse.ArgumentParser(description="최종 판 채널 단위 치환 중요도(refit × 평가 쌍, 채널 11·5회)", allow_abbrev=False)
    ap.add_argument("--vdir", default=str(C.ROOT / "05_최종모델" / "개별보고서_3-0-LSTM"))
    ap.add_argument("--code-root", default=str(C.ROOT / "04_본실험" / "코드"))
    ap.add_argument("--results-root", default=str(C.ROOT / "데이터" / "results"))
    ap.add_argument("--data-root", default=str(C.ROOT / "데이터"))
    ap.add_argument("--channel-map", default=str(HERE / CHANNEL_MAP))
    ap.add_argument("--out", default=str(C.OUT_ROOT / "08_순열중요도" / "개별보고서_채널" / "결과"))
    ap.add_argument("--h-to", type=int, default=60, help="이 h 까지만 계산(probe = 1). 60 이면 끝에서 합침")
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--no-speed", action="store_true", help="GPU 색인 길·빠른 예측·키 입력 스위치를 끔(CPU 이어 붙이기 — 느림)")
    ap.add_argument("--gpu-fraction", type=float, default=0.4, help="이 프로세스 GPU 상한(0.4 이하)")
    ap.add_argument("--min-free-gib", type=float, default=16.0, help="시작 때 GPU 여유 바닥(= 0.4 × 40 GiB)")
    ap.add_argument("--threads", type=int, default=8, help="BLAS·OpenMP 스레드(8 이하), torch = min(설정 n_jobs 4, 이 값)")
    ap.add_argument("--overwrite", action="store_true", help="합친 결과 바꿔 쓰기")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    peak = C.ProcPeak().start()          # 최대 상주 메모리·스레드 수(run json 'proc' — 서버 규칙 'CPU 스레드 8 이하' 기록)
    if not 1 <= args.h_to <= 60:
        C.die("--h-to 는 1~60")
    if not 1 <= args.threads <= 8:
        C.die("--threads 는 1~8")
    out = C.resolve_out(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lock = None if args.check_only else C.ensure_lock()
    vdir = C.check_readonly_path(args.vdir, "판 폴더")
    code_root = C.check_readonly_path(args.code_root, "코드 사본")
    inputs_root = C.check_readonly_path(args.results_root, "결과 뿌리")
    data_root = C.check_readonly_path(args.data_root, "자료 뿌리")
    cmap_path = C.check_readonly_path(args.channel_map, "채널 표")
    cmap = read_channel_map(cmap_path)
    code = C.bootstrap(code_root, args.threads, CODE_MD5)   # code_md5 는 기록만(04_본실험/코드 는 주석 정리본)

    import numpy as np
    import pandas as pd

    from lst import evaluate as ev
    from lst import folds as fd
    from lst import importance as im
    from lst import inputs as ip
    from lst import metrics as mt
    from lst import registry as rg
    from lst import resources as rs
    from lst import runner as rn
    from lst.hassign import H_MAX, u_tie_many
    from lst.paths import resolve

    t_all = time.time()
    smd5 = {n: C.file_md5(cmap_path if n == CHANNEL_MAP else HERE / n) for n in SCRIPT_FILES}
    rep = {"what": "최종 판 채널 단위 치환 중요도(refit × 평가 쌍, 채널 11 × 5회)", "started": C.now(), "lock": lock,
           "args": {k: (C.tilde(v) if isinstance(v, str) else v) for k, v in vars(args).items()},
           "scripts_md5": smd5, "code_md5": code}

    # ---- 판 기록 대조(최종 판인지)
    spec, run_meta, done, info = C.check_run(vdir, code, expect_spec_md5=SPEC_MD5)
    if spec.kind != "dl" or spec.algorithm != "LSTM" or spec.W != 60:
        C.die(f"최종 판(LSTM, W 60)이 아님: {spec.kind}·{spec.algorithm}·W {spec.W}")
    bad = [n for n, m5 in REF_MD5.items() if C.file_md5(vdir / n) != m5]
    if C.file_md5(vdir / "model_refit") != MODEL_REFIT_MD5:
        bad.append("model_refit")
    if C.file_md5(vdir / "inputs_refit" / "dl_preprocessor.json") != PREP_REFIT_MD5:
        bad.append("inputs_refit/dl_preprocessor.json")
    if C.file_md5(vdir / "run_meta.json") != RUN_META_MD5:
        bad.append("run_meta.json")
    cv = rn._load_scores(vdir / "cv_scores.json")
    ts = rn._load_scores(vdir / "test_scores.json")
    nums = {"cv_band_weighted": float(cv["cv_band_weighted"]),
            "test_pr_auc_band_weighted": float(ts["report"]["pr_auc_band_weighted"]),
            "threshold": float(cv["threshold"]["threshold"])}
    if nums != REPORT_NUMBERS:
        bad.append(f"보고 수치 {nums}")
    if bad:
        C.die(f"최종 판 파일·수치가 보고한 판 값과 다름: {bad}")
    cfg = C.load_stage_cfg(code_root, *CONFIG)
    if spec.name not in vdir.name:
        C.die(f"판 폴더 이름({vdir.name})에 판 이름({spec.name})이 없음")
    info["inputs_md5"] = C.check_input_md5(cfg, run_meta, data_root, inputs_root)
    rep["run"] = info
    cols_saved = rn.read_json(vdir / "columns_refit.json")["columns"]
    prep = ip.DLPreprocessor.load(vdir / "inputs_refit" / "dl_preprocessor.json")
    if prep.vocab is None:
        C.die("최종 판 전처리기에 x_cat 이 없음(예상과 다름)")
    sel = build_sel(cols_saved, prep.seq_channel_names, prep.static_names, list(rg.CAT4_DL), cmap, np)
    rep["channels"] = [{"번호": ci + 1, "채널": ch, **{k: int(sel[ch][k].size) if k in sel[ch] else 0 for k in KEYS},
                        "컬럼": [c for c, cc in cmap if cc == ch]} for ci, ch in enumerate(CHANNELS)]
    samples_path = resolve(inputs_root, cfg["samples"])
    inc_path = resolve(inputs_root, cfg["incomplete_months"])
    speed_on = not args.no_speed
    C.log(f"최종 판 {spec.name}: 판 설정·code_md5·모델·전처리기·입력 md5·보고 수치·채널 표(194 컬럼 → 채널 11) 대조 통과")
    if args.check_only:
        rep["proc"] = peak.stop()
        C.write_json(out / "check_only.json", rep, overwrite=True)
        C.log(f"점검만 끝 → {C.tilde(out / 'check_only.json')}")
        return 0

    # ---- 준비
    from lst import models_dl as md
    from lst import scope as scope_
    from lst import speed as spd
    from lst import wiring as wr

    import torch

    scope_.apply(cfg, inputs_root, None)          # 설정에 scope 칸 없음 = 국내 + 해외(원래 실행과 같음)
    spd.configure({"gpu_importance": True, "fast_predict": True, "dl_keyed_inputs": True} if speed_on else None)
    rep["gpu"] = C.gpu_setup(args.gpu_fraction, args.min_free_gib)
    rs.check_resources(out)
    fp_before = C.ro_fingerprint([vdir])
    samples = ev.SampleTable.read(samples_path)
    inc = ev.load_incomplete(inc_path)
    permit = ev.report_permit(PERMIT_STAGE, "report_assets 채널 단위 치환 중요도 — 최종 판 refit 모델 × 평가 쌍(판 test 점수와 "
                                            "같은 모집단)에서 채널을 섞은 뒤 구간 가중 PR-AUC 하락을 잼(재학습 없음, 보고용)")
    rep["test_permit"] = {"stage": permit.stage, "reason": permit.reason, "at": C.now()}
    truth = ev.TestTruth.load(samples_path, permit)
    tag = {"variant": spec.name, "spec_md5": SPEC_MD5, "code_md5": code, "samples_md5": C.file_md5(samples_path),
           "speed": speed_on}
    sp = fd.SPLITS["refit"]
    sig = run_sig({"perm_seed": PERM_SEED, "seed_rule": "[2026, 4, 30000 + 채널 번호, r]", "R": R, "channels": list(CHANNELS),
                   "sel": {ch: {k: v.tolist() for k, v in sel[ch].items()} for ch in CHANNELS},
                   "split": [int(sp.train_end), int(sp.score_start), int(sp.score_end)],
                   "incomplete": sorted(map(list, inc)), "samples": im._samples_md5(samples), "tag": tag,
                   "scripts_md5": smd5})
    store = Store(out / "state", sig)
    hm_all = rn.read_h_metrics(vdir / "h_metrics.csv")
    hm = hm_all[hm_all["split"].astype(str) == "test"].copy()
    hm.index = hm["h"].astype(int).to_numpy()
    if len(hm) != H_MAX or hm.index.duplicated().any():
        C.die("판 h_metrics.csv 의 test 행이 h 1~60 하나씩이 아님")

    t0 = time.time()
    C.log("자료 묶음(context) 읽기 …")
    ctx = ip.load_context(cfg["context"], data_root, inputs_root, components=list(COMPONENTS))
    rep["context_seconds"] = round(time.time() - t0, 1)
    asm = ip.DLInputs(ctx, wr.version_spec(spec), "refit")
    asm.prep = prep
    if list(asm.columns) != list(cols_saved):
        C.die("refit: 저장 컬럼과 지금 전처리기 컬럼이 다름")
    model = md.DLClassifier.load(vdir / "model_refit")
    rs.limit_gpu_memory(args.gpu_fraction)        # 모델 읽기(resolve_device)가 상한을 다시 정하므로 인자 값으로
    rep["determinism"] = md.set_determinism(int(cfg["seed"]))
    n_torch = min(int(cfg["n_jobs"]), args.threads)
    torch.set_num_threads(n_torch)
    rep["torch_threads"] = n_torch
    rep["env"] = C.env_info()
    leaf = im.Leaf(f"{spec.name}-refit", asm, model)
    gpu_ok = speed_on and im._gpu_capable(leaf)
    rngs = make_rngs(np)
    run = {"computed": [], "resumed": [], "sec_per_h": {}, "gpu_fallback_h": [], "started": C.now(), "path_check": None}
    ooms0 = int(torch.cuda.memory_stats().get("num_ooms", 0))

    for h, idx in test_pairs(samples, inc, fd, np):
        if h > args.h_to:
            break
        if idx.size == 0:
            continue
        d = store.load(h, np)
        if d is not None:
            im._replay(rngs, im._cell_sizes(samples.src_route[idx]))
            if str(d["rng_md5"]) != im._rng_md5(rngs):
                C.die(f"h {h}: 재생한 난수 상태가 저장 값과 다름")
            if int(d["n"]) != idx.size or d["ph"].shape != (len(CHANNELS), R):
                C.die(f"h {h}: 저장된 쌍 수·모양이 지금과 다름")
            run["resumed"].append(h)
            continue
        t_h = time.time()
        rs.check_resources(out)
        n = int(idx.size)
        meta = im._pair_meta(samples, idx, h)
        kk = samples.keys[idx]
        y = truth.y_for(kk).astype(np.int64)
        u = u_tie_many(kk, np.full(n, h, dtype=np.int64))
        E = im._HEval(meta)
        pb = E.base(leaf)                                   # 입력 만들기 + 섞기 전 예측(판 predict 길)
        bh = mt.pr_auc(y, pb, u)
        rec = hm.loc[h]
        if rec is None or int(rec["n_pairs"]) != n or int(rec["n_pos"]) != int(y.sum()) \
                or not abs(bh - float(rec["pr_auc"])) <= BASE_TOL:
            C.die(f"h {h}: 섞기 전 쌍 {n}·검출 {int(y.sum())}·PR-AUC {bh} ≠ 판 h_metrics.csv test 행 "
                  f"{None if rec is None else (int(rec['n_pairs']), int(rec['n_pos']), float(rec['pr_auc']))}"
                  f"(허용 {BASE_TOL}) — 예측 길이 원래와 다름")
        t_base = time.time() - t_h
        X = E.X(leaf)
        cells = im.h_block_cells(samples.src_route[idx], kk)
        const = const_in_cells(X, cells, np)
        g = E.gpu_input(leaf) if gpu_ok else None
        if g is not None:
            miss = sorted({k for s in sel.values() for k in s} - set(g.t))
            if miss:
                C.die(f"GPU 입력에 없는 키 {miss} — 섞은 값이 예측에 들어가지 않음")
        else:
            missk = sorted({k for s in sel.values() for k in s} - set(X))
            if missk:
                C.die(f"입력에 없는 키 {missk}")
        ph = np.full((len(CHANNELS), R), np.nan)
        base_take = np.tile(np.arange(n, dtype=np.int64), R)
        pc, pc_sec = None, 0.0
        if h == 1 and g is not None:                       # 길 대조(docstring '길 대조') — h 1 을 계산할 때만
            t_pc = time.time()
            ident = g.predict(leaf, sel[CHANNELS[0]], base_take, base_take)
            blk = [ident[j * n:(j + 1) * n] for j in range(R)]
            pc = {"h": 1, "n": n, "identity_5n": {
                "max_abs_vs_base": float(max(np.abs(b - pb).max() for b in blk)),
                "max_abs_pr_auc_vs_base": float(max(abs(mt.pr_auc(y, b, u) - bh) for b in blk))}, "channels": {}}
            del ident, blk
            pc_sec += time.time() - t_pc
        for ci, ch in enumerate(CHANNELS):
            P = [im.permute_rows(n, cells, rngs[(ci, r)]) for r in range(1, R + 1)]
            sel_take = np.concatenate(P)
            if g is not None:
                pred = g.predict(leaf, sel[ch], base_take, sel_take)
            else:
                pred = leaf.predict(im._take_dict(X, base_take, sel[ch], sel_take))
            if pred.shape != (R * n,):
                C.die(f"{ch}: 섞은 예측 길이 {pred.shape} ≠ {R * n}")
            for j in range(R):
                ph[ci, j] = mt.pr_auc(y, pred[j * n:(j + 1) * n], u)
            if pc is not None:                             # r = 1 순열: GPU 색인 길(n 행) ↔ CPU 이어 붙이기 길(n 행)
                t_pc = time.time()
                one = np.arange(n, dtype=np.int64)
                p_gpu = g.predict(leaf, sel[ch], one, P[0])
                p_cpu = leaf.predict(im._take_dict(X, one, sel[ch], P[0]))
                pc["channels"][ch] = {
                    "max_abs_gpu_vs_cpu": float(np.abs(p_gpu - p_cpu).max()),
                    "abs_pr_auc_gpu_vs_cpu": float(abs(mt.pr_auc(y, p_gpu, u) - mt.pr_auc(y, p_cpu, u))),
                    "max_abs_gpu_n_vs_gpu_5n_block1": float(np.abs(p_gpu - pred[:n]).max())}
                del p_gpu, p_cpu
                pc_sec += time.time() - t_pc
        if pc is not None:
            vals = ([v["max_abs_gpu_vs_cpu"] for v in pc["channels"].values()]
                    + [v["max_abs_gpu_n_vs_gpu_5n_block1"] for v in pc["channels"].values()]
                    + [pc["identity_5n"]["max_abs_vs_base"]])
            aucs = [v["abs_pr_auc_gpu_vs_cpu"] for v in pc["channels"].values()] + [pc["identity_5n"]["max_abs_pr_auc_vs_base"]]
            pc["max_abs_pred"], pc["max_abs_pr_auc"] = float(max(vals)), float(max(aucs))
            pc["flag"] = bool(pc["max_abs_pred"] > 1e-6 or pc["max_abs_pr_auc"] > 1e-9)
            pc["seconds"] = round(pc_sec, 1)          # h 1 의 sec_per_h 에 들어감 — 본 실행 어림 때는 이 값을 뺄 것
            run["path_check"] = pc
            C.log(f"{'[주의] ' if pc['flag'] else ''}h 1 길 대조: 예측 최대 차이 {pc['max_abs_pred']:.3g}, "
                  f"PR-AUC 최대 차이 {pc['max_abs_pr_auc']:.3g}(항등 순열 ↔ 섞기 전 {pc['identity_5n']['max_abs_pr_auc_vs_base']:.3g})")
        elif h == 1:
            run["path_check"] = {"h": 1, "skipped": "GPU 색인 길을 쓰지 않음(--no-speed 또는 GPU 에 못 올림) — 대조할 길 없음"}
        if E.gpu_fallbacks or (gpu_ok and g is None):
            run["gpu_fallback_h"].append(h)
            C.log(f"h {h}: GPU 에 못 올림 — CPU 이어 붙이기 길(값 같음)")
        E.release()
        del E, X, g
        sec = time.time() - t_h
        store.save(h, np, bh=np.float64(bh), ph=ph, n=np.int64(n), n_pos=np.int64(int(y.sum())),
                   base_pred=np.asarray(pb, dtype=np.float64), sec=np.float64(sec), sec_base=np.float64(t_base),
                   rng_md5=np.array(im._rng_md5(rngs)),
                   const_static=const.get("x_static", np.zeros(0, bool)), const_cat=const.get("x_cat", np.zeros(0, bool)))
        run["computed"].append(h)
        run["sec_per_h"][h] = {"total": round(sec, 1), "input_and_base": round(t_base, 1), "path_check": round(pc_sec, 1)}
        C.log(f"h {h} 끝(쌍 {n:,}, {sec:.0f}초 — 입력·섞기 전 {t_base:.0f}초, 섞은 뒤 55회분 {sec - t_base:.0f}초)")

    run["cuda_max_memory_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2 ** 30, 3)
    run["cuda_total_gib"] = round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 2)
    run["cuda_num_ooms"] = int(torch.cuda.memory_stats().get("num_ooms", 0)) - ooms0
    run["gpu_fraction"] = args.gpu_fraction
    fp_after = C.ro_fingerprint([vdir])
    run["ro_changed"] = C.ro_diff(fp_before, fp_after)
    run["finished"] = C.now()
    run["seconds_total"] = round(time.time() - t_all, 1)
    run["proc"] = peak.snapshot()
    rep["run_part"] = run
    C.write_json(out / "state" / "runs" / f"{time.strftime('%Y%m%d-%H%M%S')}.json", rep, overwrite=False)
    if run["ro_changed"]:
        C.die(f"판 폴더 파일이 바뀜(읽기 전용 대조 실패): {run['ro_changed'][:5]}")
    C.log(f"계산 h {len(run['computed'])}개, 이어받은 h {len(run['resumed'])}개, 최대 예약 GPU "
          f"{run['cuda_max_memory_reserved_gib']} GiB, 메모리 부족 {run['cuda_num_ooms']}번, {run['seconds_total']:.0f}초, "
          f"최대 상주 메모리 {run['proc']['vm_hwm_gib']} GiB, 프로세스 스레드 수 최대 {run['proc']['threads_max_sampled']}")
    if args.h_to < H_MAX:
        C.log(f"--h-to {args.h_to} — 합치지 않고 끝(같은 명령에서 --h-to 를 빼면 남은 h 만 계산)")
        return 0

    # ================================================================ 합치기(60 개 h 전부)
    bh = np.full(H_MAX, np.nan)
    ph = np.full((len(CHANNELS), R, H_MAX), np.nan)
    parts, npairs, npos, secs = [], 0, 0, 0.0
    cst = {"x_static": None, "x_cat": None}
    for h, idx in test_pairs(samples, inc, fd, np):
        if idx.size == 0:
            continue
        d = store.load(h, np)
        if d is None:
            C.die(f"h {h} 상태 없음 — 다시 돌릴 것")
        if int(d["n"]) != idx.size or d["base_pred"].shape != (idx.size,):
            C.die(f"h {h}: 저장 쌍 수가 지금과 다름")
        bh[h - 1] = float(d["bh"])
        ph[:, :, h - 1] = d["ph"]
        npairs += int(d["n"])
        npos += int(d["n_pos"])
        secs += float(d["sec"])
        parts.append(pd.DataFrame({"lims_data_key": samples.keys[idx], "h": np.full(idx.size, h, np.int16),
                                   "fold": ev.TEST_FOLD, "pred": d["base_pred"]}))
        for k, a in (("x_static", d["const_static"]), ("x_cat", d["const_cat"])):
            cst[k] = a.copy() if cst[k] is None else (cst[k] & a)
    if (npairs, npos) != (EXPECT_PAIRS, EXPECT_POS):
        C.die(f"평가 쌍 {npairs}·검출 {npos} ≠ 판 test 모집단 {EXPECT_PAIRS}·{EXPECT_POS}")
    base = mt.band_weighted(bh)
    preds = pd.concat(parts, ignore_index=True)
    del parts
    t_eval = ev.score_test(preds, samples, truth, REPORT_NUMBERS["threshold"], inc, require_complete=False)
    rec_rep = ts["report"]
    chk = {"n_pairs": {"score_test": int(t_eval["report"]["n_pairs"]), "판 기록": int(rec_rep["n_pairs"]),
                       "h 합": npairs},
           "band_weighted": {"h 별 합(band_weighted)": base, "score_test": float(t_eval["report"]["pr_auc_band_weighted"]),
                             "판 기록": REPORT_NUMBERS["test_pr_auc_band_weighted"]},
           "pooled": {"score_test": float(t_eval["report"]["pr_auc_pooled"]), "판 기록": float(rec_rep["pr_auc_pooled"])}}
    ok = (chk["n_pairs"]["score_test"] == chk["n_pairs"]["판 기록"] == npairs
          and abs(base - chk["band_weighted"]["score_test"]) <= SAME_TOL
          and abs(chk["band_weighted"]["score_test"] - REPORT_NUMBERS["test_pr_auc_band_weighted"]) <= BASE_TOL
          and abs(chk["pooled"]["score_test"] - chk["pooled"]["판 기록"]) <= BASE_TOL)
    chk["pass"] = bool(ok)
    rep["base_check"] = chk
    if not ok:
        C.write_json(out / "base_check_failed.json", rep, overwrite=True)
        C.die(f"섞기 전 점수가 판 기록과 다름(허용 {BASE_TOL}): {chk}")
    del preds
    ph_band = np.array([[mt.band_weighted(ph[ci, j]) for j in range(R)] for ci in range(len(CHANNELS))])
    recs, summ = summarize(base, ph_band, np)
    names = {"x_static": list(prep.static_names), "x_cat": list(rg.CAT4_DL)}
    constant = [f"{k}:{names[k][i]}" for k in ("x_static", "x_cat") if cst[k] is not None
                for i in np.flatnonzero(cst[k])]
    ch_of = dict(cmap)
    for row in summ:
        row["칸 안 값이 모두 같아 섞어도 안 바뀐 컬럼(x_static·x_cat)"] = ", ".join(
            c for c in constant if ch_of[c] == row["채널"])
        row.update({f"{k} 수": int(sel[row["채널"]][k].size) if k in sel[row["채널"]] else 0 for k in KEYS})
    C.write_csv(pd.DataFrame(recs), out / "chan_importance_records.csv", overwrite=args.overwrite)
    C.write_csv(pd.DataFrame(summ), out / "chan_importance_summary.csv", overwrite=args.overwrite)
    meta_out = {"what": rep["what"], "R": R, "perm_seed": PERM_SEED, "seed_rule": "[2026, 4, 30000 + 채널 번호, r]",
                "cells": "같은 (h, src_route) 칸 안 쌍끼리(lst/importance.h_block_cells·permute_rows)",
                "metric": "섞기 전 − 섞은 뒤 구간 가중 PR-AUC(h 별 lst/metrics.pr_auc → band_weighted)",
                "share": "성능 하락 비중 = 평균 하락 ÷ 평균 하락이 양수인 채널의 평균 하락 합",
                "base": base, "base_by_h": bh, "base_check": chk, "n_pairs": npairs, "n_pos": npos,
                "seconds_h_sum": secs, "channels": rep["channels"], "constant_in_cell": constant,
                "constant_note": "x_seq 채널은 보지 않음. g_div50(같은 h 칸 안에서 값이 하나)이 들어 있으면 '계절·예측 시차' "
                                 "채널의 하락은 계절 컬럼만 섞은 효과(예측 시차 부분은 이 방식으로 잴 수 없음)", "scripts_md5": smd5, "code_md5": code, "tag": tag,
                "run": info, "test_permit": rep["test_permit"], "finished": C.now()}
    C.write_json(out / "chan_meta.json", meta_out, overwrite=args.overwrite)
    C.write_md5sums(out, ["chan_importance_records.csv", "chan_importance_summary.csv", "chan_meta.json"])
    top = sorted(summ, key=lambda r: r["순위(평균 하락 큰 순)"])[:3]
    C.log("합치기 끝 — 섞기 전 " + f"{base} (판 기록과 차이 {abs(base - REPORT_NUMBERS['test_pr_auc_band_weighted']):.3g}), 상위 "
          + ", ".join(f"{r['채널']} {r['평균 하락']:.5f}({r['성능 하락 비중']:.3f})" for r in top))
    return 0


if __name__ == "__main__":
    C.run_main(main)

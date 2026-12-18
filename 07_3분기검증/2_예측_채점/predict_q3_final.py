# -*- coding: utf-8 -*-
"""[논문 2026-12-02 사본: 설정만 s3_0_D_food2x.json — 최종 모델(식품 갱신 LSTM)] predict_q3.py — 3분기 (시료, h 1~60) 쌍 입력을 패키지 조립 순서 그대로 만들어 저장된 refit 모델로 예측한다(다시 학습 없음).

따르는 코드(패키지 01_소스코드, 고치지 않고 불러 씀) — 검증용/predict_sample.py 와 같은 순서
  1) 설정 configs/s3_0_D.json → s3.load_decision_1_3·load_selection_2·specs_3_0("D") 에서 3-0-LSTM 판 → 저장 spec.json·
     spec md5 대조(predict_sample.py 95~102줄)
  2) 입력 자료 = ip.load_context(inputs.py 164~210줄). 기상·SPI 만 이 스크립트가 같은 줄(183~192줄: wf.combined_cube·
     ip.spi_cubes)로 읽되, 해외 기상·해외 SPI 경로만 ov_weather_q3.py 결과(09-30 까지 늘린 표)로 바꿈.
     md5 는 run_meta.json 과 대조해 '같음/다름'을 기록만(predict_sample.py 106~111줄은 다르면 멈춤 → 우회).
  3) ip.DLInputs(ctx, spec, split) + 저장 전처리기 inputs_refit/dl_preprocessor.json + DLClassifier.load(model_refit)
     (predict_sample.py 113~116줄)
  4) h = 1..60 마다: 행 표(lims_data_key·src_route·sido·sgg·p2·p3·d·h) → rn.add_bounds(m, W)(runner.py 364~375줄:
     T = d − h, E = min(d, T + 10), S = E − W + 1, g, R) → asm.transform → model.predict_proba(predict_sample.py 129~138줄)
우회한 곳(패키지 코드는 그대로, 이 스크립트 안에서만)
  - 쌍 고르기: fd.iter_scoring_pairs_by_h 는 고정 4판 T 범위만(folds.py 78~84·132~140줄) → q3 는 시료마다 h 1~60 전부(확정 사항 4).
  - 이력 기준일 C(확정 사항 2): split=None 으로 조립(inputs.py prepare_rows 256~257줄의 'C ≤ refit train 끝' 막힘을 안 거침),
    설정 y_cut 을 2026-06-30 으로(메모리 사본) → 이력 모집단 = 패키지 시료 표 중 d ≤ 2026-06-30(inputs.py 524~526줄), C = T 직전
    06-30(history.c_from_T — T ≥ 2026-07-01 이면 2026-06-30, T ≤ 06-30 이면 2025-06-30). 집계는 d ≤ C 시료만(history 규칙).
  - 범주 번호표 밖 값(확정 사항 3): DLPreprocessor._cat_codes(inputs.py 794~804줄)는 번호표 밖이면 멈춤 → 이 객체에만 같은 함수를
    다시 붙여 '번호표 밖 → 0(OOV, 임베딩 0 벡터)'으로. 번호표 안·학습에 없던 범주 → 0 은 원래 그대로. 칼럼마다 쌍 수 기록.
  - 해외 단위가 기상·SPI 표에 없으면 windows.unit_index 가 멈춤 → 기본 멈춤(--missing-units stop), nan 이면 그 단위를 빈 행(NaN)
    으로 붙여 '표 밖 = NaN' 규칙으로(결정 필요 — 쓰면 보고에 적힘).
  - 덜 찬 달 규칙 안 씀(확정 사항 4).
3분기 전용 부분의 직접 대조(q3 모드 — check 모드 쌍(T ≤ 2026-05-01, C = 2025-06-30, E ≤ 06-30)은 이 부분을 안 거치므로)
  - 이력 칸: --hist-check-h 의 h 마다 그 h 의 3분기 쌍 전부에서, C 마다 따로 만든 모집단(패키지 시료 표 중 d ≤ C, 조립 때
    캐시 안 씀)으로 hi.history_features 를 다시 계산 → 저장 전처리기 표준화(ip._standardize·평균·표준편차) → x_static
    이력 칸·결측 표시 칸과 대조(최대 |차이| ≤ 1e-6·결측 표시 불일치 0 이어야 저장, 아니면 멈춤). C = 2025-06-30·2026-06-30 둘 다 섞임.
  - window 결측 비율: ip.range_nan_counts(패키지 결측 점검 도구)로 3분기 쌍의 [S, E] 기상·SPI(관측 [S, T−1]·예보 [T, E]) 빈 칸
    비율을 경로·변수별로 세고, 같은 방식의 refit 채점 쌍(학습 때 test 기간) 비율과 나란히 적음. 06-30 뒤 날만 따로도 셈
    (해외 = 늘린 표 부분). 차이가 --nan-warn-excess(기본 0.02) 보다 크면 크게 경고(멈추지는 않음 — 사용자 판단).
  - 표 점검(멈춤): ov_weather_q3_report.json 의 06-30 까지 대조 통과·해외 출력 md5 일치·국내 표 끝 ≥ 가장 늦은 E·
    06-30 뒤 해외 행 > 0. 국내 표 3분기 window 빈 칸 수는 보고에 옮겨 적음.
  - 입력 md5: 실제로 쓴 파일 경로로 표를 만듦(해외 기상·해외 SPI = 바꿔 쓴 파일, 나머지 = 패키지 파일 → run_meta 와 대조),
    y_cut 2025-06-30 → 2026-06-30 을 따로 적음.
  - 이력 모집단 보고: C = 2025-06-30·2026-06-30 1년 창의 달·경로별 검체·검출 수와 1년·5년 창 합계를 나란히 적음
    (C = 2026-06-30 모집단 = 첫 적재분뿐 → 덜 찬 달·나중 적재분이 빠짐, 동작은 확정 규칙 그대로).
누수 막기: 입력 = T 시점 정보(기상 window E = min(d, T + 10) 완전 예보 가정은 패키지 규칙 그대로), 3분기 시료 표의 y 는 읽지 않음
  (채점은 score_q3.py 가 따로). 이력 모집단 = 패키지 시료 표(첫 적재분) 중 d ≤ C — 3분기 시료(d ≥ 07-01 > C)는 안 들어감.
모드
  --mode q3    : <out>/pred_q3.parquet(lims_data_key·h·d·T·E·S·g·R·C·src_route·sgg·p3·oov_<범주>·pred) + 입력예시.npz·
                 입력예시_행.csv(--array-h 의 h 마다 1쌍) + predict_q3_report.json
  --mode check : 공통 경로 회귀 확인 — 같은 조립 객체(설정·전처리기·모델·조립 순서)로 평가 기간(refit) 쌍 h 마다 --per-h 개
                 (기본 50 × 60 = 3,000쌍, 씨앗 0 — predict_sample.py 124~133줄과 같은 고르기)를 예측해 05/예측값/pred_refit.parquet
                 저장값과 비교(통과 기준 = predict_sample.py 20줄: 상대 ≤ 1e-3·절대 ≤ 1e-4·순위 상관 ≥ 0.99999) + 06 샘플출력
                 refit_예측대조.csv 와도 비교. 이 쌍은 C = 2025-06-30·E ≤ 06-30·번호표 안이라 3분기 전용 부분(C = 2026-06-30 이력,
                 06-30 뒤 해외 기상·SPI, 번호표 밖 → 0, --missing-units)은 거치지 않음 — 그것은 q3 모드의 직접 대조가 맡음
확정 사항: (2) C = T 직전 06-30 · (3) OOV = 0 · (4) 덜 찬 달 없음, 예측 대상 = 원 19,270행 중 시료 규칙(RR2 시군구 못 정함·
  RR4 나라 못 정함·RR8 등)을 거쳐 samples_q3.parquet 에 남은 검체 × h 1~60 전부(빠진 행은 예측·채점에 없음 — 사유별 수는
  samples_q3 의 excluded_rows_q3.parquet·q3_report.json excluded_by_rule/detail) · (5) GPU 서버
  (--device cuda --gpu-mem-frac ≤ 0.4, 스레드 8 = lst.resources.set_thread_env).
실행: <venv>/bin/python -X utf8 q3/predict_q3.py --pkg <패키지 뿌리> --mode q3 --samples <samples_q3.parquet>
        --ov-weather <해외_나라_일별_기상_1차_q3.parquet> --spi-ov <SPI_해외_q3.parquet> --device cuda --gpu-mem-frac 0.4 --out <폴더>
로컬 실행(run_local.py 가 부름 — 2026-12-01 로컬용으로 맞춤, 서버 원본은 q3_server_backup/)
  - --device cpu, --min-ram-gb(lst.resources 가용 RAM 바닥값 15GiB → 이 값, 디스크 10GiB 그대로 — 계산 불변).
  - --chunk N: h 마다 쌍을 N 개씩 나눠 조립·예측(16GB PC 메모리). N 은 models_dl.PRED_BATCH(8192)의 배수여야 함 →
    모델 묶음(predict_proba 가 8192 쌍씩 나눔)의 구성이 나누지 않을 때와 같음. 조립은 키 고유값 계산(inputs.py 구현 세부 (g))
    이라 행마다 독립. --chunk-selftest-h 의 h 마다 나누지 않은 조립·예측을 따로 해 입력 배열·예측이 바이트까지 같은지
    대조 — 다르면 저장 안 하고 멈춤. 0 이면 나누지 않음(서버와 같음).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import time
import types
from collections import Counter
from pathlib import Path

COMPONENTS = ("weather", "spi", "food", "livestock", "soil", "eco", "gw", "missing")   # predict_sample.py 55줄
VARIANT = "3-0-LSTM"
SPEC_MD5 = "0fbc4d9f40b5a0e7626e1610669d6e1d"                                       # predict_sample.py 57줄
TOL_REL, TOL_ABS, MIN_RANK_CORR = 1e-3, 1e-4, 0.99999                               # predict_sample.py 58줄
META_COLS = ["lims_data_key", "src_route", "sido", "sgg", "p2", "p3", "d"]


def say(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def md5_file(p) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pkg", required=True, help="패키지 뿌리(리스테리아_기술검증_제출패키지)")
    ap.add_argument("--mode", required=True, choices=("q3", "check"))
    ap.add_argument("--samples", help="q3: samples_q3.parquet(samples_q3.py 결과)")
    ap.add_argument("--ov-weather", required=True, help="ov_weather_q3.py 의 해외_나라_일별_기상_1차_q3.parquet")
    ap.add_argument("--spi-ov", required=True, help="ov_weather_q3.py 의 SPI_해외_q3.parquet")
    ap.add_argument("--y-cut", default="2026-06-30", help="이력 모집단 끝(확정 사항 2: 2026-06-30)")
    ap.add_argument("--per-h", type=int, default=50, help="check: h 마다 고를 평가 쌍 수(씨앗 0)")
    ap.add_argument("--array-h", default="1,5,10,11,12,20,30,40,50,60")
    ap.add_argument("--missing-units", default="stop", choices=("stop", "nan"))
    ap.add_argument("--ov-report", help="ov_weather_q3_report.json(기본 = --ov-weather 와 같은 폴더)")
    ap.add_argument("--hist-check-h", default="1,10,11,30,60", help="q3: 이력 칸 직접 대조를 할 h(그 h 의 쌍 전부)")
    ap.add_argument("--nan-warn-excess", type=float, default=0.02,
                    help="q3: window 결측 비율이 refit 채점 쌍보다 이만큼(비율 차) 넘게 크면 경고")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--min-ram-gb", type=float, help="가용 RAM 바닥값(GiB) — 주면 패키지 15 대신 이 값(로컬 16GB PC)")
    ap.add_argument("--chunk", type=int, default=0, help="h 마다 쌍을 이 수씩 나눠 조립·예측(PRED_BATCH 배수, 0 = 안 나눔)")
    ap.add_argument("--chunk-selftest-h", default="1,60",
                    help="q3 · --chunk > 0: 나누지 않은 조립·예측과 바이트 대조할 h(빈 문자열 = 안 함)")
    ap.add_argument("--gpu-mem-frac", type=float, default=0.4)
    ap.add_argument("--out", required=True)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse(argv)
    pkg = Path(a.pkg).resolve()
    code = pkg / "01_소스코드"
    sys.path.insert(0, str(code))
    from lst.resources import check_resources, set_thread_env   # numpy·torch 전에(스레드 8)

    set_thread_env()
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq

    from lst import evaluate as ev
    from lst import folds as fd
    from lst import history as hi
    from lst import inputs as ip
    from lst import models_dl as md
    from lst import runner as rn
    from lst import stage3 as s3
    from lst import wiring as wr
    from lst.paths import resolve

    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"결과 폴더가 비어 있지 않음(덮어쓰기 금지): {out}")
    out.mkdir(parents=True, exist_ok=True)
    rep = {"mode": a.mode, "device": a.device, "y_cut": a.y_cut, "missing_units": a.missing_units, "chunk": a.chunk}
    rs_mod = sys.modules[check_resources.__module__]
    floor = {"package_min_available_ram_gb": rs_mod.MIN_AVAILABLE_RAM_GB, "used_min_available_ram_gb": None,
             "min_free_disk_gb": rs_mod.MIN_FREE_DISK_GB}
    if a.min_ram_gb is not None:              # 로컬(16GB PC): 바닥값만 낮춤 — 계산 불변(검증용/run_low_ram.py 와 같은 방식)
        rs_mod.MIN_AVAILABLE_RAM_GB = a.min_ram_gb
        floor["used_min_available_ram_gb"] = a.min_ram_gb
    rep["resources"] = {**check_resources(out), **floor}   # 패키지 스크립트와 같은 바닥값(가용 RAM·디스크) — 모자라면 멈춤

    def write_rep() -> None:
        name = "predict_q3_report.json" if a.mode == "q3" else "predict_check_report.json"
        (out / name).write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    ovrep_path = Path(a.ov_report) if a.ov_report else Path(a.ov_weather).parent / "ov_weather_q3_report.json"
    if not ovrep_path.exists():
        raise SystemExit(f"ov_weather_q3.py 보고서 없음: {ovrep_path.name}(--ov-report 로 지정)")
    ovrep = json.loads(ovrep_path.read_text(encoding="utf-8"))
    repl_md5 = {"overseas_weather": md5_file(a.ov_weather), "spi_overseas": md5_file(a.spi_ov)}

    if a.device.startswith("cuda"):
        import torch
        if not (0.0 < a.gpu_mem_frac <= 0.4):
            raise SystemExit(f"--gpu-mem-frac 는 0 초과 0.4 이하: {a.gpu_mem_frac}")
        dev = torch.device(a.device)
        torch.cuda.set_per_process_memory_fraction(a.gpu_mem_frac, dev.index if dev.index is not None else 0)
        rep["gpu_mem_frac"] = a.gpu_mem_frac
        say(f"GPU 메모리 상한 {a.gpu_mem_frac:.0%}")

    d03 = pkg / "03_학습검증평가데이터_분할정보"
    data_root, inputs_root = d03 / "data_root", d03 / "inputs_root"
    mdir = pkg / "02_학습모델파일" / VARIANT
    cfg = json.loads((code / "configs" / "s3_0_D_food2x.json").read_text(encoding="utf-8"))

    # 1) 판 설정(predict_sample.py 95~102줄)
    dec = s3.load_decision_1_3(inputs_root, cfg["decision_1_3"])
    sel = s3.load_selection_2(inputs_root, cfg["selection_2"], dec)
    spec = next(s for s in s3.specs_3_0("D", dec, sel) if s.name == VARIANT)
    saved = json.loads((mdir / "spec.json").read_text(encoding="utf-8"))
    assert spec.to_dict() == saved, "판 설정이 저장된 spec.json 과 다름"
    assert spec.md5() == SPEC_MD5, f"spec md5 {spec.md5()} ≠ {SPEC_MD5}"
    say(f"판 설정 일치: spec md5 {spec.md5()} · W {spec.W}")

    # 2) 입력 자료(load_context — 기상·SPI 는 같은 줄로 해외 경로만 바꿔)
    t0 = time.time()
    ccfg = copy.deepcopy(cfg["context"])
    ccfg["y_cut"] = a.y_cut
    ctx = ip.load_context(ccfg, data_root, inputs_root,
                          components=[c for c in COMPONENTS if c not in ("weather", "spi")])
    R = ccfg["results"]
    dom = ip._read(resolve(inputs_root, R["domestic_weather"]), ["sgg_code", "date"] + list(ip.wf.CUBE_VARS))
    ov = ip._read(a.ov_weather, ["alpha_3", "sgg", "date"] + list(ip.rg.WEATHER19) + list(ip.wf.OVERSEAS_RENAME))
    ctx.wx = ip.wf.combined_cube(dom, ov)
    del dom, ov
    ctx.spi_obs, ctx.spi_fc = ip.spi_cubes(ip._read(resolve(inputs_root, R["spi_domestic_obs"])),
                                           ip._read(resolve(inputs_root, R["spi_domestic_fc"])),
                                           ip._read(a.spi_ov))
    # 입력 md5 = 이 실행이 실제로 읽은 파일 기준(해외 기상·해외 SPI 는 바꿔 쓴 파일 → run_meta 와 다른 것이 정상)
    run_meta = json.loads((mdir / "run_meta.json").read_text(encoding="utf-8"))
    used, pkg_diff = {}, []
    for grp, root, pre in (("results", inputs_root, "inputs:"), ("data", data_root, "root:")):
        for k, rel in ccfg[grp].items():
            rm = run_meta["inputs_md5"].get(pre + rel)
            if k in repl_md5:
                f = Path(a.ov_weather if k == "overseas_weather" else a.spi_ov)
                used[k] = {"file": f.name, "md5": repl_md5[k], "package_file": rel, "run_meta_md5": rm,
                           "status": "바꿔 씀(ov_weather_q3.py 로 09-30 까지 늘린 표 — 06-30 까지 패키지 표와 칸마다 같음은 "
                                     "ov_weather_q3_report.json)"}
            else:
                v = md5_file(resolve(root, rel))
                used[k] = {"file": rel, "md5": v, "run_meta_md5": rm,
                           "status": "패키지 파일 그대로 — run_meta 와 " + ("같음" if v == rm else "다름")}
                if v != rm:
                    pkg_diff.append(k)
    rep["inputs_used_md5"] = used
    rep["y_cut_changed"] = {"package_config": cfg["context"]["y_cut"], "this_run": a.y_cut,
                            "why": "이력 모집단 끝(확정 사항 2: C = T 직전 06-30 → 3분기 T 는 2026-06-30)"}
    for k, f in (("overseas_weather", a.ov_weather), ("spi_overseas", a.spi_ov)):
        if ovrep["outputs_md5"].get(Path(f).name) != repl_md5[k]:
            raise SystemExit(f"{Path(f).name} md5 가 ov_weather_q3_report.json 기록과 다름 — 다른 실행의 파일")
    say(f"입력 자료 읽음({time.time() - t0:.0f}초) · 기상 표 {np.datetime64(ctx.wx.start, 'D')} ~ "
        f"{np.datetime64(ctx.wx.end, 'D')} · 바꿔 쓴 표: overseas_weather·spi_overseas · y_cut "
        f"{cfg['context']['y_cut']} → {a.y_cut} · 패키지 파일 중 run_meta 와 다른 것 {pkg_diff}")

    # 3) 조립 객체·전처리기·모델(split=None — C 막힘 우회, 확정 사항 2)
    vs = wr.version_spec(spec)
    asm = ip.DLInputs(ctx, vs, None)
    prep = ip.DLPreprocessor.load(mdir / "inputs_refit" / "dl_preprocessor.json")
    oov = {c: Counter() for c in ip.rg.CAT4_DL}
    oov_vals = {c: Counter() for c in ip.rg.CAT4_DL}
    counting = [True]                          # 나눔 자기 대조 때는 OOV 를 다시 세지 않음

    def _cat_codes(self, raw):   # inputs.py 794~804줄과 같고, 번호표 밖 값만 멈추지 않고 0(확정 사항 3)
        res = np.zeros((raw.n, len(ip.rg.CAT4_DL)), dtype=np.int64)
        for j, c in enumerate(ip.rg.CAT4_DL):
            idx = self._vidx[c]
            v = raw.cat[c]
            codes = np.fromiter((idx.get(s, -1) for s in v), dtype=np.int64, count=v.shape[0])
            seen = np.fromiter((s in self.seen[c] for s in v), dtype=bool, count=v.shape[0])
            unk = codes < 0
            if counting[0]:
                oov[c]["not_in_vocab"] += int(unk.sum())
                oov[c]["in_vocab_not_seen"] += int((~unk & ~seen).sum())
                for s_ in v[unk]:
                    oov_vals[c][s_] += 1
            res[:, j] = np.where(seen & ~unk, codes, 0)
        return res

    prep._cat_codes = types.MethodType(_cat_codes, prep)
    asm.prep = prep
    model = md.DLClassifier.load(mdir / "model_refit", device=a.device)
    if a.chunk < 0 or (a.chunk > 0 and a.chunk % md.PRED_BATCH):
        raise SystemExit(f"--chunk 는 0 또는 PRED_BATCH({md.PRED_BATCH}) 배수: {a.chunk}")
    rep["chunk_rule"] = {"chunk": a.chunk, "pred_batch": md.PRED_BATCH}
    say(f"모델 불러옴: model_refit(arch {model.arch}) · 장치 {a.device}")

    def ensure_units(units: set) -> None:
        miss = {"wx": sorted(units - set(ctx.wx.units)), "spi_obs": sorted(units - set(ctx.spi_obs.units)),
                "spi_fc": sorted(units - set(ctx.spi_fc.units))}
        rep["units_missing_in_tables"] = miss
        if any(miss.values()):
            if a.missing_units == "stop":
                write_rep()
                raise SystemExit(f"기상·SPI 표에 없는 단위: {miss} — 결정 필요(--missing-units nan = 빈 행)")
            for attr, key in (("wx", "wx"), ("spi_obs", "spi_obs"), ("spi_fc", "spi_fc")):
                c = getattr(ctx, attr)
                if miss[key]:
                    add = np.full((len(miss[key]), c.n_days, len(c.variables)), np.nan)
                    setattr(ctx, attr, ip.wn.DailyCube(c.start, tuple(c.units) + tuple(miss[key]), c.variables,
                                                       np.concatenate([c.values, add], axis=0)))
            ctx.drop_anomaly_cache()

    # ---- 표 점검(ov_weather_q3_report.json): 못 쓰는 표면 멈춤, 국내 표 3분기 window 빈 칸 수는 옮겨 적음
    def table_gate(max_E: int, q3: bool) -> None:
        g = {"report": ovrep_path.name, "max_E": str(fd.as_date(np.array([max_E], dtype=np.int64))[0])}
        stops = []
        for k in ("overseas_weather_le_package_end", "spi_overseas_le_package_end"):
            if not ovrep[k]["ok"]:
                stops.append(f"{k}: 06-30 까지 패키지 표와 다른 칸")
        dom = ovrep["domestic_tables_window"]
        g["domestic_tables"], nan_any = {}, False
        for name in ("domestic_weather", "spi_domestic_obs", "spi_domestic_fc"):
            t = dom[name]
            nz = {c: v for c, v in t["window_nan_cells"].items() if v}
            nan_any |= bool(nz)
            g["domestic_tables"][name] = {"date_max": t["date_max"], "window": dom["window"], "window_rows": t["window_rows"],
                                          "window_nan_cells_total": int(sum(t["window_nan_cells"].values())),
                                          "window_nan_cells_nonzero": nz}
            if fd.day(str(t["date_max"])[:10]) < max_E:
                stops.append(f"{name} 표 끝 {t['date_max']} < 가장 늦은 E {g['max_E']}")
        for nm, cube in (("wx", ctx.wx), ("spi_obs", ctx.spi_obs), ("spi_fc", ctx.spi_fc)):
            if cube.end < max_E:
                stops.append(f"{nm} 표 끝 {np.datetime64(cube.end, 'D')} < 가장 늦은 E {g['max_E']}")
        if q3:
            g["overseas_after_package_end"] = {"weather": ovrep["overseas_weather_after_package_end"],
                                               "spi": ovrep["spi_overseas_after_package_end"]}
            if ovrep["overseas_weather_after_package_end"]["rows"] == 0:
                stops.append("해외 기상 06-30 뒤 행 0")
        g["stops"] = stops
        rep["table_gate"] = g
        if stops:
            write_rep()
            raise SystemExit("표 점검 멈춤: " + "; ".join(stops))
        if q3 and nan_any:
            say("!! 주의: 국내 표의 3분기 window 기간(ov_weather_q3_report)에 빈 칸 있음 — window_nan_rates(학습 때 test 쌍 대비)"
                " 확인")

    # ---- window 결측 비율(ip.range_nan_counts — 패키지 결측 점검 도구). 쌍을 (경로, 단위, S, T, E) 로 묶어 셈
    def pair_frame(d: np.ndarray, sgg: np.ndarray, route: np.ndarray, take_by_h) -> pd.DataFrame:
        parts = []
        for h, idx in take_by_h:
            if len(idx) == 0:
                continue
            b = ip.wn.window_bounds(d[idx], h, spec.W)
            f = pd.DataFrame({"route": route[idx], "sgg": sgg[idx], "S": b.S, "T": b.T, "E": b.E})
            parts.append(f.groupby(["route", "sgg", "S", "T", "E"], sort=False).size().rename("n").reset_index())
        f = pd.concat(parts, ignore_index=True)
        return f.groupby(["route", "sgg", "S", "T", "E"], sort=False)["n"].sum().reset_index()

    def _nan_sum(cube, sgg, lo, hi_, n):
        ok = lo <= hi_
        if not ok.any():
            return np.zeros(len(cube.variables)), 0.0
        c = ip.range_nan_counts(cube, sgg[ok], lo[ok], hi_[ok]).astype(np.float64)
        return (c * n[ok, None]).sum(axis=0), float(((hi_ - lo + 1)[ok] * n[ok]).sum())

    def nan_rates(f: pd.DataFrame, floor: int | None = None) -> dict:
        """경로별 {wx: 변수 → 빈 칸 비율, spi: …, cells_per_var, pairs}. floor 가 있으면 그 날 이후 칸만."""
        res = {}
        for route, g in f.groupby("route"):
            sgg = g["sgg"].to_numpy(dtype=object).astype(str)
            S, T, E = (g[c].to_numpy(np.int64) for c in ("S", "T", "E"))
            n = g["n"].to_numpy(np.float64)
            lo = S if floor is None else np.maximum(S, floor)
            nw, dw = _nan_sum(ctx.wx, sgg, lo, E, n)
            no, do_ = _nan_sum(ctx.spi_obs, sgg, lo, T - 1, n)                       # SPI 관측 칸 = S ~ T−1
            nf, df_ = _nan_sum(ctx.spi_fc, sgg, T if floor is None else np.maximum(T, floor), E, n)   # 예보 칸 = T ~ E
            res[route] = {"pairs": int(n.sum()), "wx_cells_per_var": dw, "spi_cells_per_var": do_ + df_,
                          "wx": {v: (nw[i] / dw if dw else None) for i, v in enumerate(ctx.wx.variables)},
                          "spi": {v: ((no[i] + nf[i]) / (do_ + df_) if do_ + df_ else None)
                                  for i, v in enumerate(ctx.spi_obs.variables)}}
        return res

    def nan_warnings(q3r: dict, ref: dict) -> list:
        w = []
        for route, r in q3r.items():
            for kind in ("wx", "spi"):
                for v, x in r[kind].items():
                    y = ref.get(route, {}).get(kind, {}).get(v)
                    if x is not None and y is not None and x - y > a.nan_warn_excess:
                        w.append({"route": route, "table": kind, "var": v, "q3": round(x, 4), "refit_test": round(y, 4)})
        return w

    # ---- 이력 칸 직접 대조(3분기 전용 부분: C = 2026-06-30 이력 — check 쌍은 안 거침)
    st_names = [c.name for c in prep.st_cols]
    hist_cols = [c for c in st_names if c.startswith(("hist_", "woe_"))]
    num_pos = np.cumsum(prep.st_num) - 1
    sidx = {c: prep.static_names.index(c) for c in hist_cols}
    ind_idx = {c: prep.static_names.index(ip.rg.indicator_name(c)) for c in hist_cols
               if ip.rg.indicator_name(c) in prep.static_names}
    hist_h = {int(x) for x in a.hist_check_h.split(",") if x.strip()}
    hist_keep = []
    POP_COLS = ["lims_data_key", "y", "d", "p2", "p3", "sgg", "sido", "src_route"]
    sd_all = fd.day_ints(ctx.samples["d"])

    def verify_history() -> dict:
        pops, res = {}, {"columns": hist_cols, "tolerance_abs": 1e-6, "by_C": {}}
        worst, ind_bad, n_cells, same = 0.0, 0, 0, 0
        for h, m, xs in hist_keep:
            d = fd.day_ints(m["d"])
            C = hi.c_from_T(fd.to_days(m["T"]))
            route = m["src_route"].to_numpy(dtype=object)
            for c in np.unique(C):
                sel = C == c
                if c not in pops:   # 조립 때 쓴 캐시(ctx.population(y_cut))와 따로, d ≤ C 시료만으로 새로 만듦
                    pops[c] = hi.Population.from_samples(ctx.samples.loc[sd_all <= c, POP_COLS])
                hr = pd.DataFrame({"d": d[sel], "C": C[sel],
                                   **{k: m[k].to_numpy(dtype=object)[sel] for k in ("p2", "p3", "sgg", "sido")}})
                hf = hi.history_features(pops[c], hr, ks=[vs.k])   # 조립과 같은 k(VersionSpec)
                ov_ = route[sel] == ip.OVERSEAS
                cs = str(fd.as_date(np.array([c], dtype=np.int64))[0])
                bc = res["by_C"].setdefault(cs, {"pairs": 0, "population_rows": int(pops[c].d.shape[0]),
                                                 "raw_mean": {}})
                bc["pairs"] += int(sel.sum())
                for col in hist_cols:
                    j = st_names.index(col)
                    mi = int(num_pos[j])
                    raw = hf[col].to_numpy(dtype=np.float64).astype(np.float32)   # 조립과 같이 float32 칸에 담긴 값
                    z = ip._standardize(raw[:, None], prep.st_mean[mi:mi + 1], prep.st_std[mi:mi + 1],
                                        prep.st_zero[mi:mi + 1])[:, 0]
                    got = xs[sel, sidx[col]]
                    diff = np.abs(z.astype(np.float64) - got.astype(np.float64))
                    worst = max(worst, float(diff.max()) if diff.size else 0.0)
                    same += int((z == got).sum())
                    n_cells += int(z.size)
                    if col in ind_idx:
                        exp = np.isnan(raw) & ~(bool(prep.st_struct[j]) & ov_)
                        ind_bad += int((exp.astype(np.float32) != xs[sel, ind_idx[col]]).sum())
                    if col.startswith("hist_logn1y") or col.startswith("hist_rate1y"):
                        bc["raw_mean"].setdefault(col, []).append(float(np.nanmean(raw)) if np.isfinite(raw).any() else None)
        for bc in res["by_C"].values():
            bc["raw_mean"] = {k: (float(np.mean([x for x in v if x is not None])) if any(x is not None for x in v) else None)
                              for k, v in bc["raw_mean"].items()}
        res.update({"h_checked": sorted({h for h, _, _ in hist_keep}), "cells": n_cells, "byte_same_cells": same,
                    "max_abs_diff": worst, "indicator_mismatch": ind_bad,
                    "pass": bool(n_cells > 0 and worst <= 1e-6 and ind_bad == 0)})
        return res

    # ---- 이력 모집단 보고(확정 규칙 그대로 — 동작 안 바꿈)
    def population_report() -> dict:
        s = ctx.samples
        mon = fd.as_date(sd_all).astype("datetime64[M]").astype(str)
        route = s["src_route"].to_numpy(dtype=object)
        out_ = {}
        for cs in ("2025-06-30", "2026-06-30"):
            c = fd.day(cs)
            r = {}
            for L in ("1y", "5y"):
                lo = int(hi.window_lo(np.array([c]), L)[0])
                m = (sd_all >= lo) & (sd_all <= c)
                y = s["y"].to_numpy()[m].astype(np.int64)
                r[f"window_{L}"] = {"from": str(fd.as_date(np.array([lo]))[0]), "to": cs, "n": int(m.sum()),
                                    "pos": int(y.sum()),
                                    "by_route": {k: int((route[m] == k).sum()) for k in ("domestic", "overseas")}}
                if L == "1y":
                    t = pd.DataFrame({"month": mon[m], "route": route[m], "y": y})
                    by = t.groupby(["month", "route"])["y"].agg(n="size", pos="sum").reset_index()
                    r["window_1y_by_month"] = {f"{x.month} {x.route}": {"n": int(x.n), "pos": int(x.pos)}
                                               for x in by.itertuples()}
            out_[f"C={cs}"] = r
        inc = json.loads((inputs_root / "s0" / "0-1" / "apply" / "12_incomplete_months.json").read_text(encoding="utf-8"))
        out_["package_incomplete_months"] = inc.get("incomplete")
        out_["note"] = ("C = 2026-06-30 이력 모집단 = 패키지 시료 표(첫 적재분) 중 d ≤ 2026-06-30. 첫 적재 뒤 DB 에 들어온 "
                        "06-30 이전 검체(3분기 적재분 중 규칙재현 표에 안 든 행 등)와 덜 찬 달의 빠진 검체는 들어가지 않아, "
                        "1년 창 칸(hist_logn1y_* 등)이 학습 때(C = 2025-06-30 이전) 분포보다 작게 나올 수 있음. "
                        "확정 사항 (2)·(4) 그대로라 동작은 바꾸지 않음")
        return out_

    want_h = {int(x) for x in a.array_h.split(",") if x.strip()}
    arrays, arr_rows = {"x_seq": [], "x_static": [], "x_cat": []}, []

    def run_pairs(meta_all: pd.DataFrame, take_by_h):
        parts = []
        t1 = time.time()
        with asm.pair_cache():
            for h, take_h in take_by_h:
                if len(take_h) == 0:
                    continue
                step = len(take_h) if a.chunk <= 0 else a.chunk
                for ci, c0 in enumerate(range(0, len(take_h), step)):
                    parts.append(_one_chunk(meta_all, h, take_h[c0:c0 + step], ci == 0))
                if h % 10 == 0:
                    say(f"  h {h} 까지 {sum(len(x) for x in parts):,}쌍 ({time.time() - t1:.0f}초)")
        return pd.concat(parts, ignore_index=True)

    def _one_chunk(meta_all: pd.DataFrame, h: int, take, first: bool) -> pd.DataFrame:
        """h 의 쌍 take 를 조립·예측(나눔 한 조각). 내용은 서버판 run_pairs 의 h 안쪽과 같음."""
        m = meta_all.iloc[take][META_COLS].copy()
        m["h"] = np.int16(h)
        m = rn.add_bounds(m, spec.W)
        X = asm.transform(m)
        p = np.asarray(model.predict_proba(X), dtype=np.float64)
        C = hi.c_from_T(fd.to_days(m["T"]))
        part = pd.DataFrame({"lims_data_key": m["lims_data_key"].to_numpy(), "h": np.int16(h),
                             "d": m["d"].to_numpy(), "T": m["T"].to_numpy(), "E": m["E"].to_numpy(),
                             "S": m["S"].to_numpy(), "g": m["g"].to_numpy(), "R": m["R"].to_numpy(),
                             "C": fd.as_date(C), "src_route": m["src_route"].to_numpy(),
                             "sgg": m["sgg"].to_numpy(), "p3": m["p3"].to_numpy(), "pred": p})
        if "x_cat" in X:   # 0 = OOV(번호표 밖 + 번호표 안·학습에 없던 범주)
            for j, c in enumerate(ip.rg.CAT4_DL):
                part[f"oov_{c}"] = X["x_cat"][:, j] == 0
        if h in hist_h:   # 이력 칸 직접 대조용(그 h 쌍 전부의 x_static — 나누면 조각마다)
            hist_keep.append((h, m[["d", "T", "p2", "p3", "sgg", "sido", "src_route"]].reset_index(drop=True),
                              X["x_static"].copy()))
        if h in want_h and first:   # 그 h 의 첫 쌍(나누지 않을 때와 같은 쌍)
            for k in arrays:
                arrays[k].append(X[k][:1])
            arr_rows.append({c: str(part[c].iloc[0]) for c in ("lims_data_key", "d", "T", "E", "S", "C",
                                                                "src_route", "sgg", "p3")}
                            | {"h": h, "g": int(part["g"].iloc[0]), "pred": float(p[0])})
        del X
        return part

    def chunk_selftest(meta_all: pd.DataFrame, idx: np.ndarray, res: pd.DataFrame) -> dict:
        """--chunk-selftest-h 의 h 마다: 나누지 않은 조립·예측(새 pair_cache) vs (1) 본 실행(나눔) 예측 (2) 같은 h 를 다시
        나눠 조립한 입력 배열 — 바이트 대조(NaN = NaN). OOV 는 다시 세지 않음."""
        hs = [int(x) for x in a.chunk_selftest_h.split(",") if x.strip()]
        out_ = {"h": hs, "chunk": a.chunk, "by_h": {}}
        counting[0] = False
        try:
            for h in hs:
                m = meta_all.iloc[idx][META_COLS].copy()
                m["h"] = np.int16(h)
                m = rn.add_bounds(m, spec.W)
                with asm.pair_cache():
                    Xw = asm.transform(m)
                pw = np.asarray(model.predict_proba(Xw), dtype=np.float64)
                r_h = res[res["h"] == h]
                keys_same = bool(np.array_equal(r_h["lims_data_key"].to_numpy(), m["lims_data_key"].to_numpy()))
                pred_same = bool(keys_same and np.array_equal(r_h["pred"].to_numpy(), pw))
                arr_same = {k: True for k in Xw}
                with asm.pair_cache():
                    for c0 in range(0, len(idx), a.chunk):
                        Xc = asm.transform(m.iloc[c0:c0 + a.chunk])
                        for k in Xw:
                            arr_same[k] &= bool(np.array_equal(Xc[k], Xw[k][c0:c0 + a.chunk], equal_nan=True))
                        del Xc
                out_["by_h"][h] = {"pairs": int(len(idx)), "keys_same_order": keys_same, "pred_byte_same": pred_same,
                                   "max_abs_diff": float(np.abs(r_h["pred"].to_numpy() - pw).max()) if keys_same else None,
                                   "arrays_byte_same": arr_same}
                del Xw
        finally:
            counting[0] = True
        out_["pass"] = all(v["pred_byte_same"] and all(v["arrays_byte_same"].values()) for v in out_["by_h"].values())
        return out_

    def save_examples(tag: str) -> None:
        np.savez_compressed(out / f"{tag}_입력예시.npz", **{k: np.concatenate(v) for k, v in arrays.items() if v},
                            x_seq_channels=np.array(prep.seq_channel_names), x_static_columns=np.array(prep.static_names),
                            x_cat_columns=np.array(list(ip.rg.CAT4_DL)))
        pd.DataFrame(arr_rows).to_csv(out / f"{tag}_입력예시_행.csv", index=False, encoding="utf-8-sig")

    if a.mode == "q3":
        if not a.samples:
            raise SystemExit("--mode q3 는 --samples 필요")
        q = pq.read_table(a.samples, columns=META_COLS).to_pandas()   # y 는 읽지 않음(채점은 score_q3.py)
        if q["lims_data_key"].duplicated().any():
            raise SystemExit("3분기 시료 표 키 중복")
        pkg_keys = set(ctx.samples["lims_data_key"])
        rep["q3_keys_in_package_samples"] = int(q["lims_data_key"].isin(pkg_keys).sum())
        if rep["q3_keys_in_package_samples"]:
            raise SystemExit("3분기 키가 패키지 시료 표(이력 모집단)에 있음 — 멈춤")
        rep["samples_md5"], rep["samples_rows"] = md5_file(a.samples), int(len(q))
        ensure_units(set(q["sgg"].astype(str)))
        qd = fd.day_ints(q["d"])
        table_gate(int(qd.max()), q3=True)   # E ≤ d → 가장 늦은 E = 가장 늦은 d
        all_idx = np.arange(len(q))
        # window 결측 비율: 3분기 쌍 vs refit 채점 쌍(학습 때 test 기간, 같은 표·같은 규칙)
        t2 = time.time()
        fq = pair_frame(qd, q["sgg"].astype(str).to_numpy(dtype=object), q["src_route"].to_numpy(dtype=object),
                        [(h, all_idx) for h in range(1, 61)])
        fr = pair_frame(sd_all, ctx.samples["sgg"].astype(str).to_numpy(dtype=object),
                        ctx.samples["src_route"].to_numpy(dtype=object),
                        list(fd.iter_scoring_pairs_by_h(sd_all, fd.SPLITS["refit"])))
        cut_after = fd.day("2026-07-01")
        wnr = {"q3_window": nan_rates(fq), "refit_test_window": nan_rates(fr),
               "q3_after_2026-06-30_only": nan_rates(fq, floor=cut_after),
               "warn_excess": a.nan_warn_excess,
               "how": "ip.range_nan_counts 로 쌍마다 [S, E] 빈 칸(표 밖 날짜·없는 값) 수 ÷ 칸 수 — 기상 = 그 표 [S, E], "
                      "SPI = 관측 [S, T−1] + 예보 [T, E]. after_2026-06-30_only = 07-01 이후 칸만(해외 = 늘린 표 부분)"}
        wnr["warnings"] = nan_warnings(wnr["q3_window"], wnr["refit_test_window"])
        wnr["warnings_after_2026-06-30"] = nan_warnings(wnr["q3_after_2026-06-30_only"], wnr["refit_test_window"])
        rep["window_nan_rates"] = wnr
        ov_after = wnr["q3_after_2026-06-30_only"].get("overseas", {})
        say(f"window 결측 비율 셈({time.time() - t2:.0f}초) · 해외 06-30 뒤 칸 결측 비율 rain "
            f"{ov_after.get('wx', {}).get('rain')} · spi3 {ov_after.get('spi', {}).get('spi3')}")
        if wnr["warnings"] or wnr["warnings_after_2026-06-30"]:
            say("!!!!!!!! 경고: 3분기 window 결측 비율이 학습 때 test 쌍보다 "
                f"{a.nan_warn_excess:g} 넘게 큰 변수 — {wnr['warnings'] + wnr['warnings_after_2026-06-30']} "
                "(결측 표시 1·표준화 0 으로 들어감 — 보고서 window_nan_rates 확인, 판단은 사용자)")
        write_rep()
        res = run_pairs(q, [(h, all_idx) for h in range(1, 61)])
        if a.chunk > 0 and a.chunk_selftest_h.strip():
            rep["chunk_selftest"] = cst = chunk_selftest(q, all_idx, res)
            say(f"나눔 자기 대조(나누지 않은 조립·예측과 바이트 대조): { {h: (v['pred_byte_same'], v['arrays_byte_same']) for h, v in cst['by_h'].items()} } · 통과 {cst['pass']}")
            if not cst["pass"]:
                write_rep()
                raise SystemExit("나눠 조립·예측한 결과가 나누지 않을 때와 다름 — 예측 저장 안 함")
        rep["history_direct_check"] = verify_history()
        hv = rep["history_direct_check"]
        say(f"이력 칸 직접 대조: h {hv['h_checked']} · C별 쌍 { {k: v['pairs'] for k, v in hv['by_C'].items()} } · "
            f"최대 |차이| {hv['max_abs_diff']:.2e} · 결측 표시 불일치 {hv['indicator_mismatch']} · 통과 {hv['pass']}")
        rep["history_population"] = population_report()
        if not hv["pass"]:
            write_rep()
            raise SystemExit("이력 칸 직접 대조 실패 — 3분기 C = 2026-06-30 이력 조립이 history_features 와 다름(예측 저장 안 함)")
        res.to_parquet(out / "pred_q3.parquet", index=False)
        save_examples("q3")
        Cd = pd.Series(res["C"].astype(str)).value_counts().to_dict()
        rep.update({"pairs": int(len(res)), "samples": int(res["lims_data_key"].nunique()), "C_counts": Cd,
                    "T_range": [str(res["T"].min()), str(res["T"].max())],
                    "oov_pairs": {c: dict(v) for c, v in oov.items()},
                    "oov_values_pairs": {c: dict(v.most_common(50)) for c, v in oov_vals.items()},
                    "oov_samples_any": (int(res.groupby("lims_data_key")[[f"oov_{c}" for c in ip.rg.CAT4_DL]].any()
                                            .any(axis=1).sum()) if "oov_sgg" in res.columns else None),
                    "oov_pairs_flag_counts": {c: int(res[f"oov_{c}"].sum()) for c in ip.rg.CAT4_DL
                                              if f"oov_{c}" in res.columns},
                    "pred_md5": md5_file(out / "pred_q3.parquet")})
        write_rep()
        say(f"예측 {len(res):,}쌍({rep['samples']:,}검체 × h) → pred_q3.parquet · 번호표 밖 쌍 "
            f"{ {c: v.get('not_in_vocab', 0) for c, v in oov.items()} }")
        return 0

    # ---- check: 평가 쌍(predict_sample.py 119~140줄과 같은 고르기)
    samples = ev.SampleTable.read(inputs_root / cfg["samples"])
    meta = samples.meta()
    ensure_units(set(meta["sgg"].astype(str)))
    rng = np.random.default_rng(0)
    takes = []
    for h, idx in fd.iter_scoring_pairs_by_h(samples.d_days, fd.SPLITS["refit"]):
        if idx.size == 0:
            continue
        takes.append((h, np.sort(rng.choice(idx, min(a.per_h, idx.size), replace=False)) if a.per_h > 0 else idx))
    table_gate(int(max(samples.d_days[t].max() for _, t in takes)), q3=False)
    res = run_pairs(meta, takes)
    hv = verify_history()   # check 쌍은 C = 2025-06-30 뿐 — 같은 대조 함수가 학습 때 경로에서도 맞는지 확인용
    rep["history_direct_check"] = hv
    saved_pred = pq.read_table(pkg / "05_성능검증_상세자료" / "예측값" / "pred_refit.parquet").to_pandas()
    lut = saved_pred.set_index(["lims_data_key", "h"])["pred"]
    res["저장된_예측"] = lut.reindex(pd.MultiIndex.from_arrays([res["lims_data_key"].to_numpy(),
                                                              res["h"].to_numpy(np.int16)])).to_numpy()
    assert res["저장된_예측"].notna().all(), "저장 예측에 없는 쌍"
    res["절대_차이"] = (res["pred"] - res["저장된_예측"]).abs()
    res["상대_차이"] = res["절대_차이"] / res["저장된_예측"].abs()
    mx, mr = float(res["절대_차이"].max()), float(res["상대_차이"].max())
    corr = float(np.corrcoef(res["저장된_예측"].rank().to_numpy(), res["pred"].rank().to_numpy())[0, 1])
    res.to_csv(out / "check_예측대조.csv", index=False, encoding="utf-8-sig")
    save_examples("check")
    sub = pkg / "06_입출력정의_샘플" / "샘플출력" / "refit_예측대조.csv"
    cmp06 = None
    if a.per_h == 50 and sub.exists():
        s6 = pd.read_csv(sub, encoding="utf-8-sig")
        mm = res.merge(s6[["lims_data_key", "h", "다시_낸_예측"]], on=["lims_data_key", "h"], how="outer", indicator=True)
        both = mm["_merge"] == "both"
        cmp06 = {"same_pairs": bool(both.all()), "pairs": int(both.sum()),
                 "max_abs_diff_vs_06_재예측": float((mm.loc[both, "pred"] - mm.loc[both, "다시_낸_예측"]).abs().max())}
    ok = mr <= TOL_REL and mx <= TOL_ABS and corr >= MIN_RANK_CORR and hv["pass"]
    rep.update({"pairs": int(len(res)), "max_abs_diff": mx, "max_rel_diff": mr, "median_rel_diff": float(res["상대_차이"].median()),
                "rank_corr": corr, "byte_same_pairs": int((res["절대_차이"] == 0).sum()), "compare_06_sample": cmp06,
                "oov_pairs": {c: dict(v) for c, v in oov.items()}, "pass": ok,
                "criteria": f"상대 ≤ {TOL_REL:g} · 절대 ≤ {TOL_ABS:g} · 순위 상관 ≥ {MIN_RANK_CORR} · 이력 칸 직접 대조 통과",
                "scope": "공통 경로 회귀 확인 — C = 2025-06-30·E ≤ 06-30·번호표 안 쌍이라 3분기 전용 부분(C = 2026-06-30 이력, "
                         "06-30 뒤 해외 기상·SPI, 번호표 밖 → 0)은 거치지 않음(그것은 q3 모드 직접 대조가 맡음)"})
    write_rep()
    say(f"평가 쌍 {len(res):,}개 · 최대 절대 차이 {mx:.3e} · 최대 상대 차이 {mr:.3e} · 순위 상관 {corr:.7f} · 06 대조 {cmp06} · "
        f"이력 칸 직접 대조 최대 |차이| {hv['max_abs_diff']:.2e}·결측 표시 불일치 {hv['indicator_mismatch']}")
    print("결론(공통 경로 회귀 확인):", "같은 설정·전처리기·모델·조립 순서로 다시 낸 평가 쌍 예측이 저장값과 허용 범위 안에서 같음"
          " — 3분기 전용 부분은 q3 모드 직접 대조로 확인" if ok else "차이가 허용 범위보다 큼(또는 이력 칸 직접 대조 실패)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

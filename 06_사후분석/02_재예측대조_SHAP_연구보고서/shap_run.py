# -*- coding: utf-8 -*-
"""shap_run.py — 최종 모델('2차: 13구조 1위 + 식품 갱신' 의 model_refit)의 평가(test) 쌍 표본 SHAP.

방법(재학습 없음): shap.GradientExplainer(expected gradients). 설명할 행마다 배경 1행과 t~U(0,1)을 뽑아
  φ = 평균(∇f(배경 + t·(x − 배경)) ⊙ (x − 배경)),  f = 모델 로짓(출력층 값 — sigmoid 전, models_dl.py:24-25·609).
  모델 출력은 확률이 아니라 로짓이므로 그대로 씀. 기준값 + Σφ 는 표집 추정이라 f(x) 와 '≈'(차이 = additivity_resid) —
  정확한 로짓은 logit_fx, 확률은 sigmoid(logit_fx) ≈ pred_model_now.
  범주 4개(sido·sgg·p2·p3)는 정수 번호라 미분이 안 됨 → 모델의 범주 임베딩 출력(CatEmbedding, 136칸 — train 에 없던 번호는
  0 벡터)을 입력으로 받는 감싸기로 설명하고 범주마다 임베딩 칸 SHAP 을 더함. 감싸기 계산 = _RNNNet.forward
  (lst/models_dl.py:604-609) — 같은 로짓인지 모든 표본 행에서 대조함.
  기준값 E[f(배경)] = 배경 행 로짓 평균(로짓 단위 — 배경 평균 예측 확률이 아님, GradientExplainer 는 기준값을 주지 않음)
  → 덧셈 성질 Σφ ≈ f(x) − E[f(배경)] 점검(잔차가 크면 [주의] 와 shap_meta.json additivity.flag — 멈추지는 않음).
표집 오차: 행마다 nsamples/2 씩 두 번(rseed 다르게) 계산해 두 값의 평균을 φ 로 씀(nsamples 번 한 번과 같은 추정).
  두 값 차이의 반 e = (φ¹ − φ²)/2 는 φ 의 표집 오차와 분산이 같음 → 칸·변수·묶음·시점·범주 값마다
  noise_sd = √(가중 평균 e²), 오차 바닥 noise_floor = √(2/π)·noise_sd ≈ 0.798·noise_sd(참 SHAP 이 0 이어도 평균 |SHAP| 이
  대략 이만큼 나옴 — 행마다 오차가 다르면 그 상한), noise_ratio = 평균 |SHAP| ÷ noise_floor. noise_ratio ≥ --noise-ratio-min
  (기본 3)인 줄만 rank 를 매김(보수적 — 효과가 오차의 1~2배인 줄은 빠짐, rank_all 은 모두·오차만큼 부푼 값 기준).
  보고용 = 오차를 뺀 값: 크기 w_rms_shap_denoised = √max(0, 가중 평균 φ² − 가중 평균 e²)(E[φ²] = 참 값² + 오차², E[e²] =
  오차² — 보고 표 머리 이름 'RMS SHAP(로짓, 오차 보정)'), 비중 share_rms_denoised = w_rms_shap_denoised ÷ 그 표 줄의 합
  (선형 척도 — 그 표 안에서만 씀, 칸·변수 비중을 더해 묶음 비중을 만들지 않음), 순위 rank_denoised. 검출 쌍만:
  pos_rms_shap_denoised·pos_share_rms_denoised·rank_pos_denoised(같은 규칙). 요약 표는 rank_denoised 순으로 정렬.
  내부용: share_sq_denoised(제곱 척도 비중 = w_rms_shap_denoised² ÷ 합 — 1위에 크게 쏠림), rms_over_mean_abs(= RMS ÷ 평균 |SHAP|
  — 모든 쌍에 같은 크기면 1, 정규분포 꼴 약 1.25, 쌍의 비율 p 에만 효과면 약 1/√p: 큰 줄은 '드문 큰 효과' — 보고 문장에서
  '널리 중요'로 쓰지 않음). 평균 |SHAP| 과 그 비중 share_of_sum·rank_all 은 오차만큼 부푼 값(줄마다 오차 바닥이 분자·분모에
  쌓여 상위 줄 비중이 눌림 — 얼마나인지 shap_meta.json noise.floor_sum_over_mean_abs_sum)이라 내부 점검용.
  검출 쌍만 점검 칸: pos_noise_sd·pos_noise_ratio(같은 규칙)·rank_pos.
  순위 정밀도(내부 점검 — nsamples 를 올려 다시 돌릴지만 정함, 보고서에 옮기지 않음): 오차 뺀 제곱 den2 = 층별 가중 평균 u
  (u = φ² − e² = φ¹φ² — 두 반쪽 곱, 행마다 참 값² 의 불편 추정)의 SE 를 두 가지로 잼(strat_var):
    nsamples 몫(행·배경 고정) SE_MC — (배경 행, t) 뽑기만: 행마다 4φ²e² 가 Var(φ¹φ² | 행) 의 불편 추정(반쪽 오차 정규 근사).
    행 표본 포함 SE_total — 층마다 (N_h ÷ Σw)²·[(1 − f_h)·max(0, var(u) − 평균 4φ²e²) + 평균 4φ²e²] ÷ n_h 의 합(f_h = n_h ÷ N_h
      — 두 몫의 비율은 변수마다 다름(mc_share_var), 전수 층(--n-pos 0 의 검출 층·고른 쌍)은 nsamples 몫만).
  배경 500행 뽑기 몫은 둘 다 빠짐(모든 쌍에 공통이라 행 수로 줄지 않음 — 지금 출력으로는 못 잼). 보고용 순위 상위 20 변수
  (rank_denoised, 검출 쌍만 rank_pos_denoised)의 den2·두 SE, 이웃 순위 간격과 그 SE(두 가지·행 표본 몫)·갈리는 데 필요한
  nsamples 배수 k_need·판정을 shap_meta.json noise.top20_rank_precision·top20_rank_pos_precision 에 남김. k_need = 간격의
  nsamples 몫 분산 ÷ ((간격 ÷ 2)² − 간격의 행 표본 몫 분산)(nsamples 를 k 배로 하면 nsamples 몫 분산이 1/k 로 준다고 본 보수적
  어림 — 실제로는 1/k 와 1/k² 사이. 분모가 0 이하면 inf: 몇 배로 올려도 안 갈림). 판정은 다시 돌릴지만 정함(보고 순위는
  rank_denoised·rank_pos_denoised 그대로): 간격 ≥ 2·SE_total = 다시 돌릴 필요 없음(separate), 그보다 작고 k_need ≤ K_MAX =
  nsamples 를 ⌈k_need⌉ 배로 올려 다시 돌리면 갈릴 수 있음(raise_nsamples — 돌릴지는 사용자가 정함), 그 밖 = 관측 간격으로는
  K_MAX 배로도 안 갈림 — 다시 돌리지 않음(tie).
  방향의 상관(w_corr_value_shap)도 오차로 0 쪽으로 줄어든 만큼을 되돌림(φ 분산에서 가중 평균 e² 를 뺌).
  noise_sd 는 배경 행을 고정했을 때의 (배경 행, t) 뽑기 오차만 잼(배경을 다시 뽑을 때의 차이는 들어가지 않음).
  개별 쌍 그림은 --pairs-file 로 그 쌍만 큰 nsamples 로 다시 계산(--main-meta 로 본 실행과 배경·모델이 같은지 대조).
  (shap 0.54.1 의 return_variances 는 분산을 n 이 아니라 √n 으로 나눔 — _gradient.py:688 — 그래서 쓰지 않음)
표본: test 채점 쌍(덜 찬 달 쌍 제외 — test 점수와 같은 모집단, 4,609,526쌍·검출 14,280) 중 검출 쌍은 전부(기본 --n-pos 0),
  불검출 쌍은 N_neg 를 무작위(씨앗 고정)로 뽑음. 가중치 = 그 층 모집단 수 ÷ 표본 수(검출 층 = 1) → 가중 평균 = test 쌍 전체
  평균의 추정. --pairs-file 이면 그 쌍만(가중치 1 — 가중 평균 = 고른 쌍의 단순 평균).
  개수: n·n_pos·n_sample·n_pos_sample 은 (시료, h) 쌍 수 — 시료 하나가 h 마다(최대 60번) 되풀이됨. 고유 시료(lims_data_key) 수는
  n_keys·n_pos_keys·n_neg_keys(meta population·sample·띠별, 국내·h 띠·시점·범주 값 표). 검출 쌍만 지표(pos_*)는 검출 시료의
  정적·범주 값을 h 수만큼 되풀이한 평균임.
배경: refit 학습 행(시료당 h 1개 — runner.py:916-920, 585,102행) 중 무작위 N_bg 행(씨앗 고정). 기여의 뜻 = '학습 자료 평균 대비'
  — 부호 있는 평균 SHAP 은 'test 기간 쌍이 학습 기간 배경보다 평균 얼마나 올리고 내리나'(학습 기간과 test 기간의 값 분포가
  다른 변수는 그 차이가 섞임). 배경 행의 칸 값 = background_values_raw.parquet(원 단위)·background_values_model.parquet(모델
  입력 척도), 요약 표의 bg_value_median(배경 값 중앙값 — test 쪽 value_median 과 같은 기준 값)으로 견줌.
방향(값이 클수록 SHAP 이 오르나): x_static = 원 단위 값, x_seq = 마지막 7일(E−6~E) 평균값 기준(SHAP 이 마지막 며칠에
  몰려 60일 평균은 SHAP 을 만든 값과 다름). E 날 값·|SHAP| 가중 평균값·60일 평균(차감 채널 *_anom 은 빼고) 기준은
  summary_seq_direction.csv. 날짜별 원 단위 값 = values_seq_raw.npy(값 채널). 방향 지표는 가중치 기준(사실상 불검출 쌍) —
  검출 쌍만은 pos_ 를 붙인 칸.
예보 칸(T~E) 값은 lst/windows.py:15-16 그대로: '예보 칸 값: 기본은 같은 표(완전 예보 가정 — 예보 칸 = 관측값, §0). 국내 SPI
  처럼 T 부터 다른 값을 이어 붙일 때는 `forecast_cube` 를 줌(§4-5·§7-1: 이음 위치 T).' — 이 판 x_seq 에서 forecast_cube 를
  주는 채널은 SPI(lst/inputs.py:707-714).
장치: 기본 CPU(eval 모드 cuDNN LSTM 은 역전파가 안 됨). --device cuda 면 SHAP 동안 cuDNN 을 끄고(torch.backends.cudnn.flags)
  결정적 알고리즘 강제를 풂(SHAP 만 — 예측값 대조는 원래 길).
멈춤·이어하기: 행을 --chunk 개씩 묶어 묶음마다 chunks/chunk_NNNN.npz 로 저장(서명 포함) → 다시 돌리면 끝난 묶음은 건너뜀.
  서명 = SHAP 계산에 들어가는 것만: 모델·전처리기 md5, 설명할 입력·배경 입력 배열 md5, 쌍·가중치·정답·배경 키, 계산 함수(감싸기·
  explainer 만들기·묶음 계산·출력 꼴 맞추기·축 합치기) 원문 md5, nsamples·batch·rseed·chunk·장치·스레드·shap·torch 판.
  그래서 요약·쓰기 코드만 고치면 끝난 묶음을 그대로 씀(스크립트 파일 md5 는 shap_meta.json scripts 에만 남김).
  묶음 i 의 rseed = --rseed + 2i 와 --rseed + 2i + 1(shap 이 전역 numpy 난수를 이 값으로 정함). 처음부터 = --fresh.
  서명을 만들 때 스크립트 파일 md5 를 다시 재서 시작 때와 다르면 멈춤(계산 함수 원문 md5 는 시작 때 잼).
  최종 파일·MD5SUMS 를 다 쓰면 chunks/ 는 지움(같은 값이 최종 파일에 있음 — 남기려면 --keep-chunks. run_all.sh 의 (b) 본
  실행은 남김: 요약·쓰기 코드만 고쳐 다시 할 때 그대로 씀).
시간 재기(--probe N): 표본에서 무작위 N 행(씨앗 [seed, 3] — h 1~60·검출·불검출이 섞임)만 계산해 행당 시간과 변수별 표집
  오차를 probe/probe.json 에 남김 — 보고용 순위 상위 20 변수(가중·검출 쌍만)의 오차 뺀 RMS 상대 SE 두 가지(nsamples 몫·행
  표본 포함)를 본 실행 층 크기로 어림(층마다 평균·분산만 이 행들에서 — rel_se_mc_rms_scaled·rel_se_total_rms_scaled), 참고로
  noise_ratio. 이웃 간격 판정은 본 실행에서(probe 는 행이 적어 간격 자체가 흔들림).
예측값 대조: --pred-dir 의 pred_refit.parquet 과 표본 예측(지금 장치)을 대조 — 먼저 (a) 대조 통과 기록을 확인
  (r1118_common.pred_dir_problems: verify_report.json pass·허용 차이 상한·세 대조·네 split·이 판 기록, MD5SUMS md5). 로짓
  차이 최대가 --pred-logit-tol(기본 0.01, 상한 0.05)을 넘거나 p99 가 그 1/10 을 넘으면 SHAP 전에 멈춤. 파일·통과 기록이
  없으면 멈춤(시간 재기처럼 대조 없이 할 때만 --allow-no-pred-check).

출력(--out 아래만): README.md 표 참고 — shap_pairs.parquet(쌍별 정보·예측·로짓·가중치·덧셈 점검), shap_columns.parquet(쌍 × 칸
  SHAP 194칸, x_seq 는 시점 합), values_model.parquet·values_raw.parquet(칸 값 — 모델 입력 척도·원 단위, values_raw 는 x_seq
  방향용 값 <칸>@last7·@E·@phiw 를 덧붙임), values_seq_raw.npy(쌍 × 시점 × 값 채널, 원 단위), shap_arrays.npz(시점별
  SHAP·임베딩 칸 SHAP·표집 오차 e 등), shap_seq_full.npy(쌍 × 시점 × 채널), background.parquet(배경 행 키·로짓),
  background_values_raw.parquet·background_values_model.parquet(배경 행 칸 값), summary_*.csv, shap_meta.json, MD5SUMS.txt.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import hashlib
import json
import math
import re
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load_common():
    """r1118_common.py 를 파일 경로로 부름 — 스크립트 폴더를 import 경로(sys.path)에 넣지 않음(그 폴더에 json.py·
    shap/ 같은 것이 있어도 표준 모듈·pylib 의 shap 을 가리지 못하게). 표준 라이브러리만 부르는 모듈(스레드 설정 전 numpy 없음)."""
    import importlib.util

    sp = importlib.util.spec_from_file_location("r1118_common", HERE / "r1118_common.py")
    if sp is None or sp.loader is None:
        raise ImportError(f"r1118_common.py 를 못 부름: {HERE / 'r1118_common.py'}")
    mod = importlib.util.module_from_spec(sp)
    sys.modules["r1118_common"] = mod
    sp.loader.exec_module(mod)
    return mod


cm = _load_common()
cm.drop_from_syspath(HERE)     # -I 없이 부를 때 파이썬이 넣은 스크립트 폴더도 뺌('import shap' 이 pylib 의 shap 만 잡게)

BANDS = (("h01_20", 1, 20), ("h21_40", 21, 40), ("h41_60", 41, 60))    # evaluate.BAND_NAMES 와 같은 구간
H_GROUPS = (("all", 1, 60), ("h01_03", 1, 3), ("h04_09", 4, 9), ("h10_60", 10, 60))   # 시점 표 h 묶음(예보 칸 길이 min(h,10))
LEAD = 10                                                                # E = min(d, T + 10) → E − T = min(h, 10)(windows.py:4)
LAST_K = 7                                                               # 방향 기본 기준: 마지막 7일(E−6~E)
SQRT_2_PI = math.sqrt(2.0 / math.pi)                                     # E|N(0, σ²)| = σ·√(2/π)
NO_LABEL = "설명 없음 — 확인 필요"
CAT_MIN_KEYS = 5                       # 범주 값 표: 고유 시료가 이보다 적은 값은 같은 범주 칸 안에서 뒤쪽으로(keys_ge_min False)
ADD_RATIO_RANGE = (0.8, 1.25)          # 덧셈 점검: 잔차 RMS ÷ 반쪽 차이로 잰 Σφ 표집 오차 RMS 가 이 밖이면 flag(계통 오차 의심)
ADD_RATIO_MIN_ROWS = 100               # 그 비율 판정은 표본 쌍이 이 수 이상일 때만(적으면 비율 자체가 크게 흔들림)
CHUNK_FORMAT = 3                       # 묶음 파일 꼴(서명에 들어감 — 1 = 스크립트 파일 md5 를 서명에 넣던 옛 꼴, 2 = 검출 쌍
                                       # e² 합(noise_seq_pos_sq)이 없던 꼴)
PRED_LOGIT_TOL_DEFAULT = 0.01          # 표본 예측 ↔ pred_refit 로짓 차이 허용(최대) — 11-18 시험 CPU ↔ GPU 최대 2.3e-4
PRED_LOGIT_TOL_MAX = 0.05              # 그 허용의 상한(크게 주어 대조를 사실상 끄지 못하게 — run_all.sh shap_args_ok 와 같은 값)
TOP_CHECK = 20                         # 보고용 순위(rank_denoised·rank_pos_denoised) 상위 몇 줄의 순위 정밀도(SE 두 가지·이웃 간격)를 볼지
SEP_SE = 2.0                           # 이웃 순위 간격 ≥ SEP_SE × SE_total(행 표본 포함)이면 separate(다시 돌릴 필요 없음 — 참 동률이어도 약 5%)
K_MAX = 4                              # 그보다 작을 때 nsamples 를 올려 다시 돌릴 배수의 상한(200 → 800, CPU 로 SHAP 약 160분 — 사용자가
                                       # 정함): 갈리는 데 필요한 배수 k_need ≤ K_MAX 면 raise_nsamples, 넘으면 tie(k_need 는 그대로 남김)
MAIN_SIG_KEYS = ("model_md5", "prep_md5", "bg_md5", "bg_inputs_md5")   # pairs 가 본 실행과 같아야 하는 서명 칸(모델·배경)
DIR_BASES = {
    "last7": f"마지막 {LAST_K}일(E−{LAST_K - 1}~E) 평균(값 있는 날)",
    "E": "E 날 값",
    "phiw": "그 채널 시점별 |SHAP| 가중 평균값 Σ|φ_t|·x_t ÷ Σ|φ_t|(값 있는 날)",
    "mean60": "60일 평균(값 있는 날)",
}
DIR_KEYS = ("w_share_with_value", "value_median", "high_mean_shap", "low_mean_shap", "high_w_share", "w_corr_value_shap")
FINAL_FILES = ("shap_pairs.parquet", "shap_columns.parquet", "values_model.parquet", "values_raw.parquet",
               "values_seq_raw.npy", "shap_arrays.npz", "shap_seq_full.npy", "background.parquet",
               "background_values_model.parquet", "background_values_raw.parquet", "summary_columns.csv", "summary_variables.csv", "summary_variables_domestic.csv", "summary_groups.csv",
               "summary_ids.csv", "summary_variables_by_hband.csv", "summary_seq_time.csv", "summary_seq_T_offset.csv",
               "summary_seq_channel_time.csv", "summary_seq_direction.csv", "summary_categories.csv",
               "shap_meta.json", "MD5SUMS.txt")


def parse_args(argv):
    ap = argparse.ArgumentParser(description="최종 모델 test 쌍 표본 SHAP(GradientExplainer, 로짓 기준)",
                                 allow_abbrev=False)
    cm.add_common_args(ap)
    ap.add_argument("--pylib", default=None, help="shap 을 따로 깐 폴더(없으면 지금 환경의 shap)")
    ap.add_argument("--pred-dir", help="predict_run.py 출력 폴더 — pred_refit.parquet(verify_report.json pass·MD5SUMS 확인)로 "
                                       "표본 예측값을 대조. 없으면 멈춤(--allow-no-pred-check 면 건너뜀)")
    ap.add_argument("--allow-no-pred-check", action="store_true",
                    help="pred_refit 이 없거나 대조 통과 기록이 없어도 계속(시간 재기·쌍 다시 계산용 — 본 실행에는 쓰지 않음)")
    ap.add_argument("--pairs-file", help="설명할 쌍 목록(csv·parquet, 칸 lims_data_key·h — test 채점 모집단 안의 쌍만). 주면 "
                                         "표본을 뽑지 않고 이 쌍만(가중치 1). 개별 쌍 그림용(--nsamples 2000 이상)")
    ap.add_argument("--main-meta", help="--pairs-file 일 때만: 본 실행 shap_meta.json — 그 서명의 모델·전처리기·배경(키·입력 "
                                        "배열) md5 가 지금과 다르면 멈춤(파일이 없으면 [주의] 만)")
    ap.add_argument("--n-pos", type=int, default=0,
                    help="검출 쌍 표본 수(0 = 전부 — 기본. test 모집단 검출 쌍 14,280, 검출 층 가중치 1)")
    ap.add_argument("--n-neg", type=int, default=12000, help="불검출 쌍 표본 수")
    ap.add_argument("--n-bg", type=int, default=500, help="배경 행 수(refit 학습 행에서)")
    ap.add_argument("--nsamples", type=int, default=200,
                    help="설명할 행 하나에 뽑는 (배경, t) 수 — 2 이상 짝수(반씩 두 번 계산해 표집 오차를 잼)")
    ap.add_argument("--batch-size", type=int, default=200, help="GradientExplainer 기울기 묶음 크기")
    ap.add_argument("--seed", type=int, default=42, help="표본·배경 뽑기 씨앗(default_rng([seed, 1])·([seed, 2]))")
    ap.add_argument("--rseed", type=int, default=42, help="SHAP 묶음 i 의 rseed = rseed + 2i, rseed + 2i + 1(반씩 두 번)")
    ap.add_argument("--chunk", type=int, default=250, help="한 번에 설명하고 저장할 행 수")
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--gpu-fraction", type=float, default=0.4)
    ap.add_argument("--min-free-gib", type=float, default=4.0)
    ap.add_argument("--torch-threads", type=int, default=8)
    ap.add_argument("--pred-logit-tol", type=float, default=PRED_LOGIT_TOL_DEFAULT,
                    help="표본 예측(지금 장치) ↔ pred_refit 로짓 차이: 최대가 이 값을 넘거나 p99 가 이 값/10 을 넘으면 SHAP "
                         "전에 멈춤(입력 조립이 조금만 어긋나도 잡게). 11-18 시험 CPU ↔ GPU 차이는 최대 2.3e-4·중앙값 4.5e-5 "
                         "(원래 예측은 GPU cuDNN·TF32 허용, CPU 는 FP32). 장치 차이만으로 넘으면 shap_meta.json pred_check 를 "
                         f"보고 이 값만 조정(0 초과 {PRED_LOGIT_TOL_MAX} 이하 — 기본보다 크면 [주의]·pred_check 에 표시)")
    ap.add_argument("--noise-ratio-min", type=float, default=3.0,
                    help="평균 |SHAP| ÷ 오차 바닥(0.798 × 표집 오차 SD)이 이 값 이상인 줄만 rank(나머지는 rank 빈칸, rank_all 은 모두)")
    ap.add_argument("--probe", type=int, default=0,
                    help="표본에서 무작위 N 행(씨앗 [seed, 3])만 계산해 행당 시간·변수별 표집 오차를 재고 끝(probe/ 아래에 씀)")
    ap.add_argument("--no-full-seq", action="store_true",
                    help="shap_seq_full.npy(쌍 × 시점 × 채널 SHAP)·values_seq_raw.npy(쌍 × 시점 × 값 채널)를 쓰지 않음 "
                         "— chunks/ 도 지우면 날짜별 값은 남지 않음")
    ap.add_argument("--fresh", action="store_true", help="--out/chunks 를 지우고 처음부터")
    ap.add_argument("--keep-chunks", action="store_true", help="끝난 뒤 chunks/ 묶음 파일을 지우지 않음(기본: 지움)")
    return ap.parse_args(argv)


# ================================================================ 계산 도우미(numpy 만)
def wmean_cols(x, w):
    import numpy as np

    w = np.asarray(w, dtype=np.float64)
    return (w[:, None] * x).sum(axis=0) / float(w.sum())


def wquantile(v, w, q: float) -> float:
    import numpy as np

    o = np.argsort(v, kind="mergesort")
    vs, cw = v[o], np.cumsum(w[o])
    i = int(np.searchsorted(cw, q * cw[-1], side="left"))
    return float(vs[min(i, vs.size - 1)])


def high_low(v, phi, w):
    """값 높음·낮음 때 가중 평균 SHAP. 기준 = 가중 중앙값(값 없는 행 빼고): 높음 = 중앙값 초과, 낮음 = 이하.
    값이 몰려 '초과'가 비면(예: 0/1 칸에서 1 이 절반 이상) 높음 = 중앙값 이상, 낮음 = 미만. 한쪽이 비면 NaN.
    돌려줌 = (높음 평균, 낮음 평균, 높음 가중 비율, 중앙값)."""
    import numpy as np

    nan = float("nan")
    ok = np.isfinite(v)
    if ok.sum() < 2:
        return nan, nan, nan, nan
    v, phi, w = v[ok], phi[ok], w[ok]
    med = wquantile(v, w, 0.5)
    hi = v > med
    if not hi.any():
        hi = v >= med
    lo = ~hi
    if not hi.any() or not lo.any():
        return nan, nan, nan, med
    wh, wl = float(w[hi].sum()), float(w[lo].sum())
    return float((w[hi] * phi[hi]).sum() / wh), float((w[lo] * phi[lo]).sum() / wl), wh / (wh + wl), med


def wcorr(v, phi, w, e=None) -> float:
    """값 ↔ SHAP 가중 상관(값 없는 행 빼고) — 양수 = 값이 클수록 로짓을 올림. e(반씩 두 번 계산한 차이의 반 — φ 의 표집
    오차와 분산이 같음)를 주면 표집 오차로 0 쪽으로 줄어든 만큼을 되돌림: cov_w(v, φ) ÷ √(var_w(v)·(var_w(φ) − 가중 평균 e²))
    (오차는 평균 0·값과 무관이라 공분산은 그대로, φ 분산에서만 오차 몫을 뺌 — 같은 행(값 있는 행)으로). 오차를 뺀 φ 분산이
    0 이하면 NaN(신호가 오차에 묻힘 — ±1 로 자르면 거짓 완전 상관이 됨), 값은 [−1, 1] 로 자름."""
    import numpy as np

    ok = np.isfinite(v)
    if ok.sum() < 3:
        return float("nan")
    v, phi, w = v[ok], phi[ok], w[ok]
    sw = w.sum()
    dv = v - (w * v).sum() / sw
    dp = phi - (w * phi).sum() / sw
    vv, pp = float((w * dv * dv).sum()), float((w * dp * dp).sum())
    if e is not None:
        ee = np.asarray(e, dtype=np.float64)[ok]
        pp -= float((w * ee * ee).sum())
    if vv <= 0 or pp <= 0:
        return float("nan")
    return float(min(1.0, max(-1.0, float((w * dv * dp).sum()) / math.sqrt(vv * pp))))


def dir_stats(v, phi, w, e=None) -> dict:
    """방향 지표(DIR_KEYS): 값 있는 행 가중 비율, 가중 중앙값, 값 높음·낮음 때 가중 평균 SHAP, 높음 비율, 값 ↔ SHAP 상관
    (e 를 주면 표집 오차를 되돌린 상관 — wcorr). v 가 None 이면 모두 NaN."""
    import numpy as np

    nan = float("nan")
    if v is None:
        return dict.fromkeys(DIR_KEYS, nan)
    v = np.asarray(v, dtype=np.float64)
    hm, lm, sh, med = high_low(v, phi, w)
    ok = np.isfinite(v)
    return {"w_share_with_value": float(w[ok].sum() / w.sum()) if w.sum() > 0 else nan, "value_median": med,
            "high_mean_shap": hm, "low_mean_shap": lm, "high_w_share": sh, "w_corr_value_shap": wcorr(v, phi, w, e)}


def nanmean_rows(a):
    """(N, W) → 행마다 값 있는 날 평균(다 결측이면 NaN)."""
    import numpy as np

    a = np.asarray(a, dtype=np.float64)
    ok = ~np.isnan(a)
    cnt = ok.sum(axis=1)
    s = np.where(ok, a, 0.0).sum(axis=1)
    out = np.full(a.shape[0], np.nan)
    np.divide(s, cnt, out=out, where=cnt > 0)
    return out


def seq_dir_values(xv, ph) -> dict:
    """x_seq 채널 하나: xv (N, W) 값(NaN = 결측), ph (N, W) 그 채널 시점별 SHAP → 방향용 값(N,) 4가지(DIR_BASES)."""
    import numpy as np

    xv = np.asarray(xv, dtype=np.float64)
    ok = np.isfinite(xv)
    a = np.where(ok, np.abs(np.asarray(ph, dtype=np.float64)), 0.0)
    s = a.sum(axis=1)
    num = (a * np.where(ok, xv, 0.0)).sum(axis=1)
    phiw = np.full(xv.shape[0], np.nan)
    np.divide(num, s, out=phiw, where=s > 0)
    return {"last7": nanmean_rows(xv[:, -LAST_K:]), "E": xv[:, -1].copy(), "phiw": phiw, "mean60": nanmean_rows(xv)}


def noise_fields(wma, nsd, ratio_min: float, prefix: str = "") -> dict:
    """평균 |SHAP|(wma)·표집 오차 SD(nsd) → noise_sd·noise_floor(= 0.798·nsd)·noise_ratio·noise_ok(ratio ≥ ratio_min).
    prefix 를 주면 칸 이름 앞에 붙임(검출 쌍만 = 'pos_')."""
    wma, nsd = float(wma), float(nsd)
    floor = SQRT_2_PI * nsd
    if floor > 0:
        ratio = wma / floor
    else:
        ratio = math.inf if wma > 0 else float("nan")
    return {f"{prefix}noise_sd": nsd, f"{prefix}noise_floor": floor, f"{prefix}noise_ratio": ratio,
            f"{prefix}noise_ok": bool(not math.isnan(ratio) and ratio >= ratio_min)}


def ratio_or_nan(a: float, b: float) -> float:
    """a ÷ b(b 가 0 이하이거나 NaN 이면 NaN)."""
    return float(a) / float(b) if (b == b and b > 0) else float("nan")


def sqrt_or_nan(v: float) -> float:
    """√v(v 가 NaN 이면 NaN — 분산 어림은 0 이상)."""
    return math.sqrt(v) if v == v else float("nan")


def stats_rows(phi, info, w, y, values=None, noise=None, ratio_min: float = 3.0) -> list:
    """phi (N, K) → K 줄. noise (N, K) = 반씩 두 번 계산한 차이의 반 e 를 주면 맨 앞에 보고용(오차를 뺀 값):
    w_rms_shap_denoised = √max(0, 가중 평균 φ² − 가중 평균 e²)(보고 표 머리 'RMS SHAP(로짓, 오차 보정)'),
    share_rms_denoised = 그 값 ÷ K 줄 합(선형 척도 비중 — 그 표 안에서만 씀), 검출 쌍만 pos_rms_shap_denoised·
    pos_share_rms_denoised. 그다음 가중 평균 SHAP(test 쌍 전체 추정)·검출·불검출 쌍만 평균 SHAP(부호 — 오차 평균 0 이라 부풀지
    않음), 가중 평균 |SHAP|·그 비중 share_of_sum·검출·불검출 쌍만 평균 |SHAP|(오차만큼 부푼 값 — 내부 점검용), 내부용
    share_sq_denoised·pos_share_sq_denoised(제곱 척도 비중 = w_rms_shap_denoised² ÷ 합 — 1위에 크게 쏠림)·rms_over_mean_abs·
    pos_rms_over_mean_abs(= 오차 뺀 RMS ÷ 평균 |SHAP| — 큰 줄 = 드문 큰 효과), 표집 오차(noise_fields — 가중 평균 기준이라
    사실상 불검출 쌍의 오차, 검출 쌍만은 pos_noise_*). values[k](방향용 값, 없으면 None)를 주면 방향 지표(DIR_KEYS — 가중치
    기준이라 사실상 불검출 쌍, 상관은 noise 를 주면 표집 오차를 되돌린 값)와 검출 쌍만의 방향 지표(pos_ + DIR_KEYS)."""
    import numpy as np

    nan = float("nan")
    w = np.asarray(w, dtype=np.float64)
    a = np.abs(phi)
    wma = wmean_cols(a, w)
    wm = wmean_cols(phi, w)
    tot = float(wma.sum())
    pos = y == 1
    neg = ~pos
    K = phi.shape[1]
    p_ma = a[pos].mean(axis=0) if pos.any() else np.full(K, nan)
    p_m = phi[pos].mean(axis=0) if pos.any() else np.full(K, nan)
    n_ma = a[neg].mean(axis=0) if neg.any() else np.full(K, nan)
    n_m = phi[neg].mean(axis=0) if neg.any() else np.full(K, nan)
    if noise is not None:
        e2 = noise * noise
        p2 = phi * phi
        we2 = wmean_cols(e2, w)
        nsd = np.sqrt(we2)
        den2 = np.maximum(0.0, wmean_cols(p2, w) - we2)
        den = np.sqrt(den2)
        sden, sden2 = float(den.sum()), float(den2.sum())
        if pos.any():
            pe2 = e2[pos].mean(axis=0)
            p_nsd = np.sqrt(pe2)
            p_den2 = np.maximum(0.0, p2[pos].mean(axis=0) - pe2)
            p_den = np.sqrt(p_den2)
            psden, psden2 = float(p_den.sum()), float(p_den2.sum())
        else:
            p_nsd = p_den = p_den2 = np.full(K, nan)
            psden = psden2 = nan
    rows = []
    for k in range(K):
        r = dict(info[k])
        if noise is not None:                       # 보고용(오차를 뺀 값 — 선형 척도)을 앞에
            r.update({"w_rms_shap_denoised": float(den[k]), "share_rms_denoised": ratio_or_nan(den[k], sden),
                      "pos_rms_shap_denoised": float(p_den[k]), "pos_share_rms_denoised": ratio_or_nan(p_den[k], psden)})
        r.update({"w_mean_shap": float(wm[k]), "pos_mean_shap": float(p_m[k]), "neg_mean_shap": float(n_m[k]),
                  "w_mean_abs_shap": float(wma[k]), "share_of_sum": float(wma[k]) / tot if tot > 0 else nan,
                  "pos_mean_abs_shap": float(p_ma[k]), "neg_mean_abs_shap": float(n_ma[k])})
        if noise is not None:                       # 내부용: 제곱 척도 비중·드문 큰 효과 가늠
            r.update({"share_sq_denoised": ratio_or_nan(den2[k], sden2),
                      "pos_share_sq_denoised": ratio_or_nan(p_den2[k], psden2),
                      "rms_over_mean_abs": ratio_or_nan(den[k], wma[k]),
                      "pos_rms_over_mean_abs": ratio_or_nan(p_den[k], p_ma[k])})
            r.update(noise_fields(wma[k], nsd[k], ratio_min))
            if pos.any():
                r.update(noise_fields(p_ma[k], p_nsd[k], ratio_min, prefix="pos_"))
            else:
                r.update({"pos_noise_sd": nan, "pos_noise_floor": nan, "pos_noise_ratio": nan, "pos_noise_ok": False})
        if values is not None:
            ek = None if noise is None else noise[:, k]
            r.update(dir_stats(values[k], phi[:, k], w, ek))
            if pos.any():
                vk = None if values[k] is None else np.asarray(values[k])[pos]
                ekp = None if noise is None else noise[pos, k]
                r.update({f"pos_{kk}": vv for kk, vv in dir_stats(vk, phi[pos, k], w[pos], ekp).items()})
            else:
                r.update({f"pos_{kk}": nan for kk in DIR_KEYS})
        rows.append(r)
    return rows


def ranked(rows, pd, by=None):
    """순위 칸을 앞에 넣고 정렬. 보고용: rank_denoised = 오차를 뺀 크기 w_rms_shap_denoised(> 0 인 줄만) 순위,
    rank_pos_denoised = 검출 쌍만 오차를 뺀 크기 pos_rms_shap_denoised(> 0 인 줄만) 순위. 내부 점검용: rank = noise_ok 인
    줄만의 평균 |SHAP| 순위(나머지 빈칸 — 보수적), rank_all = 평균 |SHAP| 순위(모두 — 표집 오차만큼 부푼 값),
    rank_pos = 검출 쌍만 평균 |SHAP| 순위(pos_noise_ok 인 줄만). by 를 주면 그 묶음 안에서.
    정렬 = rank_denoised(없는 줄은 뒤로) → rank_all(noise 없이 만든 줄이면 rank_all 만)."""
    df = pd.DataFrame(rows)

    def rk(col, ok):
        key = df[col].where(ok)
        if by is None:
            return key.rank(ascending=False, method="first")
        return key.groupby(df[by]).rank(ascending=False, method="first")

    every = pd.Series(True, index=df.index)
    new = []
    if "w_rms_shap_denoised" in df:
        new.append(("rank_denoised", rk("w_rms_shap_denoised", df["w_rms_shap_denoised"].gt(0)).astype("Int64")))
    if "pos_rms_shap_denoised" in df:
        new.append(("rank_pos_denoised",
                    rk("pos_rms_shap_denoised", df["pos_rms_shap_denoised"].gt(0)).astype("Int64")))
    new += [("rank", rk("w_mean_abs_shap", df["noise_ok"].eq(True) if "noise_ok" in df else every).astype("Int64")),
            ("rank_all", rk("w_mean_abs_shap", every).astype(int))]
    if "pos_noise_ok" in df:
        new.append(("rank_pos", rk("pos_mean_abs_shap", df["pos_noise_ok"].eq(True)).astype("Int64")))
    at = 0 if by is None else 1
    for i, (name, s) in enumerate(new):
        df.insert(at + i, name, s)
    keys = (["rank_denoised"] if "rank_denoised" in df else []) + ["rank_all"]
    return df.sort_values(([] if by is None else [by]) + keys, na_position="last").reset_index(drop=True)


def bg_stats(v) -> dict:
    """배경 행 값(방향 기준과 같은 값 — x_static 원 단위, x_seq 마지막 7일 평균)의 중앙값·값 있는 비율. 배경 행은 refit 학습
    행에서 고르게 뽑아 가중치 없음. test 쪽 value_median(가중 중앙값)과 견줘 부호 있는 평균 SHAP 을 읽음."""
    import numpy as np

    nan = float("nan")
    if v is None:
        return {"bg_value_median": nan, "bg_share_with_value": nan}
    v = np.asarray(v, dtype=np.float64)
    ok = np.isfinite(v)
    return {"bg_value_median": float(np.median(v[ok])) if ok.any() else nan,
            "bg_share_with_value": float(ok.mean()) if v.size else nan}


def key_counts(sample_pos, y) -> dict:
    """(시료, h) 쌍의 시료 표 행 번호(시료마다 하나 — lims_data_key 와 1:1)·정답 → 고유 시료 수
    n_keys·n_pos_keys(검출 시료)·n_neg_keys. 쌍 수(n·n_pos)와 달리 시료가 h 마다 되풀이된 것을 한 번만 셈."""
    import numpy as np

    sp = np.asarray(sample_pos)
    yv = np.asarray(y)
    return {"n_keys": int(np.unique(sp).size), "n_pos_keys": int(np.unique(sp[yv == 1]).size),
            "n_neg_keys": int(np.unique(sp[yv != 1]).size)}


def spearman(a, b) -> float:
    """순위 상관(두 반쪽 계산의 순위가 얼마나 같은지)."""
    import numpy as np
    import pandas as pd

    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.size < 3:
        return float("nan")
    ra, rb = pd.Series(a).rank().to_numpy(), pd.Series(b).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def strata_of(yv, design: dict, pos_only: bool = False) -> list:
    """rank_precision 의 층 목록 [(행 mask, N_h 층 모집단 수, n_h 본 실행 층 표본 수)]. yv = 넘길 행들의 정답(본 실행 표본
    전부·probe 행·검출 쌍만 — pos_only 면 넘길 행이 모두 검출 쌍), design = {'pos': (N, n), 'neg': (N, n)}(층별 표본 —
    검출 층을 전부 쓰면 n = N 전수) 또는 {'pairs': (N, N), 'pairs_pos': (n, n)}(고른 쌍 — 그 쌍 전부라 전수)."""
    import numpy as np

    yv = np.asarray(yv)
    every = np.ones(yv.size, dtype=bool)
    if "pairs" in design:
        return [(every, *design["pairs_pos" if pos_only else "pairs"])]
    if pos_only:
        return [(every, *design["pos"])]
    return [(yv == 1, *design["pos"]), (yv != 1, *design["neg"])]


def strat_var(vals, mc, strata) -> tuple:
    """층별 가중 평균 (1/W)·Σ_h (N_h/n_h)·Σ_{i∈h} vals_i(W = Σ N_h)의 분산 어림 → (V_total, V_mc).
    vals (n,) = 행마다 값(u = φ² − e² = φ¹φ², 또는 이웃 두 줄 u 의 차이), mc (n,) = 행마다 nsamples 몫 분산 어림(4φ²e², 차이면
    4(φ_k e_k − φ_j e_j)² — 같은 행에서 두 줄 오차가 얽힌 몫까지. 반쪽 오차 정규 근사에서 불편), strata = strata_of 꼴.
    넘긴 행은 층 표본 전부(본 실행)이거나 그 무작위 일부(probe — 층마다 평균·분산만 이 행들에서 재고 본 실행 크기 n_h 로 어림).
      V_mc = Σ_h (N_h/W)²·mean_h(mc)/n_h — nsamples 몫(행·배경 고정: (배경 행, t) 뽑기만).
      V_total = Σ_h (N_h/W)²·[(1 − f_h)·max(0, var_h(vals) − mean_h(mc)) + mean_h(mc)]/n_h, f_h = n_h/N_h — 행 표본 포함
        (var_h = ddof 1 표본 분산 = 행 사이 분산 + nsamples 몫 → nsamples 몫을 빼서 행 사이 몫만 (1 − f_h) 배 — 0 아래면 0 이라
        V_total ≥ V_mc. 전수 층(f_h = 1 — 검출 쌍 전부·고른 쌍)은 nsamples 몫만).
    배경 행 뽑기 몫은 어느 쪽에도 없음. 층에 넘긴 행이 없거나 표본 층(f_h < 1)인데 1행뿐이면 어림할 수 없어 NaN."""
    import numpy as np

    nan = float("nan")
    vals = np.asarray(vals, dtype=np.float64)
    mc = np.asarray(mc, dtype=np.float64)
    W_ = float(sum(float(N_h) for _, N_h, _ in strata))
    if not W_ > 0:
        return nan, nan
    vt = vm = 0.0
    for msk, N_h, n_h in strata:
        if N_h <= 0:
            continue
        msk = np.asarray(msk, dtype=bool)
        m_ = int(msk.sum())
        f_h = min(1.0, float(n_h) / float(N_h))
        if m_ < 1 or n_h < 1 or (f_h < 1.0 and m_ < 2):
            return nan, nan
        mc_h = float(mc[msk].mean())
        sb = max(0.0, float(vals[msk].var(ddof=1)) - mc_h) if f_h < 1.0 else 0.0
        c = (float(N_h) / W_) ** 2 / float(n_h)
        vm += c * mc_h
        vt += c * ((1.0 - f_h) * sb + mc_h)
    return vt, vm


def k_need_to_separate(gap: float, v_rows: float, v_mc: float, sep: float = SEP_SE) -> float:
    """관측 간격 gap 이 sep·SE 에 닿으려면 nsamples 를 몇 배로 해야 하나. nsamples 를 k 배로 하면 간격 분산 = v_rows(행 표본 몫 —
    nsamples 로 안 줄어듦) + v_mc ÷ k(nsamples 몫)로 봄 → k_need = v_mc ÷ ((gap ÷ sep)² − v_rows). 분모가 0 이하(간격이 행 표본
    몫만으로도 sep·SE 에 못 닿음)거나 gap ≤ 0 이면 inf(몇 배로 올려도 안 갈림). nsamples 몫 분산은 실제로 1/k 와 1/k² 사이로
    줄어 이 값은 보수적(크게 나옴). 관측 간격을 참 간격으로 씀(다시 돌리면 간격도 흔들림). 이미 갈렸으면 1 이하. 값이 NaN 이면 NaN."""
    if not (gap == gap and v_rows == v_rows and v_mc == v_mc):
        return float("nan")
    room = (gap / sep) ** 2 - v_rows
    if gap <= 0 or room <= 0:
        return math.inf
    return v_mc / room


def rank_precision(df, names, phi, e, strata, top: int = TOP_CHECK, name_col: str = "variable",
                   rank_col: str = "rank_denoised", value_col: str = "w_rms_shap_denoised",
                   ratio_col: str = "noise_ratio", gaps: bool = True) -> dict:
    """순위 정밀도 — 보고용 순위(rank_col) 상위 top 줄의 den2 = value_col²(= 층별 가중 평균 u, u = φ² − e² = φ¹φ²)와 그 SE 두
    가지(strat_var): se_mc_den2 = nsamples 몫(행·배경 고정), se_total_den2 = 행 표본 포함(불검출 쌍 뽑기 몫 + nsamples 몫).
    배경 행 뽑기 몫은 둘 다 빠짐. rel_se_*_rms = 오차 뺀 RMS 의 상대 SE 어림(델타법: SE(den2) ÷ 2den2), mc_share_var =
    V_mc ÷ V_total. gaps 면 이웃 순위(k, k+1) 간격 gap_den2_to_next(den2 차이)와 그 SE 두 가지·mc_share_gap, 간격 SE 의 행 표본
    몫 se_rows_gap_to_next = √max(0, se_total² − se_mc²), 갈리는 데 필요한 nsamples 배수 k_need_to_separate(k_need_to_separate
    함수 — inf = 몇 배로도 안 갈림), 판정 verdict_to_next(다시 돌릴지만 정함 — 보고 순위는 rank_col 그대로): separate = 간격 ≥
    SEP_SE·se_total(다시 돌릴 필요 없음 — 참 동률이어도 약 5% 는 여기로: 순서가 관측값으로 정해짐), raise_nsamples = 그보다
    작고 k_need ≤ K_MAX(nsamples 를 ⌈k_need⌉ 배로 올려 다시 돌리면 갈릴 수 있음 — 돌릴지는 사용자가 정함), tie = 그 밖
    (관측 간격으로는 K_MAX 배로도 안 갈림 — 다시 돌리지 않음). max_k_need_raise = raise_nsamples 쌍의 k_need 최대(없으면 NaN).
    df = ranked 표(name_col 칸 = names 의 줄들), phi·e = (n, K)(칸 순서 = names, 행 = strata mask 의 행 — 검출 쌍판이면 검출
    쌍만). gaps=False 면 간격은 재지 않음(probe — 행이 적어 간격 자체가 흔들림)."""
    import numpy as np

    nan = float("nan")
    idx = {n: i for i, n in enumerate(names)}
    head = df[df[rank_col].astype("float64").le(top)].sort_values(rank_col)
    order = [idx[v] for v in head[name_col]]
    P_ = np.asarray(phi, dtype=np.float64)[:, order]
    E_ = np.asarray(e, dtype=np.float64)[:, order]
    U = P_ * P_ - E_ * E_                                              # (n, t) 행마다 φ¹φ²(참 값² 의 불편 추정)
    Q = P_ * E_                                                        # (n, t) 행마다 φ·e(nsamples 몫 분산 어림 = 4Q²)
    den2 = head[value_col].to_numpy(dtype=np.float64) ** 2
    recs = []
    cnt = {"separate": 0, "raise_nsamples": 0, "tie": 0}
    for i in range(len(order)):
        r = head.iloc[i]
        vt, vm = strat_var(U[:, i], 4.0 * Q[:, i] ** 2, strata)
        se_t, se_m = sqrt_or_nan(vt), sqrt_or_nan(vm)
        rec = {rank_col: int(r[rank_col]), name_col: r[name_col], value_col: float(r[value_col]), "den2": float(den2[i]),
               "se_mc_den2": se_m, "se_total_den2": se_t, "mc_share_var": ratio_or_nan(vm, vt),
               "rel_se_mc_rms": ratio_or_nan(se_m, 2.0 * den2[i]), "rel_se_total_rms": ratio_or_nan(se_t, 2.0 * den2[i]),
               ratio_col: float(r[ratio_col])}
        if gaps and i + 1 < len(order):
            dq = Q[:, i] - Q[:, i + 1]
            vtg, vmg = strat_var(U[:, i] - U[:, i + 1], 4.0 * dq * dq, strata)
            gap = float(den2[i] - den2[i + 1])
            se_tg, se_mg = sqrt_or_nan(vtg), sqrt_or_nan(vmg)
            share_g = ratio_or_nan(vmg, vtg)
            v_rows = max(0.0, vtg - vmg) if vtg == vtg and vmg == vmg else nan   # 간격 분산의 행 표본 몫(nsamples 로 안 줄어듦)
            k_need = k_need_to_separate(gap, v_rows, vmg)
            if not se_tg == se_tg:
                verdict = None                                         # SE 를 못 잼(행이 모자람)
            elif gap > 0 and gap >= SEP_SE * se_tg:
                verdict = "separate"
            elif k_need <= K_MAX:
                verdict = "raise_nsamples"
            else:
                verdict = "tie"
            if verdict is not None:
                cnt[verdict] += 1
            rec.update({"gap_den2_to_next": gap, "se_mc_gap_to_next": se_mg, "se_total_gap_to_next": se_tg,
                        "se_rows_gap_to_next": sqrt_or_nan(v_rows), "mc_share_gap": share_g,
                        "gap_over_se_total": ratio_or_nan(gap, se_tg), "k_need_to_separate": k_need,
                        "verdict_to_next": verdict})
        recs.append(rec)

    def mx(k):
        v = [x[k] for x in recs if x[k] == x[k]]
        return max(v) if v else nan

    outd = {"rank_col": rank_col, "value_col": value_col, "top": top, "n_rows": len(recs),
            "max_rel_se_mc_rms": mx("rel_se_mc_rms"), "max_rel_se_total_rms": mx("rel_se_total_rms"),
            "strata": [{"N": int(N_h), "n": int(n_h), "rows_given": int(np.asarray(msk).sum()),
                        "census": bool(n_h >= N_h)} for msk, N_h, n_h in strata], "rows": recs}
    if gaps:
        k_raise = [x["k_need_to_separate"] for x in recs if x.get("verdict_to_next") == "raise_nsamples"]
        outd.update({"n_neighbor_pairs": max(0, len(recs) - 1), "n_separate": cnt["separate"],
                     "n_raise_nsamples": cnt["raise_nsamples"], "n_tie": cnt["tie"],
                     **{f"pairs_{k}": [f"{x[rank_col]}·{x[rank_col] + 1}" for x in recs if x.get("verdict_to_next") == k]
                        for k in ("raise_nsamples", "tie")},
                     "k_max": K_MAX, "max_k_need_raise": max(k_raise) if k_raise else nan})
    return outd


def agg(phi, keys):
    """칸 → 묶음 합(SHAP 은 더하면 그 묶음 기여). keys[i] = 칸 i 의 묶음. 돌려줌 = (묶음 이름(처음 나온 순), (N, K))."""
    import numpy as np

    names = list(dict.fromkeys(keys))
    pos = {n: i for i, n in enumerate(names)}
    out = np.zeros((phi.shape[0], len(names)))
    for i, k in enumerate(keys):
        out[:, pos[k]] += phi[:, i]
    return names, out


def norm_sv(sv, shapes):
    """shap 출력 → 입력마다 (n, …) float64. 0.54 꼴 = 입력마다 배열 끝에 출력 축(크기 1). 옛 꼴(출력 목록 안 입력 목록)도 받음."""
    import numpy as np

    if isinstance(sv, list) and len(sv) == 1 and isinstance(sv[0], (list, tuple)):
        sv = sv[0]
    if not isinstance(sv, (list, tuple)) or len(sv) != len(shapes):
        cm.die(f"SHAP 출력 꼴이 예상과 다름: {type(sv).__name__}")
    out = []
    for a, shp in zip(sv, shapes, strict=True):
        a = np.asarray(a, dtype=np.float64)
        if a.shape == tuple(shp) + (1,):
            a = a[..., 0]
        if a.shape != tuple(shp):
            cm.die(f"SHAP 출력 모양 {a.shape} ≠ {tuple(shp)}")
        out.append(a)
    return out


def reduce_phi(ps, pst, pe, off):
    """x_seq (n, W, C)·x_static (n, S)·임베딩 (n, E) SHAP → (칸별 (n, C + S + 4), 시점별 (n, W), 합 (n,)).
    x_seq 축 1 = 시점(0 = S … W−1 = E — windows.py:10), 축 2 = 채널(inputs.py:715·894): 칸별 = 시점 합(축 1),
    시점별 = 채널 합(축 2). 범주 j = 임베딩 칸 off[j]:off[j+1] 합. 칸 순서 = columns_refit.json. (선형 — 표집 오차 e 에도 씀)"""
    import numpy as np

    ch = ps.sum(axis=1)
    tm = ps.sum(axis=2)
    cat = np.stack([pe[:, off[j]:off[j + 1]].sum(axis=1) for j in range(len(off) - 1)], axis=1)
    cols = np.concatenate([ch, pst, cat], axis=1)
    total = ps.sum(axis=(1, 2)) + pst.sum(axis=1) + pe.sum(axis=1)
    return cols, tm, total


def make_wrapper(net):
    import torch
    from torch import nn

    class LSTMLogit(nn.Module):
        """_RNNNet.forward(lst/models_dl.py:604-609)와 같은 계산 — 범주 자리에 CatEmbedding 출력(연속값)을 받음.
        출력 = 로짓 (B, 1)(sigmoid 전, squeeze 안 함 — shap 은 outputs[:, i] 를 씀)."""

        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, x_seq, x_static, e_cat):
            n = self.inner
            _, hn = n.rnn(x_seq)
            h = (hn[0] if isinstance(hn, tuple) else hn)[-1]
            z = torch.cat([n.drop(h), x_static, e_cat], dim=1)   # 원래 = cat([h, cat([x_static, 임베딩])]) — 같은 값·순서
            z = n.drop(n.head[1](n.head[0](z)))
            return n.head[2](z)

    return LSTMLogit(net)


def make_explainer(shap, wrapper, background, batch_size: int, backend):
    """shap.GradientExplainer(expected gradients) — 배경 = [x_seq, x_static, 범주 임베딩] 배경 행(원문 md5 가 묶음 서명에 들어감)."""
    with backend():
        return shap.GradientExplainer(wrapper, background, batch_size=batch_size, local_smoothing=0)


def explain_chunk(explainer, xs, xst, e, a: int, b: int, half: int, rseed0: int, shapes, backend, off, wts,
                  ypos) -> dict:
    """행 a~b−1 을 nsamples/2(= half) 씩 두 번(rseed0, rseed0 + 1) 설명 → 묶음 파일에 쓸 배열들.
    φ = 두 반쪽 평균(nsamples 전부), e = 차이/2(φ 의 표집 오차와 분산이 같음). 채널 × 시점 e² 는 가중 합(noise_seq_wsq)과
    검출 쌍만의 합(noise_seq_pos_sq — ypos = 검출 쌍 1·불검출 0)으로만 남김(쌍별 e 는 너무 큼). 원문 md5 가 묶음 서명에 들어감."""
    import numpy as np

    halves = []
    for k_h in range(2):
        with backend():
            sv = explainer.shap_values([xs[a:b], xst[a:b], e[a:b]], nsamples=half, rseed=rseed0 + k_h)
        halves.append(norm_sv(sv, shapes(b - a)))
        del sv
    (ps1, pst1, pe1), (ps2, pst2, pe2) = halves
    ps, pst, pe = (ps1 + ps2) / 2, (pst1 + pst2) / 2, (pe1 + pe2) / 2
    es, est, ee = (ps1 - ps2) / 2, (pst1 - pst2) / 2, (pe1 - pe2) / 2
    cols_c, tm_c, tot_c = reduce_phi(ps, pst, pe, off)
    ncols_c, ntm_c, ntot_c = reduce_phi(es, est, ee, off)
    es2 = es * es
    return {"phi_cols": cols_c, "phi_time": tm_c, "phi_emb": pe, "phi_seq": ps.astype(np.float32), "total": tot_c,
            "noise_cols": ncols_c, "noise_time": ntm_c, "noise_total": ntot_c,
            "noise_seq_wsq": np.einsum("n,nwc->wc", wts[a:b], es2),
            "noise_seq_pos_sq": np.einsum("n,nwc->wc", np.asarray(ypos[a:b], dtype=np.float64), es2),
            "rseed": np.array([rseed0, rseed0 + 1], dtype=np.int64)}


def arrays_md5(*arrs) -> str:
    """배열들의 자료형·모양·바이트 md5(묶음 서명용 — SHAP 이 설명하는 입력 그 자체)."""
    import numpy as np

    h = hashlib.md5()
    for x in arrs:
        x = np.ascontiguousarray(x)
        h.update(f"{x.dtype.str}|{x.shape}|".encode("ascii"))
        h.update(memoryview(x).cast("B"))
    return h.hexdigest()


def compute_code_md5() -> str:
    """SHAP 값을 정하는 함수들의 원문 md5(묶음 서명용 — 요약·쓰기 코드를 고쳐도 끝난 묶음은 그대로 씀)."""
    import inspect

    src = "\n".join(inspect.getsource(f) for f in (make_wrapper, make_explainer, explain_chunk, norm_sv, reduce_phi))
    return hashlib.md5(src.encode("utf-8")).hexdigest()


def check_net(net, S: int, emb_dims) -> None:
    from torch import nn

    bad = []
    if type(net).__name__ != "_RNNNet":
        bad.append(f"모델 몸통 {type(net).__name__}")
    if not isinstance(net.rnn, nn.LSTM) or net.rnn.num_layers != 1 or not net.rnn.batch_first:
        bad.append("RNN 이 1층 batch_first LSTM 이 아님")
    if not isinstance(net.drop, nn.Identity):
        bad.append("dropout 있음(기본 판은 0)")
    if net.tail.static_dim != S or net.tail.cat is None:
        bad.append("정적·범주 갈래 모양")
    elif [int(e.embedding_dim) for e in net.tail.cat.embs] != list(emb_dims):
        bad.append(f"임베딩 차원 {[e.embedding_dim for e in net.tail.cat.embs]} ≠ {list(emb_dims)}")
    if net.head[0].in_features != net.rnn.hidden_size + S + sum(emb_dims):
        bad.append("머리 입력 폭")
    if bad:
        cm.die("모델 구조 점검 실패: " + "; ".join(bad))


def column_info(columns, prep, rg) -> list:
    """칸(194)마다 소속: 등록부 칼럼(lst/registry.py:350-362)이면 단위(= 변수)·그룹·ID 그대로, '<칼럼>__na' 는 원 칼럼 소속
    (lst/importance.py:251-258 과 같은 규칙). 후보 아님 칸: g_div50 = 'TIME', src_route01·ov_struct_na = 'CAT5' 의 src_route
    (같은 값 칸 — 해외 여부로 합침), x_cat 4 = 'CAT5'(registry 구현 세부 (a)). unit_kind = 등록부 단위 종류(window·anom·spi·table)."""
    lookup = {c.name: c for c in list(prep.seq_cols) + list(prep.st_cols)}
    kinds = {u.name: u.kind for u in prep.spec.units()}
    na = rg.NA_SUFFIX
    out = []
    for full in columns:
        block, name = full.split(":", 1)
        is_ind = name.endswith(na) and name[: -len(na)] in lookup
        base = name[: -len(na)] if is_ind else name
        c = lookup.get(base)
        if c is not None:
            r = {"variable": c.unit, "unit_no": c.unit_no, "group": c.group, "group_no": c.group_no, "id": c.id,
                 "candidate": True, "source": c.source, "unit_kind": kinds.get(c.unit)}
        elif block == "x_static" and name == "g_div50":
            r = {"variable": "g", "unit_no": None, "group": "h·g: g(= d − E)", "group_no": None, "id": "TIME",
                 "candidate": False, "source": "g", "unit_kind": None}
        elif block == "x_static" and name in ("src_route01", rg.STRUCT_COLUMN):
            r = {"variable": "src_route", "unit_no": None, "group": "범주 5: src_route(해외 여부)", "group_no": None,
                 "id": "CAT5", "candidate": False, "source": "src_route", "unit_kind": None}
        elif block == "x_cat" and name in rg.CAT4_DL:
            r = {"variable": name, "unit_no": None, "group": f"범주 5: {name}", "group_no": None, "id": "CAT5",
                 "candidate": False, "source": name, "unit_kind": None}
        else:
            cm.die(f"칸 소속을 못 정함: {full}")
        out.append({"column": full, "block": block, "name": name, "base": base, "is_indicator": bool(is_ind), **r})
    return out


# ================================================================ 이름표(출처 문구 그대로)
def load_labels(code_root: Path):
    """이름표 출처: 기상 19 = lst/kweather.py VARIABLES(ko·unit), 리서치 변수 = scripts/s_final.py RESEARCH_REF,
    ID = scripts/s_final.py ID_SOURCE. s_final.py 는 실행하지 않고 글자만 읽음(ast.literal_eval). 못 읽으면 빈 dict."""
    from lst import kweather as kw

    wx = {str(d["var"]): (str(d["ko"]), str(d.get("unit") or "")) for d in kw.VARIABLES}
    found = {"RESEARCH_REF": {}, "ID_SOURCE": {}}
    p = Path(code_root) / "scripts" / "s_final.py"
    if p.is_file():
        for node in ast.parse(p.read_text(encoding="utf-8")).body:
            if (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id in found):
                try:
                    found[node.targets[0].id] = dict(ast.literal_eval(node.value))
                except (ValueError, TypeError, SyntaxError):
                    pass
    return wx, found["RESEARCH_REF"], found["ID_SOURCE"]


def label_of(name: str, wx: dict, ref: dict) -> tuple:
    """내부 이름(변수·채널·칼럼) → (이름표, 단위, 이름표 출처). 출처 문구를 잇기만 함 — 없으면 NO_LABEL."""
    def wxl(v):
        if v in wx:
            return wx[v]
        if v == "wind_dir" and "wind_dir_sin" in wx and "wind_dir_cos" in wx:
            return f"{wx['wind_dir_sin'][0]}·{wx['wind_dir_cos'][0]}", wx["wind_dir_sin"][1]
        return None

    hit = wxl(name)
    if hit:
        return hit[0], hit[1], "lst/kweather.py VARIABLES"
    m_ = re.fullmatch(r"(.+)_anom(\d*)", name)
    if m_ and wxl(m_.group(1)):
        ko, unit = wxl(m_.group(1))
        n_ma = f"(n_ma {m_.group(2)})" if m_.group(2) else ""
        return f"{ko} 이동평균 차감{n_ma}", unit, "lst/kweather.py VARIABLES + lst/registry.py 차감(anom) 단위"
    if name in ref:
        lit, page, desc = ref[name]
        return str(desc), "", f"scripts/s_final.py RESEARCH_REF({lit}, {page})"
    return NO_LABEL, "", ""


def column_label(r: dict, wx: dict, ref: dict) -> tuple:
    if r["block"] == "x_static" and r["name"] == "g_div50":
        return "g ÷ 50", "", "lst/registry.py dl_fixed_static"
    if r["block"] == "x_static" and r["name"] == "src_route01":
        return "src_route(0/1)", "", "lst/registry.py dl_fixed_static"
    if r["block"] == "x_static" and r["name"] == "ov_struct_na":
        return "'해외 구조적 결측' 칼럼", "", "lst/registry.py 구현 세부 (f)"
    if r["block"] == "x_cat":
        return NO_LABEL, "", ""
    lab, unit, src = label_of(r["base"], wx, ref)
    if r["is_indicator"] and lab != NO_LABEL:
        return f"{lab} — 결측 표시(__na)", "0/1", src
    return lab, unit, src


def drop_chunks(chunk_dir: Path, out: Path) -> None:
    """끝난 뒤 묶음 파일(chunks/)을 지움 — --out 아래 이 스크립트가 만든 폴더만."""
    chunk_dir = Path(chunk_dir)
    if chunk_dir.name != "chunks" or Path(out) not in chunk_dir.parents:
        cm.die(f"지울 묶음 폴더가 --out/…/chunks 가 아님: {cm.tilde(chunk_dir)}")
    if chunk_dir.is_dir():
        n = sum(1 for _ in chunk_dir.glob("chunk_*.npz"))
        shutil.rmtree(chunk_dir)
        cm.log(f"묶음 파일 {n}개(chunks/) 지움 — 같은 값이 최종 파일에 있음(남기려면 --keep-chunks)")


def value_table(raw, Xd, prep, rg, C: int, ncol: int, ph_seq=None):
    """칸 값(원 단위 (n, ncol) — values_raw 규칙: x_seq 값 채널 = 값 있는 날 60일 평균, x_seq __na 채널 = 60일 중 결측 비율,
    x_static = 원 단위(g_div50 → g 일수, src_route01·ov_struct_na → 해외 0/1, __na·원핫 → 0/1), x_cat = NaN)과 x_seq 칸 j 의
    방향용 값 4가지(seq_dir_values — ph_seq(그 행들의 시점별 SHAP)가 없으면 phiw = NaN). 표본 쌍과 배경 행에 같이 씀."""
    import numpy as np

    n = Xd["x_seq"].shape[0]
    nv = len(prep.seq_cols)
    vals = np.full((n, ncol), np.nan)
    dcols = {}
    zeros = None
    for j in range(C):
        xv = raw.seq[:, :, j] if j < nv else Xd["x_seq"][:, :, j]   # 값 채널 = 원 단위, 결측 표시 채널 = 0/1
        if ph_seq is None:
            if zeros is None:
                zeros = np.zeros(xv.shape)
            ph = zeros                                               # |SHAP| 0 → phiw 는 NaN
        else:
            ph = ph_seq[:, :, j]
        dcols[j] = seq_dir_values(xv, ph)
        vals[:, j] = dcols[j]["mean60"]                              # x_seq 칸 값 = 60일 평균(예전 그대로)
    st_pos = {nm: k for k, nm in enumerate(raw.static_names)}
    for k, nm in enumerate(prep.static_names):
        if nm == "g_div50":
            vals[:, C + k] = raw.g.astype(np.float64)                # g 일수(= d − E)
        elif nm in ("src_route01", rg.STRUCT_COLUMN):
            vals[:, C + k] = raw.overseas.astype(np.float64)         # 해외 = 1
        elif nm in st_pos:
            vals[:, C + k] = raw.static[:, st_pos[nm]].astype(np.float64)
        else:
            vals[:, C + k] = Xd["x_static"][:, k].astype(np.float64)  # 결측 표시 칸(0/1)
    return vals, dcols


def check_raw(raw, prep, n: int, W: int, what: str) -> None:
    """원 단위 입력(build_dl_raw)이 전처리기 칼럼·모양과 맞는지."""
    nv = len(prep.seq_cols)
    if raw.seq_names != [c.name for c in prep.seq_cols] or raw.static_names != [c.name for c in prep.st_cols]:
        cm.die(f"{what}: 원 단위 입력 칼럼이 전처리기와 다름")
    if list(prep.seq_channel_names[:nv]) != list(raw.seq_names) or raw.seq.shape != (n, W, nv):
        cm.die(f"{what}: x_seq 값 채널(앞 {nv}개) 이름·모양이 원 단위 입력과 다름")


def missing_columns_info(prep) -> dict:
    """결측 표시(__na) 칸이 없는 값 칸 목록(이 판 전처리기 그대로) — 그 칸은 결측이 값 0(표준화 뒤 = 학습 평균)으로만 들어가
    그 칸·변수 SHAP 에 섞임. 구조적 결측 칸은 __na 칸이 있어도 해외 행의 __na 를 0 으로 둠."""
    seq_cols, st_cols = list(prep.seq_cols), list(prep.st_cols)
    return {
        "x_seq_value_channels_without_na": [c.name for c, m_ in zip(seq_cols, prep.seq_ind, strict=True) if not m_],
        "x_static_numeric_without_na": [c.name for c, m_, nm in zip(st_cols, prep.st_ind, prep.st_num, strict=True)
                                        if nm and not m_],
        "structural_x_seq": [c.name for c in seq_cols if c.structural],
        "structural_x_static": [c.name for c in st_cols if c.structural],
        "rule": "__na 칸이 없는 값 칸(x_seq_value_channels_without_na·x_static_numeric_without_na)은 결측이 값 0(표준화 뒤 = "
                "학습 평균 — lst/inputs.py:767-772·889·911-912)으로만 들어가 그 칸·변수 SHAP 에 섞임(해외 행뿐 아니라 국내 결측 "
                "행도). 구조적 결측(structural_*) 칸은 __na 칸이 있으면 해외 행의 __na 를 0 으로 둠(lst/inputs.py:893·917). "
                "칸별 값 있는 비율 = summary_columns 의 w_share_with_value(x_static = 원 단위 값, x_seq = 마지막 7일 기준)"}


def probe_noise_summary(chunk_dir, n_chunks: int, info, w, y, ratio_min: float, pd, strata, strata_pos=None,
                        top: int = TOP_CHECK) -> dict:
    """시간 재기(probe) 묶음으로 변수별 표집 오차 어림 — 본 실행 전에 미리 봄. 행은 표본에서 무작위로 뽑아(h 1~60·검출·불검출
    섞임) 본 실행과 같은 가중치로 평균. 보고용 순위 상위 top 변수(가중 — strata, 검출 쌍만 — strata_pos)의 오차 뺀 RMS 상대
    SE 두 가지(rank_precision — 층의 N_h·n_h = 본 실행 층 크기, 층마다 평균·분산만 이 행들에서 재서 본 실행 크기로 어림):
    rel_se_mc_rms_scaled(nsamples 몫 — 행·배경 고정)·rel_se_total_rms_scaled(행 표본 포함). 배경 행 뽑기 몫은 빠짐. 이웃 간격
    판정은 본 실행에서(행이 적어 den2·간격 자체가 흔들림)."""
    import numpy as np

    pc_, nc_ = [], []
    for ci in range(n_chunks):
        with np.load(Path(chunk_dir) / f"chunk_{ci:04d}.npz", allow_pickle=False) as z:
            pc_.append(z["phi_cols"])
            nc_.append(z["noise_cols"])
    keys = [r["variable"] for r in info]
    names, pv = agg(np.concatenate(pc_), keys)
    _, nv_ = agg(np.concatenate(nc_), keys)
    y = np.asarray(y)
    w = np.asarray(w, dtype=np.float64)
    df = ranked(stats_rows(pv, [{"variable": v} for v in names], w, y, noise=nv_, ratio_min=ratio_min), pd)
    head = df[df["rank_denoised"].astype("float64").le(top)]     # 보고용 순위 상위(순위 없는 줄 = 오차뿐 — 빼고)

    def scaled(prec):               # 본 실행 크기로 어림한 칸은 이름에 _scaled
        recs = []
        for rr in prec["rows"]:
            rec = {k: v for k, v in rr.items()
                   if k not in ("se_mc_den2", "rel_se_mc_rms", "se_total_den2", "rel_se_total_rms")}
            rec.update({"se_mc_den2_scaled": rr["se_mc_den2"], "rel_se_mc_rms_scaled": rr["rel_se_mc_rms"],
                        "se_total_den2_scaled": rr["se_total_den2"], "rel_se_total_rms_scaled": rr["rel_se_total_rms"]})
            recs.append(rec)
        return recs

    prec = rank_precision(df, names, pv, nv_, strata, top, gaps=False)
    pm = y == 1
    prec_p = (rank_precision(df, names, pv[pm], nv_[pm], strata_pos, top, rank_col="rank_pos_denoised",
                             value_col="pos_rms_shap_denoised", ratio_col="pos_noise_ratio", gaps=False)
              if strata_pos is not None and pm.any() else None)
    return {"rows": int(y.size), "n_pos_rows": int(pm.sum()), "n_variables": int(len(df)),
            "n_variables_noise_ok": int(df["noise_ok"].sum()), "noise_ratio_min": ratio_min,
            "top": top, "scaled_to_strata": prec["strata"],
            "max_rel_se_mc_rms_scaled": prec["max_rel_se_mc_rms"],
            "max_rel_se_total_rms_scaled": prec["max_rel_se_total_rms"], "top_by_rank_denoised": scaled(prec),
            "max_rel_se_total_rms_scaled_pos": prec_p["max_rel_se_total_rms"] if prec_p else None,
            "top_by_rank_pos_denoised": scaled(prec_p) if prec_p else None,
            "n_top_noise_ratio_lt_min": int((head["noise_ratio"] < ratio_min).sum()),
            "rule": f"보고용 순위 상위 {top} 변수(rank_denoised·검출 쌍만 rank_pos_denoised)의 오차 뺀 RMS 가 본 실행에서 흔들릴 "
                    "크기의 어림(상대 SE — 본 실행 층 크기로 어림): rel_se_mc_rms_scaled = nsamples 몫(행·배경 고정), "
                    "rel_se_total_rms_scaled = 행 표본 포함(불검출 쌍 뽑기 몫 + nsamples 몫). 배경 행 뽑기 몫은 빠짐. "
                    "nsamples 를 올려 다시 돌릴지는 본 실행 뒤 noise.top20_rank_precision·top20_rank_pos_precision 의 "
                    "verdict_to_next·k_need_to_separate 로 봄 — 여기 값은 미리 보기. n_top_noise_ratio_lt_min(noise_ratio < "
                    f"{ratio_min} 인 수)은 참고만(순위 정밀도를 재지 않음)"}


def main_run_check(main_meta, sig: dict) -> tuple:
    """고른 쌍(pairs) 실행이 본 실행과 같은 모델·전처리기·배경인지 — 본 실행 shap_meta.json 의 shap.signature 를 지금 서명과
    대조. 돌려줌 = (다른 칸 목록(MAIN_SIG_KEYS 중 — 있으면 멈춤), 기록 dict). 파일이 없거나 못 읽으면 다른 칸 없음·checked False."""
    if main_meta is None or not Path(main_meta).is_file():
        return [], {"checked": False, "main_meta": cm.tilde(main_meta) if main_meta is not None else None,
                    "note": "본 실행 shap_meta.json 없음 — 배경·모델이 본 실행과 같은지 대조 못 함"}
    try:
        mm = json.loads(Path(main_meta).read_text(encoding="utf-8"))
        msig = (mm.get("shap") or {}).get("signature") or {}
    except (OSError, ValueError, AttributeError):
        return [], {"checked": False, "main_meta": cm.tilde(main_meta), "note": "본 실행 shap_meta.json 을 못 읽음"}
    diff = [k for k in MAIN_SIG_KEYS if msig.get(k) != sig.get(k)]
    other = [k for k in ("compute_code_md5", "device", "torch", "shap", "batch_size") if msig.get(k) != sig.get(k)]
    return diff, {"checked": True, "main_meta": cm.tilde(main_meta), "compared": list(MAIN_SIG_KEYS),
                  "different": diff, "other_different": other,
                  "main_base_value_logit": (mm.get("background") or {}).get("base_value_logit")}


def import_shap(pylib):
    if pylib is None:
        import shap
        return shap
    return _import_shap_from(pylib)


def _import_shap_from(pylib: Path):
    """pylib 을 sys.path 맨 뒤에 붙여 shap 을 부름(venv 의 numpy·torch 등이 먼저 — pylib 은 --no-deps 설치)."""
    if not pylib.is_dir():
        cm.die(f"pylib 없음: {cm.tilde(pylib)}")
    if str(pylib) not in sys.path:
        sys.path.append(str(pylib))
    try:
        import shap
    except ImportError as e:
        cm.die(f"shap 을 못 부름({e}) — run_all.sh 설치 단계(logs/shap_install.log) 확인")
    sf = getattr(shap, "__file__", None)            # 이름만 같은 폴더(이름공간 패키지)를 잡으면 __file__ 이 없음
    if not sf:
        cm.die(f"pylib 에서 shap 을 못 찾음(이름만 같은 폴더를 부름: {cm.tilde(list(getattr(shap, '__path__', [])))})")
    pre = Path(sys.prefix).resolve()
    for name in ("numpy", "scipy", "pandas", "sklearn", "torch"):
        mod = sys.modules.get(name)
        mf = getattr(mod, "__file__", None) if mod is not None else None
        if mod is not None and (not mf or not Path(mf).resolve().is_relative_to(pre)):
            cm.die(f"{name} 가 venv 가 아닌 곳에서 옴({cm.tilde(mf)}) — pylib 에 의존 패키지가 깔렸는지 확인")
    if not Path(sf).resolve().is_relative_to(pylib):
        cm.die(f"shap 이 pylib 이 아닌 곳에서 옴: {cm.tilde(sf)}")
    return shap


def pick_pairs(path: Path, keys_pop, h_pop):
    """--pairs-file(csv·parquet, 칸 lims_data_key·h) → test 채점 모집단(덜 찬 달 제외) 안의 위치. 없거나 겹치면 멈춤."""
    import numpy as np
    import pandas as pd

    if path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path, dtype={"lims_data_key": str}, encoding="utf-8-sig")
    if not {"lims_data_key", "h"} <= set(df.columns) or df.empty:
        cm.die("--pairs-file 에 lims_data_key·h 칸과 행이 있어야 함")
    k = df["lims_data_key"].astype(str).to_numpy()
    hv = pd.to_numeric(df["h"], errors="coerce")
    if hv.isna().any() or (hv % 1 != 0).any():
        cm.die("--pairs-file 의 h 는 정수여야 함")
    hv = hv.to_numpy().astype(np.int64)
    want = pd.MultiIndex.from_arrays([k, hv])
    if want.duplicated().any():
        cm.die("--pairs-file 에 같은 쌍(lims_data_key·h)이 두 번 이상 있음")
    pop = pd.MultiIndex.from_arrays([np.asarray(keys_pop).astype(str), np.asarray(h_pop).astype(np.int64)])
    loc = pop.get_indexer(want)
    if (loc < 0).any():
        cm.die(f"--pairs-file 의 쌍 {int((loc < 0).sum())}개가 test 채점 모집단(덜 찬 달 제외)에 없음")
    return loc.astype(np.int64)


# ================================================================ 본체
def main(argv=None) -> int:
    args = parse_args(argv)
    for nm in ("n_neg", "nsamples", "chunk", "batch_size"):
        if getattr(args, nm) < 1:
            cm.die(f"--{nm.replace('_', '-')} ≥ 1")
    if args.nsamples < 2 or args.nsamples % 2:
        cm.die(f"--nsamples 는 2 이상 짝수(반씩 두 번 계산해 표집 오차를 잼): {args.nsamples}")
    if args.n_pos < 0 or args.n_bg < 2 or not 1 <= args.torch_threads <= cm.THREADS or args.probe < 0:
        cm.die(f"--n-pos ≥ 0(0 = 전부), --n-bg ≥ 2, --torch-threads 1~{cm.THREADS}, --probe ≥ 0")
    if not args.noise_ratio_min > 0 or not 0 < args.pred_logit_tol <= PRED_LOGIT_TOL_MAX:
        cm.die(f"--noise-ratio-min > 0, --pred-logit-tol 0 초과 {PRED_LOGIT_TOL_MAX} 이하(대조를 사실상 끄지 못하게): "
               f"{args.noise_ratio_min}·{args.pred_logit_tol}")
    if args.pairs_file and args.probe:
        cm.die("--pairs-file 과 --probe 는 같이 쓰지 않음")
    if args.main_meta and not args.pairs_file:
        cm.die("--main-meta 는 --pairs-file 과 같이만 씀")
    if args.pred_logit_tol > PRED_LOGIT_TOL_DEFAULT:
        cm.log(f"[주의] --pred-logit-tol {args.pred_logit_tol}(기본 {PRED_LOGIT_TOL_DEFAULT} 보다 큼) — shap_meta.json "
               "pred_check.tol_differs_from_default 에 남김")
    P = cm.resolve_paths(args)
    pylib = Path(args.pylib).expanduser().resolve() if args.pylib else None
    pred_dir = Path(args.pred_dir).expanduser().resolve() if args.pred_dir else None
    pairs_file = Path(args.pairs_file).expanduser().resolve() if args.pairs_file else None
    main_meta = Path(args.main_meta).expanduser().resolve() if args.main_meta else None
    if pairs_file is not None and not pairs_file.is_file():
        cm.die(f"--pairs-file 없음: {cm.tilde(pairs_file)}")
    scripts = cm.scripts_md5(HERE)
    code_md5_start = compute_code_md5()           # 계산 함수 원문 md5 — 지금(시작 때) 잼(뒤에 파일이 바뀌어도 이 값을 씀)
    cm.bootstrap(P.code_root)

    import gc

    import numpy as np
    import pandas as pd
    import torch

    from lst import evaluate as ev
    from lst import folds as fd
    from lst import inputs as ip
    from lst import models_dl as md
    from lst import registry as rg
    from lst import resources as rs
    from lst import runner as rn
    from lst import wiring as wr
    from lst.paths import resolve

    shap = import_shap(pylib)
    nan = float("nan")
    rmin = args.noise_ratio_min
    t_all = time.time()
    secs = {}
    out = P.out
    probe = args.probe > 0
    work = out / "probe" if probe else out
    chunk_dir = work / "chunks"
    if not probe and not args.overwrite:          # 긴 계산 전에 덮어쓰기 막기
        have = [n for n in FINAL_FILES if (out / n).exists()]
        if have:
            cm.die(f"이미 있는 출력(바꿔 쓰려면 --overwrite): {have}")
    if args.fresh and chunk_dir.exists():
        if out not in chunk_dir.parents:
            cm.die("묶음 폴더가 --out 밖")
        shutil.rmtree(chunk_dir)
    chunk_dir.mkdir(parents=True, exist_ok=True)
    rs.check_resources(out)
    meta = {"what": "최종 모델(model_refit) test 쌍 표본 SHAP — shap.GradientExplainer(expected gradients), 로짓 기준",
            "started": cm.now(), "paths": {**cm.paths_info(P), "pylib": cm.tilde(pylib) if pylib else None,
                                           "pred_dir": cm.tilde(pred_dir) if pred_dir else None,
                                           "pairs_file": cm.tilde(pairs_file) if pairs_file else None,
                                           "main_meta": cm.tilde(main_meta) if main_meta else None},
            "scripts": {"dir": cm.tilde(HERE), "md5": scripts},
            "args": {k: v for k, v in vars(args).items() if k not in ("vdir", "out", "code_root", "config",
                                                                      "inputs_root", "data_root", "pylib", "pred_dir",
                                                                      "pairs_file", "main_meta")}}

    # ------------------------------------------------------------ 판 기록 대조·자료
    spec, run_meta, meta["run"] = cm.check_run(P, args.expect_spec_md5, args.expect_code_md5)
    cfg = cm.load_cfg(P, spec, args.expect_config_md5)
    meta["run"]["config_md5"] = cm.file_md5(P.config)  # 설정 파일 md5(load_cfg 가 기대값과 대조함)
    cm.log(f"판 {spec.name}: 판 설정 md5·code_md5·설정 파일 md5 대조 통과. 입력 파일 md5 대조 …")
    meta["inputs_md5"] = cm.check_input_md5(P, cfg, run_meta)
    samples_path = resolve(P.inputs_root, cfg["samples"])
    inc_path = resolve(P.inputs_root, cfg["incomplete_months"])
    samples = ev.SampleTable.read(samples_path)
    torch.set_num_threads(args.torch_threads)
    meta["env"] = {**cm.env_info(), "torch_threads": torch.get_num_threads(), "shap": shap.__version__}
    if args.device == "cuda":
        meta["gpu"] = cm.gpu_setup(args.gpu_fraction, args.min_free_gib)
    dev = torch.device(args.device)
    t0 = time.time()
    cm.log("자료 묶음(context) 읽기 …")
    w = cm.load_context(P, cfg)
    vs = wr.version_spec(spec)
    asm = cm.make_asm(w, vs, P.vdir, "refit")
    prep = asm.prep
    model = cm.load_model(P.vdir, "refit", args.device, asm, spec)
    net = model.net
    net.eval()
    ap_ = rn.read_json(P.vdir / "applied_params_refit.json")
    emb_dims = [int(x) for x in ap_["emb_dims"]]
    W, C, S = int(model.dims["W"]), int(model.dims["C"]), int(model.dims["S"])
    check_net(net, S, emb_dims)
    off = [int(x) for x in np.cumsum([0] + emb_dims)]           # [0, 9, 59, 86, 136]
    columns = list(asm.columns)                                 # = columns_refit.json(make_asm 이 대조)
    if len(columns) != C + S + len(emb_dims) or columns[C + S:] != [f"x_cat:{c}" for c in rg.CAT4_DL]:
        cm.die("칸 목록이 x_seq C + x_static S + x_cat 4 꼴이 아님")
    info = column_info(columns, prep, rg)
    wx_lab, ref_lab, id_src = load_labels(P.code_root)
    meta["missing_columns"] = missing_columns_info(prep)       # __na 칸이 없는 값 칸(결측이 값 0 으로만 들어감)
    thr = float(rn._load_scores(P.vdir / "cv_scores.json")["threshold"]["threshold"])
    if not 0 < thr < 1:
        cm.die(f"cv_scores.json 판정 기준값이 (0, 1) 밖: {thr}")
    meta["threshold"] = {"prob": thr, "logit": math.log(thr) - math.log1p(-thr),
                         "from": "판 폴더 cv_scores.json threshold.threshold — test 점수 채점에 쓴 판정 기준값"
                                 "(lst/runner.py:1794-1800). 폭포 그림 기준선은 logit(로짓 단위)"}
    secs["context_model"] = round(time.time() - t0, 1)

    # ------------------------------------------------------------ test 모집단(채점 쌍 − 덜 찬 달)·표본
    t0 = time.time()
    permit = ev.report_permit(cm.PERMIT_STAGE, "report_1118 SHAP — 최종 모델 설명용 test 쌍 표본(검출·불검출 층) 뽑기, "
                                               "재학습 없음")
    meta["test_permit"] = cm.permit_info(permit)       # test 정답 열람 기록(단계·이유·시각)
    truth = ev.TestTruth.load(samples_path, permit)
    inc = ev.load_incomplete(inc_path)
    pos_l, h_l = [], []
    for h, idx in fd.iter_scoring_pairs_by_h(samples.d_days, fd.SPLITS["refit"]):
        if idx.size:
            pos_l.append(idx)
            h_l.append(np.full(idx.size, h, np.int16))
    pos_all = np.concatenate(pos_l)
    h_all = np.concatenate(h_l)
    n_scored = int(pos_all.size)
    if n_scored != samples.expected_pairs("refit") or n_scored != int(run_meta["timings"]["refit"]["n_pairs"]):
        cm.die(f"test 채점 쌍 수 {n_scored} 가 기록과 다름")
    bad = fd.incomplete_pair_mask(samples.d_days[pos_all], samples.src_route[pos_all], inc)
    pos_all, h_all = pos_all[~bad], h_all[~bad]
    y_all = truth.y_for(samples.keys[pos_all])
    ts = rn.read_json(P.vdir / "test_scores.json")
    if (pos_all.size != ts["report"]["n_pairs"] or int(y_all.sum()) != ts["report"]["n_pos"]
            or int(bad.sum()) != ts["incomplete"]["n_pairs"]):
        cm.die(f"test 모집단 {pos_all.size}쌍·검출 {int(y_all.sum())}·덜 찬 달 {int(bad.sum())} 이 test_scores.json 과 다름")
    ipos, ineg = np.flatnonzero(y_all == 1), np.flatnonzero(y_all == 0)
    if pairs_file is not None:                                  # 고른 쌍만(개별 쌍 그림용) — 가중치 1
        sel = pick_pairs(pairs_file, samples.keys[pos_all], h_all)
        k_pos = int(y_all[sel].sum())
        k_neg = int(sel.size) - k_pos
        wts = np.ones(sel.size)
    else:
        k_pos = ipos.size if args.n_pos == 0 else min(args.n_pos, ipos.size)
        k_neg = min(args.n_neg, ineg.size)
        if k_pos < 1 or k_neg < 1:
            cm.die(f"검출·불검출 표본이 비어 있음(검출 {k_pos}·불검출 {k_neg})")
        rng = np.random.default_rng([args.seed, 1])
        s_pos = ipos.copy() if k_pos == ipos.size else rng.choice(ipos, size=k_pos, replace=False)   # 전부면 뽑지 않음
        s_neg = rng.choice(ineg, size=k_neg, replace=False)
        sel = np.concatenate([s_pos, s_neg])
        wts = np.concatenate([np.full(k_pos, ipos.size / k_pos), np.full(k_neg, ineg.size / k_neg)])
    order = np.lexsort((pos_all[sel], h_all[sel]))              # h → 시료 위치 순(재현용)
    sel, wts = sel[order], wts[order]
    pos, hh, yy = pos_all[sel], h_all[sel], y_all[sel].astype(np.int8)
    keys = samples.keys[pos].astype(str)
    N = int(sel.size)
    pos_m = yy == 1
    # 순위 정밀도(rank_precision)의 층 — 이름: (층 모집단 수 N_h, 층 표본 수 n_h). 고른 쌍은 그 쌍 전부라 전수(행 표본 몫 없음)
    if pairs_file is not None:
        design = {"pairs": (N, N), "pairs_pos": (int(pos_m.sum()), int(pos_m.sum()))}
    else:
        design = {"pos": (int(ipos.size), int(k_pos)), "neg": (int(ineg.size), int(k_neg))}

    def band_counts(hv, yv, pv, wv=None):
        outb = {}
        for b, lo, hi in BANDS:
            mk = (hv >= lo) & (hv <= hi)
            outb[b] = {"n": int(mk.sum()), "n_pos": int(yv[mk].sum()), **key_counts(pv[mk], yv[mk])}
            if wv is not None:
                outb[b]["w_sum"] = float(wv[mk].sum())
        return outb

    count_note = ("n·n_pos·n_neg = (시료, h) 쌍 수 — 시료 하나가 h 마다(최대 60번) 되풀이됨. 고유 시료(lims_data_key) 수 = "
                  "n_keys·n_pos_keys·n_neg_keys")
    meta["population"] = {"n_pairs_scored": int(pos_all.size), "n_pos": int(ipos.size), "n_neg": int(ineg.size),
                          **key_counts(pos_all, y_all), "count_unit": count_note,
                          "n_incomplete_excluded": int(bad.sum()), "by_band": band_counts(h_all, y_all, pos_all)}
    meta["sample"] = {"mode": "pairs_file" if pairs_file is not None else "stratified", "n": N, "n_pos": int(k_pos),
                      "n_neg": int(k_neg), **key_counts(pos, yy), "count_unit": count_note,
                      "order": "h → 시료 위치", "by_band": band_counts(hh, yy, pos, wts)}
    if pairs_file is not None:
        meta["sample"].update({"pairs_file": cm.tilde(pairs_file), "pairs_file_md5": cm.file_md5(pairs_file),
                               "weights": "모두 1(고른 쌍만 — 가중 평균 = 고른 쌍의 단순 평균, test 전체 추정이 아님)"})
    else:
        meta["sample"].update({"pos_all": bool(k_pos == ipos.size), "weight_pos": ipos.size / k_pos,
                               "weight_neg": ineg.size / k_neg, "seed": [args.seed, 1]})
    del pos_all, h_all, y_all, bad
    gc.collect()

    # ------------------------------------------------------------ 입력(표본·배경)
    cm.log(f"표본 {N}쌍(검출 {k_pos}·불검출 {k_neg}) = 고유 시료 {meta['sample']['n_keys']}개(검출 "
           f"{meta['sample']['n_pos_keys']}·불검출 {meta['sample']['n_neg_keys']}), 모집단 검출 쌍 {meta['population']['n_pos']}"
           f" = 검출 시료 {meta['population']['n_pos_keys']}개. 입력 만들기 …")
    m = samples.meta().iloc[pos].copy()
    m["h"] = hh.astype(np.int16)
    m = rn.add_bounds(m, spec.W)
    X = asm.transform(m)
    if X["x_seq"].shape != (N, W, C) or X["x_static"].shape != (N, S) or X["x_cat"].shape != (N, len(emb_dims)):
        cm.die("표본 입력 모양이 모델과 다름")
    known = samples.known_frame()
    from lst import stage4 as s4                                # 이 판 학습 행 = 연도별 무작위 언더샘플링으로 고른 refit 학습 행
    plan = s4.RowPlan.from_dict(spec.extra["s4"]["row_plan"])
    rows_tr = s4.plan_train_rows(known, "refit", plan, P.inputs_root)
    if len(rows_tr) != int(run_meta["timings"]["refit"]["train_rows"]):
        cm.die(f"refit 학습 행 {len(rows_tr)} ≠ run_meta {run_meta['timings']['refit']['train_rows']}")
    rng_b = np.random.default_rng([args.seed, 2])
    bi = np.sort(rng_b.choice(len(rows_tr), size=min(args.n_bg, len(rows_tr)), replace=False))
    bg = rn.add_bounds(rows_tr.iloc[bi], spec.W)
    Xb = asm.transform(bg)
    del known, rows_tr
    gc.collect()
    secs["sample_inputs"] = round(time.time() - t0, 1)

    # ------------------------------------------------------------ 예측값 대조(원래 예측 길 ↔ pred_refit)
    t0 = time.time()
    if dev.type == "cuda":
        md.set_determinism(int(cfg["seed"]))                    # 재예측과 같은 길(cuDNN eval)
    p_model = model.predict_proba(X)                            # float64, 이 장치

    def logit(p):
        p = np.clip(np.asarray(p, dtype=np.float64), 1e-300, 1 - 1e-16)
        return np.log(p) - np.log1p(-p)

    p_saved = np.full(N, np.nan)
    pr = (pred_dir / "pred_refit.parquet") if pred_dir is not None else None
    tol_max, tol_p99 = args.pred_logit_tol, args.pred_logit_tol / 10
    if pr is not None and pr.is_file():
        # (a) 대조 통과 기록(run_all.sh pred_ready 와 같은 함수) — 이 판(판 설정·코드·설정 md5, 판 폴더)의 기록인지, 보고한
        # 판 값(run.ref_md5·model_md5·prep_md5·run_meta_md5·report_numbers)과 같은지도 봄
        bad_v, notes_v = cm.pred_dir_problems(pred_dir, HERE, vdir=P.vdir, spec_md5=args.expect_spec_md5,
                                              code_md5=args.expect_code_md5, config_md5=args.expect_config_md5)
        for nt in notes_v:
            cm.log(f"[주의] {nt}")
        if bad_v:
            why = "; ".join(bad_v)
            if not args.allow_no_pred_check:
                cm.die(f"pred_refit 이 재예측 대조를 통과한 파일인지 확인 못 함({why}) — run_all.sh 의 (a) 를 먼저 끝낼 것"
                       "(대조 없이 하려면 --allow-no-pred-check)")
            cm.log(f"[주의] pred_refit 확인 못 함({why}) — --allow-no-pred-check 라 값 대조만 하고 계속")
        d = pd.read_parquet(pr, columns=["lims_data_key", "h", "pred"])
        mi = pd.MultiIndex.from_arrays([d["lims_data_key"].astype(str).to_numpy(), d["h"].to_numpy().astype(np.int64)])
        loc = mi.get_indexer(pd.MultiIndex.from_arrays([keys, hh.astype(np.int64)]))
        if (loc < 0).any():
            cm.die(f"pred_refit 에 없는 표본 쌍 {int((loc < 0).sum())}개")
        p_saved = d["pred"].to_numpy(dtype=np.float64)[loc]
        dl = np.abs(logit(p_model) - logit(p_saved))
        pc = {"file": pr.name, "file_md5": cm.file_md5(pr), "verify_ok": not bad_v, "verify_problems": bad_v,
              "verify_notes": notes_v, "device_now": dev.type,
              "n_exact_equal": int((p_model == p_saved).sum()), "max_abs_prob_diff": float(np.abs(p_model - p_saved).max()),
              "max_abs_logit_diff": float(dl.max()), "median_abs_logit_diff": float(np.median(dl)),
              "p99_abs_logit_diff": float(np.quantile(dl, 0.99)),
              "stop_rule": f"로짓 차이 최대 > {tol_max} 또는 p99 > {tol_p99} 이면 멈춤(중앙값은 기록만)",
              "tol_logit_max": tol_max, "tol_logit_p99": tol_p99, "tol_logit_default": PRED_LOGIT_TOL_DEFAULT,
              "tol_logit_upper_limit": PRED_LOGIT_TOL_MAX, "tol_differs_from_default": tol_max != PRED_LOGIT_TOL_DEFAULT}
        del d, mi, loc
        cm.log(f"예측값 대조(pred_refit ↔ 지금 {dev.type}): 같은 값 {pc['n_exact_equal']}/{N}, 로짓 차이 최대 "
               f"{pc['max_abs_logit_diff']:.3g}·p99 {pc['p99_abs_logit_diff']:.3g}·중앙값 {pc['median_abs_logit_diff']:.3g}")
        if pc["max_abs_logit_diff"] > tol_max or pc["p99_abs_logit_diff"] > tol_p99:
            cm.die(f"표본 예측이 pred_refit 과 다름(로짓 차이 최대 {pc['max_abs_logit_diff']:.4g}·p99 "
                   f"{pc['p99_abs_logit_diff']:.4g}, 허용 최대 {tol_max}·p99 {tol_p99}, 중앙값 "
                   f"{pc['median_abs_logit_diff']:.4g}) — 표본 키·h·입력 확인. 장치 차이(GPU TF32 ↔ CPU FP32)만으로 넘은 "
                   f"것이면 SHAP_ARGS 의 --pred-logit-tol 만 조정(상한 {PRED_LOGIT_TOL_MAX})")
    else:
        if not args.allow_no_pred_check:
            cm.die("pred_refit.parquet 이 없어 예측값 대조를 못 함(--pred-dir) — run_all.sh 의 (a) 를 먼저 끝낼 것"
                   "(대조 없이 하려면 --allow-no-pred-check)")
        pc = {"skipped": "pred_refit.parquet 없음(--pred-dir) — --allow-no-pred-check"}
        cm.log("[주의] pred_refit.parquet 이 없어 예측값 대조를 건너뜀(--allow-no-pred-check)")
    meta["pred_check"] = pc

    # ------------------------------------------------------------ 감싸기·로짓·기준값
    if dev.type == "cuda":
        torch.use_deterministic_algorithms(False)              # SHAP 기울기 계산 중 '결정적 구현 없음' 멈춤 방지(SHAP 만)

        def backend():
            return torch.backends.cudnn.flags(enabled=False)    # eval 모드 cuDNN LSTM 은 역전파가 안 됨
    else:
        backend = contextlib.nullcontext
    wrapper = make_wrapper(net).to(dev).eval()
    for prm in wrapper.parameters():
        prm.requires_grad_(False)

    def tens(a):
        return torch.from_numpy(np.ascontiguousarray(a)).to(dev)

    xs, xst, xc = tens(X["x_seq"]), tens(X["x_static"]), tens(X["x_cat"])
    bs, bst, bc = tens(Xb["x_seq"]), tens(Xb["x_static"]), tens(Xb["x_cat"])
    fx = np.empty(N)
    same_all, max_wd = True, 0.0
    with backend(), torch.no_grad():
        e = net.tail.cat(xc)                                    # (N, 136) — seen 버퍼로 OOV → 0 벡터(models_dl.py:441-448)
        be = net.tail.cat(bc)
        for a in range(0, N, 4096):
            b = min(N, a + 4096)
            l1 = wrapper(xs[a:b], xst[a:b], e[a:b])[:, 0]
            l0 = net(xs[a:b], xst[a:b], xc[a:b])["logit"]
            same_all = same_all and bool(torch.equal(l1, l0))
            max_wd = max(max_wd, float((l1 - l0).abs().max()))
            fx[a:b] = l1.double().cpu().numpy()
        fbg = wrapper(bs, bst, be)[:, 0].double().cpu().numpy()
    if max_wd > 1e-5:
        cm.die(f"감싸기 로짓이 모델 로짓과 다름(최대 차이 {max_wd:.3g})")
    base = float(fbg.mean())
    seen = [getattr(net.tail.cat, f"seen{j}").cpu().numpy() for j in range(len(emb_dims))]
    x_cat_eff = np.stack([np.where(seen[j][X["x_cat"][:, j]], X["x_cat"][:, j], 0) for j in range(len(emb_dims))],
                         axis=1)
    meta["model"] = {"n_params": int(sum(p_.numel() for p_ in net.parameters())), "dims": dict(model.dims),
                     "emb_dims": emb_dims, "emb_offsets": off, "cat_sizes": list(model.cat_sizes),
                     "seen_counts": [int(s.sum()) for s in seen], "output": "logit"}
    meta["wrapper_check"] = {"torch_equal_all_rows": same_all, "max_abs_diff": max_wd, "device": dev.type}
    meta["background"] = {"n": int(len(bi)), "seed": [args.seed, 2], "from": "refit 학습 행(시료당 h 1개, 연도별 무작위 언더샘플링으로 고른 학습 자료 — 모델이 실제로 학습한 행)",
                          "n_pos": int(bg["y"].sum()), "n_overseas": int((bg["src_route"] == "overseas").sum()),
                          "base_value_logit": base,
                          "sigmoid_of_mean_logit": float(0.5 * (1.0 + math.tanh(base / 2.0))),
                          "mean_pred_prob_background": float((0.5 * (1.0 + np.tanh(fbg / 2.0))).mean()),
                          "note": "SHAP 기준값 = 배경 행 로짓 평균(로짓 단위). sigmoid(기준값)은 배경 행 평균 예측 확률이 "
                                  "아님(평균 확률은 mean_pred_prob_background) — 보고서에 '평균 확률'로 옮기지 않음",
                          "logit_min": float(fbg.min()), "logit_max": float(fbg.max()), "logit_sd": float(fbg.std())}
    secs["checks"] = round(time.time() - t0, 1)
    cm.log(f"감싸기 대조: 모든 행 같은 로짓 {same_all}(최대 차이 {max_wd:.3g}), 기준값 E[f(배경)] = {base:.4f}(로짓)")

    # ------------------------------------------------------------ SHAP(반씩 두 번, 묶음마다 저장 — 이어하기)
    n_run = min(N, args.probe) if probe else N
    half = args.nsamples // 2
    ypos_all = pos_m.astype(np.float64)                         # 검출 쌍 1·불검출 0(묶음의 검출 쌍 e² 합용)
    if probe:                       # 시간 재기: 표본에서 무작위 행(h 1~60·검출·불검출 섞임 — 앞 N 행은 h = 1 쌍뿐이라)
        prow = np.sort(np.random.default_rng([args.seed, 3]).choice(N, size=n_run, replace=False))
        ti = torch.from_numpy(prow).to(dev)
        xs_r, xst_r, e_r, wts_r, ypos_r = xs[ti], xst[ti], e[ti], wts[prow], ypos_all[prow]
    else:                           # 본 실행·고른 쌍: 표본 전부(그대로)
        prow = None
        xs_r, xst_r, e_r, wts_r, ypos_r = xs, xst, e, wts, ypos_all
    now_scripts = cm.scripts_md5(HERE)
    changed = sorted(n_ for n_ in set(now_scripts) | set(scripts) if now_scripts.get(n_) != scripts.get(n_))
    if changed:                     # 시작 뒤 스크립트를 바꿔 올리면 옛 코드가 계산한 묶음에 새 서명이 찍히지 않게
        cm.die(f"스크립트 파일이 시작 뒤 바뀜 {changed} — 올리기를 끝낸 뒤 다시")
    t1 = time.time()
    # 서명 = SHAP 값을 정하는 것만(입력 배열·모델·계산 함수 원문·설정) — 요약·쓰기 코드를 고쳐도 끝난 묶음을 그대로 씀
    sig = {"chunk_format": CHUNK_FORMAT, "model_md5": cm.file_md5(P.vdir / "model_refit"),
           "prep_md5": cm.file_md5(P.vdir / "inputs_refit" / "dl_preprocessor.json"),
           "pairs_md5": hashlib.md5("\n".join(f"{k}|{int(h)}" for k, h in zip(keys, hh, strict=True))
                                    .encode("utf-8")).hexdigest(),
           "weights_md5": hashlib.md5(np.ascontiguousarray(wts, dtype=np.float64).tobytes()).hexdigest(),
           "y_md5": hashlib.md5(np.ascontiguousarray(yy, dtype=np.int8).tobytes()).hexdigest(),   # 검출 쌍 e² 합이 기댐
           "bg_md5": hashlib.md5("\n".join(f"{k}|{int(h)}" for k, h in
                                           zip(bg["lims_data_key"].astype(str), bg["h"], strict=True))
                                 .encode("utf-8")).hexdigest(),
           "inputs_md5": arrays_md5(X["x_seq"], X["x_static"], X["x_cat"]),
           "bg_inputs_md5": arrays_md5(Xb["x_seq"], Xb["x_static"], Xb["x_cat"]),
           "compute_code_md5": code_md5_start,
           "nsamples": args.nsamples, "halves": 2, "batch_size": args.batch_size, "rseed": args.rseed,
           "chunk": args.chunk, "device": dev.type, "torch_threads": args.torch_threads, "shap": shap.__version__,
           "torch": str(torch.__version__), "n_rows": n_run}
    if probe:                       # 시간 재기 묶음만 — 고른 행이 다르면 다른 묶음(본 실행 서명 칸은 그대로)
        sig["probe_rows_md5"] = hashlib.md5(prow.astype(np.int64).tobytes()).hexdigest()
    sig_json = json.dumps(sig, sort_keys=True)
    sig_md5 = hashlib.md5(sig_json.encode("utf-8")).hexdigest()
    secs["signature"] = round(time.time() - t1, 1)
    if pairs_file is not None:      # 고른 쌍: 본 실행과 같은 모델·전처리기·배경이어야 기준값·기여를 같이 볼 수 있음
        diff_m, meta["main_run_check"] = main_run_check(main_meta, sig)
        if diff_m:
            cm.die(f"본 실행(shap_meta.json)과 서명이 다름 {diff_m} — 모델·전처리기·배경(--seed·--n-bg)을 본 실행과 같게(SHAP_ARGS 확인)")
        if not meta["main_run_check"]["checked"]:
            cm.log(f"[주의] {meta['main_run_check']['note']} — 기준값·기여를 본 실행 요약과 견주기 전에 확인")
        elif meta["main_run_check"]["other_different"]:
            cm.log(f"[주의] 본 실행과 다른 계산 설정 {meta['main_run_check']['other_different']}(모델·배경은 같음)")
    n_chunks = math.ceil(n_run / args.chunk)
    shapes = lambda n: [(n, W, C), (n, S), (n, off[-1])]  # noqa: E731
    explainer = make_explainer(shap, wrapper, [bs, bst, be], args.batch_size, backend)
    t_loop, rows_new, n_skip = time.time(), 0, 0
    cm.log(f"SHAP 시작: {n_run}행 × nsamples {args.nsamples}(반씩 두 번), 묶음 {n_chunks}개({args.chunk}행), 장치 {dev.type}")
    for ci in range(n_chunks):
        a, b = ci * args.chunk, min(n_run, (ci + 1) * args.chunk)
        f = chunk_dir / f"chunk_{ci:04d}.npz"
        if f.exists():
            with np.load(f, allow_pickle=False) as z:
                if str(z["sig"]) != sig_md5 or int(z["a"]) != a or int(z["b"]) != b:
                    try:
                        old = json.loads(str(z["sig_json"])) if "sig_json" in z.files else {}
                    except ValueError:
                        old = {}
                    diff = sorted(k for k in set(old) | set(sig) if old.get(k) != sig.get(k)) if old else ["(옛 꼴 묶음)"]
                    cm.die(f"{f.name} 이 다른 입력·설정·계산 코드로 만든 묶음(다른 칸 {diff}) — 처음부터 하려면 --fresh")
            n_skip += 1
            continue
        try:
            rs.check_resources(out)                          # 가용 RAM·디스크 바닥(묶음마다)
        except Exception as e_:  # noqa: BLE001 — 바닥 아래면 이유를 남기고 멈춤(끝난 묶음은 남음)
            cm.die(f"자원 바닥(묶음 {ci}): {e_}")
        t1 = time.time()
        arrs = explain_chunk(explainer, xs_r, xst_r, e_r, a, b, half, args.rseed + 2 * ci, shapes, backend, off, wts_r,
                             ypos_r)
        cm.write_npz(f, **arrs, sig=np.array(sig_md5), sig_json=np.array(sig_json), a=np.int64(a), b=np.int64(b),
                     seconds=np.float64(time.time() - t1))
        del arrs
        rows_new += b - a
        el = time.time() - t_loop
        left = (n_run - b) * el / rows_new
        cm.log(f"묶음 {ci + 1}/{n_chunks} 행 {a}~{b - 1}: {time.time() - t1:.1f}초({1000 * (time.time() - t1) / (b - a):.0f} "
               f"ms/행), 남은 예상 {left / 60:.1f}분")
    secs["shap"] = round(time.time() - t_loop, 1)
    meta["shap"] = {"explainer": "shap.GradientExplainer(PyTorch) — expected gradients", "nsamples": args.nsamples,
                    "halves": f"행마다 nsamples/2 = {half} 씩 두 번(rseed 다르게) → 평균 = φ, 차이/2 = 표집 오차 e",
                    "batch_size": args.batch_size, "local_smoothing": 0,
                    "rseed_rule": f"묶음 i 의 rseed = {args.rseed} + 2i, {args.rseed} + 2i + 1",
                    "chunk": args.chunk, "n_chunks": n_chunks, "chunks_reused": n_skip, "signature": sig,
                    "signature_md5": sig_md5,
                    "signature_rule": "SHAP 값을 정하는 것만(모델·전처리기·입력 배열·배경·쌍·가중치·정답·계산 함수 원문·설정) — "
                                      "스크립트 파일 md5 는 scripts 칸에만(요약·쓰기 코드를 고쳐도 끝난 묶음을 그대로 씀)",
                    "output_space": "logit(sigmoid 전)",
                    "backend": "CPU" if dev.type == "cpu" else "CUDA, SHAP 동안 cuDNN 끔·결정적 알고리즘 강제 풂",
                    "seconds_per_row_new": (secs["shap"] / rows_new) if rows_new else None}

    if probe:
        y_pr = yy[prow]
        nz = probe_noise_summary(chunk_dir, n_chunks, info, wts_r, y_pr, rmin, pd, strata_of(y_pr, design),
                                 strata_of(y_pr[y_pr == 1], design, pos_only=True))
        meta["probe"] = {"rows": n_run, "rows_rule": f"표본 {N}행 중 무작위 {n_run}행(씨앗 [{args.seed}, 3])",
                         "seconds": secs["shap"],
                         "est_minutes_all_rows": (secs["shap"] / rows_new * N / 60) if rows_new else None,
                         "noise_by_variable": nz}
        meta["finished"] = cm.now()
        cm.write_json(work / "probe.json", meta, overwrite=True)
        if not args.keep_chunks:
            drop_chunks(chunk_dir, out)
        if rows_new:
            cm.log(f"시간 재기 끝: {n_run}행 {secs['shap']:.0f}초 → {N}행이면 약 "
                   f"{meta['probe']['est_minutes_all_rows']:.1f}분 (probe/probe.json)")
        else:
            cm.log("시간 재기: 새로 계산한 행 없음(같은 설정의 probe 묶음이 이미 있음 — 다시 재려면 --fresh)")
        cm.log(f"표집 오차 어림({n_run}행 → 본 실행 층 크기로 어림): 보고용 순위 상위 {nz['top']} 변수의 오차 뺀 RMS 상대 SE "
               f"최대 — nsamples 몫(행·배경 고정) {nz['max_rel_se_mc_rms_scaled']:.3%}, 행 표본 포함 "
               f"{nz['max_rel_se_total_rms_scaled']:.3%}(배경 행 뽑기 몫은 빠짐). nsamples 를 올려 다시 돌릴지는 본 실행 "
               "뒤 noise.top20_rank_precision 의 verdict_to_next·k_need_to_separate 로 봄(probe.json noise_by_variable, "
               f"참고: noise_ratio < {rmin} {nz['n_top_noise_ratio_lt_min']}개)")
        return 0

    # ------------------------------------------------------------ 모으기·덧셈 성질
    t0 = time.time()
    parts = {k: [] for k in ("phi_cols", "phi_time", "phi_emb", "phi_seq", "total", "noise_cols", "noise_time",
                             "noise_total")}
    nseq_wsq = np.zeros((W, C))
    nseq_pos_sq = np.zeros((W, C))                              # 검출 쌍만 채널 × 시점 e² 합
    for ci in range(n_chunks):
        with np.load(chunk_dir / f"chunk_{ci:04d}.npz", allow_pickle=False) as z:
            if str(z["sig"]) != sig_md5:
                cm.die(f"chunk_{ci:04d}.npz 서명이 다름")
            for k in parts:
                parts[k].append(z[k])
            nseq_wsq += z["noise_seq_wsq"]
            nseq_pos_sq += z["noise_seq_pos_sq"]
    phi_cols = np.concatenate(parts["phi_cols"])
    phi_time = np.concatenate(parts["phi_time"])
    phi_emb = np.concatenate(parts["phi_emb"])
    phi_seq = np.concatenate(parts["phi_seq"])
    total = np.concatenate(parts["total"])
    noise_cols = np.concatenate(parts["noise_cols"])
    noise_time = np.concatenate(parts["noise_time"])
    noise_total = np.concatenate(parts["noise_total"])
    del parts
    if phi_cols.shape != (N, len(columns)) or phi_seq.shape != (N, W, C) or noise_cols.shape != phi_cols.shape:
        cm.die("모은 SHAP 모양이 다름")
    if not np.allclose(phi_cols.sum(axis=1), total, rtol=1e-9, atol=1e-9):
        cm.die("칸별 SHAP 합이 전체 합과 다름(축 합치기 오류)")
    gap = fx - base
    resid = gap - total
    ar, ag = np.abs(resid), np.abs(gap)
    rel = ar / np.maximum(ag, 1e-3)
    bg_sd = float(fbg.std())
    noise_rms = float(np.sqrt(np.mean(noise_total ** 2)))
    resid_rms = float(np.sqrt(np.mean(resid ** 2)))
    add = {
        "rule": "Σφ(모든 입력 칸) ≈ f(x) − E[f(배경)] (로짓)", "base_value_logit": base,
        "abs_resid_mean": float(ar.mean()), "abs_resid_median": float(np.median(ar)),
        "abs_resid_p95": float(np.quantile(ar, 0.95)), "abs_resid_max": float(ar.max()), "resid_sd": float(resid.std()),
        "abs_gap_mean": float(ag.mean()), "abs_gap_median": float(np.median(ag)),
        "rel_resid_median": float(np.median(rel)), "rel_resid_p95": float(np.quantile(rel, 0.95)),
        "corr_sum_phi_vs_gap": float(np.corrcoef(total, gap)[0, 1]) if N > 2 else nan,
        "share_rows_abs_resid_le_0.05": float((ar <= 0.05).mean()), "share_rows_rel_resid_le_0.1": float((rel <= 0.1).mean()),
        # 잔차 = 표집 오차(행마다 배경 행을 nsamples 번만 뽑는 오차 + t 를 뽑는 오차). 앞쪽 크기 어림 = 배경 로짓 SD ÷ √nsamples
        "bg_logit_sd": bg_sd, "resid_sd_ref_bg_draws": bg_sd / math.sqrt(args.nsamples),
        # 배경을 다시 뽑을 때 기준값이 흔들리는 크기(noise_* 에는 들어가지 않음 — 배경 행을 고정하고 잼)
        "base_value_se_bg_resample": bg_sd / math.sqrt(len(fbg)),
        # 반씩 두 번 계산한 차이로 잰 Σφ 표집 오차 — expected gradients 의 Σφ 는 f(x) − 기준값의 불편 추정이라 잔차 RMS 와
        # 비율이 1 근처여야 함(뚜렷이 벗어나면 감싸기·기울기·정밀도 쪽 계통 오차)
        "noise_total_rms": noise_rms, "resid_rms": resid_rms,
        "resid_rms_over_noise_total_rms": resid_rms / noise_rms if noise_rms > 0 else nan,
        "ratio_range": list(ADD_RATIO_RANGE), "ratio_min_rows": ADD_RATIO_MIN_ROWS,
        "flag_rule": f"rel_resid_median > 0.1 또는 corr_sum_phi_vs_gap < 0.95 또는(쌍 {ADD_RATIO_MIN_ROWS}개 이상일 때) "
                     f"resid_rms_over_noise_total_rms 가 [{ADD_RATIO_RANGE[0]}, {ADD_RATIO_RANGE[1]}] 밖이면 flag(멈추지 "
                     "않음) — 앞 둘은 --nsamples 를 늘려 --fresh 로 다시(서명이 바뀜), 비율은 감싸기·기울기·정밀도 확인"}
    ratio = add["resid_rms_over_noise_total_rms"]
    add["ratio_out_of_range"] = bool(N >= ADD_RATIO_MIN_ROWS
                                     and not ADD_RATIO_RANGE[0] <= ratio <= ADD_RATIO_RANGE[1])
    add["flag"] = bool(add["rel_resid_median"] > 0.1 or not add["corr_sum_phi_vs_gap"] >= 0.95
                       or add["ratio_out_of_range"])
    meta["additivity"] = add
    cm.log(f"덧셈 성질: |Σφ − (f(x) − 기준값)| 중앙값 {add['abs_resid_median']:.4f}, 95% {add['abs_resid_p95']:.4f}"
           f"(|f(x) − 기준값| 중앙값 {add['abs_gap_median']:.3f}), 상대 잔차 중앙값 {add['rel_resid_median']:.3f}, "
           f"상관 {add['corr_sum_phi_vs_gap']:.4f}, 잔차 RMS {resid_rms:.4f}(반쪽 차이로 잰 표집 오차 {noise_rms:.4f}, "
           f"비율 {ratio:.3f})")
    if add["rel_resid_median"] > 0.1 or not add["corr_sum_phi_vs_gap"] >= 0.95:
        cm.log("[주의] 덧셈 잔차가 기준을 넘음(상대 잔차 중앙값 > 0.1 또는 상관 < 0.95) — shap_meta.json additivity.flag = "
               "true. 결과는 그대로 씀. 줄이려면 --nsamples 를 늘려 --fresh 로 다시")
    if add["ratio_out_of_range"]:
        cm.log(f"[주의] 잔차 RMS ÷ 반쪽 차이로 잰 표집 오차 = {ratio:.3f} 이 [{ADD_RATIO_RANGE[0]}, {ADD_RATIO_RANGE[1]}] 밖 — "
               "표집 오차로 설명되지 않는 잔차(감싸기·기울기·정밀도 쪽 계통 오차 의심). additivity.flag = true, 결과는 그대로 씀")

    # ------------------------------------------------------------ 칸 값(설명용)·방향용 값 — 표본 쌍과 배경 행
    x_seq_mean = X["x_seq"].astype(np.float64).mean(axis=1)      # (N, C) 모델 입력 척도(표준화) 시점 평균
    vals_model = np.concatenate([x_seq_mean, X["x_static"].astype(np.float64), x_cat_eff.astype(np.float64)], axis=1)
    raw = ip.build_dl_raw(m, w.ctx, prep.spec, split=asm.split)  # 표준화 전 원 단위(결측 NaN) — inputs.py:677-732
    check_raw(raw, prep, N, W, "표본 쌍")
    nv = len(prep.seq_cols)
    seq_raw = raw.seq                                            # (N, W, nv) float32, 결측 NaN — values_seq_raw.npy
    vals_raw, dir_cols = value_table(raw, X, prep, rg, C, len(columns), phi_seq)   # dir_cols: x_seq 칸 j → 방향용 값 4가지
    del raw
    # 배경 행 값(요약 전용 — 묶음 서명 밖): 부호 있는 평균 SHAP(test 쌍 대 배경)을 읽을 때 test 값과 견줌
    n_bg = int(len(bg))
    raw_bg = ip.build_dl_raw(bg, w.ctx, prep.spec, split=asm.split)
    check_raw(raw_bg, prep, n_bg, W, "배경 행")
    bg_vals_raw, bg_dir_cols = value_table(raw_bg, Xb, prep, rg, C, len(columns))
    del raw_bg
    bg_cat_eff = np.stack([np.where(seen[j][Xb["x_cat"][:, j]], Xb["x_cat"][:, j], 0) for j in range(len(emb_dims))],
                          axis=1)
    bg_vals_model = np.concatenate([Xb["x_seq"].astype(np.float64).mean(axis=1), Xb["x_static"].astype(np.float64),
                                    bg_cat_eff.astype(np.float64)], axis=1)
    gc.collect()

    # ------------------------------------------------------------ 요약
    dir_main, basis_col, bg_main = [], [], []                    # 칸마다 방향 기본 값·기준 설명·배경 행의 같은 기준 값
    for i, r in enumerate(info):
        if r["block"] == "x_seq":
            dir_main.append(dir_cols[i]["last7"])
            bg_main.append(bg_dir_cols[i]["last7"])
            basis_col.append(f"x_seq {DIR_BASES['last7']}")
        elif r["block"] == "x_static":
            dir_main.append(vals_raw[:, i])
            bg_main.append(bg_vals_raw[:, i])
            basis_col.append("x_static 값(원 단위 — 결측 표시·원핫 칸은 0/1)")
        else:
            dir_main.append(None)
            bg_main.append(None)
            basis_col.append("")
    col_info = []
    for i, r in enumerate(info):
        lab, unit, lsrc = column_label(r, wx_lab, ref_lab)
        isrc = id_src.get(r["id"], (NO_LABEL, ""))
        col_info.append({**r, "label": lab, "label_unit": unit, "label_from": lsrc, "id_source": isrc[0],
                         "id_period": isrc[1], "value_basis": basis_col[i]})
    rows_c = stats_rows(phi_cols, col_info, wts, yy, dir_main, noise_cols, rmin)
    for r, vb in zip(rows_c, bg_main, strict=True):
        r.update(bg_stats(vb))                                   # 배경 값 중앙값(value_median 과 같은 기준)
    sum_cols = ranked(rows_c, pd)

    var_keys = [r["variable"] for r in info]
    var_names, phi_var = agg(phi_cols, var_keys)
    _, noise_var = agg(noise_cols, var_keys)
    var_info, var_vals, var_vcol, var_bg = [], [], [], []
    for v in var_names:
        idx = [i for i, r in enumerate(info) if r["variable"] == v]
        r0 = info[idx[0]]
        vc = [i for i in idx if not info[i]["is_indicator"] and info[i]["block"] != "x_cat"]
        same = len(vc) >= 1 and all(np.array_equal(dir_main[vc[0]], dir_main[i], equal_nan=True) for i in vc[1:])
        var_vals.append(dir_main[vc[0]] if same else None)   # 값 칸 하나(또는 값이 같은 칸들)일 때만 방향 지표
        var_bg.append(bg_main[vc[0]] if same else None)
        var_vcol.append(vc[0] if same and info[vc[0]]["block"] == "x_seq" else None)
        lab, unit, lsrc = label_of(v, wx_lab, ref_lab)
        isrc = id_src.get(r0["id"], (NO_LABEL, ""))
        var_info.append({"variable": v, "label": lab, "label_unit": unit, "label_from": lsrc, "group": r0["group"],
                         "group_no": r0["group_no"], "id": r0["id"], "id_source": isrc[0], "id_period": isrc[1],
                         "candidate": r0["candidate"], "unit_kind": r0["unit_kind"], "n_columns": len(idx),
                         "columns": "|".join(info[i]["name"] for i in idx),
                         "value_basis": basis_col[vc[0]] if same else ""})
    rows_v = stats_rows(phi_var, var_info, wts, yy, var_vals, noise_var, rmin)
    for r, vb in zip(rows_v, var_bg, strict=True):
        r.update(bg_stats(vb))
    sum_vars = ranked(rows_v, pd)

    def counts_of(mask) -> dict:
        """표본 일부(mask)의 개수 — n_sample·n_pos_sample = (시료, h) 쌍, n_keys·n_pos_keys·n_neg_keys = 고유 시료."""
        return {"n_sample": int(mask.sum()), "n_pos_sample": int(yy[mask].sum()), **key_counts(pos[mask], yy[mask])}

    dom = m["src_route"].astype(str).to_numpy() != "overseas"   # 국내 쌍만(해외 행은 일부 기상 채널이 구조적 결측)
    if dom.any():
        rows_d = stats_rows(phi_var[dom], var_info, wts[dom], yy[dom],
                            [None if v is None else v[dom] for v in var_vals], noise_var[dom], rmin)
        for r, vb in zip(rows_d, var_bg, strict=True):
            r.update(bg_stats(vb))                                   # 배경은 SHAP 기준 그대로(배경 행 전체)
        sum_dom = ranked(rows_d, pd)
        at_ = int(sum_dom.columns.get_loc("variable"))               # 순위 칸 뒤, 변수 이름 앞
        for i_, (k_, v_) in enumerate(counts_of(dom).items()):
            sum_dom.insert(at_ + i_, k_, v_)
    else:
        sum_dom = pd.DataFrame({"note": ["국내 쌍 없음"]})

    grp_keys = [r["group"] for r in info]
    grp_names, phi_grp = agg(phi_cols, grp_keys)
    _, noise_grp = agg(noise_cols, grp_keys)
    grp_info = []
    for g in grp_names:
        glab = label_of(g, wx_lab, ref_lab)[0]
        if glab == NO_LABEL and not re.fullmatch(r"[A-Za-z0-9_]+", g):   # '기온'·'범주 5: sido' 처럼 이미 설명인 이름
            glab = g
        grp_info.append({"group": g, "label": glab, "group_no": next(r["group_no"] for r in info if r["group"] == g),
                         "ids": "|".join(sorted({r["id"] for r in info if r["group"] == g})),
                         "n_variables": len({r["variable"] for r in info if r["group"] == g}),
                         "n_columns": sum(r["group"] == g for r in info)})
    sum_grps = ranked(stats_rows(phi_grp, grp_info, wts, yy, noise=noise_grp, ratio_min=rmin), pd)

    id_keys = [r["id"] for r in info]
    id_names, phi_id = agg(phi_cols, id_keys)
    _, noise_id = agg(noise_cols, id_keys)
    id_info = [{"id": i_, "id_source": id_src.get(i_, (NO_LABEL, ""))[0], "id_period": id_src.get(i_, (NO_LABEL, ""))[1],
                "n_variables": len({r["variable"] for r in info if r["id"] == i_}),
                "n_columns": sum(r["id"] == i_ for r in info)} for i_ in id_names]
    sum_ids = ranked(stats_rows(phi_id, id_info, wts, yy, noise=noise_id, ratio_min=rmin), pd)

    band_rows = []
    for bname, lo, hi in BANDS:
        mk = (hh >= lo) & (hh <= hi)
        if mk.any():
            cnt = counts_of(mk)
            for r in stats_rows(phi_var[mk], var_info, wts[mk], yy[mk], noise=noise_var[mk], ratio_min=rmin):
                band_rows.append({"band": bname, **cnt, **r})
    sum_band = ranked(band_rows, pd, by="band")

    # 방향 기준 4가지(칸·변수) — 차감 채널(unit_kind anom)은 60일 평균 기준을 쓰지 않음(0 근처라 뜻 없음)
    dir_rows = []

    def add_dir(level, name, label, r0, vals, ph, ne):     # ne = 그 칸·변수의 표집 오차 e(상관의 오차 몫을 되돌림)
        for bname, bdesc in DIR_BASES.items():
            skip = bname == "mean60" and r0["unit_kind"] == "anom"
            st = dir_stats(None if skip else vals[bname], ph, wts, ne)
            dir_rows.append({"level": level, "name": name, "label": label, "variable": r0["variable"],
                             "unit_kind": r0["unit_kind"], "is_indicator": r0["is_indicator"], "basis": bname,
                             "basis_desc": bdesc,
                             "note": "차감 채널 — 60일 평균은 0 근처라 방향을 보지 않음" if skip else "", **st})

    for j in range(C):
        add_dir("column", columns[j], col_info[j]["label"], info[j], dir_cols[j], phi_cols[:, j], noise_cols[:, j])
    for vi, v in enumerate(var_names):
        if var_vcol[vi] is not None:
            add_dir("variable", v, var_info[vi]["label"], info[var_vcol[vi]], dir_cols[var_vcol[vi]], phi_var[:, vi],
                    noise_var[:, vi])
    seq_dir = pd.DataFrame(dir_rows)

    # 시점별(t_index 0 = S … 59 = E)·T 기준 날 — h 묶음별(all·h01_03·h04_09·h10_60)
    t_idx = np.arange(W)
    lead = np.minimum(hh.astype(np.int64), LEAD)
    offm = t_idx[None, :] - (W - 1) + lead[:, None]             # 시점 → T 기준 날: 0 = T, 음수 = 관측 칸, 0 이상 = 예보 칸
    time_rows, off_rows = [], []
    for gname, lo, hi in H_GROUPS:
        gm = (hh >= lo) & (hh <= hi)
        if not gm.any():
            continue
        wg, pg, sg = wts[gm], pos_m[gm], pos[gm]
        tg, ng = phi_time[gm], noise_time[gm]
        tga = np.abs(tg)
        wma_t, wm_t = wmean_cols(tga, wg), wmean_cols(tg, wg)
        we2_t = wmean_cols(ng * ng, wg)
        nsd_t = np.sqrt(we2_t)
        den_t = np.sqrt(np.maximum(0.0, wmean_cols(tg * tg, wg) - we2_t))   # 오차를 뺀 RMS(보고용)
        if pg.any():                                            # 검출 쌍만 오차를 뺀 RMS(같은 규칙 — 검출 층 가중치 1)
            p_den_t = np.sqrt(np.maximum(0.0, (tg[pg] ** 2).mean(axis=0) - (ng[pg] ** 2).mean(axis=0)))
        else:
            p_den_t = np.full(W, nan)
        nk_g = int(np.unique(sg).size)
        for t in range(W):
            time_rows.append({"h_group": gname, "n_sample": int(gm.sum()), "n_pos_sample": int(pg.sum()), "n_keys": nk_g,
                              "t_index": t, "days_before_E": W - 1 - t, "w_rms_shap_denoised": float(den_t[t]),
                              "pos_rms_shap_denoised": float(p_den_t[t]),
                              "w_mean_abs_shap": float(wma_t[t]), "w_mean_shap": float(wm_t[t]),
                              "pos_mean_abs_shap": float(tga[pg, t].mean()) if pg.any() else nan,
                              "pos_mean_shap": float(tg[pg, t].mean()) if pg.any() else nan,
                              "neg_mean_abs_shap": float(tga[~pg, t].mean()) if (~pg).any() else nan,
                              "neg_mean_shap": float(tg[~pg, t].mean()) if (~pg).any() else nan,
                              **noise_fields(wma_t[t], nsd_t[t], rmin)})
        og = offm[gm]
        sw_g = float(wg.sum())
        for o in range(int(og.min()), int(og.max()) + 1):
            msk = og == o
            has = msk.any(axis=1)                              # 쌍마다 그 날은 많아야 한 시점
            if not has.any():
                continue
            sw = float(wg[has].sum())
            wma_o = float((wg * (msk * tga).sum(axis=1)).sum() / sw)
            p_o = (msk * tg).sum(axis=1)                       # 쌍마다 그 날 SHAP(그 날이 없는 쌍 = 0 — 합에 안 들어감)
            e_o = (msk * ng).sum(axis=1)
            we2_o = float((wg * e_o * e_o).sum()) / sw
            hp = has & pg                                      # 그 날이 있는 검출 쌍
            p_den_o = (math.sqrt(max(0.0, float((p_o[hp] ** 2).mean()) - float((e_o[hp] ** 2).mean())))
                       if hp.any() else nan)
            off_rows.append({"h_group": gname, "day_from_T": o, "part": "예보 칸(T~E)" if o >= 0 else "관측 칸(S~T−1)",
                             "w_share_pairs": sw / sw_g, "n_sample": int(has.sum()), "n_pos_sample": int(hp.sum()),
                             "n_keys": int(np.unique(sg[has]).size),
                             "w_rms_shap_denoised": math.sqrt(max(0.0, float((wg * p_o * p_o).sum()) / sw - we2_o)),
                             "pos_rms_shap_denoised": p_den_o,
                             "w_mean_abs_shap": wma_o, "w_mean_shap": float((wg * p_o).sum() / sw),
                             **noise_fields(wma_o, math.sqrt(we2_o), rmin)})
    seq_time = pd.DataFrame(time_rows)
    seq_off = pd.DataFrame(off_rows)

    wsum = float(wts.sum())
    ct_abs = np.einsum("n,nwc->wc", wts, np.abs(phi_seq).astype(np.float64)) / wsum
    ct_mean = np.einsum("n,nwc->wc", wts, phi_seq.astype(np.float64)) / wsum
    sq_ = phi_seq.astype(np.float64)
    np.square(sq_, out=sq_)
    ct_den = np.sqrt(np.maximum(0.0, (np.einsum("n,nwc->wc", wts, sq_) - nseq_wsq) / wsum))   # 오차를 뺀 RMS(보고용)
    del sq_
    n_pos_rows = int(pos_m.sum())
    if n_pos_rows:                  # 검출 쌍만 오차를 뺀 RMS(같은 규칙 — 행 묶음으로 더해 큰 임시 배열 없이)
        psq = np.zeros((W, C))
        for a_ in range(0, N, 2048):
            pm_ = pos_m[a_:a_ + 2048]
            if pm_.any():
                x_ = phi_seq[a_:a_ + 2048][pm_].astype(np.float64)
                psq += (x_ * x_).sum(axis=0)
        ct_pos_den = np.sqrt(np.maximum(0.0, (psq - nseq_pos_sq) / n_pos_rows))
        del psq
    else:
        ct_pos_den = np.full((W, C), nan)
    ct_nsd = np.sqrt(nseq_wsq / wsum)
    ct_floor = SQRT_2_PI * ct_nsd
    with np.errstate(divide="ignore", invalid="ignore"):
        ct_ratio = np.where(ct_floor > 0, ct_abs / ct_floor, np.where(ct_abs > 0, np.inf, np.nan))
    ch_names = list(prep.seq_channel_names)
    if [f"x_seq:{c}" for c in ch_names] != columns[:C]:
        cm.die("x_seq 채널 이름이 칸 목록 앞부분과 다름")
    seq_ct = pd.DataFrame({"channel": np.repeat(ch_names, W),
                           "label": np.repeat([col_info[j]["label"] for j in range(C)], W),   # summary_columns 의 label
                           "t_index": np.tile(t_idx, C),
                           "days_before_E": np.tile(W - 1 - t_idx, C), "w_rms_shap_denoised": ct_den.T.reshape(-1),
                           "pos_rms_shap_denoised": ct_pos_den.T.reshape(-1),
                           "w_mean_abs_shap": ct_abs.T.reshape(-1), "w_mean_shap": ct_mean.T.reshape(-1),
                           "noise_sd": ct_nsd.T.reshape(-1), "noise_floor": ct_floor.T.reshape(-1),
                           "noise_ratio": ct_ratio.T.reshape(-1), "noise_ok": (ct_ratio >= rmin).T.reshape(-1)})

    cat_rows = []
    for j, cname in enumerate(rg.CAT4_DL):
        ph = phi_cols[:, C + S + j]
        ne = noise_cols[:, C + S + j]
        cf = pd.DataFrame({"value": m[cname].astype(str).to_numpy(), "skey": pos, "w": wts, "wphi": wts * ph,
                           "wabs": wts * np.abs(ph), "wphi2": wts * ph * ph, "we2": wts * ne * ne,
                           "pos": pos_m.astype(np.int64), "oov": (x_cat_eff[:, j] == 0).astype(np.int64)})
        g = cf.groupby("value", sort=True).agg(w=("w", "sum"), wphi=("wphi", "sum"), wabs=("wabs", "sum"),
                                               wphi2=("wphi2", "sum"), we2=("we2", "sum"), n=("w", "size"),
                                               n_pos=("pos", "sum"), n_oov=("oov", "sum"), n_keys=("skey", "nunique"))
        nk_pos = cf.loc[cf["pos"] == 1].groupby("value")["skey"].nunique()   # 값마다 검출 시료 수
        for val, r in g.iterrows():
            wma_v = float(r["wabs"]) / float(r["w"])
            n_k = int(r["n_keys"])
            cat_rows.append({"column": f"x_cat:{cname}", "value": val, "n_sample": int(r["n"]),
                             "n_pos_sample": int(r["n_pos"]), "n_keys": n_k, "n_pos_keys": int(nk_pos.get(val, 0)),
                             "keys_ge_min": bool(n_k >= CAT_MIN_KEYS), "w_share": float(r["w"]) / wsum,
                             "w_mean_shap": float(r["wphi"]) / float(r["w"]),
                             "w_rms_shap_denoised": math.sqrt(max(0.0, (float(r["wphi2"]) - float(r["we2"]))
                                                                  / float(r["w"]))),
                             "w_mean_abs_shap": wma_v,
                             "oov_in_model": bool(int(r["n_oov"]) == int(r["n"])),
                             **noise_fields(wma_v, math.sqrt(float(r["we2"]) / float(r["w"])), rmin)})
    # 범주 칸마다: 고유 시료 CAT_MIN_KEYS 이상인 값 먼저, 그 안에서 가중 평균 SHAP 큰 순(시료 1~2개 값이 위로 오지 않게)
    sum_cats = pd.DataFrame(cat_rows).sort_values(["column", "keys_ge_min", "w_mean_shap"],
                                                  ascending=[True, False, False]).reset_index(drop=True)

    # 표집 오차 요약 — 두 반쪽(φ ± e = 각 nsamples/2 번 계산) 순위가 얼마나 같은지(최종 φ 보다 오차가 커서 보수적)
    def half_rank(phi_k, e_k, ok=None):
        a_ = wmean_cols(np.abs(phi_k + e_k), wts)
        b_ = wmean_cols(np.abs(phi_k - e_k), wts)
        if ok is not None:
            a_, b_ = a_[ok], b_[ok]
        return spearman(a_, b_)

    var_ok = sum_vars.set_index("variable").loc[var_names, "noise_ok"].to_numpy(dtype=bool)

    def floor_share(df):            # Σ 오차 바닥 ÷ Σ 평균 |SHAP| — share_of_sum 분모 가운데 오차 몫의 어림(상한)
        s = float(df["w_mean_abs_shap"].sum())
        return float(df["noise_floor"].sum()) / s if s > 0 else nan

    top_v = sum_vars[sum_vars["rank_denoised"].astype("float64").le(TOP_CHECK)]   # 보고용 순위(rank_denoised) 상위
    # 순위 정밀도: 가중(test 쌍 전체 추정 — 층별 표본)과 검출 쌍만(검출 층 — --n-pos 0 이면 전수라 nsamples 몫만)
    prec_w = rank_precision(sum_vars, var_names, phi_var, noise_var, strata_of(yy, design), TOP_CHECK)
    prec_p = (rank_precision(sum_vars, var_names, phi_var[pos_m], noise_var[pos_m],
                             strata_of(yy[pos_m], design, pos_only=True), TOP_CHECK, rank_col="rank_pos_denoised",
                             value_col="pos_rms_shap_denoised", ratio_col="pos_noise_ratio") if pos_m.any() else None)
    meta["noise"] = {
        "method": "행마다 nsamples/2 씩 두 번(rseed 다르게) 계산 → φ = 평균, e = 차이/2(φ 의 표집 오차와 분산이 같음). "
                  "칸·변수·묶음·시점·범주 값마다 noise_sd = √(가중 평균 e²), noise_floor = 0.798 × noise_sd(참 SHAP 이 "
                  "0 이어도 평균 |SHAP| 이 대략 이만큼 나옴 — 행마다 오차가 다르면 그 상한), noise_ratio = 평균 |SHAP| ÷ "
                  "noise_floor. 가중 평균 기준이라(불검출 가중치 수백, 검출 1) 사실상 불검출 쌍의 오차 — 검출 쌍만은 "
                  "pos_noise_*. noise_sd 는 배경 행을 고정한 (배경 행, t) 뽑기 오차만(배경을 다시 뽑는 차이는 "
                  "additivity.base_value_se_bg_resample)",
        "denoised": "보고용(오차를 뺀 값): w_rms_shap_denoised = √max(0, 가중 평균 φ² − 가중 평균 e²) — E[φ²] = 참 값² + "
                    "오차², E[e²] = 오차² 라 오차가 빠진 RMS 크기(평균 |SHAP| 과 다른 척도 — 보고 표 머리 이름 'RMS SHAP(로짓, "
                    "오차 보정)'). 비중 share_rms_denoised = w_rms_shap_denoised ÷ 그 표 줄의 합(선형 척도). 비중은 그 표 "
                    "안에서만 씀 — 칸·변수 비중을 더해 묶음 비중을 만들지 않음(묶음 비중은 summary_groups 값). 검출 쌍만은 "
                    "pos_rms_shap_denoised·pos_share_rms_denoised. 순위 rank_denoised·rank_pos_denoised, 요약 표 정렬 = "
                    "rank_denoised. 시점·T 기준 날·채널×시점 표에는 w_rms_shap_denoised·pos_rms_shap_denoised, 범주 값 "
                    "표에는 w_rms_shap_denoised. 내부용: share_sq_denoised·pos_share_sq_denoised(제곱 척도 비중 — 1위에 크게 "
                    "쏠림, 보고에 옮기지 않음), rms_over_mean_abs·pos_rms_over_mean_abs(오차 뺀 RMS ÷ 평균 |SHAP| — 모든 쌍에 "
                    "같은 크기면 1, 정규분포 꼴 약 1.25, 쌍의 비율 p 에만 같은 크기 효과면 약 1/√p(4 ≈ 6%, 6 ≈ 3%). 평균 "
                    "|SHAP| 이 오차로 부푼 만큼 작게 나옴. 큰 줄은 드문 큰 효과 — 보고 문장에서 '널리 중요'로 쓰지 않음)",
        "floor_sum_over_mean_abs_sum": {"columns": floor_share(sum_cols), "variables": floor_share(sum_vars),
                                        "groups": floor_share(sum_grps)},
        "floor_sum_rule": "Σ noise_floor ÷ Σ w_mean_abs_shap — 평균 |SHAP| 합(share_of_sum 의 분모) 가운데 오차 바닥이 차지하는 "
                          "몫의 어림(상한). 클수록 share_of_sum 의 상위 줄 비중이 눌림(보고에는 share_rms_denoised)",
        "noise_ratio_min": rmin,
        f"top{TOP_CHECK}_rank_precision": prec_w,
        f"top{TOP_CHECK}_rank_pos_precision": prec_p,
        "rank_precision_strata": {k_: {"N": int(v_[0]), "n": int(v_[1]), "f": ratio_or_nan(v_[1], v_[0]),
                                       "census": bool(v_[1] >= v_[0])} for k_, v_ in design.items()},
        "rank_precision_rule": (
            f"순위 정밀도(내부 점검용 — 보고서에 옮기지 않음): 보고용 순위 상위 {TOP_CHECK} 변수(top{TOP_CHECK}_rank_precision "
            f"= rank_denoised, top{TOP_CHECK}_rank_pos_precision = 검출 쌍만 rank_pos_denoised)의 den2(= 오차 뺀 RMS²)와 그 "
            "SE 두 가지 — se_mc_den2 = nsamples 몫(행·배경 고정: (배경 행, t) 뽑기만 — 행마다 4φ²e² 가 Var(φ¹φ² | 행) 의 "
            "불편 추정, 반쪽 오차 정규 근사), se_total_den2 = 행 표본 포함(층마다 (N_h ÷ Σw)²·[(1 − f_h)·max(0, var(u) − 평균 "
            "4φ²e²) + 평균 4φ²e²] ÷ n_h 의 합, u = φ² − e² = φ¹φ², f_h = n_h ÷ N_h — 두 몫의 비율은 변수마다 다름"
            "(mc_share_var), 전수 층(검출 쌍 전부·고른 쌍)은 nsamples 몫만; 층 = rank_precision_strata). "
            "rel_se_mc_rms·rel_se_total_rms = 오차 뺀 RMS 의 상대 SE 어림(SE ÷ 2den2), mc_share_var·mc_share_gap = "
            "nsamples 몫 분산 ÷ 행 표본 포함 분산. 이웃 순위 간격 gap_den2_to_next(den2 차이)와 그 두 SE(se_mc_gap_to_next·"
            "se_total_gap_to_next — 행마다 u 차이와 4(φ_k e_k − φ_j e_j)², 같은 행에서 두 변수 오차가 얽힌 몫까지), 행 표본 "
            "몫 se_rows_gap_to_next = √max(0, se_total² − se_mc²)(nsamples 로 안 줄어듦). 갈리는 데 필요한 nsamples 배수 "
            f"k_need_to_separate = se_mc_gap² ÷ ((gap ÷ {SEP_SE:g})² − se_rows_gap²)(nsamples 를 k 배로 하면 nsamples 몫 "
            "분산이 1/k 로 준다고 본 보수적 어림 — 실제로는 1/k 와 1/k² 사이. 관측 간격을 참 간격으로 씀. 분모가 0 이하면 "
            "'inf' = 몇 배로 올려도 안 갈림). 판정 verdict_to_next 는 다시 돌릴지만 정함(보고 순위는 rank_denoised·"
            f"rank_pos_denoised 그대로): separate = 간격 ≥ {SEP_SE:g}·se_total_gap_to_next(다시 돌릴 필요 없음 — 참 동률이어도 "
            f"약 5% 는 여기로: 순서가 관측값으로 정해짐), raise_nsamples = 그보다 작고 k_need_to_separate ≤ k_max({K_MAX:g} — "
            "nsamples 를 지금 × ⌈k_need⌉ 로 올려 --fresh 로 다시 돌리면 갈릴 수 있음, 돌릴지는 사용자가 정함 — SHAP 시간도 그 "
            f"배수, 다시 돌린다면 --nsamples = 지금 × ⌈max_k_need_raise⌉), tie = 그 밖(관측 간격으로는 {K_MAX:g}배로도 안 갈림 — 다시 돌리지 "
            "않음). k_need_to_separate 는 판정과 따로 남김(다른 상한으로도 읽을 수 있게). 배경 행 뽑기 몫은 두 SE 어디에도 "
            "없음(rank_precision_background)"),
        "rank_precision_background": (
            "빠짐 — 배경 500행 뽑기 몫(모든 쌍에 공통이라 행 수를 늘려도 줄지 않음)은 지금 출력으로 못 잼. 선형 칸 어림: "
            "학습 기간(배경)과 test 의 평균 차이가 1 SD 면 den2 상대 SD 약 1/√500 ≈ 4.5%(RMS 약 2.2%), 차이가 없으면 거의 0. "
            "촘촘한 순위를 꼭 말해야 할 때만(선택) --seed·--rseed 를 바꾼 두 번째 실행(표본과 배경이 같이 바뀜)으로 상위 "
            f"{TOP_CHECK} 의 den2 를 견줌(README)"),
        f"top{TOP_CHECK}_variables_by_rank_denoised_noise_ratio_lt_min": int((top_v["noise_ratio"] < rmin).sum()),
        "top_check_rule": f"참고만: 보고용 순위 상위 {TOP_CHECK} 변수 중 noise_ratio(평균 |SHAP| ÷ 오차 바닥) < {rmin} 인 수 — "
                          "보고값(오차 뺀 RMS)은 행마다 오차를 빼고 행 평균이라 noise_ratio 와 정밀도가 거의 무관(nsamples "
                          f"판단은 top{TOP_CHECK}_rank_precision)",
        "rank_rule": "보고용 = rank_denoised(오차를 뺀 크기 > 0 인 줄)·rank_pos_denoised(검출 쌍만). 내부 점검용 = rank"
                     f"(noise_ratio ≥ {rmin} 인 줄만 — 보수적, 효과가 오차의 1~2배인 줄은 빠짐), rank_all(모두 — 평균 |SHAP| "
                     f"은 오차만큼 부풂), rank_pos(검출 쌍만 평균 |SHAP|, pos_noise_ratio ≥ {rmin} 인 줄만). 게이트·noise 칸은 "
                     "내부 점검용",
        "n_rank_ok": {"columns": int(sum_cols["noise_ok"].sum()), "of_columns": int(len(sum_cols)),
                      "variables": int(sum_vars["noise_ok"].sum()), "of_variables": int(len(sum_vars)),
                      "variables_rank_denoised": int(sum_vars["rank_denoised"].notna().sum()),
                      "variables_pos": int(sum_vars["pos_noise_ok"].sum()),
                      "groups": int(sum_grps["noise_ok"].sum()), "of_groups": int(len(sum_grps)),
                      "seq_time_all": int(seq_time.loc[seq_time["h_group"] == "all", "noise_ok"].sum()),
                      "seq_channel_time": int(seq_ct["noise_ok"].sum()), "of_seq_channel_time": int(len(seq_ct))},
        "rank_spearman_half_runs": {"columns": half_rank(phi_cols, noise_cols),
                                    "variables": half_rank(phi_var, noise_var),
                                    "variables_rank_ok": half_rank(phi_var, noise_var, var_ok),
                                    "note": "평균 |SHAP| 척도(두 반쪽 각각, 오차를 빼지 않음) — 보고 순위(rank_denoised)의 "
                                            f"정밀도와 다름(그것은 top{TOP_CHECK}_rank_precision)"},
        "per_pair": "쌍 하나의 칸별 표집 오차 어림(행 평균) = summary_columns.csv 의 noise_sd(불검출 쌍)·pos_noise_sd(검출 "
                    "쌍), 쌍별 e 는 shap_arrays.npz 의 noise_cols(쌍 × 194). 개별 쌍 폭포 그림은 --pairs-file 로 그 쌍만 "
                    "nsamples 2,000 이상 다시 계산(run_all.sh pairs — 본 실행과 모델·배경이 같은지 main_run_check 로 대조). "
                    "판정 기준선 = threshold.logit",
        "return_variances": "shap 0.54.1 의 return_variances 는 분산을 n 이 아니라 √n 으로 나눔(_gradient.py:688) — 쓰지 않음"}
    cm.log(f"표집 오차: rank 를 매긴 변수 {meta['noise']['n_rank_ok']['variables']}/{len(sum_vars)}개"
           f"(평균 |SHAP| ≥ {rmin} × 오차 바닥), 두 반쪽 변수 순위 상관 {meta['noise']['rank_spearman_half_runs']['variables']:.3f}, "
           f"Σ오차 바닥 ÷ Σ평균 |SHAP|(변수) {meta['noise']['floor_sum_over_mean_abs_sum']['variables']:.3f}")
    n_lt = meta["noise"][f"top{TOP_CHECK}_variables_by_rank_denoised_noise_ratio_lt_min"]
    for what_, pr_ in (("가중 — rank_denoised", prec_w), ("검출 쌍만 — rank_pos_denoised", prec_p)):
        if pr_ is None:
            cm.log(f"순위 정밀도({what_}): 검출 쌍 없음 — 건너뜀")
            continue
        rc_ = pr_["rank_col"]
        up_ = ", ".join(f"{x[rc_]}·{x[rc_] + 1}(k_need {x['k_need_to_separate']:.2f})" for x in pr_["rows"]
                        if x.get("verdict_to_next") == "raise_nsamples")
        tie_ = ", ".join(pr_["pairs_tie"])
        mk_ = pr_["max_k_need_raise"]
        cm.log(f"순위 정밀도({what_} 상위 {pr_['n_rows']} 변수): 오차 뺀 RMS 상대 SE 최대 — nsamples 몫(행·배경 고정) "
               f"{pr_['max_rel_se_mc_rms']:.3%}, 행 표본 포함 {pr_['max_rel_se_total_rms']:.3%}. 이웃 순위 "
               f"{pr_['n_neighbor_pairs']}쌍: 다시 돌릴 필요 없음(separate) {pr_['n_separate']}, nsamples 를 올리면 갈릴 수 "
               f"있음(raise_nsamples) {pr_['n_raise_nsamples']}{' (순위 ' + up_ + ')' if up_ else ''}, {K_MAX:g}배로도 안 "
               f"갈림(tie) {pr_['n_tie']}{' (순위 ' + tie_ + ')' if tie_ else ''}"
               + (f" — 다시 돌린다면 --nsamples {args.nsamples * math.ceil(mk_)}" if mk_ == mk_ else "")
               + " — 배경 행 뽑기 몫은 빠짐")
    cm.log(f"순위 판정(README — 다시 돌릴지만 정함, 보고 순위는 rank_denoised·rank_pos_denoised 그대로): 간격 ≥ {SEP_SE:g}·SE"
           "(행 표본 포함)면 다시 돌릴 필요 없음. raise_nsamples 쌍이 있으면 --nsamples 를 지금 × ⌈최대 k_need⌉ 로 올려 --fresh "
           f"로 다시 돌릴 수 있음(돌릴지는 사용자가 정함 — SHAP 시간도 그 배수). tie 쌍은 관측 간격으로는 {K_MAX:g}배로도 안 갈려 다시 돌리지 "
           f"않음. 참고: noise_ratio < {rmin} {n_lt}개")

    # ------------------------------------------------------------ 쓰기
    ow = args.overwrite
    pairs = pd.DataFrame({
        "row": np.arange(N), "lims_data_key": keys, "h": hh.astype(np.int16), "y": yy, "weight": wts,
        "sample_class": np.where(pos_m, "pos", "neg"),
        **{c: m[c].astype(str).to_numpy() for c in ("src_route", "sido", "sgg", "p2", "p3")},
        "d": m["d"].to_numpy(), "T": m["T"].to_numpy(), "E": m["E"].to_numpy(), "g": m["g"].to_numpy(),
        "pred_saved": p_saved, "pred_model_now": p_model, "logit_fx": fx, "base_value": base, "phi_total": total,
        "additivity_resid": resid,
        **{f"cat_code_{c}": x_cat_eff[:, j] for j, c in enumerate(rg.CAT4_DL)},
        **{f"oov_{c}": x_cat_eff[:, j] == 0 for j, c in enumerate(rg.CAT4_DL)}})
    cm.write_parquet(pairs, out / "shap_pairs.parquet", ow)

    def wide(arr):
        df = pd.DataFrame(arr, columns=columns)
        df.insert(0, "h", hh.astype(np.int16))
        df.insert(0, "lims_data_key", keys)
        df.insert(0, "row", np.arange(N))
        return df

    cm.write_parquet(wide(phi_cols), out / "shap_columns.parquet", ow)
    cm.write_parquet(wide(vals_model), out / "values_model.parquet", ow)
    extra = pd.DataFrame({f"{columns[j]}@{b_}": dir_cols[j][b_] for j in range(C) for b_ in ("last7", "E", "phiw")})
    cm.write_parquet(pd.concat([wide(vals_raw), extra], axis=1), out / "values_raw.parquet", ow)
    cm.write_npz(out / "shap_arrays.npz", ow, phi_time=phi_time, phi_emb=phi_emb, emb_offsets=np.array(off),
                 columns=np.array(columns), seq_channels=np.array(ch_names), seq_value_channels=np.array(ch_names[:nv]),
                 fx=fx, base_value=np.float64(base), weight=wts, y=yy, h=hh, total=total,
                 noise_cols=noise_cols, noise_time=noise_time, noise_total=noise_total)
    if not args.no_full_seq:
        cm.write_npy(out / "shap_seq_full.npy", phi_seq, ow)
        cm.write_npy(out / "values_seq_raw.npy", np.ascontiguousarray(seq_raw, dtype=np.float32), ow)
    bgdf = pd.DataFrame({"lims_data_key": bg["lims_data_key"].astype(str).to_numpy(), "h": bg["h"].to_numpy(),
                         "y": bg["y"].to_numpy(), **{c: bg[c].astype(str).to_numpy()
                                                     for c in ("src_route", "sido", "sgg", "p2", "p3")},
                         "d": bg["d"].to_numpy(), "logit": fbg})
    cm.write_parquet(bgdf, out / "background.parquet", ow)

    def wide_bg(arr):               # 배경 행 칸 값(행 순서 = background.parquet)
        df = pd.DataFrame(arr, columns=columns)
        df.insert(0, "h", bg["h"].to_numpy().astype(np.int16))
        df.insert(0, "lims_data_key", bg["lims_data_key"].astype(str).to_numpy())
        df.insert(0, "row", np.arange(n_bg))
        return df

    cm.write_parquet(wide_bg(bg_vals_model), out / "background_values_model.parquet", ow)
    extra_bg = pd.DataFrame({f"{columns[j]}@{b_}": bg_dir_cols[j][b_] for j in range(C) for b_ in ("last7", "E")})
    cm.write_parquet(pd.concat([wide_bg(bg_vals_raw), extra_bg], axis=1), out / "background_values_raw.parquet", ow)
    for name, df in (("summary_columns.csv", sum_cols), ("summary_variables.csv", sum_vars),
                     ("summary_variables_domestic.csv", sum_dom),
                     ("summary_groups.csv", sum_grps), ("summary_ids.csv", sum_ids),
                     ("summary_variables_by_hband.csv", sum_band), ("summary_seq_time.csv", seq_time),
                     ("summary_seq_T_offset.csv", seq_off), ("summary_seq_channel_time.csv", seq_ct),
                     ("summary_seq_direction.csv", seq_dir), ("summary_categories.csv", sum_cats)):
        cm.write_csv(df, out / name, ow)
    secs["summaries_outputs"] = round(time.time() - t0, 1)
    secs["total"] = round(time.time() - t_all, 1)
    meta["seconds"] = secs
    meta["notes"] = [
        "SHAP 단위 = 로짓(log-odds). 기준값 + Σφ ≈ f(x) — expected gradients 는 표집 추정이라 정확히 같지 않음"
        "(차이 = shap_pairs.parquet 의 additivity_resid, 표집 오차). 정확한 모델 로짓은 logit_fx, 확률은 "
        "sigmoid(logit_fx) ≈ pred_model_now. 폭포 그림 등에서 확률을 다시 계산할 때는 logit_fx 를 끝점으로 쓰고 잔차를 따로 보임.",
        "기준값(base_value) = 배경 행 로짓 평균 — 평균 확률이 아님. sigmoid(기준값)(background.sigmoid_of_mean_logit)과 "
        "배경 행 평균 예측 확률(background.mean_pred_prob_background)은 다름.",
        "보고용 값·순위 = 오차를 뺀 값: 크기 w_rms_shap_denoised = √max(0, 가중 평균 φ² − 가중 평균 e²)(RMS 척도 — 평균 |SHAP| "
        "과 다름, 보고 표 머리 이름 'RMS SHAP(로짓, 오차 보정)'), 비중 share_rms_denoised = w_rms_shap_denoised ÷ 그 표 줄의 합"
        "(선형 척도), 순위 rank_denoised(요약 표 정렬 기준), 검출 쌍만 pos_rms_shap_denoised·pos_share_rms_denoised·"
        "rank_pos_denoised. 비중은 그 표 안에서만 씀 — 칸·변수 비중을 더해 묶음 비중을 만들지 않음(묶음 비중은 summary_groups "
        "값). share_sq_denoised·pos_share_sq_denoised(제곱 척도 비중 — 1위에 크게 쏠림)는 내부용. RMS 순위는 일부 쌍에만 큰 "
        "효과(드문 큰 효과)를 위로 올림 — rms_over_mean_abs(오차 뺀 RMS ÷ 평균 |SHAP|: 모든 쌍에 같은 크기면 1, 정규분포 꼴 "
        "약 1.25, 쌍의 비율 p 에만 같은 크기 효과면 약 1/√p)가 큰 변수는 보고 문장에서 '널리 중요'로 쓰지 않음. 평균 |SHAP|"
        "(w_mean_abs_shap·pos/neg_mean_abs_shap)과 그 비중 share_of_sum·rank_all 은 표집 오차만큼 부푼 값(줄마다 오차 바닥이 "
        "분자·분모에 쌓여 상위 줄 비중이 눌림 — noise.floor_sum_over_mean_abs_sum)이라 보고에 옮기지 않음.",
        "표집 오차(내부 점검용): φ 는 행마다 nsamples/2 씩 두 번 계산한 평균. noise_sd = 그 줄 φ 의 표집 오차 크기(가중 행 "
        "평균 — 사실상 불검출 쌍, 검출 쌍만은 pos_noise_sd), noise_floor = 0.798 × noise_sd(참 SHAP 이 0 이어도 평균 |SHAP| "
        f"이 대략 이만큼 나옴), noise_ratio = 평균 |SHAP| ÷ noise_floor. rank 는 noise_ratio ≥ {rmin} 인 줄만(보수적 — 효과가 "
        "오차의 1~2배인 줄은 빠짐), rank_pos 는 검출 쌍만 평균 |SHAP| 순위"
        f"(pos_noise_ratio ≥ {rmin}). noise_sd 는 배경 행을 고정한 오차만(배경을 다시 뽑는 차이는 들어가지 않음). 순위 "
        f"정밀도 = noise.top{TOP_CHECK}_rank_precision·top{TOP_CHECK}_rank_pos_precision(상위 {TOP_CHECK} 변수의 오차 뺀 RMS "
        "SE 두 가지 — nsamples 몫(행·배경 고정)·행 표본 포함, 배경 행 뽑기 몫은 빠짐 — 내부 점검용, 다시 돌릴지만 정하고 "
        f"보고 순위는 rank_denoised·rank_pos_denoised 그대로): 이웃 순위 간격 ≥ {SEP_SE:g}·SE(행 표본 포함)면 다시 돌릴 필요 "
        f"없음, 그보다 작고 갈리는 데 필요한 nsamples 배수 k_need_to_separate ≤ {K_MAX:g} 면 --nsamples 를 지금 × ⌈k_need⌉ 로 "
        f"올려 --fresh 로 다시 돌리면 갈릴 수 있음(돌릴지는 사용자가 정함), 그 밖은 관측 간격으로는 {K_MAX:g}배로도 안 갈려 다시 "
        "돌리지 않음"
        "(verdict_to_next — noise_ratio 개수는 참고만). 개별 쌍 폭포 "
        "그림은 noise_sd(검출 쌍은 pos_noise_sd, 쌍별 e = shap_arrays.npz 의 noise_cols)보다 작은 막대를 "
        "해석하지 않고, 필요하면 그 쌍만 --pairs-file 로 nsamples 2,000 이상 다시 계산(run_all.sh pairs). 판정 기준선 = "
        "threshold(확률·로짓).",
        "가중 평균 = test 쌍 전체 추정(가중치 = 층 모집단 ÷ 표본, 검출 쌍을 전부 쓰면 검출 층 가중치 1). --pairs-file 이면 "
        "가중치 1(고른 쌍의 평균).",
        "개수: n·n_pos·n_sample·n_pos_sample 은 (시료, h) 쌍 수 — 시료 하나가 h 마다(최대 60번) 되풀이됨. 시료 수는 "
        "n_keys·n_pos_keys·n_neg_keys(고유 lims_data_key — meta population·sample·by_band, summary_variables_domestic·"
        "summary_variables_by_hband·summary_seq_time·summary_seq_T_offset·summary_categories). '검출 N건'은 n_pos_keys 로 "
        "말함. 검출 쌍만 지표(pos_*)는 검출 시료의 정적·범주 값을 h 수만큼 되풀이한 평균임.",
        "부호 있는 평균 SHAP(w_mean_shap·pos/neg_mean_shap) = test 기간 쌍이 학습 기간 배경(refit 학습 행)보다 평균 얼마나 "
        "올리고 내리나 — 학습 기간(배경)과 test 기간의 값 분포가 다른 변수는 그 차이가 섞임. 칸·변수마다 test 값 가중 중앙값"
        "(value_median)과 배경 값 중앙값(bg_value_median — 같은 기준 값)을 같이 봄(배경 행 값 = "
        "background_values_raw.parquet·background_values_model.parquet). '값이 클수록 올리나'는 값 높음·낮음 칸"
        "(high/low_mean_shap)과 상관(w_corr_value_shap)으로 봄 — 가중치 기준(사실상 불검출 쌍), 검출 쌍만은 pos_ 를 붙인 칸. "
        "상관은 표집 오차로 0 쪽으로 줄어든 만큼을 되돌린 값(φ 분산에서 가중 평균 e² 를 뺌 — 같은 값 있는 행으로, [−1, 1] 로 "
        "자름, 오차를 뺀 φ 분산이 0 이하면 빈칸)이라 오차 크기가 다른 변수끼리 견줄 수 있음. 값 높음·낮음 평균 SHAP 은 부호 "
        "있는 평균이라 치우침 없음.",
        f"x_seq 칸 SHAP = 그 채널의 60일 시점 합. 방향 지표(값 높음·낮음·상관)의 x_seq 기준 = {DIR_BASES['last7']}"
        "(value_basis 칸) — SHAP 이 마지막 며칠에 몰려 60일 평균은 SHAP 을 만든 값과 다름. E 날 값·|SHAP| 가중 평균값·"
        "60일 평균 기준은 summary_seq_direction.csv(차감 채널 *_anom 은 60일 평균 기준을 쓰지 않음). 쌍별 값은 values_raw "
        "의 <칸>@last7·@E·@phiw, 날짜별 원 단위 값은 values_seq_raw.npy(값 채널만), 날짜별 SHAP 은 shap_seq_full.npy.",
        "시점별 = summary_seq_time.csv(t_index 0 = S … 59 = E), T 기준 날 = summary_seq_T_offset.csv — 둘 다 h_group 별"
        "(all·h01_03·h04_09·h10_60). 예보 칸(T~E)은 늘 시퀀스 맨 끝 자리라 'LSTM 이 마지막 며칠에 기댐'과 '예보 칸이라 "
        "중요함'을 가를 수 없음 — T 기준 +10일 봉우리는 h ≥ 10 쌍의 마지막 자리(E)임. 예보·관측 비교는 같은 h_group 안에서 "
        "자리(days_before_E)와 함께 봄. 시점별 크기는 오차를 뺀 w_rms_shap_denoised(검출 쌍만 pos_rms_shap_denoised — "
        "시점별 SHAP 은 채널 60개 합이라 날마다 오차가 커서, 평균 |SHAP|(pos_mean_abs_shap 등)은 신호가 작은 앞쪽 날을 오차 "
        "바닥이 채워 모양이 평평해짐 — 내부 점검용). 예보 칸 값은 lst/windows.py:15-16 그대로: '예보 칸 값: 기본은 같은 표"
        "(완전 예보 가정 — 예보 칸 = 관측값, §0). 국내 SPI 처럼 T 부터 다른 값을 이어 붙일 때는 `forecast_cube` 를 줌(§4-5·"
        "§7-1: 이음 위치 T).' — 이 판 x_seq 에서 forecast_cube 를 주는 채널은 SPI(lst/inputs.py:707-714).",
        "결측: 결측 자리 값 칸은 0(= 학습 평균)이지만 그 칸 SHAP = (0 − 배경 값) × 기울기라 0 이 아님 — 결측 영향은 값 칸과 "
        "'__na' 칸에 나뉘어 들어가므로 변수 단위(summary_variables — 값 칸 + __na 칸 합)로 읽음. __na 칸 값: x_seq 는 60일 중 "
        "결측 비율(values_raw), x_static 은 0/1. __na 칸이 없는 칸(x_seq 구조적 결측 채널, x_static 의 구조적 결측 칸과 "
        "결측 표시 목록에 없는 숫자 칸 — 목록 = shap_meta.json missing_columns)은 결측이 값 0 으로만 들어가 그 변수 SHAP 에 "
        "섞임(해외 행뿐 아니라 국내 결측 행도) — 칸별 값 있는 비율은 summary_columns 의 w_share_with_value. 해외 여부 효과는 "
        "src_route01·ov_struct_na → 변수 src_route. 기상 변수 중요도를 주장할 때는 국내 쌍만 낸 "
        "summary_variables_domestic.csv 를 같이 봄.",
        "src_route01 과 ov_struct_na 는 같은 값 칸(해외 = 1) — 변수 'src_route'(해외 여부)로 합쳐 읽음.",
        "범주 SHAP = 그 범주 임베딩 칸 SHAP 합. 학습에 없던 범주(oov_*)는 임베딩 0 벡터 — 기여는 '0 벡터 대 배경'. "
        "values_raw 의 x_cat 칸은 비어 있음(숫자 값 없음), values_model 의 x_cat 칸은 모델이 쓴 범주 번호(학습에 없던 "
        "범주 = 0). summary_categories.csv 의 value 는 코드(sido·sgg·p2·p3) — 이름은 이 출력에 없음. 범주 칸마다 고유 시료 "
        f"{CAT_MIN_KEYS}개 이상인 값(keys_ge_min)을 먼저, 그 안에서 w_mean_shap 큰 순 — 시료 1~2개뿐인 값은 n_keys·"
        "n_pos_keys 와 같이 보고 해석하지 않음.",
        "이름표(label·label_unit·label_from·id_source·id_period) = lst/kweather.py VARIABLES(기상 19)·scripts/s_final.py "
        f"RESEARCH_REF(리서치 변수)·ID_SOURCE(ID) 문구 그대로 — 출처 없는 이름은 '{NO_LABEL}'(이력·WOE·SPI·계절·식품·"
        "생장 범위·토양·친환경·지하수·범주 5·g 등 대부분 — 보고서 전에 코드 사본 문구로 이름표 표를 따로 붙임). "
        "summary_seq_channel_time·summary_seq_direction 의 label 은 summary_columns(변수 줄은 summary_variables)의 label.",
    ]
    meta["shap"]["chunks_after"] = ("남김(--keep-chunks)" if args.keep_chunks
                                    else "최종 파일·MD5SUMS 를 쓴 뒤 지움(같은 값이 최종 파일에 있음)")
    meta["finished"] = cm.now()
    cm.write_json(out / "shap_meta.json", meta, ow)
    names = [n for n in FINAL_FILES if n != "MD5SUMS.txt" and (out / n).exists()]
    cm.write_md5sums(out, names, ow)
    if not args.keep_chunks:
        drop_chunks(chunk_dir, out)

    cm.log("변수(단위) 보고용 순위(rank_denoised — 오차를 뺀 RMS) 상위 15(괄호 = 평균 |SHAP| 전체 순위·게이트 순위):")
    for _, r in sum_vars.head(15).iterrows():
        rd = "-" if pd.isna(r["rank_denoised"]) else str(int(r["rank_denoised"]))
        rk = "-" if pd.isna(r["rank"]) else str(int(r["rank"]))
        cm.log(f"  {rd:>3} ({int(r['rank_all'])}·{rk}). {r['variable']} [{r['group']}] 오차 뺀 RMS "
               f"{r['w_rms_shap_denoised']:.4f}·비중 {r['share_rms_denoised']:.3f}, 검출 쌍 {r['pos_rms_shap_denoised']:.4f}, "
               f"평균 SHAP {r['w_mean_shap']:+.4f} (평균 |SHAP| {r['w_mean_abs_shap']:.4f}, RMS÷평균|SHAP| "
               f"{r['rms_over_mean_abs']:.2f}, 오차 바닥 {r['noise_floor']:.4f}, noise_ratio {r['noise_ratio']:.2f})")
    cm.log(f"끝 — {secs['total']:.0f}초, 출력 {len(names) + 1}개(MD5SUMS.txt 포함)")
    return 0


if __name__ == "__main__":
    cm.run_main(main)

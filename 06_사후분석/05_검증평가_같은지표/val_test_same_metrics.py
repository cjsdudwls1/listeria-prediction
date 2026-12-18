# 19회차(v06) 제6절 '최종 모델과 하이퍼파라미터 튜닝 모델의 검증·평가 성능' 표를 검증·평가 같은 지표 구성으로 맞추기 위한 계산
# (로컬, 학습·추론 없음 - 예측 파일만 읽음). 함수·규칙은 제6절 표를 만든 sec6_lib·lst/metrics 그대로:
#   - 평가: 평가 쌍(pred_refit, 덜 찬 달 = 해외 시료 기준일 2026-06 쌍 뺌) 한 번에 계산(제6절·17회차 r17_* 와 같음)
#   - 검증: fold 1~3 의 검증 예측(pred_fold1~3)
#       순위 지표(PR-AUC 구간 가중·구간별 PR-AUC·60일 통 PR-AUC·AUC·검사축소율(재현율 0.85)·상위 q% 포착률) = fold 별 값의 평균
#         (lst/evaluate.score_cv 의 cv_band_weighted·cv_h_bands 와 같은 방법, sec6_calc t6_runs_val_test 'val' 줄과 같음)
#       임계값 판정 지표(재현율·정밀도·F2·MCC·검사축소율·판정 쌍 비율·TP·FN·FP·TN) = fold 1~3 쌍을 합쳐 임계값에서 셈
#         (임계값을 정한 쌍과 같음, sec6_calc 'val' 줄과 같음)
#       참고로 순위 지표의 '합침' 값도 같이 씀(표에는 쓰지 않음)
# 쓰는 법: py -3 -X utf8 -E -P val_test_same_metrics.py final|tuned   (한 모델씩 - 메모리 아낌)
# 출력: 이 폴더 v06_metrics_<모델>.csv (행 = 데이터·집계, 칸 = 지표), u_<split>.npy(u_tie 캐시 - 두 모델이 같은 쌍 순서일 때만 씀)
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

R6 = Path(__file__).resolve().parents[1]        # 06_사후분석
ROOT = R6.parent
SRV = R6 / "공통"
sys.path.insert(0, str(SRV))
import sec6_lib as L  # noqa: E402

OUT = Path(__file__).resolve().parent / "결과"
CODE = ROOT / "04_본실험" / "코드"
mt, ha = L.load_project_metrics(CODE)
MODELS = {
    "final": {"name": "최종 모델", "dir": ROOT / "05_최종모델/개별보고서_3-0-LSTM/예측", "thr": 0.0018081426114138946},
    "tuned": {"name": "튜닝 모델", "dir": ROOT / "04_본실험/결과/06_튜닝/3-0-LSTM-tuned/예측", "thr": 0.002584338516023521},
}
INCOMPLETE = [("overseas", "2026-06")]
QS = (1, 5, 10, 20)
t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


key = sys.argv[1]
M = MODELS[key]
smp = pq.read_table(ROOT / "데이터/results/s0/0-1/apply/samples.parquet", columns=["lims_data_key", "y", "src_route", "d"]).to_pandas()
smp["lims_data_key"] = smp["lims_data_key"].astype(str)
smp["d"] = pd.to_datetime(smp["d"]).to_numpy().astype("datetime64[D]")
assert not smp["lims_data_key"].duplicated().any()


def pairs(path, split):
    p = pq.read_table(path, columns=["lims_data_key", "h", "fold", "pred"]).to_pandas()
    assert (p["fold"].astype(str) == split).all(), (path, split)
    p = p.drop(columns="fold")
    p["lims_data_key"] = p["lims_data_key"].astype(str)
    p["h"] = p["h"].astype(np.int64)
    assert not p.duplicated(["lims_data_key", "h"]).any()
    m = p.merge(smp, on="lims_data_key", how="left", validate="many_to_one")
    assert m["y"].notna().all()
    m["d_days"] = m["d"].to_numpy().astype("datetime64[D]").astype(np.int64)
    # 채점 범위 점검(sec6_lib._finish_pairs 와 같은 규칙)
    tr_end, s0, s1 = L.split_bounds(split)
    Tday = m["d_days"].to_numpy() - m["h"].to_numpy()
    assert ((Tday >= s0) & (Tday <= s1)).all() and (m["d_days"].to_numpy() > tr_end).all(), split
    if split == "refit":
        m = m[~L.incomplete_mask(m, INCOMPLETE)]
    m = m.sort_values(["lims_data_key", "h"], kind="stable").reset_index(drop=True)
    return m[["lims_data_key", "h", "y", "pred"]]


def get_u(m, split):
    """u_tie(쌍 순서 = lims_data_key·h 정렬). 캐시 파일이 있으면 같은 쌍 순서인지 키 해시로 확인 뒤 씀."""
    keys = m["lims_data_key"].to_numpy()
    hh = m["h"].to_numpy()
    sig = pd.util.hash_pandas_object(pd.DataFrame({"k": keys, "h": hh}), index=False).to_numpy()
    fu, fs = OUT / f"u_{split}.npy", OUT / f"sig_{split}.npy"
    if fu.exists() and fs.exists():
        if np.array_equal(np.load(fs), sig):
            log(split, "u_tie 캐시 씀(쌍 순서 같음)")
            return np.load(fu)
        raise SystemExit(f"{split}: 캐시와 쌍 순서가 다름")
    u = L.u_tie(ha, keys, hh)
    np.save(fu, u)
    np.save(fs, sig)
    return u


def rank_metrics(y, s, h, u):
    pbh = mt.pr_auc_by_h(y, s, h, u)
    b1, b2, b3 = mt.band_means(pbh)
    rr = L.reduction_at_recall(y, s, 85, 100)
    tq = mt.top_q_capture(y, s, u, QS)
    out = {"pr_auc_band": mt.band_weighted(pbh), "pr_auc_h01_20": b1, "pr_auc_h21_40": b2, "pr_auc_h41_60": b3,
           "pr_auc_pooled": mt.pr_auc(y, s, u), "auc": L.roc_auc(y, s), "r_reduction": rr["r_reduction"]}
    out.update({f"top{q}": tq[q] for q in QS})
    return out


def thr_metrics(y, s, h, thr):
    tp, fn, fp, tn = L.confusion(y, s, thr)
    pm = L.point_metrics(tp, fn, fp, tn)
    return {"recall": pm["recall"], "precision": pm["precision"], "f2": pm["f2"], "mcc": pm["mcc"],
            "reduction": pm["reduction"], "inspect_ratio": pm["inspect_ratio"], "tp": tp, "fn": fn, "fp": fp, "tn": tn,
            "recall_band": mt.band_weighted(mt.recall_by_h(y, s, h, thr))}


rows = []
folds = {}
ys, ss, hs, us = [], [], [], []
for f in L.CV_FOLDS:
    m = pairs(M["dir"] / f"pred_{f}.parquet", f)
    y, s, h = m["y"].to_numpy(np.int64), m["pred"].to_numpy(np.float64), m["h"].to_numpy(np.int64)
    u = get_u(m, f)
    del m
    r = {"모델": M["name"], "데이터": "검증", "집계": f, "쌍 수": len(y), "검출 쌍 수": int(y.sum()),
         **rank_metrics(y, s, h, u), **thr_metrics(y, s, h, M["thr"])}
    rows.append(r)
    folds[f] = r
    ys.append(y); ss.append(s); hs.append(h); us.append(u)
    log(key, f, "끝", round(r["pr_auc_band"], 6))
RANK = ["pr_auc_band", "pr_auc_h01_20", "pr_auc_h21_40", "pr_auc_h41_60", "pr_auc_pooled", "auc", "r_reduction"] + [f"top{q}" for q in QS]
y, s, h = np.concatenate(ys), np.concatenate(ss), np.concatenate(hs)
del ys, ss, hs
thr_pool = thr_metrics(y, s, h, M["thr"])
chk = mt.select_threshold(y, s)
assert chk["threshold"] == M["thr"], (chk, M["thr"])
# 보고 행: 순위 지표 = fold 평균, 판정 지표 = 합침
rows.append({"모델": M["name"], "데이터": "검증", "집계": "보고(순위 지표 fold 평균·판정 지표 합침)",
             "쌍 수": len(y), "검출 쌍 수": int(y.sum()),
             **{k: float(np.mean([folds[f][k] for f in L.CV_FOLDS])) for k in RANK}, **thr_pool})
# 참고: 순위 지표도 합쳐서(u 는 fold 마다 같은 함수 - 키·h 로 정해지는 값이라 합쳐도 같음)
u = np.concatenate(us)
del us
rr = L.reduction_at_recall(y, s, 85, 100)
tq = mt.top_q_capture(y, s, u, QS)
rows.append({"모델": M["name"], "데이터": "검증", "집계": "참고(fold 3개 쌍 합침)", "쌍 수": len(y), "검출 쌍 수": int(y.sum()),
             "pr_auc_pooled": mt.pr_auc(y, s, u), "auc": L.roc_auc(y, s), "r_reduction": rr["r_reduction"],
             **{f"top{q}": tq[q] for q in QS}, **thr_pool})
del y, s, h, u
log(key, "검증 합침 끝")

m = pairs(M["dir"] / "pred_refit.parquet", "refit")
y, s, h = m["y"].to_numpy(np.int64), m["pred"].to_numpy(np.float64), m["h"].to_numpy(np.int64)
u = get_u(m, "refit")
del m
assert len(y) == 4_609_526 and int(y.sum()) == 14_280
rows.append({"모델": M["name"], "데이터": "평가", "집계": "평가 쌍 전체(덜 찬 달 뺌)", "쌍 수": len(y), "검출 쌍 수": int(y.sum()),
             **rank_metrics(y, s, h, u), **thr_metrics(y, s, h, M["thr"])})
log(key, "평가 끝")
pd.DataFrame(rows).to_csv(OUT / f"v06_metrics_{key}.csv", index=False, encoding="utf-8-sig")
log("저장", OUT / f"v06_metrics_{key}.csv")

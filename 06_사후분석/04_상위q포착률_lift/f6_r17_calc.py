# 17회차 제6절 계산(로컬, 학습·추론 없음) - 최종 모델·하이퍼파라미터 튜닝 모델의 예측 파일에서 다시 셈
#  (1) 상위 q% 포착률·lift(q = 1~100, 전체·국내·해외) - 정렬은 lst/metrics.top_q_capture 와 같음(원 예측값 큰 순 → u_tie 작은 순)
#  (2) 튜닝 모델 평가 지표(전체·국내·해외) - sec6_lib.scope_row 그대로(최종 모델과 같은 방식), 선행일수별 PR-AUC·검사축소율(재현율 0.85)
#  (3) 두 모델의 검증 fold 지표(AUC·임계값에서의 재현율·판정 쌍 비율) - fold 예측 파일
# 평가 쌍 = pred_refit 쌍에서 덜 찬 달(해외, 시료 기준일 2026-06) 쌍을 뺀 4,609,526쌍(sec6_calc 과 같은 규칙, 12_incomplete_months)
# 원천 파일은 읽기만 하고, 결과는 이 폴더에 새 CSV(r17_*.csv)로 씀
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
R6 = Path(__file__).resolve().parents[1]        # 06_사후분석

SRV = R6 / "공통"
sys.path.insert(0, str(SRV))
import sec6_lib as L  # noqa: E402
ROOT = R6.parent                                # 리스테리아 폴더
OUT = Path(__file__).resolve().parent / "결과"
CODE = ROOT / "04_본실험" / "코드"
mt, ha = L.load_project_metrics(CODE)
MODELS = {
    "final": {"name": "최종 모델", "dir": ROOT / "05_최종모델/개별보고서_3-0-LSTM/예측", "thr": 0.0018081426114138946},
    # 튜닝 모델 예측은 이 묶음에 없음(가중치 = 04_본실험/결과/06_튜닝 — 다시 예측하면 됨)
    "tuned": {"name": "튜닝 모델", "dir": ROOT / "04_본실험/결과/06_튜닝/3-0-LSTM-tuned/예측", "thr": 0.002584338516023521},
}
INCOMPLETE = [("overseas", "2026-06")]
t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


smp = pq.read_table(ROOT / "데이터/results/s0/0-1/apply/samples.parquet", columns=["lims_data_key", "y", "src_route", "d"]).to_pandas()
smp["lims_data_key"] = smp["lims_data_key"].astype(str)
smp["d"] = pd.to_datetime(smp["d"]).to_numpy().astype("datetime64[D]")
assert not smp["lims_data_key"].duplicated().any()


def pairs(path, split):
    p = pq.read_table(path, columns=["lims_data_key", "h", "pred"]).to_pandas()
    p["lims_data_key"] = p["lims_data_key"].astype(str)
    p["h"] = p["h"].astype(np.int64)
    m = p.merge(smp, on="lims_data_key", how="left", validate="many_to_one")
    assert m["y"].notna().all()
    m["d_days"] = m["d"].to_numpy().astype("datetime64[D]").astype(np.int64)
    if split == "refit":
        bad = L.incomplete_mask(m, INCOMPLETE)
        m = m[~bad]
    m = m.sort_values(["lims_data_key", "h"], kind="stable").reset_index(drop=True)
    return m


# ------------------------------------------------ 평가 쌍
test = {}
for k, M in MODELS.items():
    test[k] = pairs(M["dir"] / "pred_refit.parquet", "refit")
    log(k, "평가 쌍", len(test[k]), "검출", int(test[k]["y"].sum()))
assert (test["final"]["lims_data_key"].to_numpy() == test["tuned"]["lims_data_key"].to_numpy()).all()
assert (test["final"]["h"].to_numpy() == test["tuned"]["h"].to_numpy()).all()
base = test["final"]
assert len(base) == 4_609_526 and int(base["y"].sum()) == 14_280
u = L.u_tie(ha, base["lims_data_key"].to_numpy(), base["h"].to_numpy())
log("u_tie 끝")
route = base["src_route"].astype(str).to_numpy()
SCOPES = {"전체": np.ones(len(base), bool), "국내": route == "domestic", "해외": route == "overseas"}

# (1) 상위 q% 포착률·lift
rows = []
for k in MODELS:
    s_all = test[k]["pred"].to_numpy(np.float64)
    y_all = test[k]["y"].to_numpy(np.int64)
    for sc, msk in SCOPES.items():
        y, s, uu = y_all[msk], s_all[msk], u[msk]
        n, P = len(y), int(y.sum())
        order = mt.tie_broken_order(s, uu)
        cum = np.concatenate([[0], np.cumsum(y[order])])
        chk = mt.top_q_capture(y, s, uu, tuple(range(1, 101)))
        for q in range(1, 101):
            kq = -(-q * n // 100)
            cap = cum[kq] / P
            assert cap == chk[q]
            rows.append({"모델": MODELS[k]["name"], "범위": sc, "q(%)": q, "상위 쌍 수": kq, "쌍 수": n, "검출 쌍 수": P,
                         "포착 검출 쌍": int(cum[kq]), "포착률": cap, "lift": cap / (q / 100)})
topq = pd.DataFrame(rows)
topq.to_csv(OUT / "r17_topq_capture_lift.csv", index=False, encoding="utf-8-sig")
log("상위 q% 끝")

# (2) 평가 지표(전체·국내·해외) + 선행일수별
scope_rows, byh_rows = [], []
for k, M in MODELS.items():
    s_all = test[k]["pred"].to_numpy(np.float64)
    y_all = test[k]["y"].to_numpy(np.int64)
    h_all = test[k]["h"].to_numpy(np.int64)
    for sc, msk in SCOPES.items():
        r = L.scope_row(mt, y_all[msk], s_all[msk], h_all[msk], u[msk], M["thr"])
        r = {"모델": M["name"], "범위": sc, **r}
        scope_rows.append(r)
    for h in range(1, 61):
        mh = h_all == h
        y, s = y_all[mh], s_all[mh]
        rr = L.reduction_at_recall(y, s, 85, 100)
        byh_rows.append({"모델": M["name"], "h": h, "쌍 수": int(mh.sum()), "검출 쌍 수": int(y.sum()),
                         "PR-AUC": mt.pr_auc(y, s, u[mh]), "검사축소율(재현율 0.85)": rr["r_reduction"]})
    log(k, "평가 지표 끝")
pd.DataFrame(scope_rows).to_csv(OUT / "r17_test_scope_metrics.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(byh_rows).to_csv(OUT / "r17_test_by_h.csv", index=False, encoding="utf-8-sig")

# (3) 검증 fold
val_rows = []
for k, M in MODELS.items():
    ys, ss = [], []
    for f in ("fold1", "fold2", "fold3"):
        m = pairs(M["dir"] / f"pred_{f}.parquet", f)
        y, s = m["y"].to_numpy(np.int64), m["pred"].to_numpy(np.float64)
        tp, fn, fp, tn = L.confusion(y, s, M["thr"])
        pm = L.point_metrics(tp, fn, fp, tn)
        val_rows.append({"모델": M["name"], "fold": f, "쌍 수": len(y), "검출 쌍 수": int(y.sum()), "AUC": L.roc_auc(y, s),
                         "재현율": pm["recall"], "정밀도": pm["precision"], "F2": pm["f2"], "판정 쌍 비율": pm["inspect_ratio"],
                         "검사축소율": pm["reduction"], "tp": tp, "fn": fn, "fp": fp, "tn": tn})
        ys.append(y); ss.append(s)
        log(k, f, "끝")
    y, s = np.concatenate(ys), np.concatenate(ss)
    tp, fn, fp, tn = L.confusion(y, s, M["thr"])
    pm = L.point_metrics(tp, fn, fp, tn)
    thr_chk = mt.select_threshold(y, s)
    val_rows.append({"모델": M["name"], "fold": "합침", "쌍 수": len(y), "검출 쌍 수": int(y.sum()), "AUC": L.roc_auc(y, s),
                     "재현율": pm["recall"], "정밀도": pm["precision"], "F2": pm["f2"], "판정 쌍 비율": pm["inspect_ratio"],
                     "검사축소율": pm["reduction"], "tp": tp, "fn": fn, "fp": fp, "tn": tn,
                     "임계값 다시 정함": thr_chk["threshold"]})
    del ys, ss
pd.DataFrame(val_rows).to_csv(OUT / "r17_val_folds.csv", index=False, encoding="utf-8-sig")
log("끝")

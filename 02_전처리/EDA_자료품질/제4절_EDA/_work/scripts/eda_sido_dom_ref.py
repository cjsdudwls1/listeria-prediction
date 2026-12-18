"""제4절 6.라 참고 — '시도' 관계값을 국내 행(628,586)만으로 다시 센 값(본문 표에 넣을지는 결정 전).

본문 표(t4_16a·t4_17b)의 '시도'는 국내 16 + 해외 1개 범주('OV') = 17범주라 국내·해외 차이가 섞임.
11-19 2차 검수: 이름 '해외 한 묶음' → '해외 1개 범주', η 개수·상위 7 은 60일 평균과 같은 합계 4개도 제외(본문 표와 같은 기준).
이 스크립트는 같은 계산(eda_rel.py 와 같은 식)을 국내 행만으로 다시 해 비교용으로 둠 → 보조_시도_국내만_참고.csv.
- Cramér's V: 시도와 품목 2단계·품목 3단계·검출 여부(국내 행, 범주 = 국내 시도 16).
- Correlation ratio η: 시도 × 수치형 314개(국내 행, 결측은 변수마다 값 있는 행) — 국내 상위 7과, 본문 표(17범주) 상위 7의 국내 값.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).parent))
from common import BASE, WORK, MIR, save_csv  # noqa: E402
import varmeta as vm  # noqa: E402


def cramer(a: np.ndarray, b: np.ndarray) -> tuple[float, int, int]:
    ca, ua = pd.factorize(a); cb, ub = pd.factorize(b)
    ka, kb = len(ua), len(ub)
    tab = np.bincount(ca * kb + cb, minlength=ka * kb).reshape(ka, kb).astype(np.float64)
    tab = tab[tab.sum(1) > 0][:, tab.sum(0) > 0]
    n = tab.sum()
    E = tab.sum(1, keepdims=True) @ tab.sum(0, keepdims=True) / n
    chi2 = ((tab - E) ** 2 / E).sum()
    k = min(tab.shape) - 1
    return float(np.sqrt(chi2 / (n * k))), tab.shape[0], tab.shape[1]


def eta(x: np.ndarray, codes: np.ndarray, k: int) -> tuple[float, int, int]:
    ok = ~np.isnan(x)
    xx, g = x[ok], codes[ok]
    sst = ((xx - xx.mean()) ** 2).sum()
    cnt = np.bincount(g, minlength=k)
    sm = np.bincount(g, weights=xx, minlength=k)
    mu = np.where(cnt > 0, sm / np.maximum(cnt, 1), 0)
    ssb = (cnt * (mu - xx.mean()) ** 2).sum()
    return (float(np.sqrt(ssb / sst)) if sst > 0 else np.nan), int((cnt > 0).sum()), int(ok.sum())


def main():
    f = pq.read_table(WORK / "feats/feats.parquet").to_pandas()
    s = pq.read_table(MIR / "results/s0/0-1/apply/samples.parquet",
                      columns=["lims_data_key", "y", "src_route", "sido", "p2", "p3"]).to_pandas()
    m = s.merge(f, on="lims_data_key", how="inner", validate="one_to_one")
    dom = m[m.src_route == "domestic"].reset_index(drop=True)
    assert len(dom) == 628_586 and dom.sido.nunique() == 16
    rows = []
    full_v = pd.read_csv(BASE / "t4_16_CramersV_범주형_전체쌍.csv", encoding="utf-8-sig", dtype={"칼럼 1": str, "칼럼 2": str})
    for a in ("p2", "p3", "y"):
        v, ka, kb = cramer(dom["sido"].astype(str).to_numpy(), dom[a].astype(str).to_numpy())
        a1, b1 = ("sido", "y") if a == "y" else (a, "sido")
        fv = float(full_v[(full_v["칼럼 1"] == a1) & (full_v["칼럼 2"] == b1)]["Cramér's V"].iloc[0])
        rows.append({"구분": "Cramér's V", "변수 1": "시도", "변수 2": vm.CAT_KO[a],
                     "국내만(16범주)": f"{v:.3f}", "본문 표(국내 16 + 해외 1개 범주)": f"{fv:.3f}",
                     "국내만 원값": v, "국내만 범주 수": f"{ka} × {kb}", "국내만 행": len(dom)})
    codes, uniq = pd.factorize(dom["sido"].astype(str))
    num = vm.ordered_numeric()
    et = []
    for c in num:
        e, kk, nn = eta(dom[c].to_numpy(np.float64), codes, len(uniq))
        et.append({"칼럼": c, "수치형 변수": vm.var_label(c), "변수군": vm.var_family(c), "η 국내만": e,
                   "범주 수(값 있는 행)": kk, "값 있는 행": nn})
    et = pd.DataFrame(et)
    et["η=1(시도마다 값 하나)"] = np.where(et["η 국내만"] > 1 - 1e-9, "예", "")
    et["60일 평균과 같은 η(합계)"] = np.where(et["칼럼"].isin(vm.SUM_COLS), "예", "")
    full = pd.read_csv(BASE / "보조_CorrelationRatio_전체.csv", encoding="utf-8-sig")
    full = full[full["범주형 칼럼"] == "sido"].set_index("칼럼")["η"]
    et["η 본문 표(17범주)"] = et["칼럼"].map(full)
    keep = (et["η=1(시도마다 값 하나)"] != "예") & (et["60일 평균과 같은 η(합계)"] != "예")
    top_dom = et[keep].sort_values("η 국내만", ascending=False).head(7)
    full_k = full[~full.index.isin(vm.SUM_COLS)]
    top_full = et.loc[et["칼럼"].isin(full_k.sort_values(ascending=False).head(7).index)].sort_values("η 본문 표(17범주)", ascending=False)
    for tag, t in (("η 국내만 상위 7", top_dom), ("본문 표(17범주) 상위 7의 국내만 값", top_full)):
        for _, r in t.iterrows():
            rows.append({"구분": f"Correlation ratio: {tag}", "변수 1": "시도", "변수 2": r["수치형 변수"],
                         "국내만(16범주)": f"{r['η 국내만']:.3f}", "본문 표(국내 16 + 해외 1개 범주)": f"{r['η 본문 표(17범주)']:.3f}",
                         "국내만 원값": r["η 국내만"], "국내만 범주 수": r["범주 수(값 있는 행)"], "국내만 행": r["값 있는 행"]})
    out = pd.DataFrame(rows)
    save_csv(out, "보조_시도_국내만_참고.csv")
    nz = et[keep]
    facts = {"국내 행": len(dom), "시도 범주": 16,
             "η>=0.3 국내만": int((nz["η 국내만"] >= 0.3).sum()), "η>=0.2 국내만": int((nz["η 국내만"] >= 0.2).sum()),
             "η=1 국내만": et.loc[et["η=1(시도마다 값 하나)"] == "예", "수치형 변수"].tolist(),
             "평균풍속(60일 평균) η": {"국내만": round(float(et.loc[et["칼럼"] == "avg_wind__mean", "η 국내만"].iloc[0]), 3),
                                    "본문 표": round(float(full["avg_wind__mean"]), 3)},
             "기준": "η 개수 = η=1(시도마다 값 하나)·60일 평균과 같은 합계 4개 제외",
             "Cramér": {r["변수 2"]: [r["국내만(16범주)"], r["본문 표(국내 16 + 해외 1개 범주)"]] for r in rows if r["구분"] == "Cramér's V"}}
    json.dump(facts, open(WORK / "sido_dom_ref_facts.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(facts, ensure_ascii=False, indent=1))
    print(out.to_string())


if __name__ == "__main__":
    main()

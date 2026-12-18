"""제4절 6항(예측변수 관계 분석)용 변수 표 만들기 — 최종 판('2차: 13구조 1위 + 식품 갱신') 입력과 같은 값.

- 최종 판 학습 코드 사본(code_frozen/food2c_20261113)의 lst 함수를 그대로 부름(입력 조립 = inputs.build_dl_raw).
- 판 설정 = 서버 results/s3/3-0-D-food2/3-0-LSTM/spec.json 의 extra.version(WEATHER·HIS1~4·WX1~7·FD1·SO1·X1·X2·L1,
  k 100, n_ma 7, n_ma_dl 7), W 60.
- 시료마다 배정된 h(samples.parquet 의 h)로 T = d − h, E = min(d, T + 10), S = E − 59 (lst.windows.window_bounds).
- 시계열 채널(x_seq 값 채널 40개 = 기상 19 + 이동평균 차감 19 + SPI 2)마다 window 60일 요약:
  mean·std(ddof 0)·min·max·last(E 날 값)·slope(날짜에 대한 최소제곱 기울기, 단위/일) — 결측 날 빼고,
  누적 변수(rain·sunshine·solar_rad)는 sum(값 있는 날 합) 추가.
- 정적 수치 변수 = x_static 의 단위 칼럼 중 숫자 71개(표준화 전 원값). 계절·aw_label 은 원핫에서 범주로 되돌림.
- 검증: d ≤ 2025-06-30(최종 학습 구간) 행으로 채널·칼럼 평균·표준편차를 다시 세어 서버 dl_preprocessor.json
  (inputs_refit)의 seq_mean·seq_std·st_mean·st_std 와 대조.
읽기만 함(원 자료·서버 파일을 바꾸지 않음). 결과는 _work/feats/ 아래.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

WORK = Path(__file__).resolve().parents[1]
CODE = WORK / "code_food2c"
MIR = WORK / "mirror"
OUT = WORK / "feats"
sys.path.insert(0, str(CODE))

from lst import inputs as ip  # noqa: E402
from lst import registry as rg  # noqa: E402
from lst import folds as fd  # noqa: E402

SPEC = {"name": "3-0-LSTM", "order": 2, "W": 60, "mode": "sum",
        "include_ids": ["WEATHER", "HIS1", "HIS2", "HIS3", "HIS4", "WX1", "WX2", "WX3", "WX4", "WX5", "WX6", "WX7",
                        "FD1", "SO1", "X1", "X2", "L1"],
        "k": 100, "n_ma": 7, "n_ma_dl": 7}
CUM = ("rain", "sunshine", "solar_rad")
STATS = ("mean", "std", "min", "max", "last", "slope")


def seq_summary(x: np.ndarray, names: list[str]) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """x (U, W, C) float32 → 요약 dict(칼럼 → (U,) float64), 그리고 채널별 cnt·s1·s2 (U, C)(검증용)."""
    x = x.astype(np.float64, copy=False)
    U, W, C = x.shape
    ok = ~np.isnan(x)
    cnt = ok.sum(axis=1)                                   # (U, C)
    x0 = np.where(ok, x, 0.0)
    s1 = x0.sum(axis=1)
    s2 = (x0 ** 2).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(cnt > 0, s1 / np.maximum(cnt, 1), np.nan)
        dev = np.where(ok, x - np.where(np.isnan(mean), 0.0, mean)[:, None, :], 0.0)
        std = np.where(cnt > 0, np.sqrt((dev ** 2).sum(axis=1) / np.maximum(cnt, 1)), np.nan)
        mn = np.where(cnt > 0, np.where(ok, x, np.inf).min(axis=1), np.nan)
        mx = np.where(cnt > 0, np.where(ok, x, -np.inf).max(axis=1), np.nan)
        t = np.arange(W, dtype=np.float64)[None, :, None]
        tbar = (np.where(ok, t, 0.0).sum(axis=1) / np.maximum(cnt, 1))[:, None, :]
        tdev = np.where(ok, t - tbar, 0.0)
        sxx = (tdev ** 2).sum(axis=1)
        sxy = (tdev * dev).sum(axis=1)
        slope = np.where((cnt >= 2) & (sxx > 0), sxy / np.where(sxx > 0, sxx, 1.0), np.nan)
    last = x[:, -1, :]
    out = {}
    for j, v in enumerate(names):
        out[f"{v}__mean"] = mean[:, j]
        out[f"{v}__std"] = std[:, j]
        out[f"{v}__min"] = mn[:, j]
        out[f"{v}__max"] = mx[:, j]
        out[f"{v}__last"] = last[:, j]
        out[f"{v}__slope"] = slope[:, j]
        if v in CUM:
            out[f"{v}__sum"] = np.where(cnt[:, j] > 0, s1[:, j], np.nan)
    return out, cnt, s1, s2


def main(limit: int | None = None, chunk: int = 30_000):
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = json.load(open(CODE / "configs" / "s3_0_D_food2x.json", encoding="utf-8"))["context"]
    ctx = ip.load_context(cfg, MIR / "data", MIR / "results")
    spec = rg.load_version(SPEC)
    print(f"[{time.time()-t0:.0f}s] context loaded", flush=True)
    s = pq.read_table(MIR / "results/s0/0-1/apply/samples.parquet").to_pandas()
    s["d"] = pd.to_datetime(s["d"])
    dd = fd.day_ints(s["d"])
    order = np.lexsort((dd, s["sgg"].astype(str).to_numpy()))
    if limit:
        order = order[:limit]
    meta_all = s.iloc[order][["lims_data_key", "src_route", "sido", "sgg", "p2", "p3", "d", "h"]].reset_index(drop=True)
    is_train = (fd.day_ints(meta_all["d"]) <= fd.day("2025-06-30"))
    prep = json.load(open(MIR / "dl_preprocessor_refit.json", encoding="utf-8"))
    seq_names_all = prep["seq_names"]
    st_names_all = prep["static_names"]
    acc_seq = None
    acc_st = None
    parts = []
    for lo in range(0, len(meta_all), chunk):
        t1 = time.time()
        m = meta_all.iloc[lo:lo + chunk]
        raw = ip.build_dl_raw(m, ctx, spec, split=None, memo=None, keyed_seq=True)
        seq_names = raw.seq_names
        assert seq_names == seq_names_all[:len(seq_names)], "seq 채널 이름이 전처리기와 다름"
        summ, cnt, s1, s2 = seq_summary(raw.seq, seq_names)
        ri = raw.seq_index if raw.seq_index is not None else np.arange(len(m))
        tr = is_train[lo:lo + len(m)]
        # 검증 누적(행마다 펼쳐서 학습 행만)
        c_ = cnt[ri][tr].sum(axis=0); a_ = s1[ri][tr].sum(axis=0); b_ = s2[ri][tr].sum(axis=0)
        acc_seq = (c_, a_, b_) if acc_seq is None else (acc_seq[0] + c_, acc_seq[1] + a_, acc_seq[2] + b_)
        st = raw.static.astype(np.float64)
        sn = raw.static_names
        stok = ~np.isnan(st[tr])
        c2 = stok.sum(axis=0); a2 = np.where(stok, st[tr], 0).sum(axis=0); b2 = (np.where(stok, st[tr], 0) ** 2).sum(axis=0)
        acc_st = (c2, a2, b2) if acc_st is None else (acc_st[0] + c2, acc_st[1] + a2, acc_st[2] + b2)
        df = pd.DataFrame({k: v[ri].astype(np.float32) for k, v in summ.items()})
        stdf = pd.DataFrame(st.astype(np.float32), columns=sn)
        # 원핫 → 범주
        seas = [c for c in sn if c.startswith("season_")]
        awl = [c for c in sn if c.startswith("aw_label_")]
        num_cols = [c for c in sn if c not in seas and c not in awl]
        def back(cols, pref):
            a = stdf[cols].to_numpy()
            ok = a.sum(axis=1)
            idx = a.argmax(axis=1)
            lab = np.array([c[len(pref):] for c in cols], dtype=object)[idx]
            return np.where(ok == 1, lab, None)
        df.insert(0, "lims_data_key", m["lims_data_key"].to_numpy())
        for c in num_cols:
            df[c] = stdf[c].to_numpy()
        df["season"] = back(seas, "season_")
        df["aw_label"] = back(awl, "aw_label_")
        df["g"] = raw.g
        parts.append(df)
        print(f"[{time.time()-t0:.0f}s] rows {lo}..{lo+len(m)} keys={raw.seq.shape[0]} took {time.time()-t1:.1f}s", flush=True)
        del raw, summ, cnt, s1, s2, st, stdf
    feats = pd.concat(parts, ignore_index=True)
    tag = f"_limit{limit}" if limit else ""
    pq.write_table(pa.Table.from_pandas(feats, preserve_index=False), OUT / f"feats{tag}.parquet", compression="zstd")
    # 검증 대조
    c_, a_, b_ = acc_seq
    mean = a_ / c_
    std = np.sqrt(np.maximum(b_ / c_ - mean ** 2, 0))
    rows = []
    for j, v in enumerate(seq_names):
        rows.append({"kind": "seq", "name": v, "n": int(c_[j]), "mean_local": mean[j], "mean_server": prep["seq_mean"][j],
                     "std_local": std[j], "std_server": prep["seq_std"][j]})
    c2, a2, b2 = acc_st
    num_idx = [i for i, c in enumerate(sn) if not (c.startswith("season_") or c.startswith("aw_label_"))]
    for k, i in enumerate(num_idx):
        mu = a2[i] / c2[i] if c2[i] else np.nan
        sd = np.sqrt(max(b2[i] / c2[i] - mu ** 2, 0)) if c2[i] else np.nan
        rows.append({"kind": "static", "name": sn[i], "n": int(c2[i]), "mean_local": mu, "mean_server": prep["st_mean"][k],
                     "std_local": sd, "std_server": prep["st_std"][k]})
    chk = pd.DataFrame(rows)
    chk["mean_absdiff"] = (chk.mean_local - chk.mean_server).abs()
    chk["std_reldiff"] = ((chk.std_local - chk.std_server) / chk.std_server.replace(0, np.nan)).abs()
    chk.to_csv(OUT / f"check_vs_preprocessor{tag}.csv", index=False, encoding="utf-8-sig")
    print(chk.sort_values("std_reldiff", ascending=False).head(15).to_string())
    print("max mean_absdiff", chk.mean_absdiff.max(), "max std_reldiff", chk.std_reldiff.max())
    print(f"done {time.time()-t0:.0f}s feats {feats.shape}")


if __name__ == "__main__":
    lim = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1] != "all" else None
    main(lim)

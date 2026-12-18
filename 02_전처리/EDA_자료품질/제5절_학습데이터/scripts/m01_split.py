"""5-1 예측 설계: 학습·검증·평가 자료 구성 표(M03) + h 배정 검산.
원천: samples.parquet(시료 676,150), 최종 판 cv_scores/test_scores/run_meta(쌍 수 대조).
평가 시료 정의 = 기준일 2025-07-02 ~ 2026-06-30(90,740건, 4절 eda t4_09 와 같음) — 그중 덜 찬 달 93건은 채점에서 뺌."""
import sys, hashlib
import numpy as np, pandas as pd, pyarrow.parquet as pq
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from m_common import *
sys.stdout.reconfigure(encoding="utf-8")

df = pq.read_table(SAMPLES, columns=["lims_data_key", "y", "src_route", "d", "h", "sido", "sgg", "p2", "p3"]).to_pandas()
df["dd"] = pd.to_datetime(df["d"]).values.astype("datetime64[D]").astype(np.int64)
def D(s): return int(np.datetime64(s, "D").astype(np.int64))
def S(i): return str(np.datetime64(int(i), "D"))

# h 배정 검산: h = md5(lims_data_key)[:8] big-endian % 60 + 1
hh = np.fromiter((int.from_bytes(hashlib.md5(k.encode("utf-8")).digest()[:8], "big") % 60 + 1 for k in df["lims_data_key"]), dtype=np.int64)
h_ok = bool((hh == df["h"].to_numpy()).all())
print("h 해시 규칙 일치:", h_ok)

SPL = [("fold1", "2022-06-30", "2022-07-01", "2023-05-01"),
       ("fold2", "2023-06-30", "2023-07-01", "2024-05-01"),
       ("fold3", "2024-06-30", "2024-07-01", "2025-05-01"),
       ("refit", "2025-06-30", "2025-07-01", "2026-05-01")]
cv = jload(FINAL / "cv_scores.json"); te = jload(FINAL / "test_scores.json"); rm = jload(FINAL / "run_meta.json")
d = df["dd"].to_numpy(); y = df["y"].to_numpy().astype(int); ov = (df["src_route"] == "overseas").to_numpy()
# 덜 찬 달: 해외 d 2026-06 시료는 평가 채점에서 뺌(12_incomplete_months.json)
inc = ov & (d >= D("2026-06-01")) & (d <= D("2026-06-30"))
res = {}
for name, tr_end, s, e in SPL:
    tr = d <= D(tr_end)
    lo = np.maximum(1, d - D(e)); hi = np.minimum(60, d - D(s))
    npair = np.clip(hi - lo + 1, 0, None)
    sc = npair > 0
    gap = d == D(tr_end) + 1          # 학습 끝 다음 날(7월 1일)이 기준일 — 학습에도 채점에도 안 듦
    r = dict(train_n=int(tr.sum()), train_pos=int(y[tr].sum()),
             train_dom=int((tr & ~ov).sum()), train_ov=int((tr & ov).sum()),
             train_pos_dom=int(y[tr & ~ov].sum()), train_pos_ov=int(y[tr & ov].sum()),
             train_dmin=S(d[tr].min()), train_dmax=S(d[tr].max()),
             score_n=int(sc.sum()), score_pos=int(y[sc].sum()),
             score_dom=int((sc & ~ov).sum()), score_ov=int((sc & ov).sum()),
             score_pos_dom=int(y[sc & ~ov].sum()), score_pos_ov=int(y[sc & ov].sum()),
             pairs=int(npair.sum()), pos_pairs=int((npair * y).sum()),
             pairs_dom=int(npair[~ov].sum()), pairs_ov=int(npair[ov].sum()),
             pos_pairs_dom=int((npair * y)[~ov].sum()), pos_pairs_ov=int((npair * y)[ov].sum()),
             score_dmin=S(d[sc].min()), score_dmax=S(d[sc].max()),
             gap_day=S(D(tr_end) + 1), gap_n=int(gap.sum()), gap_pos=int(y[gap].sum()),
             gap_dom=int((gap & ~ov).sum()), gap_ov=int((gap & ov).sum()))
    # 채점 시료 = 기준일 범위 [채점 T 시작 + 1, 다음 학습 끝] 의 시료와 같은지(모든 시료에 쌍 1개 이상)
    dr = (d >= D(s) + 1) & (d <= D(e) + 60)
    r["score_eq_drange"] = bool((dr == sc).all())
    if name == "refit":
        sc2 = sc & ~inc
        r.update(inc_pairs=int(npair[inc].sum()), inc_pos=int((npair * y)[inc].sum()), inc_samples=int((sc & inc).sum()),
                 inc_ov=int((sc & inc & ov).sum()),
                 score_n_x=int(sc2.sum()), score_pos_x=int(y[sc2].sum()),
                 score_dom_x=int((sc2 & ~ov).sum()), score_ov_x=int((sc2 & ov).sum()),
                 score_pos_dom_x=int(y[sc2 & ~ov].sum()), score_pos_ov_x=int(y[sc2 & ov].sum()),
                 pairs_x=int(npair[~inc].sum()), pos_pairs_x=int((npair * y)[~inc].sum()),
                 pairs_dom_x=int(npair[~ov].sum()), pairs_ov_x=int(npair[ov & ~inc].sum()),
                 pos_pairs_dom_x=int((npair * y)[~ov].sum()), pos_pairs_ov_x=int((npair * y)[ov & ~inc].sum()),
                 test_period_n=int(((d >= D(EVAL_D0)) & (d <= D(EVAL_D1))).sum()))
    hc = np.bincount(df["h"].to_numpy()[tr], minlength=61)[1:]
    r.update(h_min=int(hc.min()), h_max=int(hc.max()))
    res[name] = r
    print(name, r)

# 대조(최종 판 기록)
chk = []
for f in ["fold1", "fold2", "fold3"]:
    chk.append((f, "쌍", res[f]["pairs"], cv["folds"][f]["n_pairs"]))
    chk.append((f, "검출 쌍", res[f]["pos_pairs"], cv["folds"][f]["n_pos"]))
    chk.append((f, "학습 행", res[f]["train_n"], rm["timings"][f]["train_rows"]))
    chk.append((f, "학습 검출", res[f]["train_pos"], rm["timings"][f]["train_pos"]))
chk.append(("refit", "학습 행", res["refit"]["train_n"], rm["timings"]["refit"]["train_rows"]))
chk.append(("refit", "학습 검출", res["refit"]["train_pos"], rm["timings"]["refit"]["train_pos"]))
chk.append(("test", "쌍(덜 찬 달 뺀)", res["refit"]["pairs_x"], te["report"]["n_pairs"]))
chk.append(("test", "검출 쌍", res["refit"]["pos_pairs_x"], te["report"]["n_pos"]))
chk.append(("test", "덜 찬 달 쌍", res["refit"]["inc_pairs"], te["incomplete"]["n_pairs"]))
chk.append(("test", "refit 예측 쌍(덜 찬 달 포함)", res["refit"]["pairs"], rm["timings"]["refit"]["n_pairs"]))
ok = all(a == b for _, _, a, b in chk)
for c in chk: print("대조", c, "OK" if c[2] == c[3] else "다름")
print("전체 대조:", ok)
r = res["refit"]
N_ALL, POS_ALL = len(df), int(y.sum())
tot_ok = (r["train_n"] + r["score_n"] + r["gap_n"] == N_ALL) and (r["train_pos"] + r["score_pos"] + r["gap_pos"] == POS_ALL)
print("최종 학습 + 평가 + 학습 끝 다음 날 = 전체:", tot_ok, r["train_n"], r["score_n"], r["gap_n"], N_ALL)
assert ok and tot_ok and h_ok and r["score_n"] == r["test_period_n"]


def rate(p, n): return f"{100*p/n:.2f}%"
rows = []
for f, lab in [("fold1", "fold 1"), ("fold2", "fold 2"), ("fold3", "fold 3")]:
    x = res[f]; s_, e_ = [z for z in SPL if z[0] == f][0][2:]
    rows.append([f"{lab} 학습", f"{x['train_dmin']} ~ {x['train_dmax']}", "-", fmt_int(x["train_n"]), fmt_int(x["train_pos"]), rate(x["train_pos"], x["train_n"]),
                 f"{fmt_int(x['train_dom'])} / {fmt_int(x['train_ov'])}", f"{fmt_int(x['train_n'])}(×1)", "fold 모델 학습"])
    rows.append([f"{lab} 검증", f"{x['score_dmin']} ~ {x['score_dmax']}", f"{s_} ~ {e_}", fmt_int(x["score_n"]), fmt_int(x["score_pos"]), rate(x["score_pos"], x["score_n"]),
                 f"{fmt_int(x['score_dom'])} / {fmt_int(x['score_ov'])}", f"{fmt_int(x['pairs'])}(검출 {fmt_int(x['pos_pairs'])})", "모델 선정·판정 기준값 결정"])
rows.append(["최종 학습", f"{r['train_dmin']} ~ {r['train_dmax']}", "-", fmt_int(r["train_n"]), fmt_int(r["train_pos"]), rate(r["train_pos"], r["train_n"]),
             f"{fmt_int(r['train_dom'])} / {fmt_int(r['train_ov'])}", f"{fmt_int(r['train_n'])}(×1)", "최종 모델 학습"])
rows.append(["평가", f"{r['score_dmin']} ~ {r['score_dmax']}", "2025-07-01 ~ 2026-05-01", fmt_int(r["score_n"]), fmt_int(r["score_pos"]), rate(r["score_pos"], r["score_n"]),
             f"{fmt_int(r['score_dom'])} / {fmt_int(r['score_ov'])}", f"{fmt_int(r['pairs_x'])}(검출 {fmt_int(r['pos_pairs_x'])})",
             "최종 성능평가"])
rows.append(["학습·평가에 들지 않음", r["gap_day"], "-", fmt_int(r["gap_n"]), fmt_int(r["gap_pos"]), rate(r["gap_pos"], r["gap_n"]),
             f"{fmt_int(r['gap_dom'])} / {fmt_int(r['gap_ov'])}", "-", "-"])
dmin_all, dmax_all = S(d.min()), S(d.max())
rows.append(["합계", f"{dmin_all} ~ {dmax_all}", "-", fmt_int(N_ALL), fmt_int(POS_ALL), rate(POS_ALL, N_ALL),
             f"{fmt_int((~ov).sum())} / {fmt_int(ov.sum())}", "-", "-"])
f1, f2, f3 = res["fold1"], res["fold2"], res["fold3"]
trr = "·".join(rate(res[k]["train_pos"], res[k]["train_n"]) for k in ["fold1", "fold2", "fold3", "refit"])
var = "·".join(rate(res[k]["score_pos"], res[k]["score_n"]) for k in ["fold1", "fold2", "fold3"])
write_csv("M03_표_학습검증평가_구성.csv",
          ["구분", "기준일 범위", "예측기준일 범위", "시료 수", "검출", "검출률", "국내 / 해외", "(시료, 선행일수) 쌍 수", "용도"], rows,
          foot=["(시료, 선행일수) 쌍 수는 학습은 시료마다 선행일수 1개(×1)이고, 검증·평가는 예측기준일이 채점 범위에 드는 쌍 전부임"],
          after=[f"검출률은 학습 fold 1~3·최종 {trr}, 검증 fold 1~3 {var}, 평가 {rate(r['score_pos'], r['score_n'])}로 구간마다 다름. "
                 "fold의 학습 자료는 뒤 fold일수록 늘어나며, 검증 시료는 최종 학습 자료에도 들어 있음",
                 f"평가 시료 중 자료가 덜 들어온 해외 2026년 6월 기준일 시료 {r['inc_samples']}건(쌍 {fmt_int(r['inc_pairs'])}개, 검출 {r['inc_pos']})은 채점에서 제외함. "
                 "평가 기간 끝 3개월을 국내·해외 따로 보아 이전 3년 같은 달 평균의 70% 미만인 달을 자료가 덜 들어온 달로 봄. "
                 f"그래서 채점 시료는 {fmt_int(r['score_n_x'])}건(국내 {fmt_int(r['score_dom_x'])}·해외 {fmt_int(r['score_ov_x'])})임",
                 f"학습 끝 다음 날(7월 1일)이 기준일인 시료는 그 분할의 학습에도 채점에도 들지 않음(최종 분할 {fmt_int(r['gap_n'])}건·검출 {r['gap_pos']}, "
                 f"fold 경계 {fmt_int(f1['gap_n'])}·{fmt_int(f2['gap_n'])}·{fmt_int(f3['gap_n'])}건은 다음 분할의 학습부터 들어감). "
                 "학습과 채점 사이의 공백 길이를 바꿔 비교한 실험은 하지 않음"],
          src=["원천: samples.parquet(시료 676,150건, 행 처리 뒤), 범위 규칙 = 최종 판 코드 lst/folds.py SPLITS",
               f"7월 1일 시료 날짜·검출: 최종 {r['gap_day']} {r['gap_n']}건(검출 {r['gap_pos']}), fold 경계 {f1['gap_day']} {f1['gap_n']}건(검출 {f1['gap_pos']})·"
               f"{f2['gap_day']} {f2['gap_n']}건(검출 {f2['gap_pos']})·{f3['gap_day']} {f3['gap_n']}건(검출 {f3['gap_pos']})",
               "덜 찬 달 규칙 문구 = 12_incomplete_months.json·계획서 §3, 학습 h 1개 규칙 = lst/hassign.py(md5 해시)",
               "평가 시료 정의 = 기준일 2025-07-02 ~ 2026-06-30(4절 eda 묶음 t4_09 의 90,740건과 같음). 6절 srv 묶음 t6_eval_data.csv 는 채점 시료 90,647건을 '평가 시료'라 부름 — 조립 때 '평가 시료 90,740건(채점 90,647건)'으로 맞출 것",
               f"검산: 쌍·검출 쌍·학습 행·학습 검출이 최종 판 cv_scores.json·test_scores.json·run_meta.json 기록과 모두 같음 = {ok}; 최종 학습 + 평가 + 학습 끝 다음 날 = 676,150 = {tot_ok}; "
               f"검증·평가 채점 시료 = 기준일 범위 시료 = {all(res[k]['score_eq_drange'] for k in res)}; h 해시 규칙 676,150건 일치 = {h_ok}",
               f"학습 행 h 분포(최종 학습): h 마다 {r['h_min']:,}~{r['h_max']:,}행",
               "덜 찬 달 = 12_incomplete_months.json(평가 기간 끝 3개월, 국내·해외 따로, 이전 3년 같은 달 평균의 70% 미만)"])
import json as _j
(OUT / "_work" / "m01_split.json").write_text(_j.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

"""제4절 1~5항(분석 대상 구성·품목·시기·지역·검출 분포·분할) 표·그림.

입력: 최종 판 시료 표(s0/0-1/apply/samples.parquet, 676,150행) + 시료 원본 파일 칼럼(판정·기준일 유형),
      0-1 apply 점검 파일(01_basic_counts·10_rr_table·11_counts_after_rules·excluded_rows), DB 이름표.
출력: report_assets/eda/ 에 CSV(utf-8-sig)·PNG(200dpi), 핵심 수치 json(_work/desc_facts.json).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).parent))
from common import (BASE, WORK, MIR, C_DOM, C_OV, C_GRAY, C_GRID, C_DOT, C_REF, C_TEXT, SEASON_ORDER, SEASON_LABEL,  # noqa: E402
                    load_samples, add_item_names, sido_names, nation_names, rate, fmt_rate, style_ax, save_csv,
                    save_fig, plt)

ROOT = Path(__file__).resolve().parents[5]   # 묶음 뿌리(리스테리아 폴더)

APPLY = MIR / "results/s0/0-1/apply"
APPLY_LOCAL = ROOT / '데이터/results/s0/0-1/apply'
facts: dict = {}
# 그림 폭(인치): 저장 뒤(bbox tight) 본문 폭 16cm 이하가 되게 정함(11-19 2차 검수 — 글자 크기는 그대로, 그림 판만 좁힘)
# f4_02 칸 제목(11-19 명세 4회차: '품목군' → '품목 2단계' - 품목 2단계 이름을 정하지 않아 코드 단계 이름 그대로)
F402_TITLE = "{r} 건수 상위 10개 2차식품분류"  # 35회차(11-23): 전 위해요소 공통 이름 통일 품목군 → 2차식품분류(12회차: 품목 2단계 → 품목군)
FIGW = {"f4_01": 6.7, "f4_02": 6.0, "f4_05": 6.25, "f4_06": 6.75, "f4_07": 3.9}


def pct(a, b, d=2):
    return round(a / b * 100, d) if b else None


# =========================================================== 1. 분석 대상 구성
def sec1(m: pd.DataFrame):
    orig = pq.read_table(MIR / "report_1118/assets/eda/listeria_data_cols.parquet",
                         columns=["lims_data_key", "src_route", "judge_result", "data_source", "mnfctur_de"]).to_pandas()
    for c in ("src_route", "judge_result", "data_source"):
        orig[c] = orig[c].astype(str)
    ds = orig["data_source"].value_counts().to_dict()      # 11-19: 시료 원본 data_source 값(첫 줄 근거 칸에 사실로 적음)
    exc = pq.read_table(APPLY_LOCAL / "excluded_rows.parquet").to_pandas()
    ex = exc.merge(orig, on="lims_data_key", how="left")
    n0_dom = int((orig.src_route == "domestic").sum()); n0_ov = int((orig.src_route == "overseas").sum())
    p0_dom = int(((orig.src_route == "domestic") & (orig.judge_result == "검출")).sum())
    p0_ov = int(((orig.src_route == "overseas") & (orig.judge_result == "검출")).sum())
    moved = int(m["rr1_moved"].sum())
    moved_pos = int(m.loc[m["rr1_moved"], "y"].sum())
    rr2 = ex[ex.rule == "RR2"]; rr8 = ex[ex.rule == "RR8"]
    assert (rr2.src_route == "domestic").all()
    # RR8 은 RR1 뒤 국내 행(원래 경로로 셈 — RR1 로 옮긴 행이 RR8 에 있는지 확인)
    rr8_moved = rr8.lims_data_key.isin(m.loc[m.rr1_moved, "lims_data_key"]).sum()
    assert rr8_moved == 0
    steps = []
    dom, ov = n0_dom, n0_ov
    pdom, pov = p0_dom, p0_ov
    # 첫 줄 이름 = 사용자 규칙(10-19, 모든 보고서: DB 테이블 이름 없이 '식품안전정보원 제공 시료 자료'로만 표기)
    steps.append(("식품안전정보원 제공 시료 자료", dom, ov, pdom, pov,
                  "시료 원본 파일 데이터/시료/listeria_data.parquet 676,520행(data_source 값: "
                  + ", ".join(f"'{k}' {v:,}행" for k, v in ds.items()) + "). 이름은 사용자 규칙(10-19)"))
    dom, ov = dom + moved, ov - moved
    pdom, pov = pdom + moved_pos, pov - moved_pos
    steps.append((f"해외 행 중 좌표가 국내인 행을 국내로 옮김({moved}행)", dom, ov, pdom, pov,
                  "규칙 RR1: 좌표 나라(나라 경계 파일)가 KOR 인 해외 행 → 국내, 시군구 배정"))
    dom -= len(rr2); pdom -= int((rr2.judge_result == "검출").sum())
    steps.append((f"시군구를 정할 수 없는 국내 행 제외({len(rr2)}행)", dom, ov, pdom, pov,
                  "규칙 RR2: 시군구 배정 규칙(02_시군구_배정)으로 시군구가 정해지지 않은 국내 행"))
    dom -= len(rr8); pdom -= int((rr8.judge_result == "검출").sum())
    steps.append((f"window 최대 100일·선행일수 60일 기준으로 2015-01-01 전 기상이 필요한 국내 행 제외({len(rr8)}행)",
                  dom, ov, pdom, pov,
                  "규칙 RR8: 학습 코드 lst/windows.py rr8_mask 설명 'W 100·h 60 최악 기준 S(= d − 149)가 국내 기상 값 "
                  "시작(2015-01-01) 전이면 True(모든 판에서 제외)'. 최종 모델 window 60일·배정 h 로는 9행 중 1행만 해당(MAP 1.가)"))
    assert dom == int((m.src_route == "domestic").sum()) and ov == int((m.src_route == "overseas").sum())
    assert pdom == int(m.loc[m.src_route == "domestic", "y"].sum()) and pov == int(m.loc[m.src_route == "overseas", "y"].sum())
    # 11-19 검수: RR8 9행을 최종 모델 window(60일)로 다시 계산 — 배정 h(lst.hassign)·h 60 가정·RR8 기준(W 100·h 60)
    sys.path.insert(0, str(WORK / "code_food2c"))
    from lst import hassign as hs, windows as wn
    r8d = rr8.copy()                                   # ex 에 시료 원본 mnfctur_de 가 이미 붙어 있음
    r8d["d"] = pd.to_datetime(r8d["mnfctur_de"]); r8d["h"] = [hs.assign_h(k) for k in r8d.lims_data_key]
    st0 = pd.Timestamp("2015-01-01")
    def _S(d, h, W):
        T = d - pd.Timedelta(days=int(h)); E = min(d, T + pd.Timedelta(days=10)); return E - pd.Timedelta(days=W - 1)
    r8rows = [(str(r.d.date()), int(r.h), str(_S(r.d, r.h, 60).date()), str(_S(r.d, 60, 60).date()), str(_S(r.d, 60, 100).date()))
              for r in r8d.sort_values(["d", "h"]).itertuples()]
    assert bool(wn.rr8_mask(r8d["d"], np.array(["domestic"] * len(r8d))).all())
    facts["1가_RR8_window재계산"] = {
        "행(d, 배정 h, S[W60·배정 h], S[W60·h60], S[W100·h60])": r8rows,
        "2015-01-01 전 기상 필요: W60·배정 h": sum(pd.Timestamp(x[2]) < st0 for x in r8rows),
        "2015-01-01 전 기상 필요: W60·h60": sum(pd.Timestamp(x[3]) < st0 for x in r8rows),
        "2015-01-01 전 기상 필요: W100·h60(RR8 기준)": sum(pd.Timestamp(x[4]) < st0 for x in r8rows)}
    facts["1가_data_source"] = {str(k): int(v) for k, v in ds.items()}
    t = pd.DataFrame([{"단계": a, "국내": b, "해외": c, "합계": b + c, "국내 검출": d, "해외 검출": e,
                       "검출 합계": d + e, "근거(학습 코드 규칙 이름, 보고서 본문에 넣지 않음)": f} for a, b, c, d, e, f in steps])
    save_csv(t, "t4_01_분석대상_구성단계.csv")
    dmin = m.d.min().date().isoformat(); dmax = m.d.max().date().isoformat()
    facts["1가"] = {"원본": len(orig), "최종": len(m), "국내_제외": int(len(rr2) + len(rr8)), "해외_제외": 0,
                   "제외_검출": int((rr2.judge_result == "검출").sum() + (rr8.judge_result == "검출").sum()),
                   "RR1_옮김": moved, "RR1_옮김_검출": moved_pos, "RR2": len(rr2), "RR8": len(rr8),
                   "RR8_d범위": [pd.to_datetime(rr8.mnfctur_de).min().date().isoformat(),
                               pd.to_datetime(rr8.mnfctur_de).max().date().isoformat()],
                   "기간": [dmin, dmax],
                   "기간_국내": [m.loc[m.src_route == "domestic", "d"].min().date().isoformat(), m.loc[m.src_route == "domestic", "d"].max().date().isoformat()],
                   "기간_해외": [m.loc[m.src_route == "overseas", "d"].min().date().isoformat(), m.loc[m.src_route == "overseas", "d"].max().date().isoformat()]}

    facts["1가_해외_나라출처"] = m.loc[m.src_route == "overseas", "nation_src"].astype(str).value_counts().to_dict()
    # 1.나 경로별
    g = m.groupby("route_ko").agg(n=("y", "size"), pos=("y", "sum"))
    rows = []
    for r in ("국내", "해외"):
        n, p = int(g.loc[r, "n"]), int(g.loc[r, "pos"])
        rows.append({"경로": r, "건수": n, "검출": p, "불검출": n - p, "검출률(%)": f"{p / n * 100:.2f}"})
    N, P = len(m), int(m.y.sum())
    rows.append({"경로": "합계", "건수": N, "검출": P, "불검출": N - P, "검출률(%)": f"{P / N * 100:.2f}"})
    save_csv(pd.DataFrame(rows), "t4_02_경로별_건수_검출.csv")
    nd, pd_ = int(g.loc["국내", "n"]), int(g.loc["국내", "pos"]); no, po = int(g.loc["해외", "n"]), int(g.loc["해외", "pos"])
    facts["1나"] = {"전체": N, "국내": nd, "해외": no, "국내비중": pct(nd, N, 1), "검출": P, "전체검출률": pct(P, N),
                   "국내검출률": pct(pd_, nd), "해외검출률": pct(po, no),
                   "배수(국내/해외)": round((pd_ / nd) / (po / no), 2), "국내검출": pd_, "국내검출비중": pct(pd_, P, 1),
                   "검출률_소수4자리": {"전체": round(P / N * 100, 4), "국내": round(pd_ / nd * 100, 4), "해외": round(po / no * 100, 4)}}

    # 1.다 기준일 유형
    rows = []
    for r in ("국내", "해외"):
        sub = m[m.route_ko == r]
        for b in ("제조일", "의뢰일", "선적일"):
            s2 = sub[sub.date_basis == b]
            n, p = len(s2), int(s2.y.sum())
            if n == 0:
                continue
            rows.append({"경로": r, "기준일 유형": b, "건수": n, "비율(%)": f"{n / len(sub) * 100:.1f}",
                         "검출": p, "검출률(%)": fmt_rate(p, n)})
    rows.append({"경로": "합계", "기준일 유형": "", "건수": N, "비율(%)": "100.0", "검출": P, "검출률(%)": f"{P / N * 100:.2f}"})
    save_csv(pd.DataFrame(rows), "t4_03_경로_기준일유형.csv")
    tot = m.date_basis.value_counts()
    facts["1다"] = {"전체": {b: [int(tot.get(b, 0)), pct(int(tot.get(b, 0)), N, 1)] for b in ("제조일", "의뢰일", "선적일")},
                   "경로별": {f"{x['경로']}-{x['기준일 유형']}": [x["건수"], x["비율(%)"], x["검출"], x["검출률(%)"]] for x in rows[:-1]}}


# =========================================================== 그림 도우미
def nice_ticks(vmax, xlim):
    """막대 축 눈금: 약 3~4칸, 오른쪽 끝(점 그림과 맞닿는 곳)에는 눈금을 두지 않음."""
    raw = vmax / 4.0
    mag = 10 ** np.floor(np.log10(raw))
    step = min((c * mag for c in (1, 2, 2.5, 5, 10) if c * mag >= raw), default=10 * mag)
    return np.arange(0, xlim * 0.93, step)


def bar_dot(ax_bar, ax_dot, labels, n_dom, n_ov, pos, ref_rate, ref_label, dot_text="rate", colors=None,
            stacked=True, count_fmt="{:,}", xmax_dot=None):
    """[B] 그림 2·6·7 꼴: 왼쪽 가로 막대(건수), 오른쪽 검출률 점 + 기준 점선."""
    y = np.arange(len(labels))[::-1]
    tot = np.asarray(n_dom) + (np.asarray(n_ov) if n_ov is not None else 0)
    if stacked and n_ov is not None:
        ax_bar.barh(y, n_dom, color=C_DOM, height=0.62, label="국내")
        ax_bar.barh(y, n_ov, left=n_dom, color=C_OV, height=0.62, label="해외")
    else:
        ax_bar.barh(y, tot, color=colors or C_DOM, height=0.62)
    xm = tot.max() * 1.22
    ax_bar.set_xlim(0, xm)
    for yy, t in zip(y, tot):
        ax_bar.text(t + xm * 0.012, yy, count_fmt.format(int(t)), va="center", fontsize=8, color=C_TEXT)
    ax_bar.set_yticks(y, labels)
    ax_bar.set_xlabel("건수")
    style_ax(ax_bar, "x")
    ax_bar.set_xticks(nice_ticks(tot.max(), xm))
    ax_bar.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{int(v):,}"))
    r = rate(pos, tot).astype(float)
    small = tot < 100                     # 건수 100건 미만 = 검출률 표기 안 함([B] 표 ※ 규칙과 같게)
    r[small] = np.nan
    for yy in y:
        ax_dot.axhline(yy, color=C_GRID, linewidth=0.8, zorder=0)
    ax_dot.scatter(r, y, color=C_DOT, s=22, zorder=3)
    for yy, sm in zip(y, small):
        if sm:
            ax_dot.text(0, yy + 0.05, "  - (건수 100건 미만)", va="center", fontsize=8, color=C_REF)
    for yy, rr, pp in zip(y, r, pos):
        if np.isnan(rr):
            continue
        txt = f"{rr:.2f}%" if dot_text == "rate" else f"{rr:.2f}% ({int(pp):,}건)"
        ax_dot.text(rr, yy + 0.05, "  " + txt, va="center", fontsize=8, color=C_TEXT)
    ax_dot.axvline(ref_rate, color=C_REF, linestyle="--", linewidth=1.0, zorder=1)
    ax_dot.text(ref_rate, y.max() + 0.75, f"{ref_label} {ref_rate:.2f}%", ha="left", va="bottom", fontsize=8, color=C_REF)
    hi = np.nanmax(r) if xmax_dot is None else xmax_dot
    ax_dot.set_xlim(0, max(hi * 1.55, ref_rate * 1.6, 0.05))
    ax_dot.set_ylim(y.min() - 0.6, y.max() + 1.2)
    ax_bar.set_ylim(y.min() - 0.6, y.max() + 1.2)
    ax_dot.set_yticks([])
    ax_dot.set_xlabel("검출률 (%)")
    for s in ("top", "right", "left"):
        ax_dot.spines[s].set_visible(False)
    ax_dot.grid(axis="x", color=C_GRID, linewidth=0.8)
    ax_dot.set_axisbelow(True)
    return r


# =========================================================== 2. 품목
def sec2(m: pd.DataFrame):
    N, P = len(m), int(m.y.sum())
    g = m.groupby(["lv1_nm", "route_ko"]).agg(n=("y", "size"), pos=("y", "sum")).unstack(fill_value=0)
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    for c in ("n_국내", "n_해외", "pos_국내", "pos_해외"):
        if c not in g:
            g[c] = 0
    g["n"] = g["n_국내"] + g["n_해외"]; g["pos"] = g["pos_국내"] + g["pos_해외"]
    g = g.sort_values("n", ascending=False)
    code_of = m.groupby("lv1_nm")["lv1_cd"].first()
    rows = []
    for k, r in g.iterrows():
        rows.append({"품목(1차 분류)": k, "1차 분류 코드": code_of.get(k) if isinstance(code_of.get(k), str) else "(코드 없음)",
                     "국내 건수": int(r.n_국내), "국내 검출": int(r.pos_국내), "국내 검출률(%)": fmt_rate(r.pos_국내, r.n_국내),
                     "해외 건수": int(r.n_해외), "해외 검출": int(r.pos_해외), "해외 검출률(%)": fmt_rate(r.pos_해외, r.n_해외),
                     "합계 건수": int(r.n), "합계 검출": int(r.pos), "합계 검출률(%)": fmt_rate(r.pos, r.n),
                     "비중(%)": f"{r.n / N * 100:.1f}", "검출 비중(%)": f"{r.pos / P * 100:.1f}"})
    nd = int((m.route_ko == "국내").sum()); no = int((m.route_ko == "해외").sum())
    pdm = int(m.loc[m.route_ko == "국내", "y"].sum()); pov = int(m.loc[m.route_ko == "해외", "y"].sum())
    rows.append({"품목(1차 분류)": "합계", "1차 분류 코드": "", "국내 건수": nd, "국내 검출": pdm,
                 "국내 검출률(%)": f"{pdm / nd * 100:.2f}", "해외 건수": no, "해외 검출": pov,
                 "해외 검출률(%)": f"{pov / no * 100:.2f}", "합계 건수": N, "합계 검출": P,
                 "합계 검출률(%)": f"{P / N * 100:.2f}", "비중(%)": "100.0", "검출 비중(%)": "100.0"})
    t = pd.DataFrame(rows)
    save_csv(t, "t4_04_품목_1차분류.csv")
    # 그림
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FIGW["f4_01"], 3.9), gridspec_kw={"width_ratios": [2.15, 1], "wspace": 0.07})
    bar_dot(a1, a2, list(g.index), g["n_국내"].to_numpy(), g["n_해외"].to_numpy(), g["pos"].to_numpy(),
            P / N * 100, "전체")
    a1.legend(loc="lower right", frameon=True, fontsize=8)
    save_fig(fig, "f4_01_품목별_건수_검출률.png")
    facts["2가나"] = {"순서(이름, 건수, 비중1자리, 검출, 검출률2자리, 검출비중1자리)": [
                        (k, int(r.n), round(r.n / N * 100, 1), int(r.pos), round(r.pos / r.n * 100, 2) if r.n else None,
                         round(r.pos / P * 100, 1)) for k, r in g.iterrows()],
                     "국내_상위": [(k, int(v), round(v / nd * 100, 1)) for k, v in g["n_국내"].sort_values(ascending=False).head(4).items()],
                     "해외_상위": [(k, int(v), round(v / no * 100, 1)) for k, v in g["n_해외"].sort_values(ascending=False).head(4).items()],
                     "경로별_검출률": {k: [fmt_rate(r.pos_국내, r.n_국내), fmt_rate(r.pos_해외, r.n_해외)] for k, r in g.iterrows()},
                     "검출없음": [k for k, r in g.iterrows() if r.pos == 0]}

    # 2.다 경로별 상위 10 품목군(2단계)
    fig, axes = plt.subplots(2, 2, figsize=(FIGW["f4_02"], 7.6), gridspec_kw={"width_ratios": [1.9, 1], "wspace": 0.07, "hspace": 0.32})
    allrows = []
    fx = {}
    for i, (r, col) in enumerate((("국내", C_DOM), ("해외", C_OV))):
        sub = m[m.route_ko == r]
        gg = sub.groupby("p2_nm").agg(n=("y", "size"), pos=("y", "sum"), code=("p2", "first")).sort_values("n", ascending=False)
        top = gg.head(10)
        mean_r = sub.y.mean() * 100
        # 점 옆 글자(검출률·검출 건수)가 그림 밖으로 나가지 않게 점 축을 넓힘(그림 폭 16cm 이하로 좁힌 뒤, 11-19 2차 검수)
        rmax = float(np.nanmax(np.where(top["n"].to_numpy() >= 100, top["pos"].to_numpy() / top["n"].to_numpy() * 100, np.nan)))
        bar_dot(axes[i, 0], axes[i, 1], list(top.index), top["n"].to_numpy(), None, top["pos"].to_numpy(), mean_r,
                f"{r} 평균", dot_text="rate_n", stacked=False, colors=col, xmax_dot=rmax * 1.3)
        axes[i, 0].set_title(F402_TITLE.format(r=r), loc="left", fontsize=9.5, color=C_TEXT)
        if i == 0:
            axes[i, 0].set_xlabel("")
            axes[i, 1].set_xlabel("")
        for k, x in gg.iterrows():
            allrows.append({"경로": r, "품목군(2단계)": k, "2단계 코드": x.code, "건수": int(x.n), "검출": int(x.pos),
                            "검출률(%)": fmt_rate(x.pos, x.n), "경로 내 비중(%)": f"{x.n / len(sub) * 100:.1f}",
                            "상위10": "예" if k in top.index else ""})
        top3 = gg.head(3)
        fx[r] = {"상위3": [(k, int(x.n), round(x.n / len(sub) * 100, 1)) for k, x in top3.iterrows()],
                 "상위3_합비중": round(top3.n.sum() / len(sub) * 100, 1), "평균검출률": round(mean_r, 2),
                 "상위10_평균초과": [(k, round(x.pos / x.n * 100, 2), int(x.pos)) for k, x in top.iterrows() if x.pos / x.n * 100 > mean_r]}
    save_fig(fig, "f4_02_경로별_상위10_품목군.png")
    save_csv(pd.DataFrame(allrows), "t4_04b_경로별_품목군_전체.csv")
    facts["2다"] = fx


# =========================================================== 3. 시기
def two_panel_time(m, key, xs, xlabel, fname, note=None):
    gd = m[m.route_ko == "국내"].groupby(key).agg(n=("y", "size"), pos=("y", "sum")).reindex(xs, fill_value=0)
    go = m[m.route_ko == "해외"].groupby(key).agg(n=("y", "size"), pos=("y", "sum")).reindex(xs, fill_value=0)
    ga = m.groupby(key).agg(n=("y", "size"), pos=("y", "sum")).reindex(xs, fill_value=0)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6.6, 5.2), sharex=True, gridspec_kw={"hspace": 0.18})
    x = np.arange(len(xs))
    a1.bar(x, gd.n, color=C_DOM, width=0.68, label="국내")
    a1.bar(x, go.n, bottom=gd.n, color=C_OV, width=0.68, label="해외")
    a1.set_ylabel("건수")
    a1.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{int(v):,}"))
    style_ax(a1, "y")
    a1.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=8)
    ra = rate(ga.pos, ga.n).astype(float); rd = rate(gd.pos, gd.n).astype(float)
    ra[ga.n.to_numpy() < 100] = np.nan          # 건수 100건 미만 = 검출률 표기 안 함(표 '-' 와 같은 규칙)
    rd[gd.n.to_numpy() < 100] = np.nan
    blank = {"전체": [str(v) for v, n in zip(xs, ga.n) if n < 100], "국내": [str(v) for v, n in zip(xs, gd.n) if n < 100]}
    overall = m.y.mean() * 100
    a2.plot(x, ra, color="#000000", marker="o", markersize=4, linewidth=1.6, label="전체 검출률")
    a2.plot(x, rd, color=C_DOM, marker="o", markersize=4, linewidth=1.6, label="국내 검출률")
    a2.axhline(overall, color=C_REF, linestyle="--", linewidth=1.0, label=f"전체 평균 {overall:.2f}%")
    a2.set_ylabel("검출률 (%)")
    a2.set_ylim(0, max(np.nanmax(ra), np.nanmax(rd)) * 1.25)
    style_ax(a2, "y")
    a2.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False, fontsize=8)
    a2.set_xticks(x, [str(v) for v in xs])
    a2.set_xlabel(xlabel)
    if note:                                       # 쓰지 않음(※ 는 HWP 본문) — 남겨 둔 인자
        fig.text(0.02, -0.01, note, fontsize=8, color=C_TEXT)
    save_fig(fig, fname)
    facts.setdefault("그림_100건미만_빈칸", {})[fname] = blank
    t = pd.DataFrame({key: xs, "국내 건수": gd.n.to_numpy(), "국내 검출": gd.pos.to_numpy(),
                      "국내 검출률(%)": [fmt_rate(p, n) for p, n in zip(gd.pos, gd.n)],
                      "해외 건수": go.n.to_numpy(), "해외 검출": go.pos.to_numpy(),
                      "해외 검출률(%)": [fmt_rate(p, n) for p, n in zip(go.pos, go.n)],
                      "합계 건수": ga.n.to_numpy(), "합계 검출": ga.pos.to_numpy(),
                      "합계 검출률(%)": [fmt_rate(p, n) for p, n in zip(ga.pos, ga.n)]})
    return t, gd, go, ga


def sec3(m: pd.DataFrame):
    t, gd, go, ga = two_panel_time(m, "month", list(range(1, 13)), "월 (기준일 기준)", "f4_03_월별_건수_검출률.png")
    t.rename(columns={"month": "월"}).to_csv(BASE / "t4_05a_월별.csv", index=False, encoding="utf-8-sig")
    rd = rate(gd.pos, gd.n); ro = rate(go.pos, go.n)
    facts["3가"] = {"국내건수범위": [int(gd.n.min()), int(gd.n.max())], "해외건수범위": [int(go.n.min()), int(go.n.max())],
                   "국내건수_최대월": int(gd.n.idxmax()), "국내건수_최소월": int(gd.n.idxmin()),
                   "해외건수_최대월": int(go.n.idxmax()), "해외건수_최소월": int(go.n.idxmin()),
                   "국내검출률": [[round(float(np.nanmin(rd)), 2), int(gd.index[np.nanargmin(rd)])], [round(float(np.nanmax(rd)), 2), int(gd.index[np.nanargmax(rd)])]],
                   "해외검출률": [[round(float(np.nanmin(ro)), 2), int(go.index[np.nanargmin(ro)])], [round(float(np.nanmax(ro)), 2), int(go.index[np.nanargmax(ro)])]],
                   "전체평균": round(m.y.mean() * 100, 2),
                   "합계건수": {int(k): int(v) for k, v in ga.n.items()},
                   "국내건수": {int(k): int(v) for k, v in gd.n.items()},
                   "해외검출률_2자리": {int(k): round(float(v), 2) for k, v in zip(go.index, ro)},
                   "국내검출률_2자리": {int(k): round(float(v), 2) for k, v in zip(gd.index, rd)}}
    # 계절
    rows = []
    for s in SEASON_ORDER:
        sub = m[m.season == s]
        d_ = sub[sub.route_ko == "국내"]; o_ = sub[sub.route_ko == "해외"]
        rows.append({"계절": SEASON_LABEL[s], "국내 건수": len(d_), "국내 검출": int(d_.y.sum()), "국내 검출률(%)": fmt_rate(d_.y.sum(), len(d_)),
                     "해외 건수": len(o_), "해외 검출": int(o_.y.sum()), "해외 검출률(%)": fmt_rate(o_.y.sum(), len(o_)),
                     "합계 건수": len(sub), "합계 검출": int(sub.y.sum()), "합계 검출률(%)": fmt_rate(sub.y.sum(), len(sub))})
    d_ = m[m.route_ko == "국내"]; o_ = m[m.route_ko == "해외"]
    rows.append({"계절": "합계", "국내 건수": len(d_), "국내 검출": int(d_.y.sum()), "국내 검출률(%)": fmt_rate(d_.y.sum(), len(d_)),
                 "해외 건수": len(o_), "해외 검출": int(o_.y.sum()), "해외 검출률(%)": fmt_rate(o_.y.sum(), len(o_)),
                 "합계 건수": len(m), "합계 검출": int(m.y.sum()), "합계 검출률(%)": fmt_rate(m.y.sum(), len(m))})
    ts = pd.DataFrame(rows)
    save_csv(ts, "t4_05_계절별_건수_검출률.csv")
    dr = [float(x) for x in ts["국내 검출률(%)"][:4]]; orr = [float(x) for x in ts["해외 검출률(%)"][:4]]
    facts["3나"] = {"국내": [min(dr), max(dr), SEASON_ORDER[int(np.argmax(dr))], round(max(dr) - min(dr), 2)],
                   "해외": [min(orr), max(orr), SEASON_ORDER[int(np.argmax(orr))]]}
    # 연도
    years = list(range(int(m.year.min()), int(m.year.max()) + 1))
    first = m.d.min().date().isoformat(); last = m.d.max().date().isoformat()
    note = f"※ {years[0]}년은 {int(first[5:7])}월 {int(first[8:10])}일부터, {years[-1]}년은 {int(last[5:7])}월 {int(last[8:10])}일까지만 포함함(기준일 기준)"
    t, gd, go, ga = two_panel_time(m, "year", years, "연도 (기준일 기준)", "f4_04_연도별_건수_검출률.png", note=None)
    t.rename(columns={"year": "연도"}).to_csv(BASE / "t4_05b_연도별.csv", index=False, encoding="utf-8-sig")
    ra = rate(ga.pos, ga.n)
    ra15 = np.array([r for y, r in zip(ga.index, ra) if y != 2015])
    facts["3다"] = {"건수": {int(y): int(n) for y, n in ga.n.items()}, "검출률": {int(y): round(float(r), 2) for y, r in zip(ga.index, ra)},
                   "검출률범위": [round(float(np.nanmin(ra)), 2), round(float(np.nanmax(ra)), 2)],
                   "검출률범위_2015제외": [round(float(np.nanmin(ra15)), 2), round(float(np.nanmax(ra15)), 2)],
                   "국내건수": {int(y): int(n) for y, n in gd.n.items()}, "주석(HWP 본문 ※)": note}


# =========================================================== 4. 지역
def sec4(m: pd.DataFrame):
    sn = sido_names(); nn = nation_names()
    d_ = m[m.route_ko == "국내"].copy()
    d_["sido_nm"] = d_.sido.map(sn)
    assert d_.sido_nm.notna().all(), d_.loc[d_.sido_nm.isna(), "sido"].unique()
    g = d_.groupby("sido_nm").agg(n=("y", "size"), pos=("y", "sum"), code=("sido", "first")).sort_values("n", ascending=False)
    mean_r = d_.y.mean() * 100
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FIGW["f4_05"], 5.6), gridspec_kw={"width_ratios": [2.15, 1], "wspace": 0.07})
    bar_dot(a1, a2, list(g.index), g.n.to_numpy(), None, g.pos.to_numpy(), mean_r, "국내 평균", stacked=False, colors=C_DOM)
    save_fig(fig, "f4_05_국내_시도별_건수_검출률.png")
    rows = [{"시도": k, "시도 코드(두 자리)": x.code, "건수": int(x.n), "비율(%)": f"{x.n / len(d_) * 100:.1f}",
             "검출": int(x.pos), "검출률(%)": fmt_rate(x.pos, x.n)} for k, x in g.iterrows()]
    rows.append({"시도": "합계", "시도 코드(두 자리)": "", "건수": len(d_), "비율(%)": "100.0", "검출": int(d_.y.sum()),
                 "검출률(%)": f"{mean_r:.2f}"})
    save_csv(pd.DataFrame(rows), "t4_06_국내_시도별_건수_검출률.csv")
    rr = (g.pos / g.n * 100).sort_values(ascending=False)
    facts["4가"] = {"상위3": [(k, int(x.n), round(x.n / len(d_) * 100, 1)) for k, x in g.head(3).iterrows()],
                   "상위3_합비중": round(g.head(3).n.sum() / len(d_) * 100, 1),
                   "검출률_높은3": [(k, round(v, 2)) for k, v in rr.head(3).items()],
                   "검출률_낮은3": [(k, round(v, 2)) for k, v in rr.tail(3).items()], "시도수": len(g), "국내평균": round(mean_r, 2)}
    # 해외
    o_ = m[m.route_ko == "해외"].copy()
    o_["nation_nm"] = o_.nation_a3.map(nn)
    miss = o_.loc[o_.nation_nm.isna(), "nation_a3"].unique()
    assert len(miss) == 0, miss
    g = o_.groupby("nation_nm").agg(n=("y", "size"), pos=("y", "sum"), code=("nation_a3", "first")).sort_values(["n"], ascending=False)
    top = g.head(20)
    mean_o = o_.y.mean() * 100
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FIGW["f4_06"], 6.2), gridspec_kw={"width_ratios": [2.15, 1], "wspace": 0.07})
    bar_dot(a1, a2, list(top.index), top.n.to_numpy(), None, top.pos.to_numpy(), mean_o, "해외 평균", dot_text="rate_n",
            stacked=False, colors=C_OV)
    save_fig(fig, "f4_06_해외_국가별_건수_검출률.png")
    rows = [{"국가": k, "국가 코드(alpha-3)": x.code, "건수": int(x.n), "비율(%)": f"{x.n / len(o_) * 100:.1f}",
             "검출": int(x.pos), "검출률(%)": fmt_rate(x.pos, x.n)} for k, x in top.iterrows()]
    rows.append({"국가": "상위 20 합계", "국가 코드(alpha-3)": "", "건수": int(top.n.sum()),
                 "비율(%)": f"{top.n.sum() / len(o_) * 100:.1f}", "검출": int(top.pos.sum()),
                 "검출률(%)": fmt_rate(top.pos.sum(), top.n.sum())})
    rows.append({"국가": "해외 전체", "국가 코드(alpha-3)": "", "건수": len(o_), "비율(%)": "100.0", "검출": int(o_.y.sum()),
                 "검출률(%)": f"{mean_o:.2f}"})
    save_csv(pd.DataFrame(rows), "t4_07_해외_국가별_상위20.csv")
    allr = [{"국가": k, "국가 코드(alpha-3)": x.code, "건수": int(x.n), "검출": int(x.pos), "검출률(%)": fmt_rate(x.pos, x.n)}
            for k, x in g.iterrows()]
    save_csv(pd.DataFrame(allr), "t4_07b_해외_국가별_전체.csv")
    above = [(k, round(x.pos / x.n * 100, 2), int(x.pos)) for k, x in top.iterrows() if x.pos / x.n * 100 > mean_o]
    facts["4나"] = {"상위5": [(k, int(x.n), round(x.n / len(o_) * 100, 1)) for k, x in g.head(5).iterrows()],
                   "상위5_합비중": round(g.head(5).n.sum() / len(o_) * 100, 1), "해외평균": round(mean_o, 2),
                   "상위20중_평균초과": above, "국가수": len(g), "KOR_행": int((o_.nation_a3 == "KOR").sum()),
                   "KOR_검출": int(o_.loc[o_.nation_a3 == "KOR", "y"].sum())}


# =========================================================== 5. 검출 분포·판정 칸·분할
def sec5(m: pd.DataFrame):
    N, P = len(m), int(m.y.sum())
    # [B] 그림의 왼쪽 패널(검출·불검출 막대)만 그림 — 오른쪽 '경로별 원본 판정코드 구성'은 해당 없음이라 그리지 않음
    #   (11-19 2차 검수: 경로별 검출·불검출로 바꿔 넣었던 오른쪽 패널은 t4_02 와 같은 수치라 삭제, '해당 없으면 하지마')
    fig, a1 = plt.subplots(figsize=(FIGW["f4_07"], 3.0))
    vals = [N - P, P]
    a1.bar([0, 1], vals, color=[C_GRAY, C_DOM], width=0.6)
    for i, v in enumerate(vals):
        a1.text(i, v + N * 0.015, f"{v:,}건 ({v / N * 100:.2f}%)", ha="center", va="bottom", fontsize=8)
    a1.set_xlim(-0.75, 1.75)
    a1.set_xticks([0, 1], ["불검출", "검출"])
    a1.set_ylabel("건수")
    a1.set_ylim(0, N * 1.15)
    a1.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{int(v):,}"))
    style_ax(a1, "y")
    # 패널 하나라 그림 안 제목은 두지 않음(캡션 '[그림 n] 검출·불검출 분포'와 겹침 — 그림 안에는 캡션을 넣지 않는 규칙)
    # 경로별 수치는 보조 표(t4_08)로만 둠(본문 5.가 문장의 국내·해외 검출률 출처)
    rows = []
    for r in ("국내", "해외"):
        sub = m[m.route_ko == r]
        rows.append({"경로": r, "검출": int(sub.y.sum()), "불검출": len(sub) - int(sub.y.sum()), "건수": len(sub),
                     "검출률(%)": f"{sub.y.mean() * 100:.2f}", "검출 1건당 불검출(건)": round((len(sub) - sub.y.sum()) / sub.y.sum(), 1)})
    rows.append({"경로": "합계", "검출": P, "불검출": N - P, "건수": N, "검출률(%)": f"{P / N * 100:.2f}",
                 "검출 1건당 불검출(건)": round((N - P) / P, 1)})
    save_fig(fig, "f4_07_검출_불검출_분포.png")
    save_csv(pd.DataFrame(rows), "t4_08_경로별_검출_불검출.csv")
    jr = m.judge_result.value_counts().to_dict()
    facts["5가"] = {"검출": P, "검출%": pct(P, N), "불검출": N - P, "불검출%": pct(N - P, N), "1건당불검출": round((N - P) / P, 1),
                   "국내검출률": rows[0]["검출률(%)"], "해외검출률": rows[1]["검출률(%)"]}
    facts["5나"] = {"판정칸_값": {str(k): int(v) for k, v in jr.items()},
                   "판정칸_칼럼": "judge_result", "적합부적합_코드": "시료 파일에는 없음 — DB 원천 판정 컬럼은 확인하지 않음(MAP [확인 필요] 2)"}
    # 분할(시료 단위, lst.folds.count_split 와 같은 정의)
    sys.path.insert(0, str(WORK / "code_food2c"))
    from lst import folds as fd
    dd = fd.day_ints(m["d"])
    y = m["y"].to_numpy(); ov = (m["src_route"] == "overseas").to_numpy()
    rows = []
    union_val = np.zeros(len(m), bool)
    for name, lab in (("fold1", "교차검증 fold 1"), ("fold2", "교차검증 fold 2"), ("fold3", "교차검증 fold 3"), ("refit", "최종 학습·평가")):
        sp = fd.SPLITS[name]
        tr = fd.train_mask(dd, sp); sc = fd.scoring_sample_mask(dd, sp)
        c = fd.count_split(dd, y, m["src_route"].to_numpy(), sp)
        assert c["train_n"] == int(tr.sum()) and c["score_n"] == int(sc.sum())
        D = lambda v: str(np.datetime64(int(v), "D"))  # noqa: E731
        lo_d, hi_d = D(sp.score_start + 1), D(sp.score_end + 60)
        rows.append({"분할": lab, "구분": "학습", "기준일(d) 범위": f"~ {D(sp.train_end)}",
                     "예측 기준일(T) 범위": "", "건수": int(tr.sum()), "검출": int(y[tr].sum()),
                     "검출률(%)": f"{y[tr].mean() * 100:.2f}", "해외 건수": int((tr & ov).sum()), "해외 검출": int(y[tr & ov].sum())})
        rows.append({"분할": lab, "구분": "평가" if name == "refit" else "검증",
                     "기준일(d) 범위": f"{lo_d} ~ {hi_d}",
                     "예측 기준일(T) 범위": f"{D(sp.score_start)} ~ {D(sp.score_end)}",
                     "건수": int(sc.sum()), "검출": int(y[sc].sum()), "검출률(%)": f"{y[sc].mean() * 100:.2f}",
                     "해외 건수": int((sc & ov).sum()), "해외 검출": int(y[sc & ov].sum())})
        if name != "refit":
            union_val |= sc
        else:
            # 평가 채점 대상 = 평가 기간 끝 3개월 중 이전 3년 같은 달 평균의 70% 미만인 달(12_incomplete_months.json: 해외 2026-06) 기준일 시료를 제외한 것
            #   — 제5·6절 묶음(model M03·srv t6_eval_data)의 평가 시료 수와 같은 기준
            inc0 = json.load(open(APPLY / "12_incomplete_months.json", encoding="utf-8"))["incomplete"]
            ym = m["d"].dt.strftime("%Y-%m").to_numpy()
            drop = np.zeros(len(m), bool)
            for r_, ym_ in inc0:
                drop |= (m["src_route"].to_numpy() == r_) & (ym == ym_)
            sc2 = sc & ~drop
            rows.append({"분할": lab, "구분": "평가(채점 대상)",
                         "기준일(d) 범위": f"{lo_d} ~ {hi_d}(해외 2026-06 기준일 {int((sc & drop).sum())}건 제외)",
                         "예측 기준일(T) 범위": f"{D(sp.score_start)} ~ {D(sp.score_end)}",
                         "건수": int(sc2.sum()), "검출": int(y[sc2].sum()), "검출률(%)": f"{y[sc2].mean() * 100:.2f}",
                         "해외 건수": int((sc2 & ov).sum()), "해외 검출": int(y[sc2 & ov].sum())})
    tr = fd.train_mask(dd, fd.SPLITS["refit"]); te = fd.scoring_sample_mask(dd, fd.SPLITS["refit"])
    neither = ~(tr | te)
    t = pd.DataFrame(rows)
    save_csv(t, "t4_09_분할별_건수_검출.csv")
    facts["5다"] = {"학습": [int(tr.sum()), int(y[tr].sum()), round(y[tr].mean() * 100, 2)],
                   "검증(3 fold 합)": [int(union_val.sum()), int(y[union_val].sum()), round(y[union_val].mean() * 100, 2)],
                   "평가": [int(te.sum()), int(y[te].sum()), round(y[te].mean() * 100, 2)],
                   "평가(채점 대상)": [int(rows[-1]["건수"]), int(rows[-1]["검출"]), rows[-1]["검출률(%)"],
                                   int(rows[-1]["해외 건수"]), int(rows[-1]["해외 검출"])],
                   "학습·평가 어디에도 없음": [int(neither.sum()), int(y[neither].sum()),
                                         sorted({str(x.date()) for x in m.loc[neither, "d"]})[:5]],
                   "부적합": "시료 파일에는 적합·부적합 판정 컬럼이 없어 셀 수 없음 — DB 원천 판정 컬럼은 확인하지 않음"}
    # 덜 찬 달(평가에서 뺀 해외 2026-06)
    inc = json.load(open(APPLY / "12_incomplete_months.json", encoding="utf-8"))
    sub = m[(m.src_route == "overseas") & (m.d.dt.strftime("%Y-%m") == "2026-06")]
    facts["5다"]["덜찬달"] = {"규칙": inc["rule"], "대상": inc["incomplete"], "시료": len(sub), "검출": int(sub.y.sum())}


def redraw_f4_02_from_csv():
    """(11-19 명세 4회차) f4_02 칸 제목만 바꿔 다시 그림 - 숫자는 이미 저장된 CSV(t4_04b·t4_02)에서 그대로 읽음.

    sec2 와 같은 그리기(bar_dot·축 설정). 상위 10 = t4_04b '상위10' 예(경로 안 건수 순서 그대로), 평균 = t4_02 경로 행.
    """
    tb = pd.read_csv(BASE / "t4_04b_경로별_품목군_전체.csv", encoding="utf-8-sig", dtype={"상위10": str})
    rt = pd.read_csv(BASE / "t4_02_경로별_건수_검출.csv", encoding="utf-8-sig").set_index("경로")
    fig, axes = plt.subplots(2, 2, figsize=(FIGW["f4_02"], 7.6), gridspec_kw={"width_ratios": [1.9, 1], "wspace": 0.07, "hspace": 0.32})
    for i, (r, col) in enumerate((("국내", C_DOM), ("해외", C_OV))):
        top = tb[(tb["경로"] == r) & (tb["상위10"] == "예")]
        assert len(top) == 10
        n = top["건수"].to_numpy(); pos = top["검출"].to_numpy()
        mean_r = rt.loc[r, "검출"] / rt.loc[r, "건수"] * 100
        rmax = float(np.nanmax(np.where(n >= 100, pos / n * 100, np.nan)))
        bar_dot(axes[i, 0], axes[i, 1], list(top["품목군(2단계)"]), n, None, pos, mean_r,
                f"{r} 평균", dot_text="rate_n", stacked=False, colors=col, xmax_dot=rmax * 1.3)
        axes[i, 0].set_title(F402_TITLE.format(r=r), loc="left", fontsize=9.5, color=C_TEXT)
        if i == 0:
            axes[i, 0].set_xlabel("")
            axes[i, 1].set_xlabel("")
    save_fig(fig, "f4_02_경로별_상위10_품목군.png")


def main():
    if "--only-f4_02" in sys.argv:
        redraw_f4_02_from_csv()
        return
    m = add_item_names(load_samples())
    sec1(m); sec2(m); sec3(m); sec4(m); sec5(m)
    json.dump(facts, open(WORK / "desc_facts.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
    print(json.dumps(facts, ensure_ascii=False, indent=1, default=str)[:12000])


if __name__ == "__main__":
    main()

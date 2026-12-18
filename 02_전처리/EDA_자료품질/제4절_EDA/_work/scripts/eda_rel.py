"""제4절 6항 예측변수 간 관계 분석 — Pearson·Spearman·계층 군집·VIF·Cramér's V·Correlation ratio·Point-biserial.

입력: _work/feats/feats.parquet(build_feats.py — 최종 판 입력 원값, 서버 전처리기 통계와 대조 일치)
      + 시료 표(y·src_route·sido·sgg·p2·p3).
- 수치형 314개 = 시계열 요약 243(40채널 × 6 + 누적 3채널 합계) + 정적 수치 71.
- 범주형 7개 = p2·p3·sido·sgg(최종 모델 x_cat) + src_route(x_static 경로 0/1) + season·aw_label(x_static 원핫).
- Pearson·Spearman·군집·VIF = 무작위 표본 100,000행(씨앗 20261118), 결측은 쌍마다 둘 다 값 있는 행으로(Pearson·
  Spearman), VIF 는 변수 평균으로 채움 — 최종 모델 전처리('표준화 → 결측 0' = 평균 채움)와 같은 방식이나, 채운 값은
  최종 학습 구간 585,102행의 평균이 아니라 이 표본 100,000행의 평균.
- Cramér's V·Correlation ratio·Point-biserial = 시료 676,150행 전부(결측은 변수마다 값 있는 행).
- 그림 안에는 ※ 문구를 넣지 않음(※ 는 HWP 본문 — MAP.md). 그림 폭은 본문 폭(약 16cm = 6.3in) 기준.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import rankdata
from matplotlib.colors import LinearSegmentedColormap

sys.path.insert(0, str(Path(__file__).parent))
from common import BASE, WORK, MIR, C_DOM, C_OV, C_GRID, C_REF, C_TEXT, style_ax, save_csv, save_fig, plt  # noqa: E402
import varmeta as vm  # noqa: E402

REL = WORK / "rel"
REL.mkdir(exist_ok=True)
SEED = 20261118
N_SAMPLE = 100_000
FIGW_VIF = 5.1          # VIF 막대 그림 폭(인치) — 저장 뒤 16cm 이하
CATS = ("p2", "p3", "sido", "sgg", "src_route", "season", "aw_label")
facts: dict = {}
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


# ------------------------------------------------------------------ 자료
def load():
    f = pq.read_table(WORK / "feats/feats.parquet").to_pandas()
    s = pq.read_table(MIR / "results/s0/0-1/apply/samples.parquet",
                      columns=["lims_data_key", "y", "src_route", "sido", "sgg", "p2", "p3", "d"]).to_pandas()
    m = s.merge(f, on="lims_data_key", how="inner", validate="one_to_one")
    assert len(m) == len(s) == 676_150
    return m


# ------------------------------------------------------------------ 상관 계산
def pearson_pairwise(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """쌍마다 둘 다 값 있는 행으로 Pearson r (정확), 그리고 쌍마다 행 수."""
    M = ~np.isnan(X)
    mu = np.nanmean(X, axis=0)
    A = np.where(M, X - mu, 0.0)
    Mf = M.astype(np.float64)
    n = Mf.T @ Mf
    Sx = A.T @ Mf                      # Sx[i, j] = Σ_{i·j 둘 다} x_i
    Sxx = (A * A).T @ Mf
    Sxy = A.T @ A
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = Sxy - Sx * Sx.T / n
        vx = Sxx - Sx ** 2 / n
        r = cov / np.sqrt(vx * vx.T)
    r[n < 3] = np.nan
    np.fill_diagonal(r, 1.0)
    return np.clip(r, -1, 1), n


def spearman_pairwise(X: np.ndarray) -> np.ndarray:
    """쌍마다 둘 다 값 있는 행에서 순위(동순위 평균)를 다시 매겨 Pearson — 결측 모양이 같은 칼럼끼리 묶어 계산(정확)."""
    p = X.shape[1]
    M = ~np.isnan(X)
    pat, inv = np.unique(M.T, axis=0, return_inverse=True)
    groups = {g: np.flatnonzero(inv.ravel() == g) for g in range(pat.shape[0])}
    R = np.full((p, p), np.nan)
    cache: dict = {}
    for g1 in groups:
        for g2 in groups:
            if g2 < g1:
                continue
            rows = pat[g1] & pat[g2]
            key = rows.tobytes()
            cols = np.union1d(groups[g1], groups[g2])
            if key not in cache:
                cache = {key: {}}            # 행 묶음이 바뀌면 이전 캐시는 버림(메모리)
            need = [c for c in cols if c not in cache[key]]
            if need:
                sub = X[np.ix_(rows, need)]
                rk = rankdata(sub, axis=0, method="average")
                rk = rk - rk.mean(axis=0)
                sd = np.sqrt((rk ** 2).mean(axis=0))
                with np.errstate(invalid="ignore", divide="ignore"):
                    z = rk / sd
                for j, c in enumerate(need):
                    cache[key][c] = z[:, j]
            Z1 = np.stack([cache[key][c] for c in groups[g1]], axis=1)
            Z2 = np.stack([cache[key][c] for c in groups[g2]], axis=1)
            blk = Z1.T @ Z2 / rows.sum()
            R[np.ix_(groups[g1], groups[g2])] = blk
            R[np.ix_(groups[g2], groups[g1])] = blk.T
    np.fill_diagonal(R, 1.0)
    return np.clip(R, -1, 1)


def fmt_r(r: float) -> str:
    """소수 넷째 자리, 반올림하면 ±1.0000 이 되지만 1 이 아닌 값은 여섯째 자리까지."""
    if abs(round(r, 4)) == 1.0 and abs(r) < 1.0:
        return f"{r:.6f}"
    return f"{r:.4f}"


def same_by_definition(a: str, b: str) -> bool:
    """정의상 같은 조합(합계 = 평균 × 값 있는 날 수): 누적 채널 sum↔mean, gr1_sum↔gr1_mean."""
    s = {a, b}
    for ch in vm.CUM:
        if s == {f"{ch}__sum", f"{ch}__mean"}:
            return True
    return s == {"gr1_sum", "gr1_mean"}


def same_by_definition_b(a: str, b: str) -> bool:
    """[확인 필요 7] 기본안([B] 파란 안내 '정의상 같은 조합은 표에서 빼고 ※로 밝힐 것'): 합계–평균 4쌍에 더해
    평균기온 (60일 평균)–평균기온 최적 범위까지 거리 (60일 평균)도 뺌 — 날마다 거리 = 30 − 평균기온(평균기온 < 30℃,
    lst/wxfeat.py _dist·RG tavg_opt (30, 37)), 같은 날들의 평균이라 window 의 모든 날이 30℃ 미만이면 두 값이 한 직선 위에 있음.
    또 합계 변수(강수량·일조시간·일사량·온도 생장 적합도의 60일 합계)가 든 조합은 같은 상대와 그 평균 변수의 조합과
    정의상 같은 값이라(합계 = 평균 × 값 있는 날 수) 평균 변수 조합으로만 적고 합계 변수 조합은 뺌."""
    sums = {f"{c}__sum" for c in vm.CUM} | {"gr1_sum"}
    return (same_by_definition(a, b) or {a, b} == {"avg_temp__mean", "rg_tavg_opt_dist_mean"}
            or bool({a, b} & sums))


def top_pairs(R: np.ndarray, cols: list[str], k: int = 6, exclude_def=True, rule=None):
    rule = rule or same_by_definition
    iu = np.triu_indices(len(cols), 1)
    v = R[iu]
    order = np.argsort(-np.abs(np.nan_to_num(v, nan=0)))
    out, excluded = [], []
    for o in order:
        a, b = cols[iu[0][o]], cols[iu[1][o]]
        if exclude_def and rule(a, b):
            excluded.append((a, b, float(v[o])))
            continue
        out.append((a, b, float(v[o])))
        if len(out) >= k:
            break
    return out, excluded


def pair_counts(R: np.ndarray, thr=(0.85, 0.90, 0.95, 0.98)):
    iu = np.triu_indices(R.shape[0], 1)
    a = np.abs(R[iu])
    a = a[~np.isnan(a)]
    return {f"|r|>={t:.2f}": int((a >= t).sum()) for t in thr}, a


# ------------------------------------------------------------------ 그림
def diverging_cmap():
    return LinearSegmentedColormap.from_list("bo", ["#1f5fae", C_DOM, "#ffffff", C_OV, "#b8441b"], N=256)


# heatmap 축 묶음(그림 전용 순서 — 묶음이 붙어 있게 다시 늘어놓음, 계산·표 순서는 vm.ordered_numeric() 그대로)
#   기상 묶음은 변수군(기온·강수·대기질·지중온도·토양수분·바람·일조·일사 순)별 이름, 이동평균 차감은 같은 순서로 한 묶음,
#   추가 수치형은 변수군(작은 군은 합침). 이름이 겹치지 않게 작은 묶음을 큰 묶음 사이에 둠.
PLOT_WX_GROUPS = ("기온", "강수", "대기질", "지중온도", "토양수분", "바람", "일조·일사")
# (14회차, 11-20) 그림 안 이름을 본문 이름으로: '검출 이력' → '검사·검출 이력', '식품·토양·지역·축사' → '식품·토양·지역 외부 지표'
#   (본문은 친환경 인증 면적 비율·지하수 정기수질검사 적합률·축사 밀도 3개를 '지역 외부 지표'라 부름). 변수군 값(varmeta)·표·CSV 는 그대로
PLOT_STATIC = (("생장식 지수", ("생장식 지수",)), ("단기 기상·습도", ("단기 기상", "습도·이슬점")),
               ("생장 범위", ("생장 범위",)), ("검사·검출 이력", ("검출 이력",)),
               ("식품·토양·지역 외부 지표", ("식품 특성", "토양", "지역 지표", "축사 밀도")))
# f4_10 범례 이름(그림 전용) - 제4절 관계분석 대상 변수 구성 표의 변수군 이름과 같게
FAM_FIG = {"검출 이력": "검사·검출 이력", "지역 지표": "지역 외부 지표(친환경·지하수)", "축사 밀도": "지역 외부 지표(축사 밀도)"}
# (14회차) 그림 픽셀 크기 고정(명세에 놓인 크기 그대로 - f4_10 은 명세 폭 140mm·keep_width). bbox 'tight' 대신 이 크기의 틀로 자름
FIG_PX = {"f4_08_Pearson_상관행렬_heatmap.png": (1223, 908), "f4_09_Spearman_상관행렬_heatmap.png": (1223, 908),
          "f4_10_계층군집_heatmap.png": (1194, 1379)}


def _tight(fig):
    """savefig(dpi=200, bbox_inches='tight') 와 같은 영역(여백 0.1in) - 글자 폭이 dpi 따라 조금 달라 200dpi 로 잼."""
    old = fig.dpi
    fig.set_dpi(200)
    fig.canvas.draw()
    tb = fig.get_tightbbox(fig.canvas.get_renderer()).padded(0.1)
    fig.set_dpi(old)
    return tb


def save_fig_px(fig, name):
    """FIG_PX 픽셀 크기 그대로 저장: 글자까지 담은 영역(tight)의 왼쪽·아래에 맞춘 같은 크기 틀로 자르고, 틀 밖 글자가 있으면 멈춤.
    common.save_fig 와 같이 _work/fig_sizes.json 에 기록하고 놓이는 크기 글자 8pt 미만이면 멈춤."""
    import json as _json
    from PIL import Image
    from matplotlib.transforms import Bbox
    from common import fig_text_sizes, MIN_PT, PLACE_MAX_MM
    W, H = FIG_PX[name]
    tb = _tight(fig)
    bb = Bbox.from_bounds(tb.x0, tb.y0, W / 200, H / 200)   # tight 저장과 같은 왼쪽·아래 기준(이름이 같으면 tight 저장과 같은 그림)
    assert tb.x1 <= bb.x1 + 1 / 200 and tb.y1 <= bb.y1 + 1 / 200, (name, "틀 밖 글자(1픽셀 넘게)", tb, bb)   # 여백 0.1in 안 1픽셀 미만은 tight 저장도 잘라냄
    sizes = fig_text_sizes(fig)
    p = BASE / name
    fig.savefig(p, dpi=200, bbox_inches=bb, facecolor="white")
    plt.close(fig)
    w, h = Image.open(p).size
    assert (w, h) == (W, H), (name, w, h, W, H)
    nat_mm = w / 200 * 25.4
    place_mm = min(nat_mm, PLACE_MAX_MM)
    mn = min(sz for sz, _ in sizes)
    rec = {"px": [w, h], "natural_mm": round(nat_mm, 1), "placed_mm": round(place_mm, 1),
           "pt_per_px": round(place_mm / w * 72 / 25.4, 4), "min_set_pt": mn, "min_printed_pt": round(mn * place_mm / nat_mm, 2),
           "min_texts": [t for sz, t in sizes if sz == mn][:5]}
    fp = WORK / "fig_sizes.json"
    try:
        d = _json.load(open(fp, encoding="utf-8"))
    except Exception:
        d = {}
    d[name] = rec
    _json.dump(d, open(fp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    assert rec["min_printed_pt"] >= MIN_PT, (name, rec)
    return p


def plot_order(cols):
    """그림 순서의 (칼럼 위치 목록, 칸마다 축 이름, 칸마다 큰 묶음, 칸마다 작은 묶음(가는 선)).

    기상 묶음은 변수군 이름을 축에 달고, 이동평균 차감 묶음은 같은 변수군 순서로 늘어놓되 축 이름은 한 번만 닮.
    """
    pos = {c: i for i, c in enumerate(cols)}
    order, lab, blk, sub = [], [], [], []
    for block, suffix in (("기상", ""), ("이동평균 차감", "_anom7")):
        for g in PLOT_WX_GROUPS:
            for ch in vm.WEATHER19:
                if vm.WEATHER_GROUP[ch] != g:
                    continue
                for c in cols:
                    if "__" in c and c.split("__")[0] == ch + suffix:
                        order.append(pos[c]); lab.append(g if block == "기상" else block); blk.append(block)
                        sub.append(f"{block}:{g}")
    for c in cols:
        if "__" in c and c.split("__")[0] in ("spi3", "spi6"):
            order.append(pos[c]); lab.append("표준강수지수"); blk.append("표준강수지수"); sub.append("표준강수지수")
    for name, fams in PLOT_STATIC:
        for c in cols:
            if "__" not in c and vm.var_family(c) in fams:
                order.append(pos[c]); lab.append(name); blk.append("추가 수치형"); sub.append(name)
    assert sorted(order) == list(range(len(cols))), "그림 순서가 변수를 빠짐없이 한 번씩 담지 않음"
    return order, lab, blk, sub


def group_ticks(labs, blks, subs):
    pos, names = [], []
    i = 0
    while i < len(labs):
        j = i
        while j + 1 < len(labs) and labs[j + 1] == labs[i]:
            j += 1
        pos.append((i + j) / 2)
        names.append(labs[i])
        i = j + 1
    thin, thick = [], []
    for k in range(1, len(labs)):
        if blks[k] != blks[k - 1]:
            thick.append(k - 0.5)
        elif subs[k] != subs[k - 1]:
            thin.append(k - 0.5)
    return pos, names, thin, thick


def heatmap_hist(R, cols, sym, fname):
    """[B] 그림 꼴: 왼쪽 상관행렬 heatmap(축 = 변수 묶음 이름), 오른쪽 |값| 분포(0.85 점선). 본문 폭 6.3in."""
    order, labs, blks, subs = plot_order(cols)
    Ro = R[np.ix_(order, order)]
    # 11-19 3차: 글자 8pt 이상(놓이는 크기) — 가로축 변수군 이름은 세로축과 같아(대칭 행렬) 빼고 세로축에만 둠, 폭 16cm 이하
    fig = plt.figure(figsize=(6.0, 4.1))
    ax = fig.add_axes([0.17, 0.05, 0.49, 0.93])
    cax = fig.add_axes([0.668, 0.05, 0.012, 0.93])
    hx = fig.add_axes([0.825, 0.05, 0.165, 0.93])
    im = ax.imshow(Ro, cmap=diverging_cmap(), vmin=-1, vmax=1, interpolation="nearest", aspect="auto")
    pos, names, thin, thick = group_ticks(labs, blks, subs)
    ax.set_xticks(pos, [""] * len(pos))
    ax.set_yticks(pos, names, fontsize=8)
    for b in thin:
        ax.axhline(b, color="#ffffff", linewidth=0.35)
        ax.axvline(b, color="#ffffff", linewidth=0.35)
    for b in thick:
        ax.axhline(b, color="#ffffff", linewidth=0.9)
        ax.axvline(b, color="#ffffff", linewidth=0.9)
    ax.tick_params(length=1.5, width=0.4, pad=1.5)
    cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=8, length=1.5, width=0.4)
    cax.set_title(f"{sym}", fontsize=8, pad=3)
    cnt, a = pair_counts(R)
    hx.hist(a, bins=np.linspace(0, 1, 51), color=C_DOM, edgecolor="white", linewidth=0.3)
    hx.axvline(0.85, color=C_REF, linestyle="--", linewidth=1)
    ymax = hx.get_ylim()[1]
    hx.text(0.83, ymax * 0.97, f"|{sym}| ≥ 0.85:\n{cnt['|r|>=0.85']:,}쌍", ha="right", va="top", fontsize=8, color=C_REF)
    hx.set_xlabel(f"|{sym}|", fontsize=8)
    hx.set_title("변수 조합 수", fontsize=8, loc="left", pad=4)
    hx.tick_params(labelsize=8)
    hx.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{int(v):,}"))
    style_ax(hx, "y")
    # (14회차) 이름이 길어져 그림이 FIG_PX 폭을 넘으면 heatmap 왼쪽 끝을 넘친 만큼 오른쪽으로 옮김(오른쪽 끝·높이는 그대로)
    for _ in range(6):
        over = _tight(fig).width - FIG_PX[fname][0] / 200
        if over <= 1 / 200:   # 1픽셀 미만은 tight 저장도 잘라냄
            break
        l, b, w_, h_ = ax.get_position().bounds
        ax.set_position([l + (over + 0.002) / fig.get_figwidth(), b, w_ - (over + 0.002) / fig.get_figwidth(), h_])
    save_fig_px(fig, fname)
    return [(n, sum(1 for x in labs if x == n)) for n in names]


# ------------------------------------------------------------------ 본 계산
def main():
    m = load()
    num = vm.ordered_numeric()
    assert set(num) <= set(m.columns), set(num) - set(m.columns)
    assert len(num) == 314
    log(f"loaded {m.shape}, numeric {len(num)}")
    rng = np.random.default_rng(SEED)
    idx = np.sort(rng.choice(len(m), N_SAMPLE, replace=False))
    smp = m.iloc[idx]
    X = smp[num].to_numpy(np.float64)
    facts["표본"] = {"행": int(N_SAMPLE), "씨앗": SEED, "국내": int((smp.src_route == "domestic").sum()),
                   "해외": int((smp.src_route == "overseas").sum()), "검출": int(smp.y.sum())}
    # ---------------- Pearson
    Rp, Np = pearson_pairwise(X)
    log("pearson done")
    np.save(REL / "pearson.npy", Rp); np.save(REL / "pearson_n.npy", Np)
    pd.DataFrame(Rp, index=num, columns=num).to_csv(BASE / "보조_Pearson_상관행렬.csv", encoding="utf-8-sig")
    cnt_p, _ = pair_counts(Rp)
    tp, exc_p = top_pairs(Rp, num, 6)
    rows = [{"순위": i + 1, "변수 1": vm.var_label(a), "변수 2": vm.var_label(b), "Pearson r(표기)": fmt_r(r), "Pearson r": r,
             "칼럼 1": a, "칼럼 2": b} for i, (a, b, r) in enumerate(tp)]
    save_csv(pd.DataFrame(rows), "t4_12_Pearson_상위6.csv")
    tpb, _ = top_pairs(Rp, num, 6, rule=same_by_definition_b)
    save_csv(pd.DataFrame([{"순위": i + 1, "변수 1": vm.var_label(a), "변수 2": vm.var_label(b), "Pearson r(표기)": fmt_r(r),
                            "Pearson r": r, "칼럼 1": a, "칼럼 2": b} for i, (a, b, r) in enumerate(tpb)]),
             "t4_12b_Pearson_상위6_기본안_평균기온거리제외.csv")
    excl_tbl = [(vm.var_label(a), vm.var_label(b), round(r, 6)) for a, b, r in exc_p if abs(r) >= 0.85]
    facts["Pearson"] = {"쌍수": cnt_p, "상위6": [(vm.var_label(a), vm.var_label(b), round(r, 6)) for a, b, r in tp],
                        "정의상_같은_조합_제외": excl_tbl, "전체쌍": int(len(num) * (len(num) - 1) / 2),
                        "|r|>=0.85_정의상같은쌍_뺀수": cnt_p["|r|>=0.85"] - len(excl_tbl)}
    # 높은 쌍의 변수 계열(변수군) 빈도
    iu = np.triu_indices(len(num), 1)
    hi = np.abs(Rp[iu]) >= 0.85
    fam = pd.Series([f"{vm.var_family(num[a])}" for a, b in zip(iu[0][hi], iu[1][hi])] +
                    [f"{vm.var_family(num[b])}" for a, b in zip(iu[0][hi], iu[1][hi])]).value_counts()
    grp = pd.Series([vm.var_group_label(num[a]) for a in iu[0][hi]] + [vm.var_group_label(num[b]) for b in iu[1][hi]]).value_counts()
    facts["Pearson"]["고상관쌍_변수군빈도"] = fam.to_dict()
    facts["Pearson"]["고상관쌍_묶음빈도_상위10"] = grp.head(10).to_dict()
    facts["그림_축묶음"] = heatmap_hist(Rp, num, "r", "f4_08_Pearson_상관행렬_heatmap.png")
    # ---------------- Spearman
    Rs = spearman_pairwise(X)
    log("spearman done")
    np.save(REL / "spearman.npy", Rs)
    pd.DataFrame(Rs, index=num, columns=num).to_csv(BASE / "보조_Spearman_상관행렬.csv", encoding="utf-8-sig")
    cnt_s, _ = pair_counts(Rs)
    ts, exc_s = top_pairs(Rs, num, 6)
    rows = [{"순위": i + 1, "변수 1": vm.var_label(a), "변수 2": vm.var_label(b), "Spearman ρ(표기)": fmt_r(r), "Spearman ρ": r,
             "칼럼 1": a, "칼럼 2": b} for i, (a, b, r) in enumerate(ts)]
    save_csv(pd.DataFrame(rows), "t4_13_Spearman_상위6.csv")
    tsb, _ = top_pairs(Rs, num, 6, rule=same_by_definition_b)
    save_csv(pd.DataFrame([{"순위": i + 1, "변수 1": vm.var_label(a), "변수 2": vm.var_label(b), "Spearman ρ(표기)": fmt_r(r),
                            "Spearman ρ": r, "칼럼 1": a, "칼럼 2": b} for i, (a, b, r) in enumerate(tsb)]),
             "t4_13b_Spearman_상위6_기본안_평균기온거리제외.csv")
    hi_s = np.abs(Rs[iu]) >= 0.85
    grp_s = pd.Series([vm.var_group_label(num[a]) for a in iu[0][hi_s]] + [vm.var_group_label(num[b]) for b in iu[1][hi_s]]).value_counts()
    excl_s = [(vm.var_label(a), vm.var_label(b), round(r, 6)) for a, b, r in exc_s if abs(r) >= 0.85]
    facts["Spearman"] = {"쌍수": cnt_s, "상위6": [(vm.var_label(a), vm.var_label(b), round(r, 6)) for a, b, r in ts],
                         "정의상_같은_조합_제외": excl_s,
                         "|ρ|>=0.85_정의상같은쌍_뺀수": cnt_s["|r|>=0.85"] - len(excl_s),
                         "고상관쌍_묶음빈도_상위10": grp_s.head(10).to_dict()}
    heatmap_hist(Rs, num, "ρ", "f4_09_Spearman_상관행렬_heatmap.png")
    # ---------------- 계층 군집(1 − |r|, 평균 연결)
    A = np.abs(np.nan_to_num(Rp, nan=0.0))
    D = 1 - A
    np.fill_diagonal(D, 0)
    D = (D + D.T) / 2
    Z = linkage(squareform(D, checks=False), method="average")
    cl = fcluster(Z, t=0.15, criterion="distance")
    cs = pd.Series(cl).value_counts()
    multi = cs[cs >= 2]
    big = int(cs.index[0])
    big_vars = [num[i] for i in np.flatnonzero(cl == big)]
    fam_big = pd.Series([vm.var_family(c) for c in big_vars]).value_counts().to_dict()
    grp_big = pd.Series([vm.var_group_label(c) for c in big_vars]).value_counts().to_dict()
    facts["군집"] = {"자르는 높이": 0.15, "2개이상_군집수": int(len(multi)), "1개_군집수": int((cs == 1).sum()),
                   "가장큰군집_크기": int(cs.iloc[0]), "가장큰군집_변수군": fam_big, "가장큰군집_묶음": grp_big,
                   "군집크기_상위5": [int(x) for x in cs.head(5).values]}
    dn = dendrogram(Z, no_plot=True)
    order = dn["leaves"]
    crow = []
    for rank, i in enumerate(order):
        crow.append({"순서": rank + 1, "칼럼": num[i], "변수": vm.var_label(num[i]), "변수군": vm.var_family(num[i]),
                     "군집 번호": int(cl[i]), "군집 크기": int(cs[cl[i]])})
    save_csv(pd.DataFrame(crow), "t4_14_계층군집_변수순서.csv")
    # 군집 요약(2개 이상)
    summ = []
    for c, sz in multi.items():
        vs = [num[i] for i in np.flatnonzero(cl == c)]
        summ.append({"군집 번호": int(c), "변수 수": int(sz),
                     "주요 구성(변수 이름 또는 변수군, 개수)": ", ".join(f"{k} {v}" for k, v in pd.Series([vm.var_group_label(x) for x in vs]).value_counts().head(5).items()),
                     "변수": " | ".join(vm.var_label(x) for x in vs)})
    save_csv(pd.DataFrame(summ), "t4_14b_계층군집_2개이상_군집.csv")
    cluster_fig(Z, A, num, order)
    log("cluster done")
    vif_and_rest(m, smp, num)


# (38회차) 뺄셈 기호 − (U+2212): 맑은 고딕에 글자가 없어 그 두 글만 DejaVu Sans 로 이어 씀(나머지 글꼴 그대로)
_MINUS_FONT = ["Malgun Gothic", "DejaVu Sans"]


def cluster_fig(Z, A, num, order):
    """그림: 덴드로그램 + |r| heatmap(본문 폭 6.3in, 그림 안 ※ 없음 — ※ 는 HWP 본문). (14회차) main 에서 떼어 냄 - 내용 그대로"""
    fig = plt.figure(figsize=(6.3, 7.0))
    axd = fig.add_axes([0.135, 0.805, 0.745, 0.165])
    axh = fig.add_axes([0.135, 0.135, 0.745, 0.665])
    axc = fig.add_axes([0.893, 0.135, 0.018, 0.665])
    from scipy.cluster import hierarchy as sch
    sch.set_link_color_palette([C_DOM])
    dendrogram(Z, ax=axd, color_threshold=0.15, above_threshold_color="#8c8c8c", no_labels=True, link_color_func=None)
    sch.set_link_color_palette(None)
    axd.axhline(0.15, color=C_REF, linestyle="--", linewidth=0.8)
    axd.text(axd.get_xlim()[1], 0.165, "1−|r| = 0.15 (|r| = 0.85) ", va="bottom", ha="right", fontsize=8, color=C_REF, fontfamily=_MINUS_FONT,
             bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    axd.set_xticks([]); axd.set_ylabel("1−|r|", fontsize=8, fontfamily=_MINUS_FONT); axd.tick_params(labelsize=8)
    for s in ("top", "right", "bottom"):
        axd.spines[s].set_visible(False)
    Ao = A[np.ix_(order, order)]
    cmap = LinearSegmentedColormap.from_list("bl", ["#ffffff", "#c6dbef", "#6baed6", "#2171b5", "#08306b"])
    im = axh.imshow(Ao, cmap=cmap, vmin=0, vmax=1, interpolation="nearest", aspect="auto")
    axh.set_yticks([]); axh.set_xticks([])
    fams = ["기상", "이동평균 차감", "표준강수지수", "단기 기상", "습도·이슬점", "생장식 지수", "생장 범위", "검출 이력",
            "식품 특성", "토양", "지역 지표", "축사 밀도"]
    fcol = ["#2a78d6", "#8fb8ea", "#1b3f73", "#eb6834", "#f4b393", "#2e9e5b", "#9fd4ad", "#7b4fa3", "#c9a227",
            "#8c6d46", "#d4598a", "#4d4d4d"]
    fmap = dict(zip(fams, fcol))
    from matplotlib.colors import ListedColormap
    strip = np.array([[fams.index(vm.var_family(num[i]))] for i in order])
    axs = fig.add_axes([0.105, 0.135, 0.025, 0.665])
    axs.imshow(strip, cmap=ListedColormap(fcol), vmin=-0.5, vmax=len(fams) - 0.5, aspect="auto", interpolation="nearest")
    axs.set_xticks([]); axs.set_yticks([])
    for sp in axs.spines.values():
        sp.set_visible(False)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=fmap[f], label=FAM_FIG.get(f, f)) for f in fams], loc="lower center", bbox_to_anchor=(0.51, 0.005),
               ncol=4, fontsize=8, frameon=False, title="왼쪽 띠: 변수군", title_fontsize=8, handlelength=1.4,
               columnspacing=1.0, handletextpad=0.4)
    cb = fig.colorbar(im, cax=axc)
    cb.set_label("|r|", fontsize=8); cb.ax.tick_params(labelsize=8)
    save_fig_px(fig, "f4_10_계층군집_heatmap.png")


def vif_and_rest(m, smp, num):
    # ---------------- VIF(표본 평균으로 결측 채움, 정의상 같은 합계 4개 뺌)
    drop = [f"{c}__sum" for c in vm.CUM] + ["gr1_sum"]
    vcols = [c for c in num if c not in drop]
    Xv = smp[vcols].to_numpy(np.float64)
    Xv = np.where(np.isnan(Xv), np.nanmean(Xv, axis=0), Xv)
    Rv = np.corrcoef(Xv, rowvar=False)
    ev = np.linalg.eigvalsh(Rv)
    try:
        inv = np.linalg.inv(Rv)
        vif = np.diag(inv)
    except np.linalg.LinAlgError:
        inv = np.linalg.pinv(Rv)
        vif = np.diag(inv)
    vt = pd.DataFrame({"칼럼": vcols, "변수": [vm.var_label(c) for c in vcols], "변수군": [vm.var_family(c) for c in vcols],
                       "VIF": vif}).sort_values("VIF", ascending=False)
    vt.to_csv(BASE / "보조_VIF_전체.csv", index=False, encoding="utf-8-sig")
    top9 = vt.head(9).copy()
    top9["VIF(표기)"] = top9["VIF"].map(lambda v: f"{v:,.2f}")          # [A] 표와 같게 소수 둘째 자리
    save_csv(top9[["변수", "VIF(표기)", "VIF", "칼럼", "변수군"]], "t4_15_VIF_상위9.csv")
    n10 = int((vt.VIF >= 10).sum()); n5 = int((vt.VIF >= 5).sum())
    facts["VIF"] = {"변수수": len(vcols), "VIF10이상": n10, "VIF10이상_%": round(n10 / len(vcols) * 100, 1),
                    "VIF5이상": n5, "상위9": [(a, float(b)) for a, b in zip(top9["변수"], top9["VIF"])],
                    "뺀 변수": drop, "최소고유값": float(ev.min()), "조건수": float(ev.max() / max(ev.min(), 1e-300)),
                    "VIF10이상_변수군": vt[vt.VIF >= 10].변수군.value_counts().to_dict(),
                    "VIF10이상_변수군(t4_10 이름)": vt[vt.VIF >= 10]["칼럼"].map(vm.var_group_t410).value_counts().to_dict()}
    # 그림: 상위 20 가로 막대(로그)
    t20 = vt.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(FIGW_VIF, 4.6))     # 11-19 2차 검수: 저장 폭 16cm 이하(글자 크기 그대로)
    ax.barh(np.arange(len(t20)), t20.VIF, color=C_DOM, height=0.65)
    ax.set_xscale("log")
    for i, v in enumerate(t20.VIF):
        ax.text(v * 1.08, i, f"{v:,.2f}", va="center", fontsize=8)
    ax.axvline(10, color=C_REF, linestyle="--", linewidth=1)
    ax.text(10, len(t20) - 0.3, " VIF 10", fontsize=8, color=C_REF, va="bottom")
    ax.set_yticks(np.arange(len(t20)), t20.변수, fontsize=8)
    ax.set_xlabel("VIF (로그 스케일)")                    # 사용자 용어 규칙(10-22): 로그 스케일
    # 축 숫자는 [A] 그림처럼 지수 꼴(10^n) 대신 보통 숫자(1, 10, 100, 1,000 …)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}"))
    ax.set_xlim(1, t20.VIF.max() * 8)
    style_ax(ax, "x")
    save_fig(fig, "f4_11_VIF_상위변수_막대.png")
    log("vif done")
    # ---------------- Point-biserial(전체 행)
    Y = m["y"].to_numpy(np.float64)
    pb = []
    for c in num:
        x = m[c].to_numpy(np.float64)
        ok = ~np.isnan(x)
        xx, yy = x[ok], Y[ok]
        if xx.std() == 0 or yy.std() == 0:
            r = np.nan
        else:
            r = float(np.corrcoef(xx, yy)[0, 1])
        pb.append({"칼럼": c, "변수": vm.var_label(c), "변수군": vm.var_family(c), "Point-biserial r": r,
                   "값 있는 행": int(ok.sum()), "그 행의 검출": int(yy.sum())})
    pbt = pd.DataFrame(pb)
    pbt["abs"] = pbt["Point-biserial r"].abs()
    pbt = pbt.sort_values("abs", ascending=False)
    pbt.drop(columns="abs").to_csv(BASE / "보조_PointBiserial_전체.csv", index=False, encoding="utf-8-sig")
    t10 = pbt.head(10).copy()
    t10.insert(0, "순위", range(1, 11))
    t10["관계 방향"] = np.where(t10["Point-biserial r"] > 0, "검출과 같은 방향", "검출과 반대 방향")
    # 소수 다섯째 자리(1·2위가 넷째 자리에서 0.0623 으로 같아 순위가 안 보임 — 열 전체를 같은 자릿수로),
    # 부호는 [A] 표처럼 양수에도 '+' 를 붙임(예: +0.0406)
    t10["Point-biserial r(표기)"] = t10["Point-biserial r"].map(lambda v: f"{v:+.5f}")
    save_csv(t10[["순위", "변수", "Point-biserial r(표기)", "관계 방향", "Point-biserial r", "칼럼", "변수군", "값 있는 행", "그 행의 검출"]],
             "t4_18_PointBiserial_상위10.csv")
    facts["PointBiserial"] = {"변수수": len(num), "abs>0.1": int((pbt["abs"] > 0.1).sum()),
                              "abs>0.05": int((pbt["abs"] > 0.05).sum()),
                              "abs최대": round(float(pbt["abs"].max()), 5),
                              "음수_변수수": int((pbt["Point-biserial r"] < 0).sum()),
                              "상위10": [(a, round(float(b), 5)) for a, b in zip(t10["변수"], t10["Point-biserial r"])],
                              "상위10_변수군": t10.변수군.value_counts().to_dict()}
    log("pointbiserial done")
    # ---------------- Correlation ratio(전체 행)
    cat_codes = {}
    for c in CATS:
        v = m[c].astype(object).where(m[c].notna(), "결측").astype(str)
        codes, uniq = pd.factorize(v)
        cat_codes[c] = (codes, len(uniq))
    eta_rows = []
    for c in num:
        x = m[c].to_numpy(np.float64)
        ok = ~np.isnan(x)
        xx = x[ok]
        sst = ((xx - xx.mean()) ** 2).sum()
        for cc in CATS:
            codes, k = cat_codes[cc]
            g = codes[ok]
            cnt = np.bincount(g, minlength=k)
            sm = np.bincount(g, weights=xx, minlength=k)
            with np.errstate(invalid="ignore", divide="ignore"):
                mu_g = np.where(cnt > 0, sm / np.maximum(cnt, 1), 0)
            ssb = (cnt * (mu_g - xx.mean()) ** 2).sum()
            eta = float(np.sqrt(ssb / sst)) if sst > 0 else np.nan
            eta_rows.append({"범주형 변수": vm.CAT_KO[cc], "범주형 칼럼": cc, "수치형 변수": vm.var_label(c), "칼럼": c,
                             "변수군": vm.var_family(c), "η": eta, "범주 수(값 있는 행)": int((cnt > 0).sum()), "값 있는 행": int(ok.sum())})
    et = pd.DataFrame(eta_rows)
    et["범주마다 값 하나(η=1)"] = np.where(et["η"] > 1 - 1e-9, "예", "")
    # 60일 합계 4개 = 60일 평균 × 60(모든 행) → η 가 60일 평균 변수와 같음: 표·개수에서 제외(11-19 2차 검수)
    et["60일 평균과 같은 η(합계)"] = np.where(et["칼럼"].isin(vm.SUM_COLS), "예", "")
    et.to_csv(BASE / "보조_CorrelationRatio_전체.csv", index=False, encoding="utf-8-sig")
    keep = (et["범주마다 값 하나(η=1)"] != "예") & (et["60일 평균과 같은 η(합계)"] != "예")
    t7 = et.sort_values(["범주형 칼럼", "η"], ascending=[True, False]).groupby("범주형 칼럼", sort=False).head(7)
    t7 = t7.set_index("범주형 칼럼").loc[list(CATS)].reset_index()
    t7["η(표기)"] = t7["η"].map(lambda v: f"{v:.3f}")
    save_csv(t7[["범주형 변수", "수치형 변수", "η(표기)", "η", "범주마다 값 하나(η=1)", "칼럼", "변수군", "범주 수(값 있는 행)", "값 있는 행"]],
             "t4_17_CorrelationRatio_범주별_상위7.csv")
    # 범주마다 값 하나인 변수(정의상 η = 1)와 60일 평균과 같은 합계 4개를 제외한 상위 7
    t7b = et[keep].sort_values(["범주형 칼럼", "η"], ascending=[True, False]).groupby("범주형 칼럼", sort=False).head(7)
    t7b = t7b.set_index("범주형 칼럼").loc[list(CATS)].reset_index()
    t7b["η(표기)"] = t7b["η"].map(lambda v: f"{v:.3f}")
    save_csv(t7b[["범주형 변수", "수치형 변수", "η(표기)", "η", "칼럼", "변수군", "범주 수(값 있는 행)", "값 있는 행"]],
             "t4_17b_CorrelationRatio_범주별_상위7_정의상η1제외.csv")
    facts["CorrRatio"] = {"조합수": len(et), "범주형": len(CATS), "수치형": len(num),
                          "범주별": {vm.CAT_KO[cc]: {"최고": (g.sort_values("η", ascending=False).iloc[0]["수치형 변수"],
                                                           round(float(g["η"].max()), 3)),
                                                    "η>=0.3": int((g["η"] >= 0.3).sum()), "η>=0.2": int((g["η"] >= 0.2).sum()),
                                                    "η>=0.3(η=1 제외)": int(((g["η"] >= 0.3) & (g["범주마다 값 하나(η=1)"] != "예")).sum()),
                                                    "η>=0.2(η=1 제외)": int(((g["η"] >= 0.2) & (g["범주마다 값 하나(η=1)"] != "예")).sum()),
                                                    "η>=0.3(η=1·합계 제외)": int(((g["η"] >= 0.3) & (g["범주마다 값 하나(η=1)"] != "예") & (g["60일 평균과 같은 η(합계)"] != "예")).sum()),
                                                    "η>=0.2(η=1·합계 제외)": int(((g["η"] >= 0.2) & (g["범주마다 값 하나(η=1)"] != "예") & (g["60일 평균과 같은 η(합계)"] != "예")).sum()),
                                                    "최고(η=1·합계 제외)": (g[(g["범주마다 값 하나(η=1)"] != "예") & (g["60일 평균과 같은 η(합계)"] != "예")].sort_values("η", ascending=False).iloc[0]["수치형 변수"],
                                                                        round(float(g[(g["범주마다 값 하나(η=1)"] != "예") & (g["60일 평균과 같은 η(합계)"] != "예")]["η"].max()), 3)),
                                                    "상위7_변수군(η=1·합계 제외)": g[(g["범주마다 값 하나(η=1)"] != "예") & (g["60일 평균과 같은 η(합계)"] != "예")].sort_values("η", ascending=False).head(7)["변수군"].value_counts().to_dict(),
                                                    "상위7_변수군(η=1·합계 제외, t4_10 이름)": g[(g["범주마다 값 하나(η=1)"] != "예") & (g["60일 평균과 같은 η(합계)"] != "예")].sort_values("η", ascending=False).head(7)["칼럼"].map(vm.var_group_t410).value_counts().to_dict(),
                                                    "범주 수": int(g["범주 수(값 있는 행)"].max()),
                                                    "η=1(범주마다 값 하나)": g.loc[g["범주마다 값 하나(η=1)"] == "예", "수치형 변수"].tolist(),
                                                    "최고(η=1 제외)": (g[g["범주마다 값 하나(η=1)"] != "예"].sort_values("η", ascending=False).iloc[0]["수치형 변수"],
                                                                     round(float(g[g["범주마다 값 하나(η=1)"] != "예"]["η"].max()), 3)),
                                                    "상위7_변수군": g.sort_values("η", ascending=False).head(7)["변수군"].value_counts().to_dict()}
                                    for cc, g in et.groupby("범주형 칼럼")}}
    log("eta done")
    # ---------------- Cramér's V(전체 행)
    allc = list(CATS) + ["y"]
    cat_codes["y"] = pd.factorize(m["y"])[0], 2
    cv = []
    for i, a in enumerate(allc):
        for b in allc[i + 1:]:
            ca, ka = cat_codes[a]; cb_, kb = cat_codes[b]
            tab = np.bincount(ca * kb + cb_, minlength=ka * kb).reshape(ka, kb).astype(np.float64)
            tab = tab[tab.sum(1) > 0][:, tab.sum(0) > 0]
            n = tab.sum()
            r_, c_ = tab.sum(1, keepdims=True), tab.sum(0, keepdims=True)
            E = r_ @ c_ / n
            chi2 = ((tab - E) ** 2 / E).sum()
            k = min(tab.shape) - 1
            V = float(np.sqrt(chi2 / (n * k))) if k > 0 else np.nan
            cv.append({"변수 1": vm.CAT_KO[a], "변수 2": vm.CAT_KO[b], "Cramér's V": V, "칼럼 1": a, "칼럼 2": b,
                       "범주 수 1": tab.shape[0], "범주 수 2": tab.shape[1], "행": int(n)})
    cvt = pd.DataFrame(cv)
    cvt["Cramér's V(표기)"] = cvt["Cramér's V"].map(lambda v: f"{v:.3f}")
    save_csv(cvt[["변수 1", "변수 2", "Cramér's V(표기)", "Cramér's V", "칼럼 1", "칼럼 2", "범주 수 1", "범주 수 2", "행"]],
             "t4_16_CramersV_범주형_전체쌍.csv")
    facts["CramersV"] = {f"{r['칼럼 1']}-{r['칼럼 2']}": round(r["Cramér's V"], 3) for r in cv}
    log("cramer done")
    json.dump(facts, open(WORK / "rel_facts.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
    print(json.dumps(facts, ensure_ascii=False, indent=1, default=str)[:20000])


def figs_only():
    """(14회차, 11-20) 그림 f4_08·f4_09·f4_10 만 다시 그림 - 저장해 둔 상관행렬(rel/pearson.npy·spearman.npy, main 이 저장)로,
    표·CSV·rel_facts.json 은 건드리지 않음. 군집은 main 과 같은 계산(1 − |r|, 평균 연결)."""
    num = vm.ordered_numeric()
    assert len(num) == 314
    Rp = np.load(REL / "pearson.npy")
    Rs = np.load(REL / "spearman.npy")
    assert Rp.shape == Rs.shape == (314, 314)
    heatmap_hist(Rp, num, "r", "f4_08_Pearson_상관행렬_heatmap.png")
    heatmap_hist(Rs, num, "ρ", "f4_09_Spearman_상관행렬_heatmap.png")
    A = np.abs(np.nan_to_num(Rp, nan=0.0))
    D = 1 - A
    np.fill_diagonal(D, 0)
    D = (D + D.T) / 2
    Z = linkage(squareform(D, checks=False), method="average")
    cluster_fig(Z, A, num, dendrogram(Z, no_plot=True)["leaves"])
    log("figs only done")


if __name__ == "__main__":
    figs_only() if "--figs-only" in sys.argv else main()

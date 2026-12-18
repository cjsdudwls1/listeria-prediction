"""제4절 EDA 묶음 공통 — 경로·자료 읽기·이름표·그림 꼴([B] 예시 그림 색).

색은 [B] 예시 그림 픽셀에서 뽑은 값: 국내 #2a78d6, 해외 #eb6834, 불검출 회색 #9aa3ad, 격자 #ecebe7.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

BASE = Path(__file__).resolve().parents[2]
WORK = BASE / "_work"
MIR = WORK / "mirror"
LAB = WORK / "labels"

C_DOM = "#2a78d6"
C_OV = "#eb6834"
C_GRAY = "#9aa3ad"
C_GRID = "#ecebe7"
C_TEXT = "#333333"
C_DOT = "#111111"
C_REF = "#7f7f7f"

plt.rcParams.update({
    "font.family": "Malgun Gothic",
    "axes.unicode_minus": False,
    "font.size": 9,
    "axes.edgecolor": "#b9b8b0",
    "axes.labelcolor": C_TEXT,
    "xtick.color": C_TEXT,
    "ytick.color": C_TEXT,
    "axes.titlesize": 10,
    "savefig.dpi": 200,
    "figure.dpi": 100,
})

SEASON = {3: "봄", 4: "봄", 5: "봄", 6: "여름", 7: "여름", 8: "여름", 9: "가을", 10: "가을", 11: "가을",
          12: "겨울", 1: "겨울", 2: "겨울"}
SEASON_ORDER = ["봄", "여름", "가을", "겨울"]
SEASON_LABEL = {"봄": "봄 (3~5월)", "여름": "여름 (6~8월)", "가을": "가을 (9~11월)", "겨울": "겨울 (12~2월)"}
ROUTE_KO = {"domestic": "국내", "overseas": "해외"}
NO_CODE = "코드없음"


def load_samples() -> pd.DataFrame:
    """최종 판 시료 표(676,150행) + 시료 원본 파일 칼럼(판정·기준일 유형·품목 이름 등, 제품명·업체명·주소 칼럼은 안 읽음)."""
    s = pq.read_table(MIR / "results/s0/0-1/apply/samples.parquet").to_pandas()
    o = pq.read_table(MIR / "report_1118/assets/eda/listeria_data_cols.parquet").to_pandas()
    for c in o.columns:
        if isinstance(o[c].dtype, pd.CategoricalDtype):
            o[c] = o[c].astype(object).where(o[c].notna(), None)
    m = s.merge(o, on="lims_data_key", how="left", suffixes=("", "_orig"), validate="one_to_one")
    assert m["judge_result"].notna().all()
    m["d"] = pd.to_datetime(m["d"])
    m["route_ko"] = m["src_route"].map(ROUTE_KO)
    m["month"] = m["d"].dt.month
    m["year"] = m["d"].dt.year
    m["season"] = m["month"].map(SEASON)
    return m


def prdlst_labels() -> pd.DataFrame:
    cl = pd.read_csv(LAB / "t_prdlst_cl.csv", dtype=str)
    return cl


def add_item_names(m: pd.DataFrame) -> pd.DataFrame:
    cl = prdlst_labels().set_index("prdlst_cd")
    nm = cl["kor_nm"].to_dict()
    top = cl["htrk_prdlst_cd"].to_dict()
    m["p2_nm"] = m["p2"].map(nm)
    m.loc[m["p2"] == NO_CODE, "p2_nm"] = "코드 없음"
    m["p3_nm"] = m["p3"].map(nm)
    m.loc[m["p3"] == NO_CODE, "p3_nm"] = "코드 없음"
    m["lv1_cd"] = m["p2"].map(top)
    m["lv1_nm"] = m["lv1_cd"].map(nm)
    m.loc[m["p2"] == NO_CODE, "lv1_nm"] = "코드 없음"
    assert m["p2_nm"].notna().all() and m["lv1_nm"].notna().all(), "품목 이름표에 없는 2단계 코드"
    return m


def sido_names() -> dict:
    rg = pd.read_csv(LAB / "korea_region_code.csv", dtype=str)
    sd = rg[rg["level"] == "sido"].copy()
    out = {}
    for code2, grp in sd.groupby(sd["legal_dong_code"].str[:2]):
        g2 = grp[grp["molit_use_yn"] == "존재"]          # 같은 두 자리에 여러 행이면 '존재' 행 우선
        out[code2] = (g2 if len(g2) else grp).iloc[0]["legal_dong_nm"]
    # 세종(36): 시도 행이 없고 시군구 행 3611000000 '세종특별자치시' 만 있음 → 그 이름
    sj = rg[rg["legal_dong_code"] == "3611000000"]["legal_dong_nm"]
    if "36" not in out and len(sj):
        out["36"] = sj.iloc[0]
    return out


def nation_names() -> dict:
    nc = pd.read_csv(LAB / "nation_code.csv", dtype=str)
    return nc.set_index("alpha_3")["name_ko"].to_dict()


def rate(pos, n):
    return np.where(np.asarray(n) > 0, np.asarray(pos) / np.maximum(np.asarray(n), 1) * 100.0, np.nan)


def fmt_rate(pos, n, digits=2, min_n=100):
    """표 표기: 건수 100건 미만은 '-'(검출률 표기 안 함 — [B] 표 아래 ※ 규칙)."""
    if n < min_n:
        return "-"
    return f"{pos / n * 100:.{digits}f}"


def style_ax(ax, grid_axis="x"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid_axis, color=C_GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save_csv(df: pd.DataFrame, name: str):
    p = BASE / name
    df.to_csv(p, index=False, encoding="utf-8-sig")
    return p


MIN_PT = 8.0          # 11-19 3차: 보고서에 놓이는 크기(200dpi 원래 크기, 본문 폭 170mm 이하)에서 모든 글자 8pt 이상
PLACE_MAX_MM = 170.0  # 생성기는 width_mm = 픽셀/200*25.4 로 놓고 본문 폭 170mm 를 넘으면 줄임


def fig_text_sizes(fig):
    """그림 안에 보이는 글자(축 이름·눈금·범례·상자 글·제목) 크기(pt) 목록."""
    from matplotlib.text import Text
    fig.canvas.draw()
    out = []
    for t in fig.findobj(Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        ax = getattr(t, "axes", None)
        out.append((float(t.get_fontsize()), t.get_text().strip()[:30]))
    return out


def save_fig(fig, name: str):
    import json
    from PIL import Image
    p = BASE / name
    sizes = fig_text_sizes(fig)
    fig.savefig(p, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    w, h = Image.open(p).size
    nat_mm = w / 200 * 25.4
    place_mm = min(nat_mm, PLACE_MAX_MM)
    scale = place_mm / nat_mm
    mn = min(s for s, _ in sizes)
    rec = {"px": [w, h], "natural_mm": round(nat_mm, 1), "placed_mm": round(place_mm, 1),
           "pt_per_px": round(place_mm / w * 72 / 25.4, 4), "min_set_pt": mn, "min_printed_pt": round(mn * scale, 2),
           "min_texts": [t for s, t in sizes if s == mn][:5]}
    fp = WORK / "fig_sizes.json"
    try:
        d = json.load(open(fp, encoding="utf-8"))
    except Exception:
        d = {}
    d[name] = rec
    json.dump(d, open(fp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    assert rec["min_printed_pt"] >= MIN_PT, (name, rec)
    return p

# -*- coding: utf-8 -*-
"""8.4 SHAP 그림: 변수별 SHAP 기여 비중 상위 20개(입력 51개 기준, %).

[그림 5](v2/draw_figs.py draw5)와 같은 꼴: 캔버스 1932x1052 px·300 dpi, 축 위치·막대 간격·막대 두께,
맑은 고딕·글자 크기, 색, 값 글자 위치 규칙(막대 끝 + [그림 5]와 같은 픽셀 간격), 범례 자리(오른쪽 아래).
색: 기상 파랑, 검출 이력 주황(그림 5와 같음), 45개 변수 밖 범주 입력 회색.
값: prof_shap/out/SHAP_변수별_기여비중_51.csv 의 전체_share_all × 100 그대로.

사용:  py -3 -X utf8 -E -P draw_shap.py   -> v3/fig_shap.png, v3/fig_shap_vs_fig5.png
"""
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
V2 = HERE
SRC = HERE
sys.path.insert(0, str(V2))
import draw_figs as F  # noqa: E402  (글꼴·색·글자 크기·style·legend_px 그대로 씀)
import matplotlib.pyplot as plt  # noqa: E402

CAT_OUT = "45개 변수 밖 범주 입력"
# 보고서 [그림 5]·본문 이름(생육 확률 식, 국내/해외 구분)과 [그림 5] 구분(기상 9개·검출 이력·식품·토양·지역 지표·축사)
NAME = {"Koutsoumanis 생장식": "생육 확률 식", "국내·해외 구분": "국내/해외 구분"}
WEATHER = {"기온", "강수", "바람", "햇빛", "지중온도", "토양수분", "습도", "대기질", "계절"}
COLORS = {"기상": F.BLUE, "검출 이력": F.ORANGE, "식품·토양": F.GREEN, "지역 지표·축사": F.PURPLE,
          "생육 확률 식": F.PINK, CAT_OUT: F.GRAY}


def category(r):
    if r["in_45"] != "True":
        return CAT_OUT
    lab = r["label"]
    if lab in WEATHER:
        return "기상"
    if r["main_channel"] == "검사·검출 이력":
        return "검출 이력"
    if r["key"].startswith("생육확률"):
        return "생육 확률 식"
    if r["main_channel"] == "지역 외부 지표":
        return "지역 지표·축사"
    return "식품·토양"   # 식품 특성·토양·생장 범위 변수(그림 5에서 '토양 pH 최적 범위 안' = 식품·토양)


def load():
    with open(SRC / "SHAP_변수별_기여비중_51.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 51
    tot = sum(float(r["전체_share_all"]) for r in rows)
    assert abs(tot - 1) < 1e-6, tot
    summ = json.loads((SRC / "SHAP_요약_8.4절.json").read_text(encoding="utf-8"))
    out6 = sum(float(r["전체_share_all"]) for r in rows if r["in_45"] != "True") * 100
    assert abs(out6 - summ["45개 변수 밖 입력 6개 비중 합(%)"]) < 1e-6
    for t in summ["상위 10개 변수(입력 전체 51개 중, %)"]:   # 요약 json 과 값 맞춤
        r = rows[t["순위"] - 1]
        assert r["label"] == t["변수"] and abs(float(r["전체_share_all"]) * 100 - t["전체"]) < 1e-9
    rows.sort(key=lambda r: -float(r["전체_share_all"]))
    top = [(NAME.get(r["label"], r["label"]), float(r["전체_share_all"]) * 100, category(r)) for r in rows[:20]]
    return top, out6


def draw(top, out):
    W, H = 1932, 1052
    fig = plt.figure(figsize=(W / F.DPI, H / F.DPI), dpi=F.DPI)
    ax = fig.add_axes(F.px_axes(W, H, 456.5, 1924.5, 10, 912.5))
    c0, pitch5 = 67.0, (857.5 - 67.0) / 19
    F.style(ax, F.FS_YT5, F.FS_XT5)
    x0 = 456.5
    vmax = top[0][1]
    # [그림 5]에서 1위 막대 끝은 축 너비의 같은 비율(1749.5 px)에 옴 -> 같은 비율로 축 범위를 잡음
    xlim = vmax * (1924.5 - x0) / (F.FIG5_BAR_PX[0] + 1.5 - x0)
    ppu = (1924.5 - x0) / xlim
    gap = 0.00011 * (1849.5 - 735.0) / 0.008 / ppu   # [그림 5] 값 글자 간격(픽셀)을 이 축 단위로
    used = []
    for i, (lab, v, k) in enumerate(top):
        ax.barh(i, v, height=0.573, color=COLORS[k], snap=False)
        ax.text(v + gap, i, f"{v:.2f}", va="center", ha="left", fontsize=F.FS_VAL5, color=F.TEXT_C)
        if k not in used:
            used.append(k)
    ax.set_yticks(range(len(top)), [t[0] for t in top])
    ax.set_ylim((912.5 - c0) / pitch5, -(c0 - 10) / pitch5)
    ax.set_xlim(0, xlim)
    ticks = [t for t in range(0, int(xlim) + 1, 2)]
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.set_xlabel("SHAP 기여 비중(%)", fontsize=F.FS_LAB5, color=F.TEXT_C)
    order = [k for k in COLORS if k in used]   # 그림에 나온 구분만 범례에(순서는 그림 5와 같게, 회색 마지막)
    n = len(order)
    y_first = 644.5 + 51.5 * (5 - n)   # 범례 맨 아래 줄을 [그림 5] 맨 아래 줄 자리에 맞춤
    lx = 1250.0                         # 긴 범례 글자('45개 변수 밖 범주 입력')가 그림 안에 들게 왼쪽으로
    F.legend_px(fig, W, H, [(COLORS[k], k, lx, y_first + 51.5 * j, lx + 96.5) for j, k in enumerate(order)],
                F.FS_LEG5)
    fig.savefig(out, dpi=F.DPI, facecolor="white")
    plt.close(fig)


def compare(a, b, out):
    import matplotlib.image as mpimg
    ia, ib = mpimg.imread(a), mpimg.imread(b)
    fig, axs = plt.subplots(2, 1, figsize=(ia.shape[1] / 150, (ia.shape[0] + ib.shape[0]) / 150 + 0.4), dpi=150)
    for ax, im, t in zip(axs, (ia, ib), ("[그림 5] permutation importance (v2/fig5.png)", "새 그림: SHAP 기여 비중 (v3/fig_shap.png)")):
        ax.imshow(im)
        ax.set_title(t, fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    top, out6 = load()
    draw(top, HERE / "fig_shap.png")
    compare(V2 / "fig5.png", HERE / "fig_shap.png", HERE / "fig_shap_vs_fig5.png")
    for i, (lab, v, k) in enumerate(top, 1):
        print(f"{i:2d}\t{lab}\t{v:.2f}\t{k}")
    print(f"45개 변수 밖 범주 입력 6개 합 {out6:.1f}%")

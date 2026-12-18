# 17회차 제6절 새 그림 2개(본문 폭 170mm 에 1:1, 맑은 고딕, 200dpi, 가장 작은 글자 9pt)
#  f6_topq_lift_s6.png  : 상위 q% 누적 포착률(누적 이득 곡선)과 lift 곡선 - 최종 모델 평가 데이터, 전체·국내·해외, 무작위 기준선
#  f6_by_h_final_s6.png : 선행일수별 PR-AUC·검사축소율(재현율 0.85) - 최종 모델과 하이퍼파라미터 튜닝 모델(후보 선 없음)
# 값 = 같은 폴더 r17_topq_capture_lift.csv·r17_test_by_h.csv(f6_r17_calc.py 결과). 최종 모델 선행일수별 값은 sec6/t6_by_h.csv 와 대조
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

R6 = Path(__file__).resolve().parents[1]        # 06_사후분석
ROOT = R6.parent                                # 리스테리아 폴더
OUT = Path(__file__).resolve().parent / "결과"
SEC6 = R6 / "03_성능평가표" / "결과"
W = 170 / 25.4
FS = 9
font_manager.fontManager.addfont("C:/Windows/Fonts/malgun.ttf")
plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": FS,
                     "axes.titlesize": 9.5, "axes.labelsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS,
                     "legend.fontsize": FS})
NAVY, ORANGE, TEAL, GREY = "#1F3864", "#D2691E", "#2E8B57", "#808080"


def rows(p):
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#E3E3E3", linewidth=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    p = OUT / name
    fig.savefig(p, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    from PIL import Image
    w, h = Image.open(p).size
    print(name, w, h, "mm", round(w / 200 * 25.4, 1), round(h / 200 * 25.4, 1))


# ------------------------------------------------ 누적 이득·lift
tq = [r for r in rows(OUT / "r17_topq_capture_lift.csv") if r["모델"] == "최종 모델"]
ser = {}
for r in tq:
    ser.setdefault(r["범위"], []).append((int(r["q(%)"]), float(r["포착률"]) * 100, float(r["lift"])))
STY = {"전체": dict(color=NAVY, lw=1.6, ls="-", zorder=3), "국내": dict(color=ORANGE, lw=1.2, ls="--", zorder=2),
       "해외": dict(color=TEAL, lw=1.2, ls=":", zorder=2)}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 3.1), gridspec_kw={"wspace": 0.28})
for sc in ("전체", "국내", "해외"):
    s = sorted(ser[sc])
    a1.plot([0] + [q for q, _, _ in s], [0] + [c for _, c, _ in s], label=sc, **STY[sc])
    a2.plot([q for q, _, _ in s], [l for _, _, l in s], label=sc, **STY[sc])
a1.plot([0, 100], [0, 100], color=GREY, ls="--", lw=1.0, label="무작위 검사")
a2.axhline(1, color=GREY, ls="--", lw=1.0)
allp = {q: (c, l) for q, c, l in ser["전체"]}
for q in (1, 5, 10, 20):
    c, l = allp[q]
    a1.plot(q, c, "o", ms=4.5, color=NAVY, zorder=4)
    a1.annotate(f"{q}%: {c:.1f}%", (q, c), xytext=(6, -4), textcoords="offset points", fontsize=FS, va="top")
    a2.plot(q, l, "o", ms=4.5, color=NAVY, zorder=4)
for q in (1, 5, 10, 20):
    a2.annotate(f"{q}%: {allp[q][1]:.1f}배", (q, allp[q][1]), xytext=(7, 2), textcoords="offset points", fontsize=FS)
a1.set_xlim(0, 100); a1.set_ylim(0, 100)
a1.set_xlabel("예측 확률 상위 쌍 비율(%)"); a1.set_ylabel("포착률(%)")
a1.set_title("누적 이득 곡선(상위 q% 포착률)", pad=4)
a2.set_xlim(0, 100); a2.set_ylim(0, None)
a2.set_xlabel("예측 확률 상위 쌍 비율(%)"); a2.set_ylabel("lift(포착률 ÷ 상위 비율)")
a2.set_title("lift 곡선", pad=4)
h1, l1 = a1.get_legend_handles_labels()
fig.legend(h1, l1, loc="lower center", bbox_to_anchor=(0.5, 0.95), ncol=4, frameon=False)
for ax in (a1, a2):
    style(ax)
save(fig, "f6_topq_lift_s6.png")

# ------------------------------------------------ 선행일수별(최종 모델·튜닝 모델)
bh = rows(OUT / "r17_test_by_h.csv")
srv = {int(r["h"]): r for r in rows(SEC6 / "t6_by_h.csv") if r["판"] == "final"}
for r in bh:
    if r["모델"] == "최종 모델":
        o = srv[int(r["h"])]
        assert abs(float(r["PR-AUC"]) - float(o["PR-AUC"])) < 1e-9, r
        assert abs(float(r["검사축소율(재현율 0.85)"]) - float(o["검사축소율(Recall 0.85)"])) < 1e-9, r
fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 3.0), gridspec_kw={"wspace": 0.30})
for nm, kw in (("하이퍼파라미터 튜닝 모델", dict(color=ORANGE, lw=1.2, ls="--", zorder=2)),
               ("최종 모델", dict(color=NAVY, lw=1.6, zorder=3))):
    key = "튜닝 모델" if nm.startswith("하이") else nm
    s = sorted((int(r["h"]), float(r["PR-AUC"]), float(r["검사축소율(재현율 0.85)"]) * 100) for r in bh if r["모델"] == key)
    a1.plot([h for h, _, _ in s], [p for _, p, _ in s], label=nm, **kw)
    a2.plot([h for h, _, _ in s], [v for _, _, v in s], label=nm, **kw)
a1.set_ylabel("PR-AUC"); a2.set_ylabel("검사축소율(재현율 0.85, %)")
a1.set_ylim(0, None); a2.set_ylim(0, None)
for ax in (a1, a2):
    ax.set_xlim(1, 60); ax.set_xticks([1, 10, 20, 30, 40, 50, 60])
    ax.axvline(10.5, color=GREY, ls=":", lw=0.9)
    ax.set_xlabel("선행일수(일)")
    style(ax)
a1.text(11.2, a1.get_ylim()[1] * 0.04, "기상 예보 구간 경계", color=GREY, fontsize=FS)
h1, l1 = a1.get_legend_handles_labels()
fig.legend(h1[::-1], l1[::-1], loc="lower center", bbox_to_anchor=(0.5, 0.92), ncol=2, frameon=False)
save(fig, "f6_by_h_final_s6.png")

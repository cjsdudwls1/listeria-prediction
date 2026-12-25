import csv, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

FD = "/tmp/claude-0/s/175192418132/scratchpad/fonts/"
for f in ("NanumGothic-Regular.ttf", "NanumGothic-Bold.ttf"):
    fm.fontManager.addfont(FD + f)
plt.rcParams.update({
    "font.family": "NanumGothic", "axes.unicode_minus": False,
    "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.edgecolor": "#333333", "axes.linewidth": 0.7,
    "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
INK, GRID, ACC = "#1a1a1a", "#d9d9d9", "#4a4a4a"

# ---------------- 그림 1: 모형 구조도 ----------------
fig, ax = plt.subplots(figsize=(3.35, 2.5))
ax.set_xlim(0, 100); ax.set_ylim(0, 78); ax.axis("off")

def box(x, y, w, h, title, sub, fill="#ffffff", fs=7.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.6",
                                fc=fill, ec=INK, lw=0.8))
    two = bool(sub) and "\n" in sub
    ty = y + h*(0.70 if two else 0.60) if sub else y + h*0.5
    ax.text(x + w/2, ty, title, ha="center", va="center",
            fontsize=fs, fontweight="bold", color=INK)
    if sub:
        ax.text(x + w/2, y + h*(0.25 if two else 0.25), sub, ha="center", va="center",
                fontsize=6.2 if two else 6.5, color=ACC, linespacing=1.18)

def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=7, lw=0.75, color=INK,
                                 shrinkA=0, shrinkB=0))

box(0,  59, 34, 16, "x_seq",    "기상 시계열\n60일 × 60채널", fill="#f0f0f0")
box(0,  40, 34, 16, "x_static", "과거 검사 이력 등\n130항목",  fill="#f0f0f0")
box(0,  21, 34, 16, "x_cat",    "지역·품목\n4항목",          fill="#f0f0f0")
box(42, 60, 24, 14, "LSTM",   "은닉 64")
box(42, 22, 24, 14, "임베딩", "9·50·27·50")
box(73, 21, 12, 54, "결\n합", "330", fs=7.4)
box(26, 2,  48, 15, "완전연결 2층", "330 → 64(ReLU) → 1")

arrow(34, 67, 42, 67)
arrow(34, 48, 73, 53)
arrow(34, 29, 42, 29)
arrow(66, 67, 73, 63)
arrow(66, 29, 73, 33)
arrow(79, 21, 79, 16.5); arrow(79, 16.5, 74.6, 9.5)
arrow(26, 9.5, 17, 9.5)
ax.text(15, 9.5, "P(검출)", ha="right", va="center", fontsize=7.4,
        fontweight="bold", color=INK)
fig.savefig("fig1_structure.png"); plt.close(fig)

# ---------------- 그림 2: 선행일수별 성능 ----------------
rows = [r for r in csv.DictReader(
    open("/home/user/listeria-prediction/06_사후분석/03_성능평가표/결과/t6_by_h.csv",
         encoding="utf-8-sig")) if r["판"] == "final"]
rows.sort(key=lambda r: int(r["h"]))
h   = [int(r["h"]) for r in rows]
pr  = [float(r["PR-AUC"]) for r in rows]
auc = [float(r["AUC"]) for r in rows]
rate= [float(r["검출 쌍 수"]) / float(r["쌍 수"]) for r in rows]
print("h", len(h), "구간평균",
      [round(sum(pr[a:b])/(b-a), 4) for a, b in ((0,20),(20,40),(40,60))])

fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.35, 3.15), sharex=True,
                             gridspec_kw={"height_ratios": [2.15, 1], "hspace": 0.13})
for a, b in ((1, 20), (41, 60)):
    a1.axvspan(a - 0.5, b + 0.5, color="#f4f4f4", zorder=0)
    a2.axvspan(a - 0.5, b + 0.5, color="#f4f4f4", zorder=0)
a1.plot(h, pr, color=INK, lw=1.2, zorder=3, label="PR-AUC")
a1.plot(h, rate, color=ACC, lw=1.0, ls=(0, (3, 2)), zorder=3, label="쌍 검출률")
for k, (a, b) in enumerate(((0, 20), (20, 40), (40, 60))):
    m = sum(pr[a:b]) / (b - a)
    a1.plot([a + 1, b], [m, m], color="#b00020", lw=1.4, zorder=4,
            label="구간 평균" if k == 0 else None)
    a1.text((a + 1 + b) / 2, 0.0082, f"{m:.4f}", ha="center", fontsize=6.8,
            color="#b00020", zorder=5)
a1.set_ylabel("PR-AUC")
a1.set_ylim(0, 0.0268)
a1.set_yticks([0, 0.005, 0.010, 0.015, 0.020, 0.025])
a1.grid(axis="y", color=GRID, lw=0.5, zorder=1)
a1.set_axisbelow(True)
a1.legend(loc="upper center", ncol=3, frameon=False, handlelength=1.5,
          columnspacing=1.2, bbox_to_anchor=(0.5, 1.19))

a2.plot(h, auc, color=INK, lw=1.2, zorder=3)
a2.set_ylabel("ROC-AUC"); a2.set_xlabel("선행일수 h (일)")
a2.set_ylim(0.755, 0.828)
a2.set_yticks([0.76, 0.78, 0.80, 0.82])
a2.set_xlim(0.5, 60.5)
a2.set_xticks([1, 10, 20, 30, 40, 50, 60])
a2.grid(axis="y", color=GRID, lw=0.5, zorder=1); a2.set_axisbelow(True)
for a in (a1, a2):
    a.spines[["top", "right"]].set_visible(False)
fig.savefig("fig2_byh.png"); plt.close(fig)
print("완료")

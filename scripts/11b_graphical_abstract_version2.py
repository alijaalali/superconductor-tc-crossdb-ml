"""
11b_graphical_abstract_version2.py -- Version 2 graphical abstract:
full-width INPUT band forking into two wider cards (METHOD, DISCOVERY) below.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch, RegularPolygon

NAVY = "#1a365d"
BLUE = "#2166ac"
RED = "#b2182b"
GOLD = "#b7791f"
GREEN = "#2f855a"
BG = "#eef2f7"
CARD = "#ffffff"
INK = "#1a202c"

fig, ax = plt.subplots(figsize=(19.0, 12.0))
ax.set_xlim(0, 19.0)
ax.set_ylim(0, 12.0)
ax.set_aspect("equal")
ax.axis("off")
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)


def shadow_card(xy, w, h, fc=CARD, ec="#d6dde5", lw=1.4, radius=0.22, zorder=2):
    x, y = xy
    sh = FancyBboxPatch((x + 0.09, y - 0.09), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                         linewidth=0, facecolor="#9aa7b8", alpha=0.35, zorder=zorder - 0.1)
    ax.add_patch(sh)
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                                 linewidth=lw, edgecolor=ec, facecolor=fc, zorder=zorder))


def header(xy, w, color, title, fontsize=14.5):
    x, y = xy
    ax.add_patch(FancyBboxPatch((x, y), w, 0.62, boxstyle="round,pad=0,rounding_size=0.2",
                                 linewidth=0, facecolor=color, zorder=3))
    ax.text(x + w / 2, y + 0.31, title, ha="center", va="center", fontsize=fontsize,
            fontweight="bold", color="white", zorder=4)


def body_text(x, y, text, fontsize=10.6, color=INK, ha="center", weight="normal"):
    ax.text(x, y, text, fontsize=fontsize, color=color, ha=ha, va="center",
            fontweight=weight, zorder=4, wrap=True)


def database_icon(cx, cy, color):
    for i, dy in enumerate([-0.28, 0, 0.28]):
        ax.add_patch(FancyBboxPatch((cx - 0.5, cy + dy - 0.09), 1.0, 0.18,
                                     boxstyle="round,pad=0,rounding_size=0.05",
                                     linewidth=1.0, edgecolor=color, facecolor="white", zorder=5))
        ax.add_patch(plt.Rectangle((cx - 0.36, cy + dy - 0.045), 0.68, 0.09,
                                    facecolor=color, alpha=0.45, zorder=6))


def tree_icon(cx, cy, color, scale=1.0):
    ax.add_patch(Circle((cx, cy + 0.42 * scale), 0.24 * scale, facecolor=color, edgecolor="none", zorder=5))
    ax.add_patch(Circle((cx - 0.34 * scale, cy), 0.19 * scale, facecolor=color, alpha=0.75, edgecolor="none", zorder=5))
    ax.add_patch(Circle((cx + 0.34 * scale, cy), 0.19 * scale, facecolor=color, alpha=0.75, edgecolor="none", zorder=5))
    ax.plot([cx, cx - 0.34 * scale], [cy + 0.42 * scale, cy], color=color, lw=1.3, zorder=5)
    ax.plot([cx, cx + 0.34 * scale], [cy + 0.42 * scale, cy], color=color, lw=1.3, zorder=5)


def check_badge(cx, cy, color):
    ax.add_patch(Circle((cx, cy), 0.24, facecolor=color, edgecolor="none", zorder=5))
    ax.plot([cx - 0.10, cx - 0.02, cx + 0.13], [cy - 0.02, cy - 0.10, cy + 0.11],
            color="white", lw=2.0, zorder=6)


def cross_badge(cx, cy, color):
    ax.add_patch(Circle((cx, cy), 0.24, facecolor=color, edgecolor="none", zorder=5))
    ax.plot([cx - 0.10, cx + 0.10], [cy - 0.10, cy + 0.10], color="white", lw=2.0, zorder=6)
    ax.plot([cx - 0.10, cx + 0.10], [cy + 0.10, cy - 0.10], color="white", lw=2.0, zorder=6)


def hexagon(cx, cy, color, r=0.38):
    ax.add_patch(RegularPolygon((cx, cy), numVertices=6, radius=r, facecolor=color, edgecolor="none", zorder=5))


# ---- Top band: INPUT ----
BW, BH = 17.6, 3.0
BX, BY = (19.0 - BW) / 2, 12.0 - 0.6 - BH
shadow_card((BX, BY), BW, BH)
header((BX, BY + BH - 0.62), BW, BLUE, "Two independently built superconductor Tc databases")

col_w = BW / 3
for i, (title, color, dense) in enumerate([
        ("Official SuperCon\nexpert-curated, decades\nof literature", RED, True),
        ("SuperCon2\nautomated, language-model-\nassisted text extraction", BLUE, True),
        ("Chemical canonicalization\nreveals the real, far larger\ncomposition overlap", GOLD, False)]):
    cx = BX + col_w * i + col_w / 2
    if i < 2:
        database_icon(cx, BY + BH - 1.5, color)
    else:
        from matplotlib.patches import Circle as _C
        ax.add_patch(_C((cx - 0.3, BY + BH - 1.5), 0.3, facecolor="none", edgecolor=color, lw=2.0, zorder=5))
        ax.plot([cx - 0.08, cx + 0.2], [BY + BH - 1.72, BY + BH - 2.0], color=color, lw=2.6, zorder=5)
    body_text(cx, BY + BH - 2.35, title, fontsize=9.8)
    if i < 2:
        ax.plot([BX + col_w * (i + 1), BX + col_w * (i + 1)], [BY + 0.35, BY + BH - 0.8],
                 color="#cbd5e0", lw=1.0, zorder=4)

# ---- Lower cards: METHOD and DISCOVERY ----
LCW, LCH = (BW - 0.7) / 2, 6.3
LY = 1.15
LX1 = BX
LX2 = BX + LCW + 0.7

# forked arrows down: vgap (gap between band bottom and card tops) comfortably
# exceeds the sum of the two stand-off offsets, straight (not curved) arc.
vgap = BY - (LY + LCH)
stand_off_top = 0.06
stand_off_bot = 0.06
fork_y0 = BY - stand_off_top
fork_y1 = LY + LCH + stand_off_bot
left_cx = LX1 + LCW / 2
right_cx = LX2 + LCW / 2
ax.add_patch(FancyArrowPatch((BX + BW / 2, fork_y0), (left_cx, fork_y1), arrowstyle="-|>",
                              mutation_scale=20, color="#444444", lw=2.0,
                              connectionstyle="arc3,rad=0.0", zorder=10))
ax.add_patch(FancyArrowPatch((BX + BW / 2, fork_y0), (right_cx, fork_y1), arrowstyle="-|>",
                              mutation_scale=20, color="#444444", lw=2.0,
                              connectionstyle="arc3,rad=0.0", zorder=10))

shadow_card((LX1, LY), LCW, LCH)
header((LX1, LY + LCH - 0.62), LCW, GOLD, "A 23-model cross-database benchmark")
d_icon = LY + LCH - 1.75
tree_icon(LX1 + LCW * 0.28, d_icon, GOLD, scale=1.0)
tree_icon(LX1 + LCW * 0.72, d_icon, BLUE, scale=0.9)
ax.add_patch(Circle((LX1 + LCW * 0.72, d_icon), 0.4, facecolor="none", edgecolor=BLUE, lw=1.8, zorder=5))
d_label = d_icon - 0.85
body_text(LX1 + LCW * 0.28, d_label, "Tree ensembles,\nboosting", fontsize=9.6)
body_text(LX1 + LCW * 0.72, d_label, "Linear, kernel,\nneural networks", fontsize=9.6)
d_div = d_label - 0.55
ax.plot([LX1 + 0.4, LX1 + LCW - 0.4], [d_div, d_div], color="#cbd5e0", lw=1.2, zorder=4)
d_head2 = d_div - 0.5
body_text(LX1 + LCW / 2, d_head2, "Trained in both directions, scored on\ngenuinely new compositions only",
          fontsize=10.2, weight="bold")
d_badges = d_head2 - 1.1
check_badge(LX1 + LCW * 0.3, d_badges, GREEN)
cross_badge(LX1 + LCW * 0.7, d_badges, RED)
body_text(LX1 + LCW / 2, d_badges - 0.75, "Attribution, uncertainty, representation,\nand robustness checks accompany every result",
          fontsize=9.3)

shadow_card((LX2, LY), LCW, LCH)
header((LX2, LY + LCH - 0.62), LCW, RED, "Transfer succeeds only for two families")
e_icon = LY + LCH - 1.75
hexagon(LX2 + LCW * 0.28, e_icon, GOLD)
hexagon(LX2 + LCW * 0.72, e_icon, GREEN)
e_label = e_icon - 0.85
body_text(LX2 + LCW * 0.28, e_label, "Cuprates transfer\nwell, one direction", fontsize=9.6)
body_text(LX2 + LCW * 0.72, e_label, "Hydrides transfer\nwell, the other way", fontsize=9.6)
e_div = e_label - 0.55
ax.plot([LX2 + 0.4, LX2 + LCW - 0.4], [e_div, e_div], color="#cbd5e0", lw=1.2, zorder=4)
e_head2 = e_div - 0.5
body_text(LX2 + LCW / 2, e_head2, "Every other family-direction\ncombination tested shows no transfer",
          fontsize=10.2, weight="bold")
e_badges = e_head2 - 1.1
ax.add_patch(Circle((LX2 + LCW / 2, e_badges), 0.42, facecolor="none", edgecolor=NAVY, lw=2.0, zorder=5))
ax.text(LX2 + LCW / 2, e_badges, "Tc", ha="center", va="center", fontsize=12.5, fontweight="bold",
        color=NAVY, zorder=6)
body_text(LX2 + LCW / 2, e_badges - 0.78, "A bias-dominated error pattern points to\nreal chemistry, not text-mining noise",
          fontsize=9.3)

ribbon_text = "Superconductor Tc transfer across databases succeeds for cuprates and hydrides, and nowhere else"
ribbon_top = LY - 0.35
ribbon_bot = ribbon_top - 0.55
ax.add_patch(FancyBboxPatch((0.3, ribbon_bot), 18.4, ribbon_top - ribbon_bot,
                             boxstyle="round,pad=0,rounding_size=0.16",
                             linewidth=0, facecolor=NAVY, zorder=3))
ax.text(9.5, (ribbon_top + ribbon_bot) / 2, ribbon_text, ha="center", va="center", fontsize=12.6,
        fontweight="bold", color="white", zorder=4)

frame_bottom = ribbon_bot - 0.3
ax.set_ylim(frame_bottom - 0.1, 12.0)
ax.add_patch(plt.Rectangle((0.08, frame_bottom), 18.84, 12.0 - frame_bottom - 0.1, fill=False,
                            edgecolor="black", lw=1.6, zorder=1000))

fig.savefig(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures", "graphical_abstract_Version2.png"),
            dpi=280, bbox_inches="tight", facecolor=BG)
print("saved graphical_abstract_Version2.png")

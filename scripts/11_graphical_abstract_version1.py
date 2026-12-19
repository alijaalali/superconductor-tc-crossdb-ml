"""
11_graphical_abstract_version1.py -- Version 1 graphical abstract:
three equal-width cards (INPUT / METHOD / DISCOVERY), left-to-right flow,
icon-based design.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch, Wedge, RegularPolygon

NAVY = "#1a365d"
BLUE = "#2166ac"
RED = "#b2182b"
GOLD = "#b7791f"
GREEN = "#2f855a"
BG = "#eef2f7"
CARD = "#ffffff"
INK = "#1a202c"

fig, ax = plt.subplots(figsize=(19.0, 9.6))
ax.set_xlim(0, 19.0)
ax.set_ylim(0, 9.6)
ax.set_aspect("equal")
ax.axis("off")
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)


def text_width_data(text, fontsize, fontweight="bold"):
    probe = ax.text(0, 0, text, fontsize=fontsize, fontweight=fontweight, alpha=0)
    fig.canvas.draw()
    bbox = probe.get_window_extent(renderer=fig.canvas.get_renderer())
    inv = ax.transData.inverted()
    (x0, _), (x1, _) = inv.transform((bbox.x0, bbox.y0)), inv.transform((bbox.x1, bbox.y1))
    probe.remove()
    return x1 - x0


def shadow_card(xy, w, h, fc=CARD, ec="#d6dde5", lw=1.4, radius=0.22, zorder=2):
    x, y = xy
    sh = FancyBboxPatch((x + 0.09, y - 0.09), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                         linewidth=0, facecolor="#9aa7b8", alpha=0.35, zorder=zorder - 0.1)
    ax.add_patch(sh)
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                                 linewidth=lw, edgecolor=ec, facecolor=fc, zorder=zorder))


def header(xy, w, color, title, fontsize=13.5):
    x, y = xy
    ax.add_patch(FancyBboxPatch((x, y), w, 0.62, boxstyle="round,pad=0,rounding_size=0.2",
                                 linewidth=0, facecolor=color, zorder=3))
    ax.text(x + w / 2, y + 0.31, title, ha="center", va="center", fontsize=fontsize,
            fontweight="bold", color="white", zorder=4)


def body_text(x, y, text, fontsize=10.6, color=INK, ha="center", weight="normal"):
    ax.text(x, y, text, fontsize=fontsize, color=color, ha=ha, va="center",
            fontweight=weight, zorder=4, wrap=True)


def database_icon(cx, cy, color, dense=True):
    for i, dy in enumerate([-0.42, -0.14, 0.14, 0.42]):
        ax.add_patch(FancyBboxPatch((cx - 0.55, cy + dy - 0.1), 1.1, 0.2,
                                     boxstyle="round,pad=0,rounding_size=0.06",
                                     linewidth=1.1, edgecolor=color, facecolor="white", zorder=5))
        if dense or i % 2 == 0:
            ax.add_patch(plt.Rectangle((cx - 0.4, cy + dy - 0.05), 0.75, 0.1,
                                        facecolor=color, alpha=0.45, zorder=6))


def tree_icon(cx, cy, color, scale=1.0):
    ax.add_patch(Circle((cx, cy + 0.5 * scale), 0.28 * scale, facecolor=color, edgecolor="none", zorder=5))
    ax.add_patch(Circle((cx - 0.4 * scale, cy), 0.22 * scale, facecolor=color, alpha=0.75, edgecolor="none", zorder=5))
    ax.add_patch(Circle((cx + 0.4 * scale, cy), 0.22 * scale, facecolor=color, alpha=0.75, edgecolor="none", zorder=5))
    ax.plot([cx, cx - 0.4 * scale], [cy + 0.5 * scale, cy], color=color, lw=1.4, zorder=5)
    ax.plot([cx, cx + 0.4 * scale], [cy + 0.5 * scale, cy], color=color, lw=1.4, zorder=5)
    ax.plot([cx, cx], [cy - 0.35 * scale, cy], color="#6b4226", lw=2.2, zorder=5)


def magnifier_icon(cx, cy, color):
    ax.add_patch(Circle((cx - 0.08, cy + 0.08), 0.34, facecolor="none", edgecolor=color, lw=2.2, zorder=5))
    ax.plot([cx + 0.18, cx + 0.46], [cy - 0.18, cy - 0.46], color=color, lw=3.0, zorder=5)


def check_badge(cx, cy, color):
    ax.add_patch(Circle((cx, cy), 0.26, facecolor=color, edgecolor="none", zorder=5))
    ax.plot([cx - 0.11, cx - 0.02, cx + 0.14], [cy - 0.02, cy - 0.11, cy + 0.12],
            color="white", lw=2.2, zorder=6)


def cross_badge(cx, cy, color):
    ax.add_patch(Circle((cx, cy), 0.26, facecolor=color, edgecolor="none", zorder=5))
    ax.plot([cx - 0.11, cx + 0.11], [cy - 0.11, cy + 0.11], color="white", lw=2.2, zorder=6)
    ax.plot([cx - 0.11, cx + 0.11], [cy + 0.11, cy - 0.11], color="white", lw=2.2, zorder=6)


def arrow(x1, y1, x2, y2, color="#444444"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=22,
                                  color=color, lw=2.2, zorder=10))


CW, CH = 5.6, 7.6
GAP = 0.95
X0 = (19.0 - 3 * CW - 2 * GAP) / 2
Y0 = 1.15

# ---- Card 1: INPUT ----
x1 = X0
shadow_card((x1, Y0), CW, CH)
header((x1, Y0 + CH - 0.62), CW, BLUE, "Two independent databases")
database_icon(x1 + 1.5, Y0 + CH - 1.9, RED)
body_text(x1 + 1.5, Y0 + CH - 2.75, "Official\nSuperCon\n(expert-curated)", fontsize=10.2)
database_icon(x1 + CW - 1.5, Y0 + CH - 1.9, BLUE)
body_text(x1 + CW - 1.5, Y0 + CH - 2.75, "SuperCon2\n(automated text\nextraction)", fontsize=10.2)
ax.plot([x1 + 0.4, x1 + CW - 0.4], [Y0 + CH - 3.35, Y0 + CH - 3.35], color="#cbd5e0", lw=1.2, zorder=4)
body_text(x1 + CW / 2, Y0 + CH - 3.85, "Over 39,000 composition-Tc\nrecords combined", fontsize=10.6, weight="bold")
body_text(x1 + CW / 2, Y0 + CH - 4.75, "Chemical canonicalization finds real\noverlap far larger than exact text\nmatching suggested", fontsize=9.8)
magnifier_icon(x1 + 1.3, Y0 + 1.25, GOLD)
magnifier_icon(x1 + CW - 1.3, Y0 + 1.25, GOLD)
body_text(x1 + CW / 2, Y0 + 0.55, "Only genuinely new compositions\nare used as the test set", fontsize=9.6)

# ---- Card 2: METHOD ----
x2 = x1 + CW + GAP
shadow_card((x2, Y0), CW, CH)
header((x2, Y0 + CH - 0.62), CW, GOLD, "A 23-model benchmark")
tree_icon(x2 + 1.5, Y0 + CH - 2.0, GOLD, scale=1.1)
body_text(x2 + 1.5, Y0 + CH - 2.9, "Tree ensembles,\nboosting", fontsize=9.8)
tree_icon(x2 + CW - 1.5, Y0 + CH - 2.0, BLUE, scale=1.0)
ax.add_patch(Circle((x2 + CW - 1.5, Y0 + CH - 2.0), 0.46, facecolor="none", edgecolor=BLUE, lw=2.0, zorder=5))
body_text(x2 + CW - 1.5, Y0 + CH - 2.9, "Linear, kernel,\nneural networks", fontsize=9.8)
ax.plot([x2 + 0.4, x2 + CW - 0.4], [Y0 + CH - 3.35, Y0 + CH - 3.35], color="#cbd5e0", lw=1.2, zorder=4)
body_text(x2 + CW / 2, Y0 + CH - 3.85, "Trained in both directions,\nscored zero-shot", fontsize=10.6, weight="bold")
body_text(x2 + CW / 2, Y0 + CH - 4.75, "Attribution, uncertainty,\nrepresentation, and robustness\nchecks run alongside the benchmark", fontsize=9.6)
check_badge(x2 + 1.3, Y0 + 1.25, GREEN)
cross_badge(x2 + CW - 1.3, Y0 + 1.25, RED)
body_text(x2 + CW / 2, Y0 + 0.55, "Broken down by superconductor\nfamily, not reported in aggregate", fontsize=9.6)

# ---- Card 3: DISCOVERY ----
x3 = x2 + CW + GAP
shadow_card((x3, Y0), CW, CH)
header((x3, Y0 + CH - 0.62), CW, RED, "A chemistry-specific result")
ax.add_patch(RegularPolygon((x3 + 1.5, Y0 + CH - 1.95), numVertices=6, radius=0.42,
                             facecolor=GOLD, edgecolor="none", zorder=5))
body_text(x3 + 1.5, Y0 + CH - 2.85, "Cuprates\ntransfer well,\none direction", fontsize=9.6)
ax.add_patch(RegularPolygon((x3 + CW - 1.5, Y0 + CH - 1.95), numVertices=6, radius=0.42,
                             facecolor=GREEN, edgecolor="none", zorder=5))
body_text(x3 + CW - 1.5, Y0 + CH - 2.85, "Hydrides\ntransfer well,\nthe other direction", fontsize=9.6)
ax.plot([x3 + 0.4, x3 + CW - 0.4], [Y0 + CH - 3.35, Y0 + CH - 3.35], color="#cbd5e0", lw=1.2, zorder=4)
body_text(x3 + CW / 2, Y0 + CH - 3.85, "Every other family tested\nshows no reliable transfer", fontsize=10.6, weight="bold")
body_text(x3 + CW / 2, Y0 + CH - 4.75, "A bias-dominated error pattern and an\nextraction-context check both point\nto real chemistry, not database noise", fontsize=9.6)
ax.add_patch(Circle((x3 + CW / 2, Y0 + 1.1), 0.5, facecolor="none", edgecolor=NAVY, lw=2.2, zorder=5))
ax.text(x3 + CW / 2, Y0 + 1.1, "Tc", ha="center", va="center", fontsize=13, fontweight="bold", color=NAVY, zorder=6)
body_text(x3 + CW / 2, Y0 + 0.42, "Transfer is a property of the\nchemistry, not the pooled dataset", fontsize=9.3)

arrow(x1 + CW + 0.08, Y0 + CH / 2, x2 - 0.08, Y0 + CH / 2)
arrow(x2 + CW + 0.08, Y0 + CH / 2, x3 - 0.08, Y0 + CH / 2)

ribbon_text = "Superconductor Tc transfer across databases succeeds for cuprates and hydrides, and nowhere else"
ax.add_patch(FancyBboxPatch((0.3, 0.15), 18.4, 0.6, boxstyle="round,pad=0,rounding_size=0.18",
                             linewidth=0, facecolor=NAVY, zorder=3))
ax.text(9.5, 0.45, ribbon_text, ha="center", va="center", fontsize=13.2, fontweight="bold",
        color="white", zorder=4)

ax.add_patch(plt.Rectangle((0.08, 0.08), 18.84, 9.44, fill=False, edgecolor="black", lw=1.6, zorder=1000))

fig.savefig(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures", "graphical_abstract_Version1.png"),
            dpi=280, bbox_inches="tight", facecolor=BG)
print("saved graphical_abstract_Version1.png")

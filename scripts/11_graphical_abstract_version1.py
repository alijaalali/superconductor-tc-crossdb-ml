"""
11_graphical_abstract_version1.py -- Version 1 graphical abstract:
three equal-width cards (INPUT / METHOD / DISCOVERY), left-to-right flow,
icon-based, matching this program's standing design conventions.
"""
import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch, Wedge, RegularPolygon
from PIL import Image

FIGDIR = str(Path(__file__).resolve().parent.parent / "figures")
DATAOVERVIEW_CROP = os.path.join(FIGDIR, "_crop_dataoverview_top.png")
CUPRATE_CROP = os.path.join(FIGDIR, "_crop_cuprate_inset.png")


def _build_dataoverview_crop():
    """Crop panel (a) (the Tc-distribution histogram) out of the real,
    already-built main-text Figure 1 (fig_dataset_overview.png, a 2-row
    stacked figure) for embedding as a real-data inset in the graphical
    abstract, instead of redrawing a simplified version from scratch."""
    im = Image.open(os.path.join(FIGDIR, "fig_dataset_overview.png")).convert("RGB")
    w, h = im.size
    im.crop((0, 120, w, int(h * 0.535))).save(DATAOVERVIEW_CROP)


def _build_cuprate_crop():
    """Crop the title/legend off the real, already-built main-text cuprate-
    matched cone plot (fig_cuprate_matched.png) for a compact inset."""
    im = Image.open(os.path.join(FIGDIR, "fig_cuprate_matched.png")).convert("RGB")
    w, h = im.size
    im.crop((0, int(h * 0.26), w, h)).save(CUPRATE_CROP)


_build_dataoverview_crop()
_build_cuprate_crop()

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


def mini_bar_chart(cx, cy, values, errs, labels, colors, w=2.0, h=1.35, ylim=None, unit_label="$R^2$"):
    """A small, real embedded data visual (not an icon): a miniature bar
    chart with error whiskers, drawn to actual scale from the study's own
    numbers, for mixing real results directly into the graphical abstract."""
    ylim = ylim or (0.0, max(v + e for v, e in zip(values, errs)) * 1.25)
    base_y = cy - h / 2
    ax.plot([cx - w / 2 - 0.08, cx + w / 2 + 0.08], [base_y, base_y], color="#94a3b8", lw=1.0, zorder=5)
    bw = w / (len(values) * 1.8)
    xs = np.linspace(cx - w / 2 + bw, cx + w / 2 - bw, len(values))
    for x, v, e, c, lab in zip(xs, values, errs, colors, labels):
        bh = (v / ylim[1]) * h
        ax.add_patch(plt.Rectangle((x - bw / 2, base_y), bw, bh, facecolor=c, edgecolor="#333333",
                                    linewidth=0.6, zorder=6))
        eh = (e / ylim[1]) * h
        ax.plot([x, x], [base_y + bh - eh, base_y + bh + eh], color="#222222", lw=1.1, zorder=7)
        ax.text(x, base_y + bh + eh + 0.09, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8,
                fontweight="bold", zorder=7)
        ax.text(x, base_y - 0.14, lab, ha="center", va="top", fontsize=7.6, zorder=7)
    ax.text(cx, base_y + h + 0.32, unit_label, ha="center", va="bottom", fontsize=8.0,
            style="italic", color="#444444", zorder=7)


def named_box(cx, cy, w, h, name, color):
    """A literal labeled box for one database -- its name written directly
    inside the box, as requested, rather than an abstract icon standing in
    for it."""
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                                 boxstyle="round,pad=0,rounding_size=0.1",
                                 linewidth=2.0, edgecolor=color, facecolor="white", zorder=5))
    ax.text(cx, cy, name, ha="center", va="center", fontsize=11.2, fontweight="bold",
            color=color, zorder=6)


def inset_image(cx, cy, w, h, path):
    """Embed an actual already-computed figure (a real result, not a
    redrawn icon) directly into the graphical abstract."""
    img = plt.imread(path)
    ax.imshow(img, extent=(cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2), zorder=5, aspect="auto")
    ax.add_patch(plt.Rectangle((cx - w / 2, cy - h / 2), w, h, fill=False,
                                edgecolor="#cbd5e0", lw=1.0, zorder=6))


def node_network_icon(cx, cy, w=2.2, h=1.3, color=GOLD):
    """Nodes connected by edges -- a literal, compact sketch of 'the ML'
    (a small feedforward network), not a tree/check/cross icon standing
    in for it."""
    layer_x = [cx - w / 2, cx, cx + w / 2]
    layer_n = [3, 4, 2]
    layer_y = []
    for n in layer_n:
        ys = np.linspace(cy - h / 2, cy + h / 2, n)
        layer_y.append(ys)
    for li in range(len(layer_x) - 1):
        for y0 in layer_y[li]:
            for y1 in layer_y[li + 1]:
                ax.plot([layer_x[li], layer_x[li + 1]], [y0, y1], color=color, lw=0.7,
                        alpha=0.55, zorder=5)
    node_colors = [BLUE, color, RED]
    for x, ys, c in zip(layer_x, layer_y, node_colors):
        for y in ys:
            ax.add_patch(Circle((x, y), 0.085, facecolor=c, edgecolor="white", linewidth=0.6, zorder=6))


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
named_box(x1 + 1.5, Y0 + CH - 1.35, 2.3, 0.85, "Official\nSuperCon", RED)
named_box(x1 + CW - 1.5, Y0 + CH - 1.35, 2.3, 0.85, "SuperCon2", BLUE)
body_text(x1 + 1.5, Y0 + CH - 2.05, "expert-curated", fontsize=8.6, color="#555555")
body_text(x1 + CW - 1.5, Y0 + CH - 2.05, "automated text extraction", fontsize=8.6, color="#555555")
ax.plot([x1 + 0.4, x1 + CW - 0.4], [Y0 + CH - 2.35, Y0 + CH - 2.35], color="#cbd5e0", lw=1.2, zorder=4)
inset_image(x1 + CW / 2, Y0 + CH - 3.75, CW - 0.9, 2.1,
            str(Path(__file__).resolve().parent.parent / "figures" / "_crop_dataoverview_top.png"))
ax.plot([x1 + 0.4, x1 + CW - 0.4], [Y0 + CH - 5.4, Y0 + CH - 5.4], color="#cbd5e0", lw=1.2, zorder=4)
body_text(x1 + CW / 2, Y0 + CH - 5.95, "39,549 composition-$T_c$ records\nused in the benchmark", fontsize=10.6, weight="bold")
body_text(x1 + CW / 2, Y0 + 0.55, "Chemical canonicalization finds real overlap far larger than exact\ntext matching suggested; only genuinely new compositions are\nused as the test set", fontsize=9.0)

# ---- Card 2: METHOD ----
x2 = x1 + CW + GAP
shadow_card((x2, Y0), CW, CH)
header((x2, Y0 + CH - 0.62), CW, GOLD, "A 23-model benchmark")
node_network_icon(x2 + CW / 2, Y0 + CH - 1.55, w=3.0, h=1.3)
body_text(x2 + CW / 2, Y0 + CH - 2.55, "Linear, kernel, tree-ensemble, boosting,\nand neural-network model families", fontsize=9.0)
ax.plot([x2 + 0.4, x2 + CW - 0.4], [Y0 + CH - 2.9, Y0 + CH - 2.9], color="#cbd5e0", lw=1.2, zorder=4)
body_text(x2 + CW / 2, Y0 + CH - 3.4, "Best $R^2=0.87$, lowest MAE $=4.6$ K\n(Extra Trees, in-distribution)", fontsize=10.2, weight="bold")
body_text(x2 + CW / 2, Y0 + CH - 4.3, "Trained in both directions,\nscored zero-shot on genuinely novel compositions", fontsize=9.4)
ax.plot([x2 + 0.4, x2 + CW - 0.4], [Y0 + CH - 4.65, Y0 + CH - 4.65], color="#cbd5e0", lw=1.2, zorder=4)
body_text(x2 + CW / 2, Y0 + CH - 5.15, "Attribution, uncertainty,\nrepresentation, and robustness\nchecks run alongside the benchmark", fontsize=9.6)
inset_image(x2 + CW / 2, Y0 + 1.25, CW - 1.1, 1.6,
            str(Path(__file__).resolve().parent.parent / "figures" / "williams_plot_supercon2_to_official.png"))

# ---- Card 3: DISCOVERY ----
x3 = x2 + CW + GAP
shadow_card((x3, Y0), CW, CH)
header((x3, Y0 + CH - 0.62), CW, RED, "A chemistry-specific result")
mini_bar_chart(x3 + CW / 2, Y0 + CH - 1.65, values=[0.344, 0.024], errs=[0.055, 0.168],
               labels=["Cuprate\n(robust)", "Hydride\n(not robust)"],
               colors=[GOLD, GREEN], w=2.4, h=0.95, ylim=(0.0, 0.46))
body_text(x3 + CW / 2, Y0 + CH - 2.95, "Cuprate is the only family-direction\nresult surviving multiplicity correction", fontsize=9.0)
ax.plot([x3 + 0.4, x3 + CW - 0.4], [Y0 + CH - 3.35, Y0 + CH - 3.35], color="#cbd5e0", lw=1.2, zorder=4)
body_text(x3 + CW / 2, Y0 + CH - 3.85, "Every other family tested\nshows no reliable transfer", fontsize=10.6, weight="bold")
body_text(x3 + CW / 2, Y0 + CH - 4.75, "A bias-dominated error pattern and a\nWilliams applicability-domain check both\nshow a systematic, not noisy, failure", fontsize=9.6)
inset_image(x3 + CW / 2, Y0 + 1.25, CW - 0.9, 1.6, CUPRATE_CROP)

arrow(x1 + CW + 0.08, Y0 + CH / 2, x2 - 0.08, Y0 + CH / 2)
arrow(x2 + CW + 0.08, Y0 + CH / 2, x3 - 0.08, Y0 + CH / 2)

ribbon_text = "Superconductor Tc transfer across databases survives rigorous testing only for cuprates"
ax.add_patch(FancyBboxPatch((0.3, 0.15), 18.4, 0.6, boxstyle="round,pad=0,rounding_size=0.18",
                             linewidth=0, facecolor=NAVY, zorder=3))
ax.text(9.5, 0.45, ribbon_text, ha="center", va="center", fontsize=13.2, fontweight="bold",
        color="white", zorder=4)

ax.add_patch(plt.Rectangle((0.08, 0.08), 18.84, 9.44, fill=False, edgecolor="black", lw=1.6, zorder=1000))

fig.savefig(str(Path(__file__).resolve().parent.parent / "figures" / "graphical_abstract_Version1.png"),
            dpi=280, bbox_inches="tight", facecolor=BG)
print("saved graphical_abstract_Version1.png")

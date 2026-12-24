"""
09_build_main_figures.py -- main-text figures for this benchmark.
Pure plotting from already-computed result files in models/ and data/processed/.
Does not re-run any modeling and does not modify any existing script/figure.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_common import (  # noqa: E402
    FIGDIR, MODELS, read_csv, read_json, savefig, model_label, direction_label,
    family_label, context_label, DIRECTION_COLORS, FAMILY_COLORS, odd_panel_gridspec,
    panel_grid,
)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np



def gini(x):
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    cum = np.cumsum(x)
    return (2 * np.sum((np.arange(1, n + 1)) * x) - (n + 1) * cum[-1]) / (n * cum[-1])


def fig_dataset_overview():
    off = __import__("pandas").read_csv(os.path.join(os.path.dirname(MODELS), "data", "processed", "supercon_official_FINAL.csv"))
    sc2 = __import__("pandas").read_csv(os.path.join(os.path.dirname(MODELS), "data", "processed", "supercon2_FINAL.csv"))

    fig = plt.figure(figsize=(8, 9))
    ax1, ax2 = panel_grid(fig, 2)

    bins = np.linspace(0, 200, 41)
    ax1.hist(off["tc_K"].clip(upper=200), bins=bins, alpha=0.6, color=DIRECTION_COLORS["official_to_supercon2"],
              label=f"Official SuperCon (n={len(off):,})")
    ax1.hist(sc2["tc_K"].clip(upper=200), bins=bins, alpha=0.6, color=DIRECTION_COLORS["supercon2_to_official"],
              label=f"SuperCon2 (n={len(sc2):,})")
    ax1.set_xlabel("Critical temperature, Tc (K)")
    ax1.set_ylabel("Number of rows")
    ax1.set_title("(a) Tc distribution by database")
    ax1.legend(frameon=False)

    def lorenz(counts):
        c = np.sort(np.asarray(counts, dtype=float))
        cum = np.cumsum(c) / c.sum()
        x = np.arange(1, len(c) + 1) / len(c)
        return np.insert(x, 0, 0), np.insert(cum, 0, 0)

    off_counts = off["reference_number"].value_counts().values
    sc2_counts = sc2["reference_doi"].value_counts().values
    g_off = gini(off_counts)
    g_sc2 = gini(sc2_counts)
    x1, y1 = lorenz(off_counts)
    x2, y2 = lorenz(sc2_counts)
    ax2.plot(x1, y1, color=DIRECTION_COLORS["official_to_supercon2"], lw=2,
              label=f"Official SuperCon (Gini={g_off:.2f})")
    ax2.plot(x2, y2, color=DIRECTION_COLORS["supercon2_to_official"], lw=2,
              label=f"SuperCon2 (Gini={g_sc2:.2f})")
    ax2.plot([0, 1], [0, 1], color="gray", ls="--", lw=1, label="Perfect equality")
    ax2.set_xlabel("Cumulative share of source papers")
    ax2.set_ylabel("Cumulative share of rows")
    ax2.set_title("(b) Source concentration (Lorenz curve)")
    ax2.legend(frameon=False, loc="upper left")

    fig.suptitle("Dataset overview", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    savefig(fig, "fig_dataset_overview.png")


def fig_composition_overlap():
    # Real, directly-stated values from the Data and Methods section, not
    # derived by subtracting an unrelated stale percentage -- an earlier
    # version of this figure computed the novel-row percentages as
    # "100 - 24.2" and "100 - 76.4", where 24.2 was a leftover number from
    # an earlier draft rather than a quantity actually used anywhere else,
    # a real bug caught during the V1 review response (2026-12-23).
    fig, ax = plt.subplots(figsize=(8, 5.5))
    labels = ["Formula-level\noverlap", "Row-level\noverlap\n(SuperCon2)",
              "Official rows\ngenuinely novel", "SuperCon2 rows\ngenuinely novel"]
    values = [34.4, 76.4, 75.8, 23.6]
    colors = ["#999999", "#999999", DIRECTION_COLORS["official_to_supercon2"],
              DIRECTION_COLORS["supercon2_to_official"]]
    bars = ax.bar(labels, values, color=colors, edgecolor="black", linewidth=0.8)
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", fontsize=11)
    ax.set_ylabel("Percent")
    ax.set_ylim(0, 110)
    ax.set_title("Composition overlap between the two databases\n(formula- and row-level, before Section 2.3's outlier/retraction screening)")
    fig.tight_layout()
    savefig(fig, "fig_composition_overlap.png")


def fig_indist_benchmark():
    off = read_csv("indist_benchmark_official.csv").sort_values("R2")
    sc2 = read_csv("indist_benchmark_supercon2.csv").sort_values("R2")

    fig = plt.figure(figsize=(9, 11))
    ax1, ax2 = panel_grid(fig, 2)
    for ax, df, title in [(ax1, off, "(a) Official SuperCon, in-distribution"),
                            (ax2, sc2, "(b) SuperCon2, in-distribution")]:
        labels = [model_label(m) for m in df["model"]]
        ax.barh(labels, df["R2"], color="#4393c3", edgecolor="black", linewidth=0.5)
        ax.set_xlabel("R-squared")
        ax.set_title(title)
        ax.axvline(0, color="black", lw=0.8)

    fig.suptitle("In-distribution benchmark across 23 models", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    savefig(fig, "fig_indist_benchmark.png")


def fig_crossdb_headline():
    # Chemistry-audited headline numbers, literature-verified subfamily-
    # resolved audit -- read from the audit rerun, not the pre-audit
    # crossdb_headline_bootstrap.json.
    audited = read_json("v2_review_response_results.json")["cleaned_headline_v2"]
    data = [
        {"direction": "official_to_supercon2",
         "best_model": audited["official_to_supercon2"]["best_model"],
         "R2_point": audited["official_to_supercon2"]["v2_audited_R2"],
         "R2_ci_lower": audited["official_to_supercon2"]["v2_audited_CI"][0],
         "R2_ci_upper": audited["official_to_supercon2"]["v2_audited_CI"][1]},
        {"direction": "supercon2_to_official",
         "best_model": audited["supercon2_to_official"]["best_model"],
         "R2_point": audited["supercon2_to_official"]["v2_audited_R2"],
         "R2_ci_lower": audited["supercon2_to_official"]["v2_audited_CI"][0],
         "R2_ci_upper": audited["supercon2_to_official"]["v2_audited_CI"][1]},
    ]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    dirs = [d["direction"] for d in data]
    r2 = [d["R2_point"] for d in data]
    lo = [d["R2_point"] - d["R2_ci_lower"] for d in data]
    hi = [d["R2_ci_upper"] - d["R2_point"] for d in data]
    colors = [DIRECTION_COLORS[d] for d in dirs]
    x = np.arange(len(dirs))
    ax.bar(x, r2, yerr=[lo, hi], capsize=8, color=colors, edgecolor="black", linewidth=0.8,
           error_kw=dict(lw=1.6, capthick=1.6))
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([direction_label(d).replace(" to ", "\nto ") for d in dirs])
    ax.set_ylabel("R-squared (novel test rows, best model)")
    ymax = max(d["R2_ci_upper"] for d in data)
    ax.set_ylim(top=ymax + 0.18)
    for i, d in enumerate(data):
        excludes_zero = d["R2_ci_lower"] > 0
        tag = "CI excludes zero" if excludes_zero else "CI crosses zero"
        ax.text(x[i], d["R2_ci_upper"] + 0.025, f"{model_label(d['best_model'])}\n({tag})",
                ha="center", va="bottom", fontsize=9.5)
    ax.set_title("Headline cross-database transfer result")
    fig.tight_layout()
    savefig(fig, "fig_crossdb_headline.png")


def fig_family_breakdown():
    # Chemistry-audited, literature-verified subfamily-resolved family
    # breakdown, not the pre-audit subgroup_family_bootstrap_ci.csv.
    df = read_csv("v2_family_holm_significance.csv").rename(
        columns={"R2": "R2_point", "CI_lo": "R2_ci_lower", "CI_hi": "R2_ci_upper"})
    order = (df[df["direction"] == "official_to_supercon2"]
             .set_index("family")["R2_point"].sort_values(ascending=False).index.tolist())
    fams = [f for f in order if f in df["family"].unique()]

    # A handful of the smallest subgroups (MgB2-type, elemental BCS in the
    # supercon2-to-official direction) have degenerate, thousands-wide
    # bootstrap CIs (too few unique sources to constrain the resample).
    # Displaying their true whisker length would collapse every other bar
    # to an invisible sliver, so the display range is capped and each
    # clipped whisker is labeled with its real, uninformative extent
    # rather than silently hidden.
    DISPLAY_FLOOR, DISPLAY_CEIL = -1.6, 1.0

    fig, ax = plt.subplots(figsize=(12, 6.5))
    width = 0.36
    x = np.arange(len(fams))
    for i, direction in enumerate(["official_to_supercon2", "supercon2_to_official"]):
        sub = df[df["direction"] == direction].set_index("family")
        r2_true = [sub.loc[f, "R2_point"] if f in sub.index else np.nan for f in fams]
        lo_true = [sub.loc[f, "R2_ci_lower"] if f in sub.index else np.nan for f in fams]
        hi_true = [sub.loc[f, "R2_ci_upper"] if f in sub.index else np.nan for f in fams]
        r2_disp = [0.0 if np.isnan(v) else min(DISPLAY_CEIL, max(DISPLAY_FLOOR, v)) for v in r2_true]
        lo_disp = [0.0 if np.isnan(v) else min(DISPLAY_CEIL, max(DISPLAY_FLOOR, v)) for v in lo_true]
        hi_disp = [0.0 if np.isnan(v) else min(DISPLAY_CEIL, max(DISPLAY_FLOOR, v)) for v in hi_true]
        lo = [max(0.0, rr - ll) for rr, ll in zip(r2_disp, lo_disp)]
        hi = [max(0.0, hh - rr) for rr, hh in zip(r2_disp, hi_disp)]
        # Real bug fixed 2026-12-23 (V1 review response): the previous
        # version hatched every bar that was not robustly POSITIVE, which
        # silently also hatched bars that are robustly NEGATIVE (a
        # confidence interval entirely below zero is just as statistically
        # conclusive as one entirely above it) -- a genuinely different,
        # and more informative, category than "crosses zero, uninformative".
        # Three-way categorization now: solid = CI excludes zero (either
        # sign), hatched = CI crosses zero (the only truly inconclusive case).
        crosses_zero = [f in sub.index and sub.loc[f, "R2_ci_lower"] <= 0 <= sub.loc[f, "R2_ci_upper"]
                         for f in fams]
        offset = (i - 0.5) * width
        bars = ax.bar(x + offset, r2_disp, width=width, color=DIRECTION_COLORS[direction],
                       edgecolor="black", linewidth=0.8, yerr=[lo, hi], capsize=4,
                       label=direction_label(direction),
                       hatch=None)
        for j, (b, cz) in enumerate(zip(bars, crosses_zero)):
            if cz:
                b.set_hatch("//")
                b.set_alpha(0.55)
            clipped = (not np.isnan(r2_true[j]) and
                       (r2_true[j] < DISPLAY_FLOOR or lo_true[j] < DISPLAY_FLOOR or hi_true[j] > DISPLAY_CEIL))
            if clipped:
                ax.text(x[j] + offset, DISPLAY_FLOOR + 0.08,
                        f"CI too wide\nto display\n(point {r2_true[j]:.1f})",
                        ha="center", va="bottom", fontsize=7.0, style="italic", rotation=90)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylim(DISPLAY_FLOOR - 0.15, DISPLAY_CEIL + 0.15)
    ax.set_xticks(x)
    ax.set_xticklabels([family_label(f) for f in fams], rotation=20, ha="right")
    ax.set_ylabel("R-squared (novel test rows)")
    ax.set_title("Cross-database transfer by superconductor family\n(solid = 95% CI excludes zero, hatched = CI crosses zero)")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    savefig(fig, "fig_family_breakdown.png")


def _cone(ax, x0, y0, z0, height, radius=0.32, n_theta=48, color="#4393c3", alpha=0.92, zorder=5):
    """Draw one 3D cone ('corn'-shape spike): circular base at z0, apex at
    z0+height. A positive height points the spike up with its tip at the
    value; a negative height flips it to point down, tip at the value."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    theta = np.linspace(0, 2 * np.pi, n_theta)
    xs = x0 + radius * np.cos(theta)
    ys = y0 + radius * np.sin(theta)
    apex = (x0, y0, z0 + height)
    side_faces = [[(xs[i], ys[i], z0), (xs[i + 1], ys[i + 1], z0), apex]
                  for i in range(n_theta - 1)]
    base_face = [(xs[i], ys[i], z0) for i in range(n_theta)]
    poly = Poly3DCollection(side_faces + [base_face], facecolor=color,
                             edgecolor="#333333", linewidths=0.15, alpha=alpha,
                             zorder=zorder)
    ax.add_collection3d(poly)


def fig_cuprate_matched():
    """3D 'corn'-spike rendering: one cone per training-scope/direction cell,
    spiking up for a positive R2 and down for a negative one, tip reaching
    the value exactly. No gridlines/panes, no axis category-name text --
    each cone's identity is given once, in a legend box, instead."""
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    import matplotlib.patches as mpatches
    df = read_csv("family_matched_crossdb_cuprate.csv")

    fig = plt.figure(figsize=(9.5, 7.5))
    ax = fig.add_subplot(111, projection="3d")
    # Disable matplotlib's automatic depth-sorting across mixed 3D artist
    # types (a flat plot_surface plane vs. the cones' Poly3DCollections):
    # its painter's-algorithm heuristic does not reliably get a thin, large
    # floor plane behind the cone spikes, regardless of the zorder passed to
    # each artist. With computed_zorder disabled, draw/zorder order is
    # honored directly, so the floor (drawn first, zorder=0) always renders
    # behind the cones (zorder=5), which is correct here since the floor is
    # genuinely the back-most object in the scene.
    ax.computed_zorder = False

    xx, yy = np.meshgrid([-0.6, 1.6], [-0.6, 1.6])
    ax.plot_surface(xx, yy, np.zeros_like(xx), color="#dddddd", alpha=0.3, zorder=0)

    x_pos = {"cuprate_only": 0, "aggregate": 1}
    y_pos = {"official_to_supercon2": 0, "supercon2_to_official": 1}
    CELL_COLORS = {
        ("official_to_supercon2", "cuprate_only"): "#2166ac",
        ("official_to_supercon2", "aggregate"): "#92c5de",
        ("supercon2_to_official", "cuprate_only"): "#b2182b",
        ("supercon2_to_official", "aggregate"): "#f4a582",
    }
    CELL_LABELS = {
        ("official_to_supercon2", "cuprate_only"): "Official $\\to$ SuperCon2, cuprate-only training",
        ("official_to_supercon2", "aggregate"): "Official $\\to$ SuperCon2, aggregate (all-chemistry) training",
        ("supercon2_to_official", "cuprate_only"): "SuperCon2 $\\to$ Official, cuprate-only training",
        ("supercon2_to_official", "aggregate"): "SuperCon2 $\\to$ Official, aggregate (all-chemistry) training",
    }

    for _, row in df.iterrows():
        d = row["direction"]
        for scope, val in [("cuprate_only", row["R2_matched"]),
                            ("aggregate", row["R2_full_training_set_same_family_subset"])]:
            color = CELL_COLORS[(d, scope)]
            _cone(ax, x_pos[scope], y_pos[d], 0.0, val, color=color)
            ax.text(x_pos[scope], y_pos[d], val + (0.025 if val >= 0 else -0.045),
                    f"{val:.3f}", ha="center", va="bottom" if val >= 0 else "top", fontsize=10)

    all_vals = np.concatenate([df["R2_matched"].values,
                                df["R2_full_training_set_same_family_subset"].values])
    zmin, zmax = min(0.0, all_vals.min()) - 0.08, max(0.0, all_vals.max()) + 0.08

    # zero-reference plane drawn earlier (before the cones, with
    # computed_zorder disabled, see above) with explicit finite bounds -- an
    # unbounded Poly3DCollection autoscale has been seen to blow the z-axis
    # out to ~1e304 on this matplotlib version if limits are left implicit.
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(-0.6, 1.6)
    ax.set_zlim(zmin, zmax)
    # No categorical axis labels or tick marks on x/y -- each cone's
    # identity is given by the legend instead; no gridlines on any pane.
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.fill = False
        axis.pane.set_edgecolor("none")
    ax.set_zlabel("$R^2$, cuprate subset", labelpad=10)
    ax.set_title("Cuprate transfer: family-matched vs. aggregate training", pad=0)
    ax.view_init(elev=18, azim=-50)

    handles = [mpatches.Patch(color=CELL_COLORS[k], label=CELL_LABELS[k]) for k in CELL_LABELS]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 0.95), fontsize=8.8, frameon=False)
    fig.tight_layout()
    savefig(fig, "fig_cuprate_matched.png")


def fig_bias_variance():
    data = read_json("bias_variance_decomposition.json")
    dirs = list(data.keys())
    fig, ax = plt.subplots(figsize=(8, 5.5))
    x = np.arange(len(dirs))
    width = 0.55
    bias = [data[d]["bias_squared"] for d in dirs]
    var = [data[d]["variance"] for d in dirs]
    ax.bar(x, bias, width=width, color="#b2182b", edgecolor="black", linewidth=0.8, label="Bias squared")
    ax.bar(x, var, width=width, bottom=bias, color="#4393c3", edgecolor="black", linewidth=0.8, label="Variance")
    ax.set_xticks(x)
    ax.set_xticklabels([direction_label(d).replace(" to ", "\nto ") for d in dirs])
    ax.set_ylabel("Mean squared error contribution (K-squared)")
    ax.set_title("Bias-variance decomposition of cross-database error")
    ax.legend(frameon=False)
    fig.tight_layout()
    savefig(fig, "fig_bias_variance.png")


if __name__ == "__main__":
    os.makedirs(FIGDIR, exist_ok=True)
    import plot_common  # noqa
    fig_dataset_overview()
    fig_composition_overlap()
    fig_indist_benchmark()
    fig_crossdb_headline()
    fig_family_breakdown()
    fig_cuprate_matched()
    fig_bias_variance()
    print("Main figures done.")

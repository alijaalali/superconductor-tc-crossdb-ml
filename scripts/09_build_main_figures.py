"""
09_build_main_figures.py -- main-text figures.
Pure plotting from already-computed result files in models/ and data/processed/.
Does not re-run any modeling and does not modify any existing script/figure.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_common import (  # noqa: E402
    FIGDIR, MODELS, read_csv, read_json, savefig, model_label, direction_label,
    family_label, context_label, DIRECTION_COLORS, FAMILY_COLORS, odd_panel_gridspec,
)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np


def fig_study_design():
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)

    def box(x, y, w, h, text, fc="#eef3fb", ec="#2166ac", fontsize=10.5):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.12",
                            fc=fc, ec=ec, lw=1.6)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fontsize, wrap=True)

    def arrow(x1, y1, x2, y2):
        a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=16,
                             color="#444444", lw=1.4)
        ax.add_patch(a)

    box(0.3, 8.0, 4.3, 1.4, "Official SuperCon database\n(curated by experts)", fc="#fde6e6", ec="#b2182b")
    box(5.4, 8.0, 4.3, 1.4, "SuperCon2 database\n(automated text extraction)", fc="#e6f0fb", ec="#2166ac")

    arrow(2.45, 8.0, 5.0, 6.6)
    arrow(7.55, 8.0, 5.0, 6.6)

    box(2.5, 5.9, 5.0, 1.3, "Canonicalization, composition-overlap\nscreening, and shared Magpie featurization")

    arrow(5.0, 5.9, 5.0, 4.9)
    box(1.2, 3.6, 7.6, 1.3, "23-model benchmark: in-distribution baselines\nin each database + bidirectional cross-database transfer test")

    arrow(5.0, 3.6, 5.0, 2.6)
    box(0.8, 1.3, 8.4, 1.3,
        "Family-level breakdown and mechanism diagnostics\n(bias-variance decomposition, extraction-context check, noise-robustness sweep)")

    arrow(5.0, 1.3, 5.0, 0.65)
    box(0.6, -0.65 + 0.9, 8.8, 1.1,
        "Transfer is family- and direction-specific,\nnot a general success or a general failure",
        fc="#fff6d6", ec="#b58900", fontsize=11.5)

    ax.set_title("Study design", fontsize=14, pad=10)
    savefig(fig, "fig_study_design.png")


def gini(x):
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    cum = np.cumsum(x)
    return (2 * np.sum((np.arange(1, n + 1)) * x) - (n + 1) * cum[-1]) / (n * cum[-1])


def fig_dataset_overview():
    off = __import__("pandas").read_csv(os.path.join(os.path.dirname(MODELS), "data", "processed", "supercon_official_FINAL.csv"))
    sc2 = __import__("pandas").read_csv(os.path.join(os.path.dirname(MODELS), "data", "processed", "supercon2_FINAL.csv"))

    fig = plt.figure(figsize=(12, 5))
    ax1, ax2 = fig.subplots(1, 2)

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
    fig, ax = plt.subplots(figsize=(8, 5.5))
    labels = ["Formula-level\noverlap", "Row-level\noverlap\n(SuperCon2)",
              "Official rows\ngenuinely novel", "SuperCon2 rows\ngenuinely novel"]
    values = [34.4, 76.4, 100 - 24.2, 100 - 76.4]
    colors = ["#999999", "#999999", DIRECTION_COLORS["official_to_supercon2"],
              DIRECTION_COLORS["supercon2_to_official"]]
    bars = ax.bar(labels, values, color=colors, edgecolor="black", linewidth=0.8)
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", fontsize=11)
    ax.set_ylabel("Percent")
    ax.set_ylim(0, 110)
    ax.set_title("Composition overlap between the two databases")
    fig.tight_layout()
    savefig(fig, "fig_composition_overlap.png")


def fig_indist_benchmark():
    off = read_csv("indist_benchmark_official.csv").sort_values("R2")
    sc2 = read_csv("indist_benchmark_supercon2.csv").sort_values("R2")

    fig = plt.figure(figsize=(12, 8))
    ax1, ax2 = fig.subplots(1, 2)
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
    data = read_json("crossdb_headline_bootstrap.json")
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
    df = read_csv("subgroup_family_bootstrap_ci.csv")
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
        robust = [f in sub.index and sub.loc[f, "R2_ci_lower"] > 0 for f in fams]
        offset = (i - 0.5) * width
        bars = ax.bar(x + offset, r2_disp, width=width, color=DIRECTION_COLORS[direction],
                       edgecolor="black", linewidth=0.8, yerr=[lo, hi], capsize=4,
                       label=direction_label(direction),
                       hatch=None)
        for j, (b, rb) in enumerate(zip(bars, robust)):
            if not rb:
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
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    savefig(fig, "fig_family_breakdown.png")


def fig_cuprate_matched():
    df = read_csv("family_matched_crossdb_cuprate.csv")
    fig, ax = plt.subplots(figsize=(8, 5.5))
    labels = []
    values = []
    colors = []
    for _, row in df.iterrows():
        d = row["direction"]
        dl = direction_label(d).replace(" to ", " to\n")
        labels.append(f"{dl}\ncuprate-only\ntrained")
        values.append(row["R2_matched"])
        colors.append(DIRECTION_COLORS[d])
        labels.append(f"{dl}\naggregate\ntrained")
        values.append(row["R2_full_training_set_same_family_subset"])
        colors.append("#bbbbbb")
    x = np.arange(len(labels))
    ax.bar(x, values, color=colors, edgecolor="black", linewidth=0.8)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylabel("R-squared, cuprate subset")
    ax.set_title("Cuprate transfer: family-matched training vs. aggregate training")
    fig.tight_layout()
    savefig(fig, "fig_cuprate_matched.png")


def fig_extraction_context():
    df = read_csv("extraction_context_stratification.csv")
    df = df[df["extraction_context"] != "unknown"]
    order = ["paragraph", "figure", "abstract", "title"]
    df["extraction_context"] = __import__("pandas").Categorical(df["extraction_context"], categories=order, ordered=True)
    df = df.sort_values("extraction_context")
    fig, ax = plt.subplots(figsize=(8, 5.5))
    bars = ax.bar([context_label(c) for c in df["extraction_context"]],
                   df["R2"], color="#4393c3", edgecolor="black", linewidth=0.8)
    for b, n in zip(bars, df["n"]):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, f"n={n}", ha="center", fontsize=10)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("R-squared")
    ax.set_title("Transfer accuracy by text-extraction context\n(Official SuperCon to SuperCon2)")
    fig.tight_layout()
    savefig(fig, "fig_extraction_context.png")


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
    fig_study_design()
    fig_dataset_overview()
    fig_composition_overlap()
    fig_indist_benchmark()
    fig_crossdb_headline()
    fig_family_breakdown()
    fig_cuprate_matched()
    fig_extraction_context()
    fig_bias_variance()
    print("Main figures done.")

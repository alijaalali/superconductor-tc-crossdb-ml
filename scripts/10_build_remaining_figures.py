"""
10_build_remaining_figures.py -- additional standard figure types
(parity scatter, ablation, hyperparameter sweep, noise-robustness,
cross-model agreement, Sobol sensitivity) not covered by script 09.
Pure plotting from already-computed result files; no re-fitting.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_common import (
    FIGDIR, read_csv, read_json, savefig, model_label, direction_label,
    clean_feature_name, DIRECTION_COLORS, DIRECTION_LABELS_ARROW, panel_grid,
)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DIRS = ["official_to_supercon2", "supercon2_to_official"]
BEST = {"official_to_supercon2": "LightGBM", "supercon2_to_official": "SVR_RBF"}


OVERLAP_GREEN = "#1b9e46"


def fig_parity():
    fig = plt.figure(figsize=(7.5, 11))
    axes = panel_grid(fig, 2)
    for ax, d in zip(axes, DIRS):
        df = read_csv(f"preds_{d}.csv")
        model = BEST[d]
        y_true = df["y_true"].values
        y_pred = df[model].values
        novel = ~df["in_other_db"].astype(bool)
        ax.scatter(y_true[~novel], y_pred[~novel], s=10, alpha=0.30, color=OVERLAP_GREEN,
                   label="Overlapping composition")
        ax.scatter(y_true[novel], y_pred[novel], s=10, alpha=0.45,
                   color=DIRECTION_COLORS[d], label="Genuinely novel composition")
        lim = [min(y_true.min(), y_pred.min()) - 5, max(y_true.max(), y_pred.max()) + 5]
        ax.plot(lim, lim, color="black", lw=1.2, ls="--")
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_xlabel("Measured critical temperature (K)")
        ax.set_ylabel("Predicted critical temperature (K)")
        ax.set_title(f"{DIRECTION_LABELS_ARROW[d]}\n{model_label(model)}")
        ax.legend(fontsize=9, loc="upper left", frameon=False)
    fig.tight_layout()
    savefig(fig, "fig_parity_scatter.png")


ALL_MODELS = ["LinearRegression", "Ridge", "Lasso", "ElasticNet", "BayesianRidge",
              "PLSRegression", "SVR_RBF", "KNeighbors", "DecisionTree", "RandomForest",
              "ExtraTrees", "GradientBoosting_sklearn", "AdaBoost", "Bagging", "XGBoost",
              "LightGBM", "CatBoost", "GaussianProcess", "ANN_plain", "ResidualMLP",
              "ChebyKAN_lite", "DeepEnsemble_5xMLP", "MCDropout_BNN"]


def fig_parity_all_models():
    """Predicted-vs-measured parity for every one of the 23 model families,
    genuinely novel compositions only, one grid per direction -- the
    best-model-only panel in the main text (fig_parity_scatter.png) shows
    only the single winning model per direction; this gives the complete
    picture for every model actually benchmarked."""
    # 23 panels at 2-per-row would still make one single image far taller
    # than any one printed page (a single \includegraphics cannot paginate
    # itself), so each direction is split into three page-sized groups of
    # at most 8 models each (2 columns throughout, exactly the layout
    # asked for), rather than one unreadable giant image.
    GROUP_SIZE = 8
    groups = [ALL_MODELS[i:i + GROUP_SIZE] for i in range(0, len(ALL_MODELS), GROUP_SIZE)]
    for d in DIRS:
        df = read_csv(f"preds_{d}.csv")
        novel = ~df["in_other_db"].astype(bool)
        y_true = df.loc[novel, "y_true"].values
        lim = [max(-5, y_true.min() - 5), y_true.max() + 5]
        for g_idx, group in enumerate(groups):
            n = len(group)
            rows = n // 2 + (1 if n % 2 else 0) if n % 2 else n // 2
            fig = plt.figure(figsize=(9.5, 2.8 * rows))
            axes = panel_grid(fig, n)
            for ax, m in zip(axes, group):
                y_pred = df.loc[novel, m].values
                r2 = 1 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - y_true.mean()) ** 2)
                ax.scatter(y_true, y_pred, s=7, alpha=0.35, color=DIRECTION_COLORS[d])
                ax.plot(lim, lim, color="black", lw=1.0, ls="--")
                ax.set_xlim(lim)
                ax.set_ylim(lim)
                ax.set_title(f"{model_label(m)} ($R^2$={r2:.2f})", fontsize=11)
                ax.tick_params(labelsize=9.5)
                ax.set_ylabel("Predicted $T_c$ (K)", fontsize=10)
                ax.set_xlabel("Measured $T_c$ (K)", fontsize=10)
            fig.suptitle(f"Parity, models {g_idx * GROUP_SIZE + 1}-{g_idx * GROUP_SIZE + n} of 23, "
                         f"genuinely novel compositions only\n{DIRECTION_LABELS_ARROW[d]}", fontsize=13)
            fig.tight_layout(rect=[0, 0, 1, 0.95])
            savefig(fig, f"fig_parity_allmodels_{d}_part{g_idx + 1}.png")


def fig_ablation():
    fig = plt.figure(figsize=(8.5, 10))
    axes = panel_grid(fig, 2)
    for ax, d in zip(axes, DIRS):
        df = read_csv("ablation_feature_groups.csv")
        sub = df[df["direction"] == d].copy()
        sub["label"] = sub["ablation"].apply(
            lambda s: "Full model (132 features)" if s == "full_model"
            else "Without " + s.replace("no_", "").replace("_statistic", "").replace("_", " ")
        )
        sub = sub.sort_values("R2")
        colors = ["#2c7fb8" if a == "full_model" else "#bdbdbd" for a in sub["ablation"]]
        ax.barh(sub["label"], sub["R2"], color=colors, edgecolor="black", linewidth=0.5)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel("R-squared, genuinely novel subset")
        ax.set_title(DIRECTION_LABELS_ARROW[d])
    fig.tight_layout()
    savefig(fig, "fig_feature_ablation.png")


def fig_hyperparam_sweep():
    fig = plt.figure(figsize=(7.5, 9.5))
    axes = panel_grid(fig, 2)
    df = read_csv("hyperparameter_sweep_lightgbm.csv")
    for ax, d in zip(axes, DIRS):
        sub = df[df["direction"] == d]
        piv = sub.pivot(index="depth", columns="n_estimators", values="R2")
        im = ax.imshow(piv.values, cmap="RdBu_r", vmin=-max(abs(piv.values.min()), abs(piv.values.max())),
                        vmax=max(abs(piv.values.min()), abs(piv.values.max())))
        ax.set_xticks(range(len(piv.columns)))
        ax.set_xticklabels(piv.columns)
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels(piv.index)
        ax.set_xlabel("Number of trees")
        ax.set_ylabel("Maximum depth")
        ax.set_title(f"LightGBM, {DIRECTION_LABELS_ARROW[d]}")
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                ax.text(j, i, f"{piv.values[i, j]:.2f}", ha="center", va="center", fontsize=9)
        fig.colorbar(im, ax=ax, label="R-squared", fraction=0.046, pad=0.04)
    fig.tight_layout()
    savefig(fig, "fig_hyperparameter_sweep.png")


def fig_noise_robustness():
    fig, ax = plt.subplots(figsize=(7, 5))
    df = read_csv("robustness_noise_stress_test.csv")
    for d in DIRS:
        sub = df[df["direction"] == d].sort_values("noise_level_relative_std")
        ax.plot(sub["noise_level_relative_std"] * 100, sub["R2"], marker="o",
                color=DIRECTION_COLORS[d], label=DIRECTION_LABELS_ARROW[d])
    ax.axhline(0, color="black", lw=0.8, ls=":")
    ax.set_xlabel("Injected feature noise (percent of feature scale)")
    ax.set_ylabel("R-squared, genuinely novel subset")
    ax.legend(frameon=False, fontsize=10)
    fig.tight_layout()
    savefig(fig, "fig_noise_robustness.png")


def fig_cross_model_agreement():
    fig = plt.figure(figsize=(7, 10.5))
    axes = panel_grid(fig, 2)
    df = read_csv("cross_model_feature_agreement.csv")
    methods = ["shap", "perm", "sobol", "gradient"]
    method_labels = {"shap": "SHAP", "perm": "Permutation", "sobol": "Sobol", "gradient": "Gradient"}
    for ax, d in zip(axes, DIRS):
        sub = df[df["direction"] == d]
        mat = np.full((4, 4), np.nan)
        np.fill_diagonal(mat, 1.0)
        for _, row in sub.iterrows():
            a, b = row["method_pair"].split("_vs_")
            i, j = methods.index(a), methods.index(b)
            mat[i, j] = row["spearman_rho"]
            mat[j, i] = row["spearman_rho"]
        im = ax.imshow(mat, cmap="viridis", vmin=0, vmax=1)
        ax.set_xticks(range(4))
        ax.set_xticklabels([method_labels[m] for m in methods])
        ax.set_yticks(range(4))
        ax.set_yticklabels([method_labels[m] for m in methods])
        ax.set_title(DIRECTION_LABELS_ARROW[d])
        for i in range(4):
            for j in range(4):
                if not np.isnan(mat[i, j]):
                    ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center",
                            fontsize=9, color="white" if mat[i, j] < 0.6 else "black")
        fig.colorbar(im, ax=ax, label="Spearman rank correlation", fraction=0.046, pad=0.04)
    fig.tight_layout()
    savefig(fig, "fig_cross_model_agreement.png")


def fig_sobol():
    fig = plt.figure(figsize=(9, 10.5))
    axes = panel_grid(fig, 2)
    for ax, d in zip(axes, DIRS):
        df = read_csv(f"sensitivity_sobol_{d}.csv").sort_values("ST_total_order", ascending=True).tail(8)
        labels = [clean_feature_name(f) for f in df["feature"]]
        y = np.arange(len(df))
        ax.barh(y - 0.17, df["S1_first_order"], height=0.34, color="#4393c3", label="First-order index")
        ax.barh(y + 0.17, df["ST_total_order"], height=0.34, color="#d6604d", label="Total-order index")
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=9)
        ax.set_xlabel("Sobol sensitivity index")
        ax.set_title(DIRECTION_LABELS_ARROW[d])
        ax.legend(fontsize=9, frameon=False, loc="lower right")
    fig.tight_layout()
    savefig(fig, "fig_sobol_sensitivity.png")


if __name__ == "__main__":
    fig_parity()
    fig_parity_all_models()
    fig_ablation()
    fig_hyperparam_sweep()
    fig_noise_robustness()
    fig_cross_model_agreement()
    fig_sobol()
    print("done")

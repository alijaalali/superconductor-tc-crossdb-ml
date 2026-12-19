"""
Shared plotting helpers for the figure- and table-building scripts.
Read-only with respect to everything in models/ and data/processed/.
No seaborn dependency (not installed in envs/supercon-ml) -- pure matplotlib.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.size": 12,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 10.5,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.grid": False,
})

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")
FIGDIR = os.path.join(ROOT, "figures")
TABDIR = os.path.join(ROOT, "tables")
os.makedirs(TABDIR, exist_ok=True)

MODEL_LABELS = {
    "LinearRegression": "Linear Regression", "Ridge": "Ridge", "Lasso": "Lasso",
    "ElasticNet": "Elastic Net", "BayesianRidge": "Bayesian Ridge",
    "PLSRegression": "PLS Regression", "SVR_RBF": "SVR (RBF)",
    "KNeighbors": "k-Nearest Neighbors", "DecisionTree": "Decision Tree",
    "RandomForest": "Random Forest", "ExtraTrees": "Extra Trees",
    "GradientBoosting_sklearn": "Gradient Boosting", "AdaBoost": "AdaBoost",
    "Bagging": "Bagging", "XGBoost": "XGBoost", "LightGBM": "LightGBM",
    "CatBoost": "CatBoost", "GaussianProcess": "Gaussian Process",
    "ANN_plain": "ANN (plain)", "ResidualMLP": "Residual MLP",
    "ChebyKAN_lite": "ChebyKAN-lite", "DeepEnsemble_5xMLP": "Deep Ensemble (5xMLP)",
    "MCDropout_BNN": "MC-Dropout BNN",
}

DIRECTION_LABELS = {
    "official_to_supercon2": "Official SuperCon to SuperCon2",
    "supercon2_to_official": "SuperCon2 to Official SuperCon",
}
DIRECTION_LABELS_ARROW = {
    "official_to_supercon2": "Official SuperCon -> SuperCon2",
    "supercon2_to_official": "SuperCon2 -> Official SuperCon",
}

FAMILY_LABELS = {
    "hydride": "Hydride", "cuprate": "Cuprate", "iron_based": "Iron-based",
    "MgB2_type": "MgB2-type", "A15_type": "A15-type",
    "heavy_fermion": "Heavy-fermion", "elemental_BCS": "Elemental BCS",
    "other": "Other",
}

CONTEXT_LABELS = {
    "paragraph": "Paragraph", "figure": "Figure caption", "abstract": "Abstract",
    "title": "Title", "unknown": "Unknown",
}

# Consistent qualitative palette for families (colorblind-friendly, muted)
FAMILY_COLORS = {
    "hydride": "#1b9e77", "cuprate": "#d95f02", "iron_based": "#7570b3",
    "MgB2_type": "#e7298a", "A15_type": "#66a61e", "heavy_fermion": "#e6ab02",
    "elemental_BCS": "#a6761d", "other": "#999999",
}

# Consistent color per direction
DIRECTION_COLORS = {
    "official_to_supercon2": "#2166ac",
    "supercon2_to_official": "#b2182b",
}


def clean_feature_name(raw):
    """Strip the 'MagpieData ' prefix and present cleanly, no underscores."""
    name = raw.replace("MagpieData ", "")
    parts = name.split(" ", 1)
    stat_map = {
        "minimum": "Minimum", "maximum": "Maximum", "range": "Range",
        "mean": "Mean", "avg_dev": "Average Deviation", "mode": "Mode",
    }
    if len(parts) == 2 and parts[0] in stat_map:
        return f"{stat_map[parts[0]]}, {parts[1]}"
    return name


def model_label(m):
    return MODEL_LABELS.get(m, m.replace("_", " "))


def direction_label(d):
    return DIRECTION_LABELS.get(d, d)


def family_label(f):
    return FAMILY_LABELS.get(f, f.replace("_", " ").title())


def context_label(c):
    return CONTEXT_LABELS.get(c, c.title())


def savefig(fig, name, directory=FIGDIR):
    path = os.path.join(directory, name)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {path}")


def read_csv(name):
    return pd.read_csv(os.path.join(MODELS, name))


def read_json(name):
    with open(os.path.join(MODELS, name)) as f:
        return json.load(f)


def odd_panel_gridspec(fig, n):
    """Return a list of axes for n logical panels, 2-per-row, last odd one
    centered in its own final row."""
    if n % 2 == 0:
        rows = n // 2
        axes = fig.subplots(rows, 2)
        return list(np.array(axes).reshape(-1))
    else:
        rows = n // 2 + 1
        gs = fig.add_gridspec(rows, 4)
        axes = []
        for i in range(n - 1):
            r, c = divmod(i, 2)
            axes.append(fig.add_subplot(gs[r, c * 2:c * 2 + 2]))
        last_row = rows - 1
        axes.append(fig.add_subplot(gs[last_row, 1:3]))
        return axes

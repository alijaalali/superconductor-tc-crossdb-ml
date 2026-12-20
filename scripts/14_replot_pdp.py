"""
14_replot_pdp.py -- re-renders the partial-dependence figures for both
directions in a 3-row (2, 2, 1) layout instead of the earlier single
1x5 row, using plot_common.odd_panel_gridspec. Refits the same model
family/hyperparameters already used for SHAP in 06_core_additions.py
(LightGBM for official->supercon2, SVR_RBF capped at 8,000 rows for
supercon2->official) -- a fast refit, not a re-run of the slow
KernelExplainer SHAP pass -- and reuses the top-5 feature order already
saved in shap_importance_{label}.csv, so no SHAP computation is repeated.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import partial_dependence
from sklearn.svm import SVR
import lightgbm as lgb

sys.path.insert(0, str(Path(__file__).parent))
from plot_common import FIGDIR, MODELS, savefig, clean_feature_name, odd_panel_gridspec
import matplotlib.pyplot as plt

base = Path(__file__).resolve().parent.parent
proc = base / "data" / "processed"
MAGPIE_PREFIX = "MagpieData "


def load_table(fname):
    df = pd.read_csv(proc / fname, low_memory=False)
    feat_cols = [c for c in df.columns if c.startswith(MAGPIE_PREFIX)]
    X = df[feat_cols].values.astype(float)
    y = df["tc_K"].values.astype(float)
    return X, y, feat_cols


def fit_for_interpretation(model_name, X_train, y_train):
    scaler = StandardScaler().fit(X_train)
    X_tr = scaler.transform(X_train)
    if model_name == "LightGBM":
        model = lgb.LGBMRegressor(n_estimators=500, max_depth=6, learning_rate=0.05,
                                   subsample=0.8, colsample_bytree=0.8, random_state=0,
                                   n_jobs=-1, verbosity=-1, min_child_samples=5)
        model.fit(X_tr, y_train)
        return model, scaler
    if model_name == "SVR_RBF":
        cap = 8000
        if len(y_train) > cap:
            rng = np.random.default_rng(0)
            idx = rng.choice(len(y_train), size=cap, replace=False)
            X_tr, y_train = X_tr[idx], y_train[idx]
        model = SVR(kernel="rbf", C=10.0, epsilon=0.1)
        model.fit(X_tr, y_train)
        return model, scaler
    raise ValueError(model_name)


def replot(label, fname, model_name):
    X_train, y_train, feat_cols = load_table(fname)
    model, scaler = fit_for_interpretation(model_name, X_train, y_train)
    X_tr_std_full = scaler.transform(X_train)
    # The partial-dependence "average" (brute) method evaluates the model
    # once per background row per grid point; for SVR_RBF this is an
    # O(n_background x n_support_vectors) kernel evaluation per grid point,
    # so the background used for the PDP curve itself (not the model fit,
    # which already uses its own 8,000-row cap above) is capped at 3,000
    # rows -- a standard PDP-background subsample, not a change to the
    # fitted model or to any reported benchmark number.
    pdp_cap = 3000
    if len(X_tr_std_full) > pdp_cap:
        rng = np.random.default_rng(0)
        idx = rng.choice(len(X_tr_std_full), size=pdp_cap, replace=False)
        X_tr_std = X_tr_std_full[idx]
    else:
        X_tr_std = X_tr_std_full

    shap_imp = pd.read_csv(Path(MODELS) / f"shap_importance_{label}.csv")
    top5 = shap_imp["feature"].head(5).tolist()
    top5_idx = [feat_cols.index(f) for f in top5]

    fig = plt.figure(figsize=(11, 11))
    axes = odd_panel_gridspec(fig, 5)
    for ax, idx, feat in zip(axes, top5_idx, top5):
        pdp_result = partial_dependence(model, X_tr_std, [idx], kind="average", grid_resolution=25)
        ax.plot(pdp_result["grid_values"][0], pdp_result["average"][0], color="black", lw=2)
        ax.set_xlabel(clean_feature_name(feat), fontsize=9.5)
        ax.set_ylabel("Predicted $T_c$ (K)", fontsize=9.5)
        ax.tick_params(labelsize=8.5)
    dir_title = label.replace("_", " ").replace(" to ", r" $\to$ ")
    fig.suptitle(f"{dir_title}: {model_name} partial dependence, top-5 SHAP features", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    savefig(fig, f"partial_dependence_{label}.png")


if __name__ == "__main__":
    replot("official_to_supercon2", "supercon_official_MODELING_FINAL.csv", "LightGBM")
    replot("supercon2_to_official", "supercon2_MODELING_FINAL.csv", "SVR_RBF")
    print("Replotted both partial-dependence figures in the 2-2-1 layout.")

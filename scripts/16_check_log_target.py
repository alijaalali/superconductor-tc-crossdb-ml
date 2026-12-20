"""
16_check_log_target.py -- diagnostic only, not yet wired into the paper.
Checks whether training directly on log10(Tc) (not just viewing the
existing raw-Tc-trained predictions through a log lens) gives a real
accuracy improvement on the novel-subset cross-database test, the same
best model family used for the headline result in each direction.
Fits only two models (one per direction); no full 23-model rerun.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
import lightgbm as lgb

sys.path.insert(0, str(Path(__file__).parent))

base = Path(__file__).resolve().parent.parent
proc = base / "data" / "processed"
MAGPIE_PREFIX = "MagpieData "


def load_table(fname):
    df = pd.read_csv(proc / fname, low_memory=False)
    feat_cols = [c for c in df.columns if c.startswith(MAGPIE_PREFIX)]
    X = df[feat_cols].values.astype(float)
    y = df["tc_K"].values.astype(float)
    overlap = df["in_other_db"].values.astype(bool)
    return X, y, ~overlap


def r2(a, b):
    return 1 - np.sum((a - b) ** 2) / np.sum((a - a.mean()) ** 2)


def fit_predict(model_name, X_train, y_train, X_test):
    scaler = StandardScaler().fit(X_train)
    X_tr = scaler.transform(X_train)
    X_te = scaler.transform(X_test)
    if model_name == "LightGBM":
        model = lgb.LGBMRegressor(n_estimators=500, max_depth=6, learning_rate=0.05,
                                   subsample=0.8, colsample_bytree=0.8, random_state=0,
                                   n_jobs=-1, verbosity=-1, min_child_samples=5)
        model.fit(X_tr, y_train)
        return model.predict(X_te)
    if model_name == "SVR_RBF":
        cap = 8000
        if len(y_train) > cap:
            rng = np.random.default_rng(0)
            idx = rng.choice(len(y_train), size=cap, replace=False)
            X_tr, y_train = X_tr[idx], y_train[idx]
        model = SVR(kernel="rbf", C=10.0, epsilon=0.1)
        model.fit(X_tr, y_train)
        return model.predict(X_te)
    raise ValueError(model_name)


X_off, y_off, novel_off = load_table("supercon_official_MODELING_FINAL.csv")
X_s2, y_s2, novel_s2 = load_table("supercon2_MODELING_FINAL.csv")

DIRS = [
    ("official_to_supercon2", X_off, y_off, X_s2[novel_s2], y_s2[novel_s2], "LightGBM"),
    ("supercon2_to_official", X_s2, y_s2, X_off[novel_off], y_off[novel_off], "SVR_RBF"),
]

print(f"{'direction':<25}{'model':<12}{'raw R2 (orig, raw target)':<28}"
      f"{'raw R2 (log-trained)':<24}{'log10 R2 (log-trained)':<24}")
for label, X_tr, y_tr, X_te, y_te, model_name in DIRS:
    # Baseline: already on disk, raw-target-trained prediction (recomputed
    # here fresh, not reusing preds_*.csv, to guarantee a fair side-by-side
    # comparison with the identical train/test split and feature scaling).
    pred_raw_target = fit_predict(model_name, X_tr, y_tr, X_te)
    r2_raw_trained_raw_space = r2(y_te, pred_raw_target)

    # Log-trained: fit on log10(Tc), predict log10(Tc), then look at BOTH
    # the back-transformed raw-Tc R2 and the log-space R2 directly.
    log_y_tr = np.log10(y_tr)
    pred_log = fit_predict(model_name, X_tr, log_y_tr, X_te)
    pred_log_backtransformed = 10 ** pred_log
    r2_log_trained_raw_space = r2(y_te, pred_log_backtransformed)
    r2_log_trained_log_space = r2(np.log10(y_te), pred_log)

    print(f"{label:<25}{model_name:<12}{r2_raw_trained_raw_space:<28.4f}"
          f"{r2_log_trained_raw_space:<24.4f}{r2_log_trained_log_space:<24.4f}")

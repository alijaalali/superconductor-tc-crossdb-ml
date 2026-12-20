"""
19_leakage_granularity_ladder.py -- within-database leakage-granularity
ladder: re-run the same model (the known in-distribution winner for each
database) under three validation granularities of increasing strictness:
  (a) random row-level 5-fold CV (no grouping at all -- rows from the same
      source/reference can appear in both train and test of a fold)
  (b) source-grouped 5-fold CV (this paper's standing in-distribution
      design -- no fold shares a source/reference with its own training set)
  (c) family-grouped 5-fold CV (entire superconductor families held out --
      the strictest within-database test, analogous to the cross-database
      test's own logic but applied WITHIN one database)
Reports mean +/- std R2 across the 5 folds at each granularity, both
databases, to make explicit how much apparent accuracy is an artifact of
loose validation design -- directly reinforcing this paper's own central
argument with an independent, within-database check.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, GroupKFold
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
from catboost import CatBoostRegressor

sys.path.insert(0, str(Path(__file__).parent))
from family_lib import add_family_column

base = Path(__file__).resolve().parent.parent
proc = base / "data" / "processed"
models_dir = base / "models"
MAGPIE_PREFIX = "MagpieData "


def load_table(fname, group_col):
    df = pd.read_csv(proc / fname, low_memory=False)
    df = add_family_column(df)
    feat_cols = [c for c in df.columns if c.startswith(MAGPIE_PREFIX)]
    X = df[feat_cols].values.astype(float)
    y = df["tc_K"].values.astype(float)
    raw_group = df[group_col].astype(str).fillna("")
    source_groups = np.where(raw_group == "", "SINGLETON_" + df.index.astype(str), raw_group)
    family_groups = df["superconductor_family"].values
    return X, y, source_groups, family_groups


def r2(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return 1 - ss_res / ss_tot if ss_tot > 0 else np.nan


def fit_predict(model_name, X_tr, y_tr, X_te):
    scaler = StandardScaler().fit(X_tr)
    X_tr_s = scaler.transform(X_tr)
    X_te_s = scaler.transform(X_te)
    if model_name == "ExtraTrees":
        from sklearn.ensemble import ExtraTreesRegressor
        m = ExtraTreesRegressor(n_estimators=300, random_state=0, n_jobs=-1)
    elif model_name == "CatBoost":
        m = CatBoostRegressor(iterations=500, depth=6, learning_rate=0.05, random_state=0,
                               verbose=False, thread_count=-1)
    else:
        raise ValueError(model_name)
    m.fit(X_tr_s, y_tr)
    return m.predict(X_te_s)


CONFIGS = {
    "official": dict(fname="supercon_official_MODELING_FINAL.csv", group_col="reference_number",
                      model="ExtraTrees"),
    "supercon2": dict(fname="supercon2_MODELING_FINAL.csv", group_col="reference_doi",
                       model="CatBoost"),
}

rows = []
rng_seed = 0
for db_label, cfg in CONFIGS.items():
    X, y, source_groups, family_groups = load_table(cfg["fname"], cfg["group_col"])
    model_name = cfg["model"]

    # (a) random row-level 5-fold CV, no grouping at all
    kf = KFold(n_splits=5, shuffle=True, random_state=rng_seed)
    fold_r2 = []
    for tr_idx, te_idx in kf.split(X):
        pred = fit_predict(model_name, X[tr_idx], y[tr_idx], X[te_idx])
        fold_r2.append(r2(y[te_idx], pred))
    rows.append(dict(database=db_label, model=model_name, granularity="random_row_level",
                      r2_mean=float(np.mean(fold_r2)), r2_std=float(np.std(fold_r2)), n_folds=5))
    print(f"{db_label} random row-level: R2 = {np.mean(fold_r2):.3f} +/- {np.std(fold_r2):.3f}")

    # (b) source-grouped 5-fold CV (standing in-distribution design)
    gkf = GroupKFold(n_splits=5)
    fold_r2 = []
    for tr_idx, te_idx in gkf.split(X, y, groups=source_groups):
        pred = fit_predict(model_name, X[tr_idx], y[tr_idx], X[te_idx])
        fold_r2.append(r2(y[te_idx], pred))
    rows.append(dict(database=db_label, model=model_name, granularity="source_grouped",
                      r2_mean=float(np.mean(fold_r2)), r2_std=float(np.std(fold_r2)), n_folds=5))
    print(f"{db_label} source-grouped: R2 = {np.mean(fold_r2):.3f} +/- {np.std(fold_r2):.3f}")

    # (c) family-grouped 5-fold CV (entire superconductor families held out)
    gkf_fam = GroupKFold(n_splits=5)
    fold_r2 = []
    for tr_idx, te_idx in gkf_fam.split(X, y, groups=family_groups):
        pred = fit_predict(model_name, X[tr_idx], y[tr_idx], X[te_idx])
        fold_r2.append(r2(y[te_idx], pred))
    rows.append(dict(database=db_label, model=model_name, granularity="family_grouped",
                      r2_mean=float(np.mean(fold_r2)), r2_std=float(np.std(fold_r2)), n_folds=5))
    print(f"{db_label} family-grouped: R2 = {np.mean(fold_r2):.3f} +/- {np.std(fold_r2):.3f}")

ladder_df = pd.DataFrame(rows)
ladder_df.to_csv(models_dir / "leakage_granularity_ladder.csv", index=False)
print(ladder_df.to_string(index=False))

"""
Step 4 extension, approved by Ali 2026-12-19, two analyses:

1. Source-level cluster-bootstrap 95% CIs on the per-family novel-subset
   R2 (HANDOFF's subgroup_family_analysis.csv currently reports point
   estimates only). Directly strengthens the central claim
   ("transfer works, modestly, for cuprates specifically, and fails
   elsewhere") with proper uncertainty, not just point estimates.

2. Family-matched (cuprate-only) cross-database check: train ONLY on
   cuprate rows from one database, test on cuprate-only novel rows of the
   other, both directions. Tests whether cuprate transfer is driven by
   cuprates' own internal chemical consistency, or just by the aggregate
   (all-family) model having "enough" cuprates in a mixed training set to
   do reasonably on cuprates at test time.
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
import lightgbm as lgb

import sys
sys.path.insert(0, str(Path(__file__).parent))
from family_lib import add_family_column
from metrics_lib import compute_full_metrics

base = Path(__file__).resolve().parent.parent
proc = base / "data" / "processed"
models_dir = base / "models"
MAGPIE_PREFIX = "MagpieData "


def load_table(fname, group_col):
    df = pd.read_csv(proc / fname, low_memory=False)
    feat_cols = [c for c in df.columns if c.startswith(MAGPIE_PREFIX)]
    X = df[feat_cols].values.astype(float)
    y = df["tc_K"].values.astype(float)
    raw_group = df[group_col].astype(str).fillna("")
    groups = np.where(raw_group == "", "SINGLETON_" + df.index.astype(str), raw_group)
    return df, X, y, groups, feat_cols


official_df, X_off, y_off, groups_off, feat_cols = load_table(
    "supercon_official_MODELING_FINAL.csv", "reference_number")
s2_df, X_s2, y_s2, groups_s2, _ = load_table(
    "supercon2_MODELING_FINAL.csv", "reference_doi")
official_df = add_family_column(official_df)
s2_df = add_family_column(s2_df)
n_features = len(feat_cols)

overlap_s2 = s2_df["in_other_db"].values.astype(bool)
overlap_off = official_df["in_other_db"].values.astype(bool)
novel_mask_s2 = ~overlap_s2
novel_mask_off = ~overlap_off

preds_off_to_s2 = pd.read_csv(models_dir / "preds_official_to_supercon2.csv")
preds_s2_to_off = pd.read_csv(models_dir / "preds_supercon2_to_official.csv")


def best_model_for(summary_path, subset="novel"):
    summary = pd.read_csv(summary_path)
    sub = summary[summary["subset"] == subset].sort_values("R2", ascending=False)
    return sub.iloc[0]["model"]


best_off_to_s2 = best_model_for(models_dir / "crossdb_official_to_supercon2.csv")
best_s2_to_off = best_model_for(models_dir / "crossdb_supercon2_to_official.csv")

# =================================================================
# 1. Source-level cluster-bootstrap 95% CI per family, novel subset
# =================================================================
def cluster_bootstrap_r2(y_true, y_pred, group_ids, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"g": group_ids, "y": y_true, "p": y_pred})
    unique_g = df["g"].unique()
    g_to_rows = {g: df[df["g"] == g] for g in unique_g}
    boot_r2 = []
    for _ in range(n_boot):
        sampled = rng.choice(unique_g, size=len(unique_g), replace=True)
        rows = pd.concat([g_to_rows[g] for g in sampled], ignore_index=True)
        ss_res = np.sum((rows["y"] - rows["p"]) ** 2)
        ss_tot = np.sum((rows["y"] - rows["y"].mean()) ** 2)
        if ss_tot > 0:
            boot_r2.append(1 - ss_res / ss_tot)
    boot_r2 = np.array(boot_r2)
    if len(boot_r2) == 0:
        return np.nan, np.nan, 0
    return np.percentile(boot_r2, 2.5), np.percentile(boot_r2, 97.5), len(boot_r2)


def family_bootstrap(df_test, preds_table, novel_mask, best_model, groups_test, label):
    rows = []
    fam = df_test.loc[novel_mask, "superconductor_family"].values
    y_true = preds_table["y_true"].values[novel_mask]
    y_pred = preds_table[best_model].values[novel_mask]
    groups_novel = groups_test[novel_mask]
    for f in np.unique(fam):
        m = fam == f
        n_unique_sources = len(np.unique(groups_novel[m]))
        if m.sum() < 5 or n_unique_sources < 3:
            rows.append(dict(direction=label, family=f, n=int(m.sum()),
                              n_unique_sources=n_unique_sources,
                              R2_point=np.nan, R2_ci_lower=np.nan, R2_ci_upper=np.nan,
                              note="too few rows/sources for a meaningful cluster bootstrap"))
            continue
        met = compute_full_metrics(y_true[m], y_pred[m], y_true, n_features)
        ci_lo, ci_hi, n_valid_boot = cluster_bootstrap_r2(y_true[m], y_pred[m], groups_novel[m])
        rows.append(dict(direction=label, family=f, n=int(m.sum()), n_unique_sources=n_unique_sources,
                          R2_point=met["R2"], R2_ci_lower=ci_lo, R2_ci_upper=ci_hi,
                          note=f"{n_valid_boot}/2000 bootstrap resamples valid"))
    return rows


bootstrap_rows = []
bootstrap_rows += family_bootstrap(s2_df, preds_off_to_s2, novel_mask_s2, best_off_to_s2,
                                    groups_s2, "official_to_supercon2")
bootstrap_rows += family_bootstrap(official_df, preds_s2_to_off, novel_mask_off, best_s2_to_off,
                                    groups_off, "supercon2_to_official")
bootstrap_df = pd.DataFrame(bootstrap_rows).sort_values(["direction", "R2_point"], ascending=[True, False])
bootstrap_df.to_csv(models_dir / "subgroup_family_bootstrap_ci.csv", index=False)
print("=== Per-family cluster-bootstrap 95% CI, novel subset ===")
print(bootstrap_df.to_string(index=False))

# =================================================================
# 2. Family-matched (cuprate-only) cross-database check
# =================================================================
def r2(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return 1 - ss_res / ss_tot if ss_tot > 0 else np.nan


def fit_model(name, X_tr, y_tr):
    scaler = StandardScaler().fit(X_tr)
    X_tr_s = scaler.transform(X_tr)
    if name == "LightGBM":
        m = lgb.LGBMRegressor(n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.8,
                               colsample_bytree=0.8, random_state=0, n_jobs=-1, verbosity=-1,
                               min_child_samples=5)
        m.fit(X_tr_s, y_tr)
    elif name == "SVR_RBF":
        cap = 8000
        X_fit, y_fit = X_tr_s, y_tr
        if len(y_tr) > cap:
            rng = np.random.default_rng(0)
            idx = rng.choice(len(y_tr), size=cap, replace=False)
            X_fit, y_fit = X_tr_s[idx], y_tr[idx]
        m = SVR(kernel="rbf", C=10.0, epsilon=0.1)
        m.fit(X_fit, y_fit)
    else:
        raise ValueError(name)
    return m, scaler


matched_rows = []

# Direction A: official(cuprate-only) -> supercon2(cuprate-only, novel)
off_cuprate_mask = official_df["superconductor_family"].values == "cuprate"
s2_cuprate_novel_mask = (s2_df["superconductor_family"].values == "cuprate") & novel_mask_s2
m, scaler = fit_model(best_off_to_s2, X_off[off_cuprate_mask], y_off[off_cuprate_mask])
pred = m.predict(scaler.transform(X_s2[s2_cuprate_novel_mask]))
r2_matched = r2(y_s2[s2_cuprate_novel_mask], pred)
matched_rows.append(dict(
    direction="official_to_supercon2", model=best_off_to_s2,
    training_scope="cuprate_only", n_train=int(off_cuprate_mask.sum()),
    n_test=int(s2_cuprate_novel_mask.sum()), R2_matched=r2_matched,
    R2_full_training_set_same_family_subset=0.0))  # filled in below

# Direction B: supercon2(cuprate-only) -> official(cuprate-only, novel)
s2_cuprate_mask = s2_df["superconductor_family"].values == "cuprate"
off_cuprate_novel_mask = (official_df["superconductor_family"].values == "cuprate") & novel_mask_off
m, scaler = fit_model(best_s2_to_off, X_s2[s2_cuprate_mask], y_s2[s2_cuprate_mask])
pred = m.predict(scaler.transform(X_off[off_cuprate_novel_mask]))
r2_matched = r2(y_off[off_cuprate_novel_mask], pred)
matched_rows.append(dict(
    direction="supercon2_to_official", model=best_s2_to_off,
    training_scope="cuprate_only", n_train=int(s2_cuprate_mask.sum()),
    n_test=int(off_cuprate_novel_mask.sum()), R2_matched=r2_matched,
    R2_full_training_set_same_family_subset=0.0))

# Fill in the "full-training-set, same-family-test-subset" comparison numbers
# (already computed in the Step 4 subgroup breakdown, re-read here for direct comparison)
subgroup_df = pd.read_csv(models_dir / "subgroup_family_analysis.csv")
for row in matched_rows:
    match = subgroup_df[(subgroup_df["direction"] == row["direction"]) & (subgroup_df["family"] == "cuprate")]
    if len(match):
        row["R2_full_training_set_same_family_subset"] = float(match.iloc[0]["R2"])

matched_df = pd.DataFrame(matched_rows)
matched_df.to_csv(models_dir / "family_matched_crossdb_cuprate.csv", index=False)
print("\n=== Family-matched (cuprate-only) cross-database check ===")
print(matched_df.to_string(index=False))
print(
    "\nInterpretation guide: if R2_matched >> R2_full_training_set_same_family_subset, "
    "restricting training to the same family sharpens cuprate transfer -- cuprates "
    "transfer because of their own internal chemical consistency, not because the "
    "aggregate model merely has enough cuprates to do reasonably on them. If R2_matched "
    "is similar to or worse than the full-training-set number, the aggregate model's "
    "broader training diversity is not hurting (or is helping) cuprate-specific transfer, "
    "and the cuprate effect is not a simple same-family-training-overlap artifact."
)

print("\nFamily bootstrap + matched cross-database extension complete.")

"""
Core additions: subgroup analysis, SHAP, permutation importance, applicability
pattern, adapted to the superconductor Tc cross-database design:
 1. Superconductor-family subgroup breakdown of both cross-database novel-
    subset results (HANDOFF Section 4's "Subgroup/failure-mode analysis").
 2. SHAP + permutation importance + partial dependence for each direction's
    best novel-subset model, refit on the FULL training database (same
    model family/hyperparameters as the main benchmark).
 3. Williams-plot applicability domain for both directions.
 4. SuperCon2 extraction-context stratification (HANDOFF Section 4,
    addition #2): rerun official->supercon2 restricted to paragraph-only
    (highest-curation-confidence) SuperCon2 rows vs. the full raw set.
 5. The flagged double-check from the Step 3b milestone: is the
    SuperCon2->official novel-subset R2 (0.662) genuinely higher than
    SuperCon2's own in-distribution R2 (0.629), or a like-for-like
    comparison artifact? Compare Tc distributions directly and refit the
    winning model (SVR_RBF) under SuperCon2's own GroupKFold protocol.
 6. Worst-prediction / error analysis for both directions.
"""
import json
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance, partial_dependence
from sklearn.svm import SVR
import lightgbm as lgb
import shap

sys.path.insert(0, str(Path(__file__).parent))
from family_lib import add_family_column, validate_against_material_class
from metrics_lib import compute_full_metrics

base = Path(__file__).resolve().parent.parent
proc = base / "data" / "processed"
models_dir = base / "models"
fig_dir = base / "figures"
fig_dir.mkdir(exist_ok=True)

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

# =================================================================
# 0. Family classifier sanity check against SuperCon2's own material_class
# =================================================================
validation = validate_against_material_class(s2_df)
print("=== Rule-based superconductor-family classifier vs. SuperCon2's own "
      "material_class field (independent check, not a guarantee of ground truth) ===")
print(validation)
print("\nFamily counts, official SuperCon:")
print(official_df["superconductor_family"].value_counts().to_string())
print("\nFamily counts, SuperCon2:")
print(s2_df["superconductor_family"].value_counts().to_string())

with open(models_dir / "family_classifier_validation.json", "w") as f:
    json.dump(validation, f, indent=2)

overlap_s2 = s2_df["in_other_db"].values.astype(bool)
overlap_off = official_df["in_other_db"].values.astype(bool)
novel_mask_s2 = ~overlap_s2
novel_mask_off = ~overlap_off

preds_off_to_s2 = pd.read_csv(models_dir / "preds_official_to_supercon2.csv")
preds_s2_to_off = pd.read_csv(models_dir / "preds_supercon2_to_official.csv")
model_cols = [c for c in preds_off_to_s2.columns
              if c not in ("y_true", "in_other_db", "reduced_formula", "source")]


def best_model_for(summary_path, subset="novel"):
    summary = pd.read_csv(summary_path)
    sub = summary[summary["subset"] == subset].sort_values("R2", ascending=False)
    return sub.iloc[0]["model"]


best_off_to_s2 = best_model_for(models_dir / "crossdb_official_to_supercon2.csv")
best_s2_to_off = best_model_for(models_dir / "crossdb_supercon2_to_official.csv")
print(f"\nBest novel-subset model: official->supercon2 = {best_off_to_s2}, "
      f"supercon2->official = {best_s2_to_off}")

# =================================================================
# 1. Superconductor-family subgroup breakdown of the two novel-subset results
# =================================================================
def family_breakdown(df_test, y_pred_col_source, novel_mask, best_model, label):
    rows = []
    fam = df_test.loc[novel_mask, "superconductor_family"].values
    y_true = y_pred_col_source["y_true"].values[novel_mask]
    y_pred = y_pred_col_source[best_model].values[novel_mask]
    for f in np.unique(fam):
        m = fam == f
        if m.sum() < 5:
            continue
        met = compute_full_metrics(y_true[m], y_pred[m], y_true, n_features)
        met["family"] = f
        met["direction"] = label
        met["best_model"] = best_model
        rows.append(met)
    return rows

family_rows = []
family_rows += family_breakdown(s2_df, preds_off_to_s2, novel_mask_s2, best_off_to_s2, "official_to_supercon2")
family_rows += family_breakdown(official_df, preds_s2_to_off, novel_mask_off, best_s2_to_off, "supercon2_to_official")
family_df = pd.DataFrame(family_rows).sort_values(["direction", "R2"], ascending=[True, False])
family_df.to_csv(models_dir / "subgroup_family_analysis.csv", index=False)
print("\n=== Superconductor-family subgroup breakdown (novel subset, best model each direction) ===")
print(family_df[["direction", "family", "n", "R2", "MAE", "RMSE"]].to_string(index=False))

# =================================================================
# 2. SHAP + permutation importance + PDP for each direction's best model,
#    refit on the FULL training database
# =================================================================
def fit_for_interpretation(model_name, X_train, y_train):
    scaler = StandardScaler().fit(X_train)
    X_tr = scaler.transform(X_train)
    if model_name == "LightGBM":
        model = lgb.LGBMRegressor(n_estimators=500, max_depth=6, learning_rate=0.05,
                                   subsample=0.8, colsample_bytree=0.8, random_state=0,
                                   n_jobs=-1, verbosity=-1, min_child_samples=5)
        model.fit(X_tr, y_train)
        return model, scaler, "tree"
    if model_name == "SVR_RBF":
        cap = 8000
        if len(y_train) > cap:
            rng = np.random.default_rng(0)
            idx = rng.choice(len(y_train), size=cap, replace=False)
            X_tr, y_train = X_tr[idx], y_train[idx]
        model = SVR(kernel="rbf", C=10.0, epsilon=0.1)
        model.fit(X_tr, y_train)
        return model, scaler, "kernel"
    raise ValueError(model_name)


def interpret_direction(label, model_name, X_train, y_train, X_test, y_test, feat_cols):
    model, scaler, kind = fit_for_interpretation(model_name, X_train, y_train)
    X_te_full = scaler.transform(X_test)

    if kind == "tree":
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_te_full)
        X_te = X_te_full
        y_te_sub = y_test
    else:
        bg = shap.sample(scaler.transform(X_train), 200, random_state=0)
        explainer = shap.KernelExplainer(model.predict, bg)
        sample_idx = np.random.default_rng(0).choice(len(X_te_full), size=min(300, len(X_te_full)), replace=False)
        shap_values = explainer.shap_values(X_te_full[sample_idx], nsamples=100)
        X_te = X_te_full[sample_idx]
        y_te_sub = y_test[sample_idx]

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    shap_imp = pd.DataFrame({"feature": feat_cols, "mean_abs_shap": mean_abs_shap}).sort_values(
        "mean_abs_shap", ascending=False)
    shap_imp.to_csv(models_dir / f"shap_importance_{label}.csv", index=False)
    print(f"\n=== Top 10 SHAP features, {label} ({model_name}) ===")
    print(shap_imp.head(10).to_string(index=False))

    plt.figure(figsize=(7, 6))
    top = shap_imp.head(15)
    plt.barh(top["feature"][::-1], top["mean_abs_shap"][::-1], color="#2d7dd2")
    plt.xlabel("mean |SHAP value| (Tc, K)")
    plt.title(f"{label}: {model_name} SHAP importance (top 15)")
    plt.tight_layout()
    plt.savefig(fig_dir / f"shap_importance_{label}.png", dpi=200)
    plt.close()

    # Permutation importance on the SAME novel-subset test data used for SHAP
    perm = permutation_importance(model, X_te, y_te_sub, n_repeats=20, random_state=0, scoring="r2")
    perm_df = pd.DataFrame({"feature": feat_cols, "perm_importance_mean": perm.importances_mean,
                             "perm_importance_std": perm.importances_std}).sort_values(
        "perm_importance_mean", ascending=False)
    perm_df.to_csv(models_dir / f"permutation_importance_{label}.csv", index=False)
    print(f"\n=== Top 10 permutation-importance features, {label} ===")
    print(perm_df.head(10).to_string(index=False))

    # Partial dependence for the top 5 SHAP features
    top5_idx = [feat_cols.index(f) for f in shap_imp["feature"].head(5)]
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    X_tr_std_full = scaler.transform(X_train)
    for ax, idx in zip(axes, top5_idx):
        pdp_result = partial_dependence(model, X_tr_std_full, [idx], kind="average", grid_resolution=25)
        ax.plot(pdp_result["grid_values"][0], pdp_result["average"][0])
        ax.set_xlabel(feat_cols[idx], fontsize=7)
        ax.set_ylabel("predicted Tc (K)")
    plt.suptitle(f"{label}: {model_name} partial dependence, top 5 SHAP features")
    plt.tight_layout()
    plt.savefig(fig_dir / f"partial_dependence_{label}.png", dpi=200)
    plt.close()

    return model, scaler, shap_imp


_, scaler_off, shap_off = interpret_direction(
    "official_to_supercon2", best_off_to_s2, X_off, y_off,
    X_s2[novel_mask_s2], y_s2[novel_mask_s2], feat_cols)
_, scaler_s2, shap_s2 = interpret_direction(
    "supercon2_to_official", best_s2_to_off, X_s2, y_s2,
    X_off[novel_mask_off], y_off[novel_mask_off], feat_cols)

# =================================================================
# 3. Williams-plot applicability domain for both directions
# =================================================================
def williams_ad(X_train, X_test_novel, y_test_novel, y_pred_novel, label):
    scaler = StandardScaler().fit(X_train)
    X_tr_std = scaler.transform(X_train)
    X_te_std = scaler.transform(X_test_novel)
    XtX_inv = np.linalg.pinv(X_tr_std.T @ X_tr_std)
    leverage = np.einsum("ij,jk,ik->i", X_te_std, XtX_inv, X_te_std)
    p = X_tr_std.shape[1]
    n = X_tr_std.shape[0]
    h_star = 3 * p / n
    resid = y_test_novel - y_pred_novel
    std_resid = (resid - resid.mean()) / (resid.std() if resid.std() > 0 else 1.0)
    outside_ad = (leverage > h_star) | (np.abs(std_resid) > 3)

    plt.figure(figsize=(7, 6))
    colors = np.where(outside_ad, "crimson", "#2d7dd2")
    plt.scatter(leverage, std_resid, c=colors, alpha=0.6, edgecolor="k", linewidth=0.2, s=12)
    plt.axvline(h_star, color="gray", linestyle="--", label=f"h* = {h_star:.3f}")
    plt.axhline(3, color="gray", linestyle=":"); plt.axhline(-3, color="gray", linestyle=":")
    plt.xlabel("Leverage (hat value)"); plt.ylabel("Standardized residual")
    plt.title(f"Williams plot, {label} (novel subset)")
    plt.legend(); plt.tight_layout()
    plt.savefig(fig_dir / f"williams_plot_{label}.png", dpi=200)
    plt.close()
    return {"direction": label, "h_star": float(h_star), "n_outside_AD": int(outside_ad.sum()),
            "n_total": int(len(outside_ad)), "frac_outside_AD": float(outside_ad.mean())}


ad_rows = []
ad_rows.append(williams_ad(X_off, X_s2[novel_mask_s2], y_s2[novel_mask_s2],
                           preds_off_to_s2[best_off_to_s2].values[novel_mask_s2], "official_to_supercon2"))
ad_rows.append(williams_ad(X_s2, X_off[novel_mask_off], y_off[novel_mask_off],
                           preds_s2_to_off[best_s2_to_off].values[novel_mask_off], "supercon2_to_official"))
ad_df = pd.DataFrame(ad_rows)
ad_df.to_csv(models_dir / "applicability_domain_williams.csv", index=False)
print("\n=== Applicability domain (Williams plot) ===")
print(ad_df.to_string(index=False))

# =================================================================
# 4. SuperCon2 extraction-context stratification (HANDOFF addition #2)
# =================================================================
s2_novel = s2_df.loc[novel_mask_s2].copy()
s2_novel["y_true"] = y_s2[novel_mask_s2]
s2_novel["y_pred_best"] = preds_off_to_s2[best_off_to_s2].values[novel_mask_s2]

context_rows = []
for ctx, g in s2_novel.groupby("extraction_context"):
    if len(g) < 10:
        continue
    met = compute_full_metrics(g["y_true"].values, g["y_pred_best"].values, g["y_true"].values, n_features)
    met["extraction_context"] = ctx
    context_rows.append(met)

# paragraph-only (highest-confidence) vs full raw set, as the headline stratified comparison
paragraph_mask_full = s2_df["extraction_context"] == "paragraph"
overall_novel = s2_novel
paragraph_novel = s2_novel[s2_novel["extraction_context"] == "paragraph"]
met_all = compute_full_metrics(overall_novel["y_true"].values, overall_novel["y_pred_best"].values,
                                overall_novel["y_true"].values, n_features)
met_para = compute_full_metrics(paragraph_novel["y_true"].values, paragraph_novel["y_pred_best"].values,
                                 paragraph_novel["y_true"].values, n_features)
context_df = pd.DataFrame(context_rows)
context_df.to_csv(models_dir / "extraction_context_stratification.csv", index=False)
print("\n=== SuperCon2 extraction-context stratification (official->supercon2 novel subset, "
      f"best model {best_off_to_s2}) ===")
print(context_df[["extraction_context", "n", "R2", "MAE"]].to_string(index=False))
print(f"\nHeadline comparison: ALL novel rows R2={met_all['R2']:.3f} (n={met_all['n']}) vs. "
      f"PARAGRAPH-ONLY (highest curation confidence) novel rows R2={met_para['R2']:.3f} "
      f"(n={met_para['n']})")
with open(models_dir / "extraction_context_headline_comparison.json", "w") as f:
    json.dump({"all_novel": {"R2": met_all["R2"], "n": met_all["n"]},
               "paragraph_only_novel": {"R2": met_para["R2"], "n": met_para["n"]}}, f, indent=2)

# =================================================================
# 5. The flagged double-check: SuperCon2->official novel R2 (0.662) vs.
#    SuperCon2's own in-distribution R2 (0.629) -- real effect or artifact?
# =================================================================
# (a) Compare Tc distributions directly
off_novel_tc = y_off[novel_mask_off]
indist_s2 = pd.read_csv(models_dir / "indist_benchmark_supercon2.csv")
tc_compare = {
    "official_novel_subset__Tc_mean": float(off_novel_tc.mean()),
    "official_novel_subset__Tc_std": float(off_novel_tc.std()),
    "official_novel_subset__Tc_median": float(np.median(off_novel_tc)),
    "supercon2_full__Tc_mean": float(y_s2.mean()),
    "supercon2_full__Tc_std": float(y_s2.std()),
    "supercon2_full__Tc_median": float(np.median(y_s2)),
}
print("\n=== Tc-distribution comparison (resolving the flagged counter-intuitive R2 ordering) ===")
print(tc_compare)

# (b) Refit SVR_RBF on SuperCon2 under SuperCon2's OWN GroupKFold protocol
# (apples-to-apples: same model family, same CV design as the in-distribution table)
def groupkfold_r2(X, y, groups, model_name, n_splits=5):
    gkf = GroupKFold(n_splits=n_splits)
    preds = np.full(len(y), np.nan)
    for tr_idx, te_idx in gkf.split(X, y, groups=groups):
        scaler = StandardScaler().fit(X[tr_idx])
        X_tr, X_te = scaler.transform(X[tr_idx]), scaler.transform(X[te_idx])
        y_tr = y[tr_idx]
        if model_name == "SVR_RBF":
            cap = 8000
            Xtr_fit, ytr_fit = X_tr, y_tr
            if len(y_tr) > cap:
                rng = np.random.default_rng(0)
                idx = rng.choice(len(y_tr), size=cap, replace=False)
                Xtr_fit, ytr_fit = X_tr[idx], y_tr[idx]
            model = SVR(kernel="rbf", C=10.0, epsilon=0.1)
        else:
            raise ValueError(model_name)
        model.fit(Xtr_fit, ytr_fit)
        preds[te_idx] = model.predict(X_te)
    met = compute_full_metrics(y, preds, y, n_features)
    return met["R2"]

svr_indist_s2_r2 = groupkfold_r2(X_s2, y_s2, groups_s2, "SVR_RBF")
apples_to_apples = {
    "SVR_RBF_supercon2_own_indist_GroupKFold_R2": svr_indist_s2_r2,
    "SVR_RBF_supercon2_to_official_novel_R2": 0.662,
    "note": ("If the in-distribution number here (same model family, same CV design) is "
             "close to or above 0.662, the original apparent 'cross-DB beats in-distribution' "
             "puzzle was a pure model-choice artifact (CatBoost was never actually the best "
             "SVR-comparable number). If it stays well below 0.662, the asymmetry is real and "
             "must be investigated further (e.g. official SuperCon's novel-overlap target "
             "distribution may simply be easier/less variable).")
}
print("\n=== Apples-to-apples check: SVR_RBF under SuperCon2's own GroupKFold protocol ===")
print(apples_to_apples)
with open(models_dir / "flagged_doublecheck_svr_indist_vs_crossdb.json", "w") as f:
    json.dump({"tc_distribution_comparison": tc_compare, "apples_to_apples": apples_to_apples}, f, indent=2)

# =================================================================
# 6. Worst-prediction / error analysis, both directions
# =================================================================
def worst_predictions(df_test, preds_table, novel_mask, best_model, label, n=20):
    sub = df_test.loc[novel_mask, ["reduced_formula", "superconductor_family"]].copy()
    sub["y_true"] = preds_table["y_true"].values[novel_mask]
    sub["y_pred"] = preds_table[best_model].values[novel_mask]
    sub["abs_resid"] = (sub["y_true"] - sub["y_pred"]).abs()
    sub = sub.sort_values("abs_resid", ascending=False)
    sub.head(n).to_csv(models_dir / f"worst_predictions_{label}.csv", index=False)
    print(f"\n=== Worst {n} predictions, {label} ({best_model}) ===")
    print(sub.head(n).to_string(index=False))
    print(f"Worst-prediction family distribution, {label}:")
    print(sub.head(n)["superconductor_family"].value_counts().to_string())


worst_predictions(s2_df, preds_off_to_s2, novel_mask_s2, best_off_to_s2, "official_to_supercon2")
worst_predictions(official_df, preds_s2_to_off, novel_mask_off, best_s2_to_off, "supercon2_to_official")

print("\nAll core additions (Step 4, part 1) complete.")

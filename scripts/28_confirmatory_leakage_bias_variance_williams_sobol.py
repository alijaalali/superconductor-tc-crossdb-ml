"""
Further robustness and methodology checks on the bidirectional
cross-database benchmark, on the chemistry-audited novel test subset:
  1. A confirmatory (training-side-only, pre-registered) model-selection
     analysis, reported alongside the exploratory best-on-test-set choice.
  2. Composition-grouped and composition-series-grouped (whole doping
     series held out) cross-validation, extending the within-database
     leakage-granularity ladder.
  3. Bias-variance decomposition rerun on the chemistry-audited novel
     subset.
  4. Williams-plot applicability-domain rejection, disaggregated into its
     leverage-only and residual-only components.
  5. Sobol global sensitivity with bootstrap confidence intervals on the
     indices, and a composition-constrained (whole-row-resampled) sampling
     scheme that preserves real inter-descriptor correlation, compared
     against the original independent-per-column scheme.
"""

import json
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.svm import SVR
import lightgbm as lgb

sys.path.insert(0, str(Path(__file__).parent))
from family_lib import add_family_column

base = Path(__file__).resolve().parent.parent
proc = base / "data" / "processed"
models_dir = base / "models"
MAGPIE_PREFIX = "MagpieData "
RNG_SEED = 0
N_BOOT = 2000

results = {}


def r2(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    tot = np.sum((y_true - y_true.mean()) ** 2)
    return 1 - np.sum((y_true - y_pred) ** 2) / tot if tot > 0 else np.nan


def source_bootstrap_r2(y_true, y_pred, groups, n_boot=N_BOOT, seed=RNG_SEED):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"g": np.asarray(groups), "y": np.asarray(y_true), "p": np.asarray(y_pred)})
    uniq = d["g"].unique()
    if len(uniq) < 3:
        return np.nan, np.nan, np.nan, []
    by_g = {g: d[d["g"] == g] for g in uniq}
    point = r2(d["y"], d["p"])
    boots = []
    for _ in range(n_boot):
        samp = rng.choice(uniq, size=len(uniq), replace=True)
        rows = pd.concat([by_g[g] for g in samp], ignore_index=True)
        tot = np.sum((rows["y"] - rows["y"].mean()) ** 2)
        if tot > 0:
            boots.append(1 - np.sum((rows["y"] - rows["p"]) ** 2) / tot)
    if not boots:
        return point, np.nan, np.nan, []
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(point), float(lo), float(hi), boots


def load_table(fname, group_col):
    df = pd.read_csv(proc / fname, low_memory=False)
    df = add_family_column(df)
    feat_cols = [c for c in df.columns if c.startswith(MAGPIE_PREFIX)]
    X = df[feat_cols].values.astype(float)
    y = df["tc_K"].values.astype(float)
    raw_group = df[group_col].astype(str).fillna("")
    groups = np.where(raw_group == "", "SINGLETON_" + df.index.astype(str), raw_group)
    return df, X, y, groups, feat_cols


off_df, X_off, y_off, groups_off, feat_cols = load_table(
    "supercon_official_MODELING_FINAL.csv", "reference_number")
s2_df, X_s2, y_s2, groups_s2, _ = load_table(
    "supercon2_MODELING_FINAL.csv", "reference_doi")
p = len(feat_cols)
novel_mask_off = ~off_df["in_other_db"].values.astype(bool)
novel_mask_s2 = ~s2_df["in_other_db"].values.astype(bool)

preds_o2s = pd.read_csv(models_dir / "preds_official_to_supercon2.csv")
preds_s2o = pd.read_csv(models_dir / "preds_supercon2_to_official.csv")
model_cols = [c for c in preds_o2s.columns if c not in
              {"y_true", "in_other_db", "reduced_formula", "source"}]

# Rebuild the exact audited (chemistry-aware) mask used for the headline benchmark.
HYDRIDE_EXCLUDE_ELEMENTS = {"O", "C", "F", "Cl", "Br", "I", "N"}
MAGNETIC_SIGNATURE_ELEMENTS = {"Mn", "Fe", "Co", "Ni", "Cr", "Gd", "Tb", "Dy", "Ho", "Er", "Tm"}
A15_BASE_PAIRS = [frozenset(pp) for pp in
                  [("Nb", "Sn"), ("Nb", "Ge"), ("Nb", "Al"), ("V", "Si"), ("V", "Ga"),
                   ("Nb", "Ga"), ("Ta", "Sn"), ("Nb", "Pt"), ("Mo", "Ir"), ("Cr", "Ir"), ("Mo", "Ge")]]
HEAVY_FERMION_ELEMENTS = {"Ce", "U", "Pu", "Np", "Yb"}
FAMILY_MAX_PLAUSIBLE_TC = {"hydride": 300.0, "cuprate": 165.0, "iron_based": 60.0,
                           "MgB2_type": 45.0, "A15_type": 25.0, "heavy_fermion": 5.0,
                           "elemental_BCS": 15.0, "other": 100.0, "unknown": 165.0}


def classify_family_fixed(element_set_str):
    if not isinstance(element_set_str, str) or not element_set_str:
        return "unknown"
    elements = set(element_set_str.split("-"))
    if "H" in elements and len(elements) <= 3 and not (elements & HYDRIDE_EXCLUDE_ELEMENTS):
        return "hydride"
    if "Cu" in elements and "O" in elements:
        return "cuprate"
    if "Fe" in elements and elements & {"As", "P", "Se", "Te", "S"}:
        return "iron_based"
    if elements == {"Mg", "B"}:
        return "MgB2_type"
    if len(elements) <= 3 and any(pair <= elements for pair in A15_BASE_PAIRS):
        return "A15_type"
    if elements & HEAVY_FERMION_ELEMENTS and "O" not in elements:
        return "heavy_fermion"
    if len(elements) == 1:
        return "elemental_BCS"
    return "other"


def is_known_nonSC_magnetic_or_cdw_chemistry(element_set_str):
    if not isinstance(element_set_str, str) or not element_set_str:
        return False
    elements = set(element_set_str.split("-"))
    if elements & MAGNETIC_SIGNATURE_ELEMENTS:
        return True
    if ({"Mo", "W"} & elements) and "O" in elements and ({"K", "Na", "Rb", "Cs", "Li"} & elements):
        return True
    if elements <= {"Ti", "O"} or elements <= {"Zn", "O"}:
        return True
    return False


off_df["family_fixed"] = off_df["element_set"].map(classify_family_fixed)
s2_df["family_fixed"] = s2_df["element_set"].map(classify_family_fixed)


def audited_mask(df, family_col="family_fixed"):
    ceiling = df[family_col].map(FAMILY_MAX_PLAUSIBLE_TC).fillna(100.0)
    magnitude_flag = df["tc_K"] > ceiling
    chem_flag = df["element_set"].apply(is_known_nonSC_magnetic_or_cdw_chemistry)
    return ~(magnitude_flag & chem_flag)  # True = kept (not excluded)


keep_s2 = audited_mask(s2_df)       # applies to official->supercon2 test rows
keep_off = audited_mask(off_df)     # applies to supercon2->official test rows (near-no-op)
clean_mask_o2s = novel_mask_s2 & keep_s2.values
clean_mask_s2o = novel_mask_off & keep_off.values
print(f"official->supercon2 audited novel n={clean_mask_o2s.sum()} "
      f"(was {novel_mask_s2.sum()})")
print(f"supercon2->official audited novel n={clean_mask_s2o.sum()} "
      f"(was {novel_mask_off.sum()})")

HEADLINE_BEST = {"official_to_supercon2": "LightGBM", "supercon2_to_official": "SVR_RBF"}

# =====================================================================
# ITEM 2: Confirmatory (training-side-only CV, pre-registered) vs.
# exploratory (test-set-peeking) model selection.
# =====================================================================
indist_off = pd.read_csv(models_dir / "indist_benchmark_official.csv")
indist_s2 = pd.read_csv(models_dir / "indist_benchmark_supercon2.csv")
print("indist_off cols:", indist_off.columns.tolist())
print(indist_off.head())


def pick_confirmatory(indist_df, model_cols):
    sub = indist_df[indist_df["model"].isin(model_cols)].copy()
    sub = sub.sort_values("R2", ascending=False)
    return sub.iloc[0]["model"], sub


confirm_off, rank_off = pick_confirmatory(indist_off, model_cols)
confirm_s2, rank_s2 = pick_confirmatory(indist_s2, model_cols)
print(f"Confirmatory (training-CV-only) pick: official_to_supercon2 -> {confirm_off}; "
      f"supercon2_to_official -> {confirm_s2}")

exploratory_table = pd.read_csv(models_dir / "v1_subgroup_family_bootstrap_ci_FIXED.csv") \
    if (models_dir / "v1_subgroup_family_bootstrap_ci_FIXED.csv").exists() else None

confirm_vs_explore = {}
for name, df_test, novel, clean, confirm_model, explore_model in [
        ("official_to_supercon2", preds_o2s, novel_mask_s2, clean_mask_o2s, confirm_off, HEADLINE_BEST["official_to_supercon2"]),
        ("supercon2_to_official", preds_s2o, novel_mask_off, clean_mask_s2o, confirm_s2, HEADLINE_BEST["supercon2_to_official"])]:
    groups = s2_df["reference_doi"].values if name == "official_to_supercon2" else off_df["reference_number"].values
    # exploratory: best model on the (audited) external test set itself
    exp_pt, exp_lo, exp_hi, _ = source_bootstrap_r2(
        df_test.loc[clean, "y_true"], df_test.loc[clean, explore_model], groups[clean])
    # confirmatory: training-side-only pick, evaluated once, same audited test rows
    conf_pt, conf_lo, conf_hi, _ = source_bootstrap_r2(
        df_test.loc[clean, "y_true"], df_test.loc[clean, confirm_model], groups[clean])
    confirm_vs_explore[name] = {
        "exploratory_model": explore_model, "exploratory_R2": exp_pt,
        "exploratory_CI": [exp_lo, exp_hi],
        "confirmatory_model": confirm_model, "confirmatory_R2": conf_pt,
        "confirmatory_CI": [conf_lo, conf_hi],
        "same_model": explore_model == confirm_model,
        "n_test": int(clean.sum()),
    }
results["confirmatory_vs_exploratory"] = confirm_vs_explore
rank_off.to_csv(models_dir / "v1_training_side_cv_ranking_official.csv", index=False)
rank_s2.to_csv(models_dir / "v1_training_side_cv_ranking_supercon2.csv", index=False)
print(json.dumps(confirm_vs_explore, indent=2))

# =====================================================================
# ITEM 3: composition-grouped and composition-series-grouped CV ladder
# =====================================================================
def fit_predict(model_name, X_tr, y_tr, X_te):
    scaler = StandardScaler().fit(X_tr)
    X_tr_s, X_te_s = scaler.transform(X_tr), scaler.transform(X_te)
    if model_name == "ExtraTrees":
        m = ExtraTreesRegressor(n_estimators=300, random_state=0, n_jobs=-1)
    elif model_name == "CatBoost":
        from catboost import CatBoostRegressor
        m = CatBoostRegressor(iterations=500, depth=6, learning_rate=0.05, random_state=0, verbose=False)
    else:
        raise ValueError(model_name)
    m.fit(X_tr_s, y_tr)
    return m.predict(X_te_s)


LADDER_CONFIGS = {
    "official": dict(X=X_off, y=y_off, df=off_df, model="ExtraTrees"),
    "supercon2": dict(X=X_s2, y=y_s2, df=s2_df, model="CatBoost"),
}
ladder_rows = []
for db_label, cfg in LADDER_CONFIGS.items():
    X, y, df, model_name = cfg["X"], cfg["y"], cfg["df"], cfg["model"]
    comp_groups = df["reduced_formula"].astype(str).values
    series_groups = df["element_set"].astype(str).values
    for gran_name, groups in [("composition_grouped", comp_groups),
                               ("composition_series_grouped", series_groups)]:
        n_unique = len(np.unique(groups))
        n_splits = min(5, n_unique)
        gkf = GroupKFold(n_splits=n_splits)
        fold_r2 = []
        for tr_idx, te_idx in gkf.split(X, y, groups=groups):
            pred = fit_predict(model_name, X[tr_idx], y[tr_idx], X[te_idx])
            fold_r2.append(r2(y[te_idx], pred))
        ladder_rows.append(dict(database=db_label, model=model_name, granularity=gran_name,
                                 r2_mean=float(np.mean(fold_r2)), r2_std=float(np.std(fold_r2)),
                                 n_folds=n_splits, n_unique_groups=int(n_unique)))
        print(f"{db_label} {gran_name}: R2 = {np.mean(fold_r2):.3f} +/- {np.std(fold_r2):.3f} "
              f"({n_unique} unique groups, {n_splits} folds)")

ladder_df = pd.DataFrame(ladder_rows)
ladder_df.to_csv(models_dir / "v1_composition_series_leakage_ladder.csv", index=False)
results["composition_series_ladder"] = ladder_rows

# =====================================================================
# ITEM 4: bias-variance decomposition rerun on the audited novel subset
# =====================================================================
def fit_lgb(X_tr, y_tr, seed=0):
    m = lgb.LGBMRegressor(n_estimators=200, max_depth=6, learning_rate=0.05, random_state=seed,
                           n_jobs=-1, verbosity=-1, min_child_samples=5)
    m.fit(X_tr, y_tr)
    return m


def bias_variance(X_train, y_train, X_test, y_test, n_boot=50, seed0=0):
    scaler = StandardScaler().fit(X_train)
    X_tr_full = scaler.transform(X_train)
    X_te = scaler.transform(X_test)
    boot_preds = np.zeros((n_boot, len(y_test)))
    rng = np.random.default_rng(seed0)
    for b in range(n_boot):
        idx = rng.choice(len(y_train), size=len(y_train), replace=True)
        m = fit_lgb(X_tr_full[idx], y_train[idx], seed=b)
        boot_preds[b] = m.predict(X_te)
    mean_pred = boot_preds.mean(axis=0)
    bias_sq = float(np.mean((mean_pred - y_test) ** 2))
    variance = float(np.mean(boot_preds.var(axis=0)))
    total_mse = float(np.mean((boot_preds - y_test[None, :]) ** 2))
    return dict(bias_squared=bias_sq, variance=variance, total_MSE=total_mse,
                variance_over_bias=variance / bias_sq if bias_sq > 0 else np.nan)


bv_audited = {}
bv_audited["official_to_supercon2"] = bias_variance(X_off, y_off, X_s2[clean_mask_o2s], y_s2[clean_mask_o2s])
bv_audited["official_to_supercon2"]["n_test"] = int(clean_mask_o2s.sum())
bv_audited["supercon2_to_official"] = bias_variance(X_s2, y_s2, X_off[clean_mask_s2o], y_off[clean_mask_s2o])
bv_audited["supercon2_to_official"]["n_test"] = int(clean_mask_s2o.sum())
# also keep pre-audit numbers alongside for direct comparison
bv_preaudit_raw = json.load(open(models_dir / "bias_variance_decomposition.json"))
results["bias_variance_audited"] = bv_audited
results["bias_variance_preaudit_for_comparison"] = bv_preaudit_raw
with open(models_dir / "v1_bias_variance_audited.json", "w") as f:
    json.dump(bv_audited, f, indent=2)
print("Bias-variance (audited novel subset):", json.dumps(bv_audited, indent=2))

# =====================================================================
# ITEM 5: Williams AD leverage-only vs. residual-only disaggregation
# =====================================================================
def williams_disagg(X_train, X_test_novel, y_test_novel, y_pred_novel, label):
    scaler = StandardScaler().fit(X_train)
    X_tr_std, X_te_std = scaler.transform(X_train), scaler.transform(X_test_novel)
    XtX_inv = np.linalg.pinv(X_tr_std.T @ X_tr_std)
    leverage = np.einsum("ij,jk,ik->i", X_te_std, XtX_inv, X_te_std)
    n_tr, p_ = X_tr_std.shape[0], X_tr_std.shape[1]
    h_star = 3 * p_ / n_tr
    resid = y_test_novel - y_pred_novel
    std_resid = (resid - resid.mean()) / (resid.std() if resid.std() > 0 else 1.0)
    leverage_flag = leverage > h_star
    residual_flag = np.abs(std_resid) > 3
    n = len(leverage)
    return dict(direction=label, h_star=float(h_star), n_total=int(n),
                n_leverage_only=int((leverage_flag & ~residual_flag).sum()),
                n_residual_only=int((residual_flag & ~leverage_flag).sum()),
                n_both=int((leverage_flag & residual_flag).sum()),
                n_either=int((leverage_flag | residual_flag).sum()),
                frac_leverage_only=float((leverage_flag & ~residual_flag).mean()),
                frac_residual_only=float((residual_flag & ~leverage_flag).mean()),
                frac_both=float((leverage_flag & residual_flag).mean()),
                frac_outside_AD_either=float((leverage_flag | residual_flag).mean()))


best_o2s_col = HEADLINE_BEST["official_to_supercon2"]
best_s2o_col = HEADLINE_BEST["supercon2_to_official"]
williams_rows = [
    williams_disagg(X_off, X_s2[novel_mask_s2], y_s2[novel_mask_s2],
                     preds_o2s[best_o2s_col].values[novel_mask_s2], "official_to_supercon2"),
    williams_disagg(X_s2, X_off[novel_mask_off], y_off[novel_mask_off],
                     preds_s2o[best_s2o_col].values[novel_mask_off], "supercon2_to_official"),
]
williams_df = pd.DataFrame(williams_rows)
williams_df.to_csv(models_dir / "v1_williams_ad_disaggregated.csv", index=False)
results["williams_ad_disaggregated"] = williams_rows
print(williams_df.to_string(index=False))

# =====================================================================
# ITEM 6: Sobol with bootstrap CI + composition-constrained sampling
# =====================================================================
def sobol_once(surrogate, X_tr, feat_cols, n_sobol, rng, constrained=False):
    if constrained:
        # whole-row resampling: preserves real inter-descriptor correlation
        idxA = rng.choice(X_tr.shape[0], size=n_sobol, replace=True)
        idxB = rng.choice(X_tr.shape[0], size=n_sobol, replace=True)
        A, B = X_tr[idxA].copy(), X_tr[idxB].copy()
    else:
        A = np.column_stack([rng.choice(X_tr[:, j], size=n_sobol, replace=True) for j in range(X_tr.shape[1])])
        B = np.column_stack([rng.choice(X_tr[:, j], size=n_sobol, replace=True) for j in range(X_tr.shape[1])])
    fA, fB = surrogate.predict(A), surrogate.predict(B)
    var_y = np.var(np.concatenate([fA, fB]))
    S1, ST = [], []
    for j in range(X_tr.shape[1]):
        AB_j = A.copy(); AB_j[:, j] = B[:, j]
        f_ABj = surrogate.predict(AB_j)
        S1.append(np.mean(fB * (f_ABj - fA)) / var_y if var_y > 0 else np.nan)
        ST.append(0.5 * np.mean((fA - f_ABj) ** 2) / var_y if var_y > 0 else np.nan)
    return np.array(S1), np.array(ST)


sobol_ci_rows = []
DIRECTIONS = {"official_to_supercon2": (X_off, y_off), "supercon2_to_official": (X_s2, y_s2)}
for label, (X_tr_raw, y_tr) in DIRECTIONS.items():
    scaler = StandardScaler().fit(X_tr_raw)
    X_tr = scaler.transform(X_tr_raw)
    surrogate = fit_lgb(X_tr, y_tr)
    N_SOBOL = 1024
    N_REPL = 15  # Monte-Carlo replicate estimates for bootstrap CI on the estimator
    rng_ind = np.random.default_rng(1)
    rng_con = np.random.default_rng(2)
    S1_reps, ST_reps = [], []
    S1_con_reps, ST_con_reps = [], []
    for r_ in range(N_REPL):
        s1, st = sobol_once(surrogate, X_tr, feat_cols, N_SOBOL, rng_ind, constrained=False)
        S1_reps.append(s1); ST_reps.append(st)
        s1c, stc = sobol_once(surrogate, X_tr, feat_cols, N_SOBOL, rng_con, constrained=True)
        S1_con_reps.append(s1c); ST_con_reps.append(stc)
    S1_reps, ST_reps = np.array(S1_reps), np.array(ST_reps)
    S1_con_reps, ST_con_reps = np.array(S1_con_reps), np.array(ST_con_reps)
    for j, feat in enumerate(feat_cols):
        sobol_ci_rows.append(dict(
            direction=label, feature=feat,
            S1_mean=float(S1_reps[:, j].mean()), S1_lo=float(np.percentile(S1_reps[:, j], 2.5)),
            S1_hi=float(np.percentile(S1_reps[:, j], 97.5)),
            ST_mean=float(ST_reps[:, j].mean()), ST_lo=float(np.percentile(ST_reps[:, j], 2.5)),
            ST_hi=float(np.percentile(ST_reps[:, j], 97.5)),
            ST_constrained_mean=float(ST_con_reps[:, j].mean()),
            ST_constrained_lo=float(np.percentile(ST_con_reps[:, j], 2.5)),
            ST_constrained_hi=float(np.percentile(ST_con_reps[:, j], 97.5)),
        ))
    print(f"{label}: Sobol with CI done ({N_REPL} MC replicates, independent-column vs. "
          f"row-resampled/constrained sampling)")

sobol_ci_df = pd.DataFrame(sobol_ci_rows).sort_values(["direction", "ST_mean"], ascending=[True, False])
sobol_ci_df.to_csv(models_dir / "v1_sobol_with_ci.csv", index=False)
top_report = sobol_ci_df.groupby("direction").head(8)
results["sobol_top_with_ci"] = top_report.to_dict("records")
print(top_report.to_string(index=False))

# correlation between independent-sampling ST and constrained-sampling ST,
# per direction -- the direct, quantitative answer to "how much does
# correlated-Magpie-descriptor structure change the Sobol ranking"
from scipy.stats import spearmanr
sobol_corr = {}
for label in DIRECTIONS:
    sub = sobol_ci_df[sobol_ci_df["direction"] == label]
    rho, pval = spearmanr(sub["ST_mean"], sub["ST_constrained_mean"])
    sobol_corr[label] = {"spearman_rho_independent_vs_constrained": float(rho), "p_value": float(pval)}
results["sobol_independent_vs_constrained_agreement"] = sobol_corr
print(json.dumps(sobol_corr, indent=2))

with open(models_dir / "v1_remaining_items_results_partI.json", "w") as f:
    json.dump(results, f, indent=2, default=str)
print("\n=== Part I (items 2,3,4,5,6) complete. Continuing to items 7,8,9 below. ===")

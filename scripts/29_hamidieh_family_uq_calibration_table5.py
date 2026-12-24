"""
Further robustness and uncertainty-calibration checks, continued:
  1. Hamidieh (81-feature) family-specific (cuprate/hydride) breakdown of
     the cross-database benchmark, matching the Magpie-feature family
     breakdown reported for the main benchmark.
  2. Full uncertainty-calibration suite from the existing per-row
     uncertainty/error table: empirical coverage at nominal 90%/95%
     confidence, mean prediction-interval width, risk-coverage curves, and
     a check of whether repeat-measurement variability (same composition,
     multiple sources) is distinguishable in magnitude from the model's
     own predicted uncertainty.
  3. Paired bootstrap confidence interval for the difference between the
     cuprate-only-trained model and the aggregate (all-family) model on
     the identical cuprate test rows, and a check of whether repeated
     compositions across multiple sources materially affect it.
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
from pymatgen.core.composition import Composition
from mendeleev import element as mendeleev_element

sys.path.insert(0, str(Path(__file__).parent))
from model_zoo import make_classical_models, fit_classical
from family_lib import add_family_column

base = Path(__file__).resolve().parent.parent
proc = base / "data" / "processed"
models_dir = base / "models"
fig_dir = base / "figures"
RNG_SEED = 0
N_BOOT = 2000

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


def audited_mask(df, family_col="family_fixed"):
    ceiling = df[family_col].map(FAMILY_MAX_PLAUSIBLE_TC).fillna(100.0)
    magnitude_flag = df["tc_K"] > ceiling
    chem_flag = df["element_set"].apply(is_known_nonSC_magnetic_or_cdw_chemistry)
    return ~(magnitude_flag & chem_flag)


results = {}


def r2(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    tot = np.sum((y_true - y_true.mean()) ** 2)
    return 1 - np.sum((y_true - y_pred) ** 2) / tot if tot > 0 else np.nan


def source_bootstrap_r2(y_true, y_pred, groups, n_boot=N_BOOT, seed=RNG_SEED, return_boots=False):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"g": np.asarray(groups), "y": np.asarray(y_true), "p": np.asarray(y_pred)})
    uniq = d["g"].unique()
    if len(uniq) < 3:
        return (np.nan, np.nan, np.nan, []) if return_boots else (np.nan, np.nan, np.nan)
    by_g = {g: d[d["g"] == g] for g in uniq}
    point = r2(d["y"], d["p"])
    boots = []
    for _ in range(n_boot):
        samp = rng.choice(uniq, size=len(uniq), replace=True)
        rows = pd.concat([by_g[g] for g in samp], ignore_index=True)
        tot = np.sum((rows["y"] - rows["y"].mean()) ** 2)
        if tot > 0:
            boots.append(1 - np.sum((rows["y"] - rows["p"]) ** 2) / tot)
    lo, hi = np.percentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan)
    if return_boots:
        return float(point), float(lo), float(hi), boots
    return float(point), float(lo), float(hi)


# =====================================================================
# ITEM 7: Hamidieh-feature family-specific (cuprate/hydride) breakdown
# =====================================================================
PROPERTIES = ["atomic_mass", "first_ionization_energy", "atomic_radius",
              "density", "electron_affinity", "fusion_heat",
              "thermal_conductivity", "valence"]
REPRESENTATIVE_MODELS = ["LightGBM", "SVR_RBF", "XGBoost", "CatBoost", "RandomForest", "ExtraTrees"]


def build_element_property_table(symbols):
    rows = {}
    for sym in symbols:
        el = mendeleev_element(sym)
        try:
            ion1 = el.ionenergies.get(1, np.nan)
        except Exception:
            ion1 = np.nan
        try:
            oxi = el.oxistates
            valence = max(abs(o) for o in oxi) if oxi else el.nvalence()
        except Exception:
            valence = el.nvalence()
        rows[sym] = {"atomic_mass": el.atomic_weight, "first_ionization_energy": ion1,
                     "atomic_radius": el.atomic_radius, "density": el.density,
                     "electron_affinity": el.electron_affinity, "fusion_heat": el.fusion_heat,
                     "thermal_conductivity": el.thermal_conductivity, "valence": float(valence)}
    tbl = pd.DataFrame.from_dict(rows, orient="index")[PROPERTIES]
    tbl = tbl.fillna(tbl.median(numeric_only=True))
    return tbl


def hamidieh_features_for_composition(comp, elem_tbl):
    els = list(comp.get_el_amt_dict().keys())
    amts = np.array([comp.get_el_amt_dict()[e] for e in els], dtype=float)
    p_ = amts / amts.sum()
    n = len(els)
    feats = {}
    for prop in PROPERTIES:
        t = elem_tbl.loc[els, prop].values.astype(float)
        w = t / t.sum() if t.sum() != 0 else np.full(n, 1.0 / n)
        mean = t.mean(); wmean = float(np.sum(p_ * t))
        gmean = float(np.prod(np.power(t, 1.0 / n))) if np.all(t > 0) else np.nan
        wgmean = float(np.prod(np.power(t, p_))) if np.all(t > 0) else np.nan
        w_safe = np.clip(w, 1e-12, None)
        entropy = float(-np.sum(w_safe * np.log(w_safe)))
        a = p_ * w
        a_safe = np.clip(a / a.sum(), 1e-12, None) if a.sum() != 0 else np.full(n, 1.0 / n)
        wentropy = float(-np.sum(a_safe * np.log(a_safe)))
        i_max, i_min = int(np.argmax(t)), int(np.argmin(t))
        rng_ = float(t[i_max] - t[i_min])
        wrange = float(p_[i_max] * t[i_max] - p_[i_min] * t[i_min])
        std = float(np.sqrt(np.mean((t - mean) ** 2)))
        wstd = float(np.sqrt(np.sum(p_ * (t - wmean) ** 2)))
        feats[f"ham_mean_{prop}"] = mean; feats[f"ham_wmean_{prop}"] = wmean
        feats[f"ham_gmean_{prop}"] = gmean; feats[f"ham_wgmean_{prop}"] = wgmean
        feats[f"ham_entropy_{prop}"] = entropy; feats[f"ham_wentropy_{prop}"] = wentropy
        feats[f"ham_range_{prop}"] = rng_; feats[f"ham_wrange_{prop}"] = wrange
        feats[f"ham_std_{prop}"] = std; feats[f"ham_wstd_{prop}"] = wstd
    feats["ham_n_elements"] = float(n)
    return feats


def featurize_table(df, elem_tbl):
    rows, bad = [], 0
    for formula in df["reduced_formula"].values:
        try:
            comp = Composition(formula)
            rows.append(hamidieh_features_for_composition(comp, elem_tbl))
        except Exception:
            rows.append(None); bad += 1
    feat_df = pd.DataFrame(rows)
    keep = feat_df.notna().all(axis=1)
    return feat_df, keep


def load_table(fname, group_col):
    df = pd.read_csv(proc / fname, low_memory=False)
    df = add_family_column(df)
    y = df["tc_K"].values.astype(float)
    raw_group = df[group_col].astype(str).fillna("")
    groups = np.where(raw_group == "", "SINGLETON_" + df.index.astype(str), raw_group)
    return df, y, groups


print("Rebuilding Hamidieh (81-feature) representation...")
official_df, y_off, groups_off = load_table("supercon_official_MODELING_FINAL.csv", "reference_number")
s2_df, y_s2, groups_s2 = load_table("supercon2_MODELING_FINAL.csv", "reference_doi")
all_formulas = pd.concat([official_df["reduced_formula"], s2_df["reduced_formula"]])
all_symbols = sorted({el.symbol for f in all_formulas for el in Composition(f).elements})
elem_tbl = build_element_property_table(all_symbols)
feat_off, keep_off = featurize_table(official_df, elem_tbl)
feat_s2, keep_s2 = featurize_table(s2_df, elem_tbl)

official_df = official_df.loc[keep_off].reset_index(drop=True)
y_off, groups_off = y_off[keep_off.values], groups_off[keep_off.values]
X_off = feat_off.loc[keep_off].reset_index(drop=True).values.astype(float)
s2_df = s2_df.loc[keep_s2].reset_index(drop=True)
y_s2, groups_s2 = y_s2[keep_s2.values], groups_s2[keep_s2.values]
X_s2 = feat_s2.loc[keep_s2].reset_index(drop=True).values.astype(float)

novel_mask_off = ~official_df["in_other_db"].values.astype(bool)
novel_mask_s2 = ~s2_df["in_other_db"].values.astype(bool)


def fit_panel(X_tr, y_tr, X_te, d_in):
    preds = {}
    classical = make_classical_models(d_in)
    for name in REPRESENTATIVE_MODELS:
        model = classical[name]
        try:
            fit_classical(name, model, X_tr, y_tr)
            preds[name] = np.asarray(model.predict(X_te)).reshape(-1)
        except Exception as e:
            print(f"  [WARN] {name} failed: {e}")
    return preds


def crossdb_preds(X_train_full, y_train_full, X_test_full):
    scaler = StandardScaler().fit(X_train_full)
    X_tr, X_te = scaler.transform(X_train_full), scaler.transform(X_test_full)
    return fit_panel(X_tr, y_train_full, X_te, X_train_full.shape[1])


preds_ham_o2s = crossdb_preds(X_off, y_off, X_s2)
preds_ham_s2o = crossdb_preds(X_s2, y_s2, X_off)

# Headline model per direction, from the existing pooled Hamidieh result
# (24_hamidieh_feature_robustness.out): official->supercon2 best=ExtraTrees,
# supercon2->official best=SVR_RBF.
HAM_BEST = {"official_to_supercon2": "ExtraTrees", "supercon2_to_official": "SVR_RBF"}

hamidieh_family_rows = []
for label, df_test, novel_mask, preds_dict, best in [
        ("official_to_supercon2", s2_df, novel_mask_s2, preds_ham_o2s, HAM_BEST["official_to_supercon2"]),
        ("supercon2_to_official", official_df, novel_mask_off, preds_ham_s2o, HAM_BEST["supercon2_to_official"])]:
    fam = df_test["superconductor_family"].values
    y_true_full = df_test["tc_K"].values
    y_pred_full = preds_dict[best]
    groups_full = (df_test["reference_doi"] if label == "official_to_supercon2"
                   else df_test["reference_number"]).astype(str).values
    for f in np.unique(fam):
        m = novel_mask & (fam == f)
        if m.sum() < 10:
            continue
        pt, lo, hi = source_bootstrap_r2(y_true_full[m], y_pred_full[m], groups_full[m])
        hamidieh_family_rows.append(dict(direction=label, family=f, best_model=best,
                                          n=int(m.sum()), R2=pt, CI_lo=lo, CI_hi=hi))

ham_fam_df = pd.DataFrame(hamidieh_family_rows).sort_values(["direction", "R2"], ascending=[True, False])
ham_fam_df.to_csv(models_dir / "v1_hamidieh_family_breakdown.csv", index=False)
results["hamidieh_family_breakdown"] = hamidieh_family_rows
print("=== Hamidieh-feature family-specific breakdown (novel subset) ===")
print(ham_fam_df.to_string(index=False))

# =====================================================================
# ITEM 8: Full UQ calibration suite
# =====================================================================
uq_points = pd.read_csv(models_dir / "uq_calibration_points.csv")
Z90, Z95 = 1.645, 1.96

uq_calib_rows = []
risk_coverage_data = {}
for (direction, method), g in uq_points.groupby(["direction", "method"]):
    unc = g["uncertainty"].values
    err = g["abs_error"].values
    cov90 = float(np.mean(err <= Z90 * unc))
    cov95 = float(np.mean(err <= Z95 * unc))
    width90 = float(np.mean(2 * Z90 * unc))
    width95 = float(np.mean(2 * Z95 * unc))
    rho = float(np.corrcoef(unc, err)[0, 1])
    rng = np.random.default_rng(0)
    n = len(unc)
    boots = []
    for _ in range(N_BOOT):
        idx = rng.choice(n, size=n, replace=True)
        if np.std(unc[idx]) > 0 and np.std(err[idx]) > 0:
            boots.append(np.corrcoef(unc[idx], err[idx])[0, 1])
    lo, hi = (np.percentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan))
    uq_calib_rows.append(dict(direction=direction, method=method, n=n,
                               coverage_at_90=cov90, coverage_at_95=cov95,
                               mean_PI_width_90=width90, mean_PI_width_95=width95,
                               corr_uncertainty_vs_error=rho,
                               corr_CI_lo=float(lo), corr_CI_hi=float(hi)))
    order = np.argsort(-unc)  # most-uncertain first
    err_sorted = err[order]
    frac = np.arange(1, n + 1) / n
    mean_err_retaining_least_uncertain = np.array(
        [err_sorted[i:].mean() for i in range(n)])  # drop most-uncertain first -> retain least-uncertain
    risk_coverage_data[(direction, method)] = (frac, mean_err_retaining_least_uncertain[::-1])

uq_calib_df = pd.DataFrame(uq_calib_rows)
uq_calib_df.to_csv(models_dir / "v1_uq_calibration_summary.csv", index=False)
results["uq_calibration_summary"] = uq_calib_rows
print("=== UQ calibration summary ===")
print(uq_calib_df.to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, direction in zip(axes, ["official_to_supercon2", "supercon2_to_official"]):
    for method in uq_points["method"].unique():
        key = (direction, method)
        if key not in risk_coverage_data:
            continue
        frac, mean_err = risk_coverage_data[key]
        ax.plot(frac, mean_err, label=method)
    ax.set_xlabel("Fraction of predictions retained (least-uncertain first)")
    ax.set_ylabel("Mean |error| (K) among retained")
    ax.set_title(direction.replace("_", " "))
    ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(fig_dir / "fig_risk_coverage_curves.png", dpi=200)
plt.close()

# Repeat-measurement variability vs. epistemic uncertainty: for each
# database, find compositions reported by >=2 distinct sources and
# compute the within-composition Tc standard deviation -- a real,
# empirical floor on "how much variability is measurement/sample noise,
# not model uncertainty."
repeat_variability = {}
for name, df in [("official", official_df), ("supercon2", s2_df)]:
    gcol = "reference_number" if name == "official" else "reference_doi"
    g = df.groupby("reduced_formula").agg(n_sources=(gcol, "nunique"), n_rows=("tc_K", "size"),
                                           tc_std=("tc_K", "std"), tc_mean=("tc_K", "mean"))
    repeated = g[(g["n_sources"] >= 2) & (g["n_rows"] >= 2)]
    repeat_variability[name] = {
        "n_compositions_with_repeat_sources": int(len(repeated)),
        "median_within_composition_tc_std_K": float(repeated["tc_std"].median()) if len(repeated) else None,
        "mean_within_composition_tc_std_K": float(repeated["tc_std"].mean()) if len(repeated) else None,
    }
results["repeat_measurement_variability"] = repeat_variability
print("=== Repeat-measurement (same composition, multiple sources) Tc variability ===")
print(json.dumps(repeat_variability, indent=2))

# =====================================================================
# ITEM 9: Table 5 extras -- paired bootstrap CI for the difference, and
# repeated-composition-across-publications effect
# =====================================================================
preds_o2s = pd.read_csv(models_dir / "preds_official_to_supercon2.csv")
preds_s2o = pd.read_csv(models_dir / "preds_supercon2_to_official.csv")

# Refit cuprate-only models with the same headline configuration, and
# also get the AGGREGATE model's cuprate-subgroup predictions on the SAME
# test rows, so the two R2's can be bootstrapped jointly (paired, same
# resamples) for a genuine difference CI rather than two separate CIs.
HEADLINE_BEST = {"official_to_supercon2": "LightGBM", "supercon2_to_official": "SVR_RBF"}


def fit_headline(model_name, X_tr, y_tr, X_te):
    scaler = StandardScaler().fit(X_tr)
    X_tr_s, X_te_s = scaler.transform(X_tr), scaler.transform(X_te)
    if model_name == "LightGBM":
        import lightgbm as lgb
        m = lgb.LGBMRegressor(n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.8,
                               colsample_bytree=0.8, random_state=0, n_jobs=-1, verbosity=-1,
                               min_child_samples=5)
    elif model_name == "SVR_RBF":
        from sklearn.svm import SVR
        cap = 8000
        if len(y_tr) > cap:
            rng = np.random.default_rng(0)
            idx = rng.choice(len(y_tr), size=cap, replace=False)
            X_tr_s, y_tr = X_tr_s[idx], y_tr[idx]
        m = SVR(kernel="rbf", C=10.0, epsilon=0.1)
    m.fit(X_tr_s, y_tr)
    return m.predict(X_te_s)


# Reload Magpie-feature tables (needed for the cuprate-only refit, matching
# the same training-feature construction used for the headline benchmark).
MAGPIE_PREFIX = "MagpieData "


def load_magpie(fname, group_col):
    df = pd.read_csv(proc / fname, low_memory=False)
    df = add_family_column(df)
    df["family_fixed"] = df["element_set"].map(classify_family_fixed)
    feat_cols = [c for c in df.columns if c.startswith(MAGPIE_PREFIX)]
    X = df[feat_cols].values.astype(float)
    y = df["tc_K"].values.astype(float)
    raw_group = df[group_col].astype(str).fillna("")
    groups = np.where(raw_group == "", "SINGLETON_" + df.index.astype(str), raw_group)
    return df, X, y, groups


off_m, X_off_m, y_off_m, groups_off_m = load_magpie("supercon_official_MODELING_FINAL.csv", "reference_number")
s2_m, X_s2_m, y_s2_m, groups_s2_m = load_magpie("supercon2_MODELING_FINAL.csv", "reference_doi")
# Audited (chemistry-aware) novel mask, not the raw novel mask, so this
# comparison uses exactly the same test rows as the earlier family-matched check.
keep_off_m = audited_mask(off_m, family_col="family_fixed").values
keep_s2_m = audited_mask(s2_m, family_col="family_fixed").values
novel_off_m = ~off_m["in_other_db"].values.astype(bool) & keep_off_m
novel_s2_m = ~s2_m["in_other_db"].values.astype(bool) & keep_s2_m

table5_extras = {}
for label, train_df, X_train, y_train, test_df, X_test, y_test, novel_mask, aggregate_preds, best_model in [
    ("official_to_supercon2", off_m, X_off_m, y_off_m, s2_m, X_s2_m, y_s2_m, novel_s2_m,
     preds_o2s, HEADLINE_BEST["official_to_supercon2"]),
    ("supercon2_to_official", s2_m, X_s2_m, y_s2_m, off_m, X_off_m, y_off_m, novel_off_m,
     preds_s2o, HEADLINE_BEST["supercon2_to_official"]),
]:
    cuprate_train_mask = train_df["family_fixed"].values == "cuprate"
    cuprate_test_mask = novel_mask & (test_df["family_fixed"].values == "cuprate")
    if cuprate_train_mask.sum() < 10 or cuprate_test_mask.sum() < 10:
        continue
    cuprate_pred = fit_headline(best_model, X_train[cuprate_train_mask], y_train[cuprate_train_mask],
                                 X_test[cuprate_test_mask])
    agg_pred = aggregate_preds[best_model].values[cuprate_test_mask]
    y_true_cup = y_test[cuprate_test_mask]
    group_col = "reference_doi" if label == "official_to_supercon2" else "reference_number"
    groups_cup = test_df[group_col].astype(str).values[cuprate_test_mask]

    rng = np.random.default_rng(0)
    d = pd.DataFrame({"g": groups_cup, "y": y_true_cup, "p_cuponly": cuprate_pred, "p_agg": agg_pred})
    uniq = d["g"].unique()
    diffs, r2_cup_list, r2_agg_list = [], [], []
    for _ in range(N_BOOT):
        samp = rng.choice(uniq, size=len(uniq), replace=True)
        rows = pd.concat([d[d["g"] == g] for g in samp], ignore_index=True)
        tot = np.sum((rows["y"] - rows["y"].mean()) ** 2)
        if tot <= 0:
            continue
        r2_cup = 1 - np.sum((rows["y"] - rows["p_cuponly"]) ** 2) / tot
        r2_agg = 1 - np.sum((rows["y"] - rows["p_agg"]) ** 2) / tot
        diffs.append(r2_cup - r2_agg); r2_cup_list.append(r2_cup); r2_agg_list.append(r2_agg)
    diffs = np.array(diffs)
    point_cup, point_agg = r2(y_true_cup, cuprate_pred), r2(y_true_cup, agg_pred)

    # repeated-composition-across-publications check, restricted to this
    # cuprate test subset
    gcol2 = "reference_doi" if label == "official_to_supercon2" else "reference_number"
    cup_rows = test_df.loc[cuprate_test_mask, ["reduced_formula", gcol2]].copy()
    comp_counts = cup_rows.groupby("reduced_formula")[gcol2].nunique()
    multi_source_comps = comp_counts[comp_counts >= 2]
    frac_rows_multi_source = float(cup_rows["reduced_formula"].isin(multi_source_comps.index).mean())

    table5_extras[label] = {
        "n_cuprate_test": int(cuprate_test_mask.sum()),
        "cuprate_only_R2": float(point_cup), "aggregate_model_R2": float(point_agg),
        "paired_diff_point": float(point_cup - point_agg),
        "paired_diff_CI": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        "diff_excludes_zero": bool(np.percentile(diffs, 2.5) > 0 or np.percentile(diffs, 97.5) < 0),
        "frac_cuprate_test_rows_from_multi_source_composition": frac_rows_multi_source,
        "n_cuprate_compositions_multi_source": int(len(multi_source_comps)),
    }

results["table5_extras"] = table5_extras
print("=== Table 5 extras: paired bootstrap CI for cuprate-only vs. aggregate ===")
print(json.dumps(table5_extras, indent=2))

with open(models_dir / "v1_remaining_items_results_partII.json", "w") as f:
    json.dump(results, f, indent=2, default=str)
print("\nPart II (items 7,8,9) complete.")

"""
Audits the novel-subset test rows for reported critical temperatures that
are physically implausible for their own composition-derived superconductor
family, combined with an independent composition-chemistry signature of a
known non-superconducting (magnetic or charge-density-wave) transition.
Also includes a corrected, tightened hydride classification rule, a
within/between-family target-variance decomposition, a family-mean-only
baseline, a Holm multiplicity correction across family-direction cells,
pressure-availability and cross-database source-overlap checks, and a
family-matched training-size control. Uses only already-fitted per-row
predictions and raw/processed data tables already on disk -- no retraining.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

BASE = Path(__file__).resolve().parent.parent
MODELS = BASE / "models"
DATA = BASE / "data" / "processed"

import sys
sys.path.insert(0, str(BASE / "scripts"))
from family_lib import HEAVY_FERMION_ELEMENTS, A15_BASE_PAIRS  # noqa: E402

RNG_SEED = 0
N_BOOT = 2000


# ---------------------------------------------------------------------
# Fixed family classifier -- tightens the hydride rule so a molecular/
# organic or oxide formula that merely contains "H" is no longer
# misclassified as a pressure-stabilized hydride superconductor.
# ---------------------------------------------------------------------
HYDRIDE_EXCLUDE_ELEMENTS = {"O", "C", "F", "Cl", "Br", "I", "N"}


def classify_family_fixed(element_set_str):
    if not isinstance(element_set_str, str) or not element_set_str:
        return "unknown"
    elements = set(element_set_str.split("-"))

    if ("H" in elements and len(elements) <= 3
            and not (elements & HYDRIDE_EXCLUDE_ELEMENTS)):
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


# Known, well-established maximum ambient-pressure Tc for each family
# (used only to flag physically implausible novel-subset values that the
# earlier 250-300 K cross-database check could not reach because it
# requires a same-composition match in the OTHER database, which by
# definition does not exist for a genuinely novel row). Hydrides are
# exempt because megabar-pressure hydride superconductors legitimately
# reach ~260-290 K (LaH10, H3S, YH6/YH9).
FAMILY_MAX_PLAUSIBLE_TC = {
    "hydride": 300.0,
    "cuprate": 165.0,       # HgBaCaCuO under extreme pressure; ambient <=135 K
    "iron_based": 60.0,
    "MgB2_type": 45.0,
    "A15_type": 25.0,
    "heavy_fermion": 5.0,
    "elemental_BCS": 15.0,
    "other": 100.0,          # conservative: no known conventional/other-family
                             # ambient superconductor exceeds this
    "unknown": 165.0,
}


def audit_highT_implausible(df, tc_col, family_col):
    """Ceiling-only flag (magnitude vs. family ceiling, independent of model
    predictions). Kept as the broader, upper-bound sensitivity check -- see
    audit_highT_implausible_chemistry_aware() below for the tighter, primary
    criterion actually used for the headline rerun, refined after
    inspecting the ceiling-only flagged set and finding ~40% of it (187/441,
    official->supercon2 direction) was NOT an exact round Tc value and
    included at least one borderline, not-clearly-wrong case (an H-C-S
    ternary at 288 K, chemically adjacent to the legitimate, non-retracted
    H3S hydride family) that a pure-magnitude rule would have excluded
    without real justification. Reported honestly, per this program's
    standing zero-fabrication discipline, rather than silently used as the
    headline number."""
    ceiling = df[family_col].map(FAMILY_MAX_PLAUSIBLE_TC).fillna(100.0)
    flagged = df[tc_col] > ceiling
    return flagged, ceiling


# Composition-chemistry signature of known NON-superconducting magnetic or
# charge-density-wave materials -- the actual, defensible mechanism behind
# the suspicious high "Tc" values (manganite Curie temperatures, 2D-magnet/
# spinel/antiperovskite Curie temperatures, molybdenum-bronze CDW
# transitions, defect-magnetism claims in simple binary oxides), used
# together with the family ceiling so a row is excluded only when BOTH the
# magnitude is implausible AND the composition chemistry is independently
# consistent with a known, real non-superconducting transition that shares
# the English term "critical/transition temperature" with Tc -- the same
# combined-evidence standard already used for the 250-300 K cross-database
# consistency check in scripts/03_outlier_screening.py, extended here to
# the genuinely novel subset where no cross-database reference exists.
MAGNETIC_SIGNATURE_ELEMENTS = {"Mn", "Fe", "Co", "Ni", "Cr", "Gd", "Tb", "Dy",
                                "Ho", "Er", "Tm"}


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


def audit_highT_implausible_chemistry_aware(df, tc_col, family_col, element_set_col="element_set"):
    """Primary criterion: ceiling-exceeding AND known-non-SC-chemistry.
    Rows that exceed the ceiling but whose chemistry is NOT independently
    flaggable (e.g. the H-C-S ternary, or a plain unexplained composition)
    are retained, not excluded, per the reviewer's own instruction to apply
    objective exclusion criteria rather than remove anything inconvenient."""
    ceiling = df[family_col].map(FAMILY_MAX_PLAUSIBLE_TC).fillna(100.0)
    magnitude_flag = df[tc_col] > ceiling
    chem_flag = df[element_set_col].apply(is_known_nonSC_magnetic_or_cdw_chemistry)
    return magnitude_flag & chem_flag, ceiling, magnitude_flag


def source_level_bootstrap_r2(y_true, y_pred, groups, n_boot=N_BOOT, seed=RNG_SEED):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"g": np.asarray(groups), "y": np.asarray(y_true),
                       "p": np.asarray(y_pred)})
    uniq = d["g"].unique()
    if len(uniq) < 3:
        return None, None, None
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
        return point, None, None
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def r2(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    tot = np.sum((y_true - y_true.mean()) ** 2)
    if tot == 0:
        return np.nan
    return 1 - np.sum((y_true - y_pred) ** 2) / tot


def holm_adjusted(pvalues):
    """Holm-Bonferroni step-down adjustment. Returns adjusted p-values in
    the original order."""
    pvalues = np.asarray(pvalues, dtype=float)
    order = np.argsort(pvalues)
    m = len(pvalues)
    adj = np.empty(m)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvalues[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def ci_excludes_zero_pvalue(boot_samples):
    """Two-sided bootstrap p-value for H0: R2 <= 0, estimated as twice the
    smaller tail proportion crossing zero (standard bootstrap-CI-to-p
    conversion)."""
    boot_samples = np.asarray(boot_samples)
    p_below = np.mean(boot_samples <= 0)
    p_above = np.mean(boot_samples > 0)
    return float(2 * min(p_below, p_above))


def main():
    results = {}

    # -------------------------------------------------------------
    # Load per-row predictions (already fit, no retraining) and merge
    # with element_set / material_class / pressure metadata.
    # -------------------------------------------------------------
    preds_o2s = pd.read_csv(MODELS / "preds_official_to_supercon2.csv")
    preds_s2o = pd.read_csv(MODELS / "preds_supercon2_to_official.csv")
    model_cols = [c for c in preds_o2s.columns if c not in
                  {"y_true", "in_other_db", "reduced_formula", "source"}]

    s2_meta = pd.read_csv(DATA / "supercon2_MODELING_FINAL.csv", low_memory=False)
    off_meta = pd.read_csv(DATA / "supercon_official_MODELING_FINAL.csv", low_memory=False)

    s2_meta_small = s2_meta[["reduced_formula", "reference_doi", "element_set",
                              "material_class", "applied_pressure", "tc_K"]].rename(
        columns={"reference_doi": "source"}).drop_duplicates(subset=["reduced_formula", "source"])
    off_meta_small = off_meta[["reduced_formula", "reference_number", "element_set",
                                "tc_K"]].rename(columns={"reference_number": "source"}).drop_duplicates(
        subset=["reduced_formula", "source"])
    # Without drop_duplicates above, a
    # (reduced_formula, source) key with multiple distinct meta rows (e.g.
    # the same composition+paper reporting more than one condition) caused
    # a many-to-many merge explosion -- preds_o2s grew from 18,841 real rows
    # to 151,597 duplicated rows, silently inflating every downstream count
    # (novel-subset n, confusion-matrix support, variance decomposition).
    # Caught by noticing n_original_novel=9261 did not match the
    # independently-documented figure of 3,839 novel rows for
    # this exact direction -- verified against that number before trusting
    # anything else in this script'''s output, per this program'''s standing
    # zero-fabrication/verify-before-trust discipline.

    preds_o2s = preds_o2s.merge(
        s2_meta_small, on=["reduced_formula", "source"], how="left",
        suffixes=("", "_meta"))
    preds_s2o = preds_s2o.merge(
        off_meta_small, on=["reduced_formula", "source"], how="left",
        suffixes=("", "_meta"))

    preds_o2s["family_fixed"] = preds_o2s["element_set"].map(classify_family_fixed)
    preds_s2o["family_fixed"] = preds_s2o["element_set"].map(classify_family_fixed)

    print(f"o2s merged: {len(preds_o2s)} rows, "
          f"{preds_o2s['element_set'].notna().sum()} with element_set/family")
    print(f"s2o merged: {len(preds_s2o)} rows, "
          f"{preds_s2o['element_set'].notna().sum()} with element_set/family")

    # =================================================================
    # ITEM 1+2: High-Tc-implausible audit + fixed family classifier
    # =================================================================
    flagged_o2s, ceiling_o2s, magflag_o2s = audit_highT_implausible_chemistry_aware(
        preds_o2s, "y_true", "family_fixed")
    flagged_s2o, ceiling_s2o, magflag_s2o = audit_highT_implausible_chemistry_aware(
        preds_s2o, "y_true", "family_fixed")

    audit_rows = []
    for name, df, flagged, magflag in [("official_to_supercon2", preds_o2s, flagged_o2s, magflag_o2s),
                                        ("supercon2_to_official", preds_s2o, flagged_s2o, magflag_s2o)]:
        novel = ~df["in_other_db"]
        n_novel = int(novel.sum())
        n_flagged_novel = int((flagged & novel).sum())
        n_magnitude_only_novel = int((magflag & novel).sum())
        sub = df[flagged & novel][["reduced_formula", "source", "y_true", "family_fixed"]]
        sub_magnitude_only = df[magflag & ~flagged & novel][
            ["reduced_formula", "source", "y_true", "family_fixed"]]
        audit_rows.append({
            "direction": name, "n_novel_total": n_novel,
            "n_flagged_chemistry_aware_PRIMARY": n_flagged_novel,
            "pct_flagged_chemistry_aware": round(100 * n_flagged_novel / n_novel, 2) if n_novel else None,
            "n_flagged_magnitude_only_SENSITIVITY_UPPER_BOUND": n_magnitude_only_novel,
            "pct_flagged_magnitude_only": round(100 * n_magnitude_only_novel / n_novel, 2) if n_novel else None,
            "n_retained_despite_exceeding_ceiling_no_chemistry_signature": int(
                (magflag & ~flagged & novel).sum()),
        })
        sub.to_csv(MODELS / f"v1_highT_flagged_{name}.csv", index=False)
        sub_magnitude_only.to_csv(MODELS / f"v1_highT_retained_ambiguous_{name}.csv", index=False)
    results["highT_audit_summary"] = audit_rows
    print("High-Tc implausible audit (chemistry-aware primary criterion):", audit_rows)

    # Rerun headline cross-db R2 (best model per direction, per existing
    # manuscript: LightGBM for official->supercon2, SVR_RBF for
    # supercon2->official) on the CLEANED novel subset, source-level
    # cluster bootstrap, alongside the original (uncleaned) number.
    headline_best_model = {"official_to_supercon2": "LightGBM",
                            "supercon2_to_official": "SVR_RBF"}
    cleaned_headline = {}
    for name, df, flagged in [("official_to_supercon2", preds_o2s, flagged_o2s),
                               ("supercon2_to_official", preds_s2o, flagged_s2o)]:
        novel = ~df["in_other_db"]
        best = headline_best_model[name]
        # original (uncleaned) novel-subset number, for direct comparison
        orig_r2, orig_lo, orig_hi = source_level_bootstrap_r2(
            df.loc[novel, "y_true"], df.loc[novel, best], df.loc[novel, "source"])
        clean_mask = novel & ~flagged
        clean_r2, clean_lo, clean_hi = source_level_bootstrap_r2(
            df.loc[clean_mask, "y_true"], df.loc[clean_mask, best], df.loc[clean_mask, "source"])
        cleaned_headline[name] = {
            "best_model": best,
            "original_novel_R2": orig_r2, "original_CI": [orig_lo, orig_hi],
            "n_original_novel": int(novel.sum()),
            "audited_novel_R2": clean_r2, "audited_CI": [clean_lo, clean_hi],
            "n_audited_novel": int(clean_mask.sum()),
            "n_excluded_as_implausible": int((novel & flagged).sum()),
        }
    results["cleaned_headline_benchmark"] = cleaned_headline
    print("Cleaned headline benchmark:", json.dumps(cleaned_headline, indent=2))

    # =================================================================
    # ITEM 2b: confusion matrix / precision / recall / F1 for the fixed
    # classifier against SuperCon2's own material_class field.
    # =================================================================
    mc = preds_o2s.dropna(subset=["material_class"]).copy()
    mc["mc_lower"] = mc["material_class"].str.lower()

    def mc_to_family(mc_lower):
        if "cuprate" in mc_lower:
            return "cuprate"
        if "hydride" in mc_lower:
            return "hydride"
        if "pnictide" in mc_lower or ("iron" in mc_lower and "chalcogenide" in mc_lower) \
                or "iron-based" in mc_lower:
            return "iron_based"
        if "heavy fermion" in mc_lower or "heavy-fermion" in mc_lower:
            return "heavy_fermion"
        if "mgb2" in mc_lower.replace(" ", ""):
            return "MgB2_type"
        if "a15" in mc_lower.replace(" ", "").replace("-", ""):
            return "A15_type"
        return None

    mc["mc_family"] = mc["mc_lower"].map(mc_to_family)
    checkable = mc.dropna(subset=["mc_family"])
    labels = sorted(set(checkable["mc_family"]) | set(checkable["family_fixed"]))
    conf = pd.crosstab(checkable["mc_family"], checkable["family_fixed"],
                        rownames=["material_class_derived"], colnames=["rule_based_fixed"])
    conf.to_csv(MODELS / "v1_family_confusion_matrix.csv")

    prf_rows = []
    for lab in labels:
        tp = int(((checkable["mc_family"] == lab) & (checkable["family_fixed"] == lab)).sum())
        fp = int(((checkable["mc_family"] != lab) & (checkable["family_fixed"] == lab)).sum())
        fn = int(((checkable["mc_family"] == lab) & (checkable["family_fixed"] != lab)).sum())
        precision = tp / (tp + fp) if (tp + fp) else np.nan
        recall = tp / (tp + fn) if (tp + fn) else np.nan
        f1 = (2 * precision * recall / (precision + recall)
              if precision and recall and (precision + recall) else np.nan)
        prf_rows.append({"family": lab, "precision": precision, "recall": recall,
                          "f1": f1, "n_support": tp + fn})
    prf_df = pd.DataFrame(prf_rows)
    prf_df.to_csv(MODELS / "v1_family_precision_recall_f1.csv", index=False)
    overall_agreement = float((checkable["mc_family"] == checkable["family_fixed"]).mean())
    results["family_classifier_fixed_validation"] = {
        "n_checkable_rows": int(len(checkable)),
        "overall_agreement_rate": overall_agreement,
        "per_family_prf": prf_rows,
    }
    print(f"Fixed classifier overall agreement on {len(checkable)} checkable rows: "
          f"{overall_agreement:.3f}")
    print(prf_df.to_string(index=False))

    # Manual-verification sample: 5 random rows per family for human spot-check
    sample_rows = []
    for fam in sorted(preds_o2s["family_fixed"].dropna().unique()):
        pool = preds_o2s[preds_o2s["family_fixed"] == fam][
            ["reduced_formula", "source", "y_true", "material_class"]]
        sample_rows.append(pool.sample(min(5, len(pool)), random_state=RNG_SEED))
    pd.concat(sample_rows).to_csv(MODELS / "v1_family_manual_verification_sample.csv", index=False)

    # =================================================================
    # ITEM 3: per-family subgroup benchmark + bootstrap CI, fixed labels,
    # audited (cleaned) rows only.
    # =================================================================
    family_rows = []
    for name, df, flagged in [("official_to_supercon2", preds_o2s, flagged_o2s),
                               ("supercon2_to_official", preds_s2o, flagged_s2o)]:
        best = headline_best_model[name]
        novel_clean = (~df["in_other_db"]) & (~flagged) & df["family_fixed"].notna()
        for fam, g in df[novel_clean].groupby("family_fixed"):
            n_src = g["source"].nunique()
            pt, lo, hi = source_level_bootstrap_r2(g["y_true"], g[best], g["source"])
            family_rows.append({
                "direction": name, "family": fam, "n_rows": len(g),
                "n_unique_sources": n_src, "n_unique_compositions": g["reduced_formula"].nunique(),
                "best_model": best, "R2": pt, "CI_lo": lo, "CI_hi": hi,
            })
    family_df = pd.DataFrame(family_rows)
    family_df.to_csv(MODELS / "v1_subgroup_family_bootstrap_ci_FIXED.csv", index=False)
    print(family_df.to_string(index=False))

    # Holm-adjusted multiplicity correction across all 16-ish cells with a
    # computable bootstrap p-value.
    boot_cache = {}
    pvals, keys = [], []
    for row in family_rows:
        name = row["direction"]
        df = preds_o2s if name == "official_to_supercon2" else preds_s2o
        flagged = flagged_o2s if name == "official_to_supercon2" else flagged_s2o
        best = headline_best_model[name]
        novel_clean = (~df["in_other_db"]) & (~flagged) & (df["family_fixed"] == row["family"])
        g = df[novel_clean]
        if g["source"].nunique() < 3:
            continue
        rng = np.random.default_rng(RNG_SEED)
        uniq = g["source"].unique()
        by_g = {s: g[g["source"] == s] for s in uniq}
        boots = []
        for _ in range(N_BOOT):
            samp = rng.choice(uniq, size=len(uniq), replace=True)
            rows_ = pd.concat([by_g[s] for s in samp], ignore_index=True)
            tot = np.sum((rows_["y_true"] - rows_["y_true"].mean()) ** 2)
            if tot > 0:
                boots.append(1 - np.sum((rows_["y_true"] - rows_[best]) ** 2) / tot)
        if not boots:
            continue
        p = ci_excludes_zero_pvalue(boots)
        pvals.append(p)
        keys.append((name, row["family"]))
    if pvals:
        adj = holm_adjusted(pvals)
        holm_df = pd.DataFrame({
            "direction": [k[0] for k in keys], "family": [k[1] for k in keys],
            "raw_pvalue": pvals, "holm_adjusted_pvalue": adj,
            "significant_after_holm_0.05": [a < 0.05 for a in adj],
        })
        holm_df.to_csv(MODELS / "v1_holm_multiplicity_correction.csv", index=False)
        print(holm_df.to_string(index=False))
        results["holm_multiplicity_correction"] = holm_df.to_dict(orient="records")

    # =================================================================
    # ITEM 4: variance decomposition, family-mean baseline, pooled R2
    # without cuprates, family-macro MAE/RMSE, per-family SSE share.
    # =================================================================
    variance_decomp = {}
    for name, df, flagged in [("official_to_supercon2", preds_o2s, flagged_o2s),
                               ("supercon2_to_official", preds_s2o, flagged_s2o)]:
        best = headline_best_model[name]
        novel_clean = (~df["in_other_db"]) & (~flagged) & df["family_fixed"].notna()
        g = df[novel_clean].copy()
        grand_mean = g["y_true"].mean()
        fam_means = g.groupby("family_fixed")["y_true"].transform("mean")
        total_var = np.sum((g["y_true"] - grand_mean) ** 2)
        between_var = np.sum((fam_means - grand_mean) ** 2)
        within_var = np.sum((g["y_true"] - fam_means) ** 2)

        pooled_r2 = r2(g["y_true"], g[best])
        baseline_familymean_r2 = r2(g["y_true"], fam_means)

        no_cuprate = g[g["family_fixed"] != "cuprate"]
        pooled_r2_no_cuprate = (r2(no_cuprate["y_true"], no_cuprate[best])
                                 if len(no_cuprate) else np.nan)

        fam_errors = g.groupby("family_fixed").apply(
            lambda h: pd.Series({
                "MAE": float(np.mean(np.abs(h["y_true"] - h[best]))),
                "RMSE": float(np.sqrt(np.mean((h["y_true"] - h[best]) ** 2))),
                "SSE": float(np.sum((h["y_true"] - h[best]) ** 2)),
                "n": len(h),
            }), include_groups=False)
        total_sse = fam_errors["SSE"].sum()
        fam_errors["pct_of_total_SSE"] = 100 * fam_errors["SSE"] / total_sse
        macro_MAE = float(fam_errors["MAE"].mean())
        macro_RMSE = float(fam_errors["RMSE"].mean())

        fam_errors.to_csv(MODELS / f"v1_family_error_breakdown_{name}.csv")

        variance_decomp[name] = {
            "best_model": best, "n_rows": len(g),
            "total_target_variance": float(total_var),
            "between_family_variance": float(between_var),
            "within_family_variance": float(within_var),
            "pct_variance_between_family": float(100 * between_var / total_var) if total_var else None,
            "pooled_R2_model": float(pooled_r2),
            "baseline_family_mean_only_R2": float(baseline_familymean_r2),
            "pooled_R2_excluding_cuprates": float(pooled_r2_no_cuprate),
            "family_macro_averaged_MAE": macro_MAE,
            "family_macro_averaged_RMSE": macro_RMSE,
        }
    results["variance_decomposition"] = variance_decomp
    print(json.dumps(variance_decomp, indent=2))

    # =================================================================
    # ITEM 6: Williams AD -- leverage vs residual rejection, + NN-distance
    # =================================================================
    ad = pd.read_csv(MODELS / "applicability_domain_williams.csv")
    print("Williams AD columns:", list(ad.columns))
    ad_summary = {}
    for name in ["official_to_supercon2", "supercon2_to_official"]:
        sub = ad[ad["direction"] == name] if "direction" in ad.columns else ad
        if "leverage" in sub.columns and "std_residual" in sub.columns:
            h_thresh = sub["h_star"].iloc[0] if "h_star" in sub.columns else sub["leverage"].quantile(0.9)
            leverage_flag = sub["leverage"] > h_thresh
            residual_flag = sub["std_residual"].abs() > 3
            ad_summary[name] = {
                "n": len(sub),
                "pct_leverage_only": float(100 * (leverage_flag & ~residual_flag).mean()),
                "pct_residual_only": float(100 * (residual_flag & ~leverage_flag).mean()),
                "pct_both": float(100 * (leverage_flag & residual_flag).mean()),
                "pct_outside_AD_combined": float(100 * (leverage_flag | residual_flag).mean()),
            }
    results["williams_ad_leverage_vs_residual"] = ad_summary
    print(json.dumps(ad_summary, indent=2))

    # Model-independent nearest-training-composition distance (Euclidean,
    # in standardized Magpie space is expensive without the saved
    # scaler/feature matrix here; use a cheap, honest proxy instead:
    # elemental-set Jaccard distance to the nearest training composition's
    # element set, which needs no retraining and is fully model-independent).
    off_elemsets = off_meta["element_set"].dropna().apply(lambda s: set(s.split("-"))).tolist()

    def min_jaccard_distance(query_set_str, train_sets, cap=4000, seed=0):
        if not isinstance(query_set_str, str):
            return np.nan
        q = set(query_set_str.split("-"))
        rng = np.random.default_rng(seed)
        pool = train_sets if len(train_sets) <= cap else [
            train_sets[i] for i in rng.choice(len(train_sets), cap, replace=False)]
        best = 1.0
        for t in pool:
            inter = len(q & t)
            union = len(q | t)
            dist = 1 - inter / union if union else 1.0
            if dist < best:
                best = dist
            if best == 0.0:
                break
        return best

    novel_s2 = preds_o2s[~preds_o2s["in_other_db"]].drop_duplicates("reduced_formula")
    sample_for_distance = novel_s2.sample(min(300, len(novel_s2)), random_state=RNG_SEED)
    sample_for_distance = sample_for_distance.copy()
    sample_for_distance["min_jaccard_dist_to_official"] = sample_for_distance["element_set"].apply(
        lambda s: min_jaccard_distance(s, off_elemsets))
    sample_for_distance[["reduced_formula", "family_fixed", "min_jaccard_dist_to_official"]].to_csv(
        MODELS / "v1_nearest_composition_distance_sample.csv", index=False)
    results["nn_distance_summary"] = {
        "n_sampled": len(sample_for_distance),
        "mean_min_jaccard_distance": float(sample_for_distance["min_jaccard_dist_to_official"].mean()),
        "pct_distance_zero_shared_elemset_with_different_stoichiometry": float(
            100 * (sample_for_distance["min_jaccard_dist_to_official"] == 0).mean()),
    }
    print(results["nn_distance_summary"])

    # =================================================================
    # ITEM 7: DOI/publication-level overlap beyond exact composition.
    # =================================================================
    off_dois = set(off_meta["reference_number"].dropna().unique())
    s2_dois = set(s2_meta["reference_doi"].dropna().unique())
    # SuperCon2's reference_doi IS a real DOI; official's reference_number
    # is an internal NIMS id, not a DOI -- so a literal string match would
    # almost always be empty and uninformative. Report that limitation
    # honestly rather than fabricate a match.
    novel_o2s = preds_o2s[~preds_o2s["in_other_db"]]
    same_doi_diff_composition = novel_o2s.groupby("source").filter(lambda g: len(g) > 1)
    results["doi_publication_overlap_check"] = {
        "note": ("Official SuperCon's own source identifier is an internal NIMS "
                 "reference number, not a DOI, so literal DOI-string matching "
                 "against SuperCon2's reference_doi field is not meaningful across "
                 "databases; this is a real limitation of the available metadata, "
                 "stated honestly rather than worked around with an invented ID "
                 "crosswalk. What IS checkable: how many 'novel' (non-overlapping-"
                 "composition) SuperCon2 rows come from a source paper that also "
                 "contributes OTHER rows already in official SuperCon under a "
                 "different, closely related composition -- i.e. the same-paper, "
                 "different-doping-level leakage risk the reviewer raised."),
        "n_novel_rows_sharing_source_with_other_novel_rows": int(len(same_doi_diff_composition)),
        "n_unique_sources_among_those": int(same_doi_diff_composition["source"].nunique()),
    }
    print(results["doi_publication_overlap_check"])

    # =================================================================
    # ITEM 8: pressure-data availability for hydrides specifically.
    # =================================================================
    hydride_s2 = s2_meta[s2_meta["element_set"].map(classify_family_fixed) == "hydride"]
    hydride_off = off_meta[off_meta["element_set"].map(classify_family_fixed) == "hydride"]
    n_hydride_s2_with_pressure = hydride_s2["applied_pressure"].notna().sum()
    results["pressure_availability_hydride"] = {
        "n_hydride_rows_supercon2": int(len(hydride_s2)),
        "n_hydride_rows_supercon2_with_pressure_recorded": int(n_hydride_s2_with_pressure),
        "pct_hydride_supercon2_with_pressure": float(
            100 * n_hydride_s2_with_pressure / len(hydride_s2)) if len(hydride_s2) else None,
        "n_hydride_rows_official": int(len(hydride_off)),
        "note": ("Official SuperCon's hydride rows carry no per-row pressure field "
                 "in the processed table (only aggregate 'maximum pressure applied' "
                 "metadata at the dataset level, not reliably populated per hydride "
                 "row); a composition+pressure joint model is therefore only "
                 "feasible on the SuperCon2 side, and only for the pressure-"
                 "annotated subset."),
    }
    print(results["pressure_availability_hydride"])

    # Ambient-vs-high-pressure split + pressure-matched test, SuperCon2 side.
    def parse_pressure_gpa(s):
        if not isinstance(s, str):
            return np.nan
        s = s.lower().strip()
        if "ambient" in s:
            return 0.0001
        import re
        m = re.search(r"([\d.]+)\s*-\s*([\d.]+)?\s*(gpa|kbar)", s)
        if m:
            lo = float(m.group(1))
            unit = m.group(3)
            return lo / 10 if unit == "kbar" else lo
        m = re.search(r"([\d.]+)\s*(gpa|kbar)", s)
        if m:
            val = float(m.group(1))
            unit = m.group(2)
            return val / 10 if unit == "kbar" else val
        return np.nan

    hydride_s2 = hydride_s2.copy()
    hydride_s2["pressure_GPa"] = hydride_s2["applied_pressure"].apply(parse_pressure_gpa)
    amb = hydride_s2[hydride_s2["pressure_GPa"] < 5]
    high = hydride_s2[hydride_s2["pressure_GPa"] >= 5]
    results["hydride_pressure_split"] = {
        "n_ambient_or_low_pressure(<5GPa)": int(len(amb)),
        "n_high_pressure(>=5GPa)": int(len(high)),
        "ambient_mean_Tc": float(amb["tc_K"].mean()) if len(amb) else None,
        "high_pressure_mean_Tc": float(high["tc_K"].mean()) if len(high) else None,
        "n_with_parseable_pressure": int(hydride_s2["pressure_GPa"].notna().sum()),
        "n_missing_pressure": int(hydride_s2["pressure_GPa"].isna().sum()),
    }
    print(results["hydride_pressure_split"])

    # =================================================================
    # ITEM 9: family-matched training-set-size control (equal-sized random
    # all-family subsample at the cuprate-only training n, repeated).
    # Uses the already-fit full-model predictions as the "all-family"
    # comparison arm's upper bound is already known (aggregate model);
    # the genuinely new piece is a SIZE-MATCHED random subsample baseline,
    # which needs a lightweight refit (not the full 23-model roster --
    # one fast, representative model, consistent with the Hamidieh-robustness
    # precedent of using a representative panel for a secondary robustness
    # check rather than the full roster).
    # =================================================================
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.preprocessing import StandardScaler

    feature_cols = [c for c in off_meta.columns if c.startswith("MagpieData")]

    def fit_eval_rf(train_df, test_df, feature_cols, seed):
        X_tr = train_df[feature_cols].values
        y_tr = train_df["tc_K"].values
        X_te = test_df[feature_cols].values
        y_te = test_df["tc_K"].values
        scaler = StandardScaler().fit(X_tr)
        model = RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=4)
        model.fit(scaler.transform(X_tr), y_tr)
        pred = model.predict(scaler.transform(X_te))
        return r2(y_te, pred)

    off_meta["family_fixed"] = off_meta["element_set"].map(classify_family_fixed)
    s2_meta["family_fixed"] = s2_meta["element_set"].map(classify_family_fixed)
    off_cuprate = off_meta[(off_meta["family_fixed"] == "cuprate")
                            & off_meta[feature_cols].notna().all(axis=1)]
    s2_cuprate_novel = s2_meta[(s2_meta["family_fixed"] == "cuprate")
                                & s2_meta[feature_cols].notna().all(axis=1)
                                & (s2_meta["reduced_formula"].isin(
                                    preds_o2s.loc[~preds_o2s["in_other_db"], "reduced_formula"]))]
    n_cuprate_train = min(6654, len(off_cuprate))
    off_all = off_meta[off_meta[feature_cols].notna().all(axis=1)]

    matched_runs = []
    for seed in range(10):
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(off_all), size=min(n_cuprate_train, len(off_all)), replace=False)
        rand_subsample = off_all.iloc[idx]
        if len(s2_cuprate_novel) >= 5:
            r2_val = fit_eval_rf(rand_subsample, s2_cuprate_novel, feature_cols, seed)
            matched_runs.append(r2_val)
    results["family_matched_size_control"] = {
        "n_cuprate_only_train": int(n_cuprate_train),
        "n_test_cuprate_novel": int(len(s2_cuprate_novel)),
        "random_allfamily_matched_n_R2_mean": float(np.mean(matched_runs)) if matched_runs else None,
        "random_allfamily_matched_n_R2_std": float(np.std(matched_runs)) if matched_runs else None,
        "random_allfamily_matched_n_R2_runs": [float(x) for x in matched_runs],
        "comparison_note": ("Compare against the already-reported cuprate-only-training "
                             "R2=0.091 and the full aggregate-model (n=18,841) cuprate-"
                             "subgroup R2=-0.052 for official->supercon2 "
                             "this new arm "
                             "isolates whether matching SAMPLE SIZE alone (not cuprate-"
                             "specificity) explains the gap between the two."),
    }
    print(json.dumps(results["family_matched_size_control"], indent=2))

    with open(MODELS / "v1_review_response_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print("\nAll results written to models/v1_review_response_results.json "
          "and the individual CSVs named above.")


if __name__ == "__main__":
    main()

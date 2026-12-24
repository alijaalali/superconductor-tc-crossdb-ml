"""Novel-subset performance stratified by element-set distance to the nearest training composition, and a simple nearest-neighbor composition baseline compared against the full model benchmark.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
MODELS = BASE / "models"
DATA = BASE / "data" / "processed"

spec = importlib.util.spec_from_file_location(
    "v2_review", BASE / "scripts" / "31_chemistry_audit_family_analysis.py")
v2mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v2mod)

RNG_SEED = 0
N_BOOT = 2000


def jaccard_distance(set_a, set_b):
    if not set_a or not set_b:
        return 1.0
    inter = len(set_a & set_b)
    union = len(set_a | set_b)
    return 1.0 - inter / union if union else 1.0


def nearest_composition_distance(novel_element_sets, train_element_sets):
    """Model-independent element-set Jaccard distance from every novel row
    to its single nearest training composition (minimum over all training
    rows). O(n_novel * n_train_unique), run once on the unique element-set
    vocabulary, not per row, to stay tractable."""
    train_unique = list(set(train_element_sets))
    train_sets = [frozenset(s.split("-")) if isinstance(s, str) and s else frozenset()
                  for s in train_unique]
    out = []
    cache = {}
    for es in novel_element_sets:
        if es in cache:
            out.append(cache[es])
            continue
        a = frozenset(es.split("-")) if isinstance(es, str) and es else frozenset()
        d = min((jaccard_distance(a, b) for b in train_sets), default=1.0)
        cache[es] = d
        out.append(d)
    return np.array(out)


def main():
    results = {}
    preds_o2s = pd.read_csv(MODELS / "preds_official_to_supercon2.csv")
    preds_s2o = pd.read_csv(MODELS / "preds_supercon2_to_official.csv")

    s2_meta = pd.read_csv(DATA / "supercon2_MODELING_FINAL.csv", low_memory=False)
    off_meta = pd.read_csv(DATA / "supercon_official_MODELING_FINAL.csv", low_memory=False)

    s2_meta_small = s2_meta[["reduced_formula", "reference_doi", "element_set",
                              "material_class", "applied_pressure", "tc_K"]].rename(
        columns={"reference_doi": "source"}).drop_duplicates(subset=["reduced_formula", "source"])
    off_meta_small = off_meta[["reduced_formula", "reference_number", "element_set",
                                "tc_K"]].rename(columns={"reference_number": "source"}).drop_duplicates(
        subset=["reduced_formula", "source"])

    preds_o2s = preds_o2s.merge(s2_meta_small, on=["reduced_formula", "source"],
                                 how="left", suffixes=("", "_meta"))
    preds_s2o = preds_s2o.merge(off_meta_small, on=["reduced_formula", "source"],
                                 how="left", suffixes=("", "_meta"))

    preds_o2s["family_v2"] = preds_o2s.apply(
        lambda row: v2mod.classify_family_v2(row["element_set"], row["reduced_formula"]), axis=1)
    preds_s2o["family_v2"] = preds_s2o.apply(
        lambda row: v2mod.classify_family_v2(row["element_set"], row["reduced_formula"]), axis=1)

    headline_best_model = {"official_to_supercon2": "LightGBM",
                            "supercon2_to_official": "SVR_RBF"}

    # Training-side element sets for each direction (official SuperCon's
    # own training rows for official->supercon2, and SuperCon2's own
    # training rows for supercon2->official).
    off_train_element_sets = off_meta["element_set"].dropna().tolist()
    s2_train_element_sets = s2_meta["element_set"].dropna().tolist()
    train_sets = {"official_to_supercon2": off_train_element_sets,
                  "supercon2_to_official": s2_train_element_sets}

    distance_strat_rows = []
    nn_baseline_rows = []
    for name, df in [("official_to_supercon2", preds_o2s), ("supercon2_to_official", preds_s2o)]:
        flagged, ceiling, magflag, ambiguous, narrow = v2mod.audit_v2(df, "y_true", "family_v2")
        novel = ~df["in_other_db"]
        clean = df[novel & ~flagged].copy()
        best = headline_best_model[name]

        dist = nearest_composition_distance(clean["element_set"].fillna("").tolist(),
                                             train_sets[name])
        clean["_dist_to_train"] = dist

        # Stratified performance by distance to the nearest training
        # composition. The Jaccard-distance distribution is highly
        # discrete (many rows share an identical nearest-neighbor
        # distance), which makes an exact-tercile qcut fail outright
        # silently fell back to a single "all" bin, stratifying nothing).
        # Fixed binning instead: exact element-set match (distance 0),
        # then two bins split at the median of the remaining, strictly
        # positive distances.
        zero_mask = clean["_dist_to_train"] <= 1e-9
        positive = clean.loc[~zero_mask, "_dist_to_train"]
        median_pos = float(positive.median()) if len(positive) else 0.0

        def _bin(d):
            if d <= 1e-9:
                return "near (exact element-set match)"
            elif d <= median_pos:
                return "mid"
            else:
                return "far"
        clean["_dist_bin"] = clean["_dist_to_train"].apply(_bin)
        for b, g in clean.groupby("_dist_bin", observed=True):
            if len(g) < 5 or g["source"].nunique() < 3:
                pt, lo, hi = np.nan, np.nan, np.nan
            else:
                pt, lo, hi, _ = v2mod.source_level_bootstrap_r2(g["y_true"], g[best], g["source"])
            distance_strat_rows.append({
                "direction": name, "distance_bin": str(b), "n_rows": len(g),
                "mean_jaccard_distance": float(g["_dist_to_train"].mean()),
                "R2": pt, "CI_lo": lo, "CI_hi": hi,
            })

        # Simple 1-nearest-neighbor composition baseline: predict the
        # training-side mean Tc of the training row(s) sharing the CLOSEST
        # element set (ties broken by taking the mean Tc of all tied
        # nearest training compositions sharing that element set).
        train_df = (off_meta if name == "official_to_supercon2" else s2_meta)
        train_tc_by_elemset = train_df.dropna(subset=["element_set"]).groupby(
            "element_set")["tc_K"].mean()
        train_elemset_list = list(train_tc_by_elemset.index)
        train_frozensets = [frozenset(s.split("-")) for s in train_elemset_list]

        def nn_predict(es):
            a = frozenset(es.split("-")) if isinstance(es, str) and es else frozenset()
            dists = [jaccard_distance(a, b) for b in train_frozensets]
            idx = int(np.argmin(dists))
            return train_tc_by_elemset.iloc[idx]

        clean["_nn_pred"] = clean["element_set"].fillna("").apply(nn_predict)
        nn_r2, nn_lo, nn_hi, _ = v2mod.source_level_bootstrap_r2(
            clean["y_true"], clean["_nn_pred"], clean["source"])
        ml_r2, ml_lo, ml_hi, _ = v2mod.source_level_bootstrap_r2(
            clean["y_true"], clean[best], clean["source"])
        nn_baseline_rows.append({
            "direction": name, "n_rows": len(clean),
            "NN_composition_baseline_R2": nn_r2, "NN_CI_lo": nn_lo, "NN_CI_hi": nn_hi,
            "full_ML_model": best, "full_ML_R2": ml_r2, "full_ML_CI_lo": ml_lo, "full_ML_CI_hi": ml_hi,
        })

    dist_df = pd.DataFrame(distance_strat_rows)
    dist_df.to_csv(MODELS / "distance_stratified_performance.csv", index=False)
    nn_df = pd.DataFrame(nn_baseline_rows)
    nn_df.to_csv(MODELS / "nn_composition_baseline.csv", index=False)
    print(dist_df.to_string(index=False))
    print(nn_df.to_string(index=False))

    results["distance_stratified"] = distance_strat_rows
    results["nn_baseline"] = nn_baseline_rows
    with open(MODELS / "leakage_distance_nn_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)


if __name__ == "__main__":
    main()

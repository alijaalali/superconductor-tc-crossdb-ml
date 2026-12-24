"""
Family-matched cuprate-only retraining check (official-to-SuperCon2
direction), refit with the same LightGBM configuration used for the
headline cross-database benchmark (model_zoo.py's LightGBM spec), so the
cuprate-only-trained model and the full, all-chemistry-trained model are
compared under identical hyperparameters -- only the training data
differs. Also reruns the random, training-size-matched (not
cuprate-specific) control under the same configuration.
"""

import json
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

sys.path.insert(0, str(Path(__file__).parent))
from family_lib import add_family_column

base = Path(__file__).resolve().parent.parent
proc = base / "data" / "processed"
models_dir = base / "models"
MAGPIE_PREFIX = "MagpieData "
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


def r2(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    tot = np.sum((y_true - y_true.mean()) ** 2)
    return 1 - np.sum((y_true - y_pred) ** 2) / tot if tot > 0 else np.nan


def cluster_bootstrap_r2(y_true, y_pred, groups, n_boot=N_BOOT, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"g": np.asarray(groups), "y": np.asarray(y_true), "p": np.asarray(y_pred)})
    uniq = d["g"].dropna().unique()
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
    return float(point), float(lo), float(hi)


def fit_headline_lgb(X_tr, y_tr, X_te):
    scaler = StandardScaler().fit(X_tr)
    X_tr_s, X_te_s = scaler.transform(X_tr), scaler.transform(X_te)
    m = lgb.LGBMRegressor(n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.8,
                           colsample_bytree=0.8, random_state=0, n_jobs=-1, verbosity=-1,
                           min_child_samples=5)
    m.fit(X_tr_s, y_tr)
    return m.predict(X_te_s)


off = pd.read_csv(proc / "supercon_official_MODELING_FINAL.csv", low_memory=False)
s2 = pd.read_csv(proc / "supercon2_MODELING_FINAL.csv", low_memory=False)
off = add_family_column(off)
s2 = add_family_column(s2)
off["family_fixed"] = off["element_set"].map(classify_family_fixed)
s2["family_fixed"] = s2["element_set"].map(classify_family_fixed)
feat_cols = [c for c in off.columns if c.startswith(MAGPIE_PREFIX)]

keep_s2 = audited_mask(s2).values
novel_s2 = ~s2["in_other_db"].values.astype(bool)
audited_novel_s2 = novel_s2 & keep_s2

cuprate_train_mask = off["family_fixed"].values == "cuprate"
cuprate_test_mask = audited_novel_s2 & (s2["family_fixed"].values == "cuprate")

X_off = off[feat_cols].values.astype(float)
y_off = off["tc_K"].values.astype(float)
X_s2 = s2[feat_cols].values.astype(float)
y_s2 = s2["tc_K"].values.astype(float)

pred_cuprate_only = fit_headline_lgb(X_off[cuprate_train_mask], y_off[cuprate_train_mask],
                                      X_s2[cuprate_test_mask])
groups_cup = s2["reference_doi"].astype(str).values[cuprate_test_mask]
pt, lo, hi = cluster_bootstrap_r2(y_s2[cuprate_test_mask], pred_cuprate_only, groups_cup)
print(f"CORRECTED official->supercon2 cuprate-only (headline LightGBM config): "
      f"n_train={cuprate_train_mask.sum()}, n_test={cuprate_test_mask.sum()}, "
      f"R2={pt:.4f}, 95% CI=[{lo:.4f}, {hi:.4f}]")

# Random, size-matched (not cuprate-specific) all-chemistry subsample control,
# same headline LightGBM config, 10 repeats.
n_cuprate_train = int(cuprate_train_mask.sum())
matched_runs = []
for seed in range(10):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(y_off), size=min(n_cuprate_train, len(y_off)), replace=False)
    pred_rand = fit_headline_lgb(X_off[idx], y_off[idx], X_s2[cuprate_test_mask])
    matched_runs.append(r2(y_s2[cuprate_test_mask], pred_rand))
matched_runs = np.array(matched_runs)
print(f"CORRECTED random size-matched control (headline LightGBM, 10 repeats): "
      f"mean R2={matched_runs.mean():.4f} +/- {matched_runs.std():.4f}, runs={list(np.round(matched_runs, 4))}")

out = {
    "official_to_supercon2_cuprate_only_corrected": {
        "model": "LightGBM (headline config, matching model_zoo.py exactly)",
        "n_train": int(cuprate_train_mask.sum()), "n_test": int(cuprate_test_mask.sum()),
        "R2": pt, "CI": [lo, hi],
    },
    "official_to_supercon2_random_sizematched_corrected": {
        "model": "LightGBM (headline config, matching model_zoo.py exactly)",
        "n_train": n_cuprate_train, "n_repeats": 10,
        "R2_mean": float(matched_runs.mean()), "R2_std": float(matched_runs.std()),
        "runs": [float(x) for x in matched_runs],
    },
}
with open(models_dir / "v1_cuprate_fix_consistent_model.json", "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))

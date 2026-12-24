"""
Family-matched cuprate-only retraining check: trains on cuprate-only rows
from each database and evaluates on the other database's cuprate-only
novel subset, compared against the full, all-chemistry-trained model's
cuprate-subgroup result, using the corrected family classifier and the
audited test rows.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
import lightgbm as lgb

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data" / "processed"
MODELS = BASE / "models"

import importlib.util
spec = importlib.util.spec_from_file_location(
    "v1_review_response", str(BASE / "scripts" / "26_v1_review_response.py"))
m26 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m26)

off_meta = pd.read_csv(DATA / "supercon_official_MODELING_FINAL.csv", low_memory=False)
s2_meta = pd.read_csv(DATA / "supercon2_MODELING_FINAL.csv", low_memory=False)
off_meta["family_fixed"] = off_meta["element_set"].map(m26.classify_family_fixed)
s2_meta["family_fixed"] = s2_meta["element_set"].map(m26.classify_family_fixed)

feature_cols = [c for c in off_meta.columns if c.startswith("MagpieData")]

# Chemistry-aware audited exclusion, applied to the SuperCon2 side (where
# almost all flags occur) -- exclude the same 194/12 rows used for the
# headline rerun.
flagged_s2 = pd.read_csv(MODELS / "v1_highT_flagged_official_to_supercon2.csv")
flagged_off = pd.read_csv(MODELS / "v1_highT_flagged_supercon2_to_official.csv")
flagged_s2_keys = set(zip(flagged_s2["reduced_formula"], flagged_s2["y_true"]))
flagged_off_keys = set(zip(flagged_off["reduced_formula"], flagged_off["y_true"]))

preds_o2s = pd.read_csv(MODELS / "preds_official_to_supercon2.csv")
preds_s2o = pd.read_csv(MODELS / "preds_supercon2_to_official.csv")
novel_s2_formulas = set(preds_o2s.loc[~preds_o2s["in_other_db"], "reduced_formula"])
novel_off_formulas = set(preds_s2o.loc[~preds_s2o["in_other_db"], "reduced_formula"])


def r2(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    tot = np.sum((y_true - y_true.mean()) ** 2)
    return 1 - np.sum((y_true - y_pred) ** 2) / tot if tot else np.nan


def cluster_bootstrap_r2(y_true, y_pred, groups, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"g": np.asarray(groups), "y": np.asarray(y_true), "p": np.asarray(y_pred)})
    uniq = d["g"].dropna().unique()
    if len(uniq) < 3:
        return r2(y_true, y_pred), None, None
    by_g = {g: d[d["g"] == g] for g in uniq}
    boots = []
    for _ in range(n_boot):
        samp = rng.choice(uniq, size=len(uniq), replace=True)
        rows = pd.concat([by_g[g] for g in samp], ignore_index=True)
        tot = np.sum((rows["y"] - rows["y"].mean()) ** 2)
        if tot > 0:
            boots.append(1 - np.sum((rows["y"] - rows["p"]) ** 2) / tot)
    lo, hi = np.percentile(boots, [2.5, 97.5]) if boots else (None, None)
    return r2(y_true, y_pred), float(lo) if boots else None, float(hi) if boots else None


def clean_rows(df, has_feats=True):
    d = df.dropna(subset=feature_cols) if has_feats else df
    return d


# ---- official -> supercon2, cuprate-only ----
off_cuprate = clean_rows(off_meta[off_meta["family_fixed"] == "cuprate"])
off_all = clean_rows(off_meta)
s2_cuprate_novel_all = s2_meta[(s2_meta["family_fixed"] == "cuprate")
                                & (s2_meta["reduced_formula"].isin(novel_s2_formulas))]
s2_cuprate_novel_clean = s2_cuprate_novel_all[
    ~s2_cuprate_novel_all.apply(lambda r: (r["reduced_formula"], r["tc_K"]) in flagged_s2_keys, axis=1)]
s2_cuprate_novel_clean = clean_rows(s2_cuprate_novel_clean)


def fit_lgb(train, test):
    Xtr, ytr = train[feature_cols].values, train["tc_K"].values
    Xte, yte = test[feature_cols].values, test["tc_K"].values
    scaler = StandardScaler().fit(Xtr)
    model = lgb.LGBMRegressor(n_estimators=300, random_state=0, verbosity=-1)
    model.fit(scaler.transform(Xtr), ytr)
    pred = model.predict(scaler.transform(Xte))
    return r2(yte, pred), test["source_db"].values if "source_db" in test.columns else None, pred, yte


def fit_svr(train, test, cap=8000, seed=0):
    Xtr, ytr = train[feature_cols].values, train["tc_K"].values
    Xte, yte = test[feature_cols].values, test["tc_K"].values
    scaler = StandardScaler().fit(Xtr)
    Xtr_std = scaler.transform(Xtr)
    rng = np.random.default_rng(seed)
    if len(ytr) > cap:
        idx = rng.choice(len(ytr), size=cap, replace=False)
        Xtr_std, ytr = Xtr_std[idx], ytr[idx]
    model = SVR(kernel="rbf", C=10.0, epsilon=0.1)
    model.fit(Xtr_std, ytr)
    pred = model.predict(scaler.transform(Xte))
    return r2(yte, pred), pred, yte


results = {}

# official->supercon2 cuprate-only training, audited clean test
Xtr, ytr = off_cuprate[feature_cols].values, off_cuprate["tc_K"].values
Xte, yte = s2_cuprate_novel_clean[feature_cols].values, s2_cuprate_novel_clean["tc_K"].values
scaler = StandardScaler().fit(Xtr)
model = lgb.LGBMRegressor(n_estimators=300, random_state=0, verbosity=-1)
model.fit(scaler.transform(Xtr), ytr)
pred = model.predict(scaler.transform(Xte))
r2_cuprate_only_o2s = r2(yte, pred)
groups_o2s = s2_cuprate_novel_clean["reference_doi"].values
_, lo_o2s, hi_o2s = cluster_bootstrap_r2(yte, pred, groups_o2s)

# official->supercon2 full-aggregate-model cuprate subgroup (audited, fixed classifier)
# -- use the already-saved aggregate model predictions, filtered to cuprate+clean
preds_o2s_cup = preds_o2s.merge(
    s2_meta[["reduced_formula", "reference_doi", "element_set", "tc_K"]].rename(
        columns={"reference_doi": "source"}).drop_duplicates(subset=["reduced_formula", "source"]),
    on=["reduced_formula", "source"], how="left")
preds_o2s_cup["family_fixed"] = preds_o2s_cup["element_set"].map(m26.classify_family_fixed)
novel_cup = (~preds_o2s_cup["in_other_db"]) & (preds_o2s_cup["family_fixed"] == "cuprate")
flagged_mask = preds_o2s_cup.apply(
    lambda r: (r["reduced_formula"], r["y_true"]) in flagged_s2_keys, axis=1)
clean_cup = preds_o2s_cup[novel_cup & ~flagged_mask]
r2_aggregate_o2s_cuprate = r2(clean_cup["y_true"], clean_cup["LightGBM"])

results["official_to_supercon2_cuprate"] = {
    "cuprate_only_training_n": len(off_cuprate),
    "cuprate_only_training_R2": r2_cuprate_only_o2s,
    "cuprate_only_training_CI": [lo_o2s, hi_o2s],
    "aggregate_model_cuprate_subgroup_R2": r2_aggregate_o2s_cuprate,
    "n_test_clean": len(s2_cuprate_novel_clean),
}

# supercon2->official cuprate-only training (thin pool), audited clean test
s2_cuprate_train = clean_rows(s2_meta[s2_meta["family_fixed"] == "cuprate"])
off_cuprate_novel_all = off_meta[(off_meta["family_fixed"] == "cuprate")
                                  & (off_meta["reduced_formula"].isin(novel_off_formulas))]
off_cuprate_novel_clean = off_cuprate_novel_all[
    ~off_cuprate_novel_all.apply(lambda r: (r["reduced_formula"], r["tc_K"]) in flagged_off_keys, axis=1)]
off_cuprate_novel_clean = clean_rows(off_cuprate_novel_clean)

r2_cuprate_only_s2o, pred_s2o, yte_s2o = fit_svr(s2_cuprate_train, off_cuprate_novel_clean)
groups_s2o = off_cuprate_novel_clean["reference_number"].values
_, lo_s2o, hi_s2o = cluster_bootstrap_r2(yte_s2o, pred_s2o, groups_s2o)

preds_s2o_cup = preds_s2o.merge(
    off_meta[["reduced_formula", "reference_number", "element_set", "tc_K"]].rename(
        columns={"reference_number": "source"}).drop_duplicates(subset=["reduced_formula", "source"]),
    on=["reduced_formula", "source"], how="left")
preds_s2o_cup["family_fixed"] = preds_s2o_cup["element_set"].map(m26.classify_family_fixed)
novel_cup2 = (~preds_s2o_cup["in_other_db"]) & (preds_s2o_cup["family_fixed"] == "cuprate")
flagged_mask2 = preds_s2o_cup.apply(
    lambda r: (r["reduced_formula"], r["y_true"]) in flagged_off_keys, axis=1)
clean_cup2 = preds_s2o_cup[novel_cup2 & ~flagged_mask2]
r2_aggregate_s2o_cuprate = r2(clean_cup2["y_true"], clean_cup2["SVR_RBF"])

results["supercon2_to_official_cuprate"] = {
    "cuprate_only_training_n": len(s2_cuprate_train),
    "cuprate_only_training_R2": r2_cuprate_only_s2o,
    "cuprate_only_training_CI": [lo_s2o, hi_s2o],
    "aggregate_model_cuprate_subgroup_R2": r2_aggregate_s2o_cuprate,
    "n_test_clean": len(off_cuprate_novel_clean),
}

with open(MODELS / "v1_cuprate_matched_rerun.json", "w") as f:
    json.dump(results, f, indent=2, default=str)
print(json.dumps(results, indent=2))

"""
Core benchmark: 23-model-family fit for
Tc (Kelvin) from 132 composition-only Magpie descriptors, run two ways:

(1) In-distribution baselines, computed SEPARATELY for official SuperCon and
    SuperCon2, under GroupKFold CV grouped by literature source (reference
    number / DOI; rows with no DOI get their own singleton group -- an
    honest choice, not a silent cluster-merge), per the standing
    "resample sources, not rows" discipline.

(2) The core bidirectional cross-database test: fit on the FULL cleaned
    table of one database, zero-shot predict on the other database's rows,
    split into the "overlap" subset (composition also present in the
    training database) and the "novel" subset (composition not present in
    the training database at all). The novel subset is the real
    external-generalization test; the overlap subset is reported alongside
    it, not instead of it, exactly so a reader can see how much of any
    apparent cross-database success is just re-recognizing shared chemistry
    (an overlap-vs-novel-subset split).

Source-level cluster bootstrap (2000 resamples) is run on the single best
model (by point-estimate R2) for each direction's novel-subset result only
-- the two headline numbers -- not for all 23 models, for
tractability; the full suite's broader bootstrap work happens in the
deep-dive script (Step 4).
"""
import json
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from model_zoo import (make_classical_models, fit_classical, NN_MODEL_SPECS,
                        train_torch_model, all_model_names)
from metrics_lib import compute_full_metrics

import torch
torch.manual_seed(0)
np.random.seed(0)

base = Path(__file__).resolve().parent.parent
proc = base / "data" / "processed"
models_dir = base / "models"
models_dir.mkdir(exist_ok=True)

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

assert feat_cols == [c for c in s2_df.columns if c.startswith(MAGPIE_PREFIX)]
n_features = len(feat_cols)
print(f"Official SuperCon: {len(y_off)} rows, {len(np.unique(groups_off))} source groups")
print(f"SuperCon2:          {len(y_s2)} rows, {len(np.unique(groups_s2))} source groups")
print(f"Features: {n_features} Magpie composition descriptors")
print(f"Model families: {len(all_model_names())}")


def fit_all_models(X_tr, y_tr, X_te, d_in):
    """Fit all 23 model families on (X_tr, y_tr) [already scaled], return
    dict[name] -> predictions on X_te."""
    preds = {}
    classical = make_classical_models(d_in)
    for name, model in classical.items():
        try:
            fit_classical(name, model, X_tr, y_tr)
            preds[name] = np.asarray(model.predict(X_te)).reshape(-1)
        except Exception as e:
            print(f"    [WARN] {name} failed: {e}")
    for name, (cls, is_ens) in NN_MODEL_SPECS.items():
        try:
            preds[name] = train_torch_model(cls, X_tr, y_tr, X_te, d_in, is_ensemble=is_ens)
        except Exception as e:
            print(f"    [WARN] {name} failed: {e}")
    return preds


# ======================= (1) In-distribution GroupKFold baselines =======================
def run_indistribution(name, X, y, groups, n_splits=5):
    print(f"\n=== In-distribution GroupKFold CV: {name} ===")
    gkf = GroupKFold(n_splits=n_splits)
    oof = {m: np.full(len(y), np.nan) for m in all_model_names()}
    for fold_i, (tr_idx, te_idx) in enumerate(gkf.split(X, y, groups=groups)):
        print(f"  Fold {fold_i + 1}/{n_splits}: train={len(tr_idx)}, test={len(te_idx)}")
        scaler = StandardScaler().fit(X[tr_idx])
        X_tr, X_te = scaler.transform(X[tr_idx]), scaler.transform(X[te_idx])
        y_tr = y[tr_idx]
        preds = fit_all_models(X_tr, y_tr, X_te, X.shape[1])
        for m, p in preds.items():
            oof[m][te_idx] = p

    rows = []
    for m, p in oof.items():
        valid = ~np.isnan(p)
        if valid.sum() < 0.5 * len(y):
            print(f"  [SKIP] {m}: only {valid.sum()}/{len(y)} valid predictions")
            continue
        met = compute_full_metrics(y[valid], p[valid], y[valid], n_features)
        met["model"] = m
        rows.append(met)
    summary = pd.DataFrame(rows).sort_values("R2", ascending=False)
    summary.to_csv(models_dir / f"indist_benchmark_{name}.csv", index=False)
    print(summary[["model", "R2", "MAE", "RMSE", "n"]].to_string(index=False))
    return summary, oof


indist_official_summary, _ = run_indistribution("official", X_off, y_off, groups_off)
indist_s2_summary, _ = run_indistribution("supercon2", X_s2, y_s2, groups_s2)


# ======================= (2) Bidirectional cross-database test =======================
def run_crossdb(train_name, X_train_full, y_train_full,
                 test_name, X_test_full, y_test_full,
                 overlap_mask_test):
    print(f"\n=== Cross-database: train on ALL of {train_name} -> zero-shot on {test_name} ===")
    scaler = StandardScaler().fit(X_train_full)
    X_tr = scaler.transform(X_train_full)
    X_te = scaler.transform(X_test_full)
    preds = fit_all_models(X_tr, y_train_full, X_te, X_train_full.shape[1])

    novel_mask = ~overlap_mask_test
    rows = []
    for subset_label, mask in [("overlap", overlap_mask_test), ("novel", novel_mask)]:
        if mask.sum() == 0:
            continue
        for m, p in preds.items():
            met = compute_full_metrics(y_test_full[mask], p[mask], y_train_full, X_train_full.shape[1])
            met["model"] = m
            met["subset"] = subset_label
            rows.append(met)
    summary = pd.DataFrame(rows).sort_values(["subset", "R2"], ascending=[True, False])
    summary.to_csv(models_dir / f"crossdb_{train_name}_to_{test_name}.csv", index=False)
    print(summary[summary["subset"] == "novel"][["model", "R2", "MAE", "RMSE", "n"]]
          .sort_values("R2", ascending=False).to_string(index=False))
    return summary, preds, novel_mask


overlap_s2 = s2_df["in_other_db"].values.astype(bool)
overlap_off = official_df["in_other_db"].values.astype(bool)

summary_off_to_s2, preds_off_to_s2, novel_mask_s2 = run_crossdb(
    "official", X_off, y_off, "supercon2", X_s2, y_s2, overlap_s2)
summary_s2_to_off, preds_s2_to_off, novel_mask_off = run_crossdb(
    "supercon2", X_s2, y_s2, "official", X_off, y_off, overlap_off)


# ======================= Source-level cluster bootstrap on the headline novel-subset result =======================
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
    return np.percentile(boot_r2, 2.5), np.percentile(boot_r2, 97.5), boot_r2


def headline_bootstrap(direction_label, summary, preds, novel_mask, y_test_full, groups_test):
    novel_summary = summary[summary["subset"] == "novel"].sort_values("R2", ascending=False)
    best_model = novel_summary.iloc[0]["model"]
    best_r2 = novel_summary.iloc[0]["R2"]
    y_true_novel = y_test_full[novel_mask]
    y_pred_novel = preds[best_model][novel_mask]
    groups_novel = groups_test[novel_mask]
    ci_lo, ci_hi, _ = cluster_bootstrap_r2(y_true_novel, y_pred_novel, groups_novel)
    mask_n = int(novel_mask.sum())
    n_sources = len(np.unique(groups_novel))
    print(f"\n[{direction_label}] Best novel-subset model: {best_model}, "
          f"R2={best_r2:.3f}, source-cluster-bootstrap 95% CI=[{ci_lo:.3f}, {ci_hi:.3f}] "
          f"(n={mask_n}, {n_sources} unique sources)")
    return {"direction": direction_label, "best_model": best_model,
            "R2_point": float(best_r2), "R2_ci_lower": float(ci_lo), "R2_ci_upper": float(ci_hi),
            "n_novel_rows": int(novel_mask.sum()),
            "n_unique_sources": int(len(np.unique(groups_novel)))}


boot_off_to_s2 = headline_bootstrap("official_to_supercon2", summary_off_to_s2,
                                     preds_off_to_s2, novel_mask_s2, y_s2, groups_s2)
boot_s2_to_off = headline_bootstrap("supercon2_to_official", summary_s2_to_off,
                                     preds_s2_to_off, novel_mask_off, y_off, groups_off)

with open(models_dir / "crossdb_headline_bootstrap.json", "w") as f:
    json.dump([boot_off_to_s2, boot_s2_to_off], f, indent=2)

# Save predictions for later figures (parity plots, SHAP, representation analysis)
pd.DataFrame(preds_off_to_s2).assign(
    y_true=y_s2, in_other_db=overlap_s2, reduced_formula=s2_df["reduced_formula"].values,
    source=groups_s2).to_csv(models_dir / "preds_official_to_supercon2.csv", index=False)
pd.DataFrame(preds_s2_to_off).assign(
    y_true=y_off, in_other_db=overlap_off, reduced_formula=official_df["reduced_formula"].values,
    source=groups_off).to_csv(models_dir / "preds_supercon2_to_official.csv", index=False)

with open(models_dir / "feature_names.json", "w") as f:
    json.dump(feat_cols, f, indent=2)

print("\nDone. Wrote indist_benchmark_{official,supercon2}.csv, "
      "crossdb_{official_to_supercon2,supercon2_to_official}.csv, "
      "crossdb_headline_bootstrap.json, preds_*.csv, feature_names.json to models/.")

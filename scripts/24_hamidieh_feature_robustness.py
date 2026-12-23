import json
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from pymatgen.core.composition import Composition
from mendeleev import element as mendeleev_element

sys.path.insert(0, str(Path(__file__).parent))
from model_zoo import make_classical_models, fit_classical
from metrics_lib import compute_full_metrics

np.random.seed(0)

base = Path(__file__).resolve().parent.parent
proc = base / "data" / "processed"
models_dir = base / "models"
models_dir.mkdir(exist_ok=True)

REPRESENTATIVE_MODELS = ["LightGBM", "SVR_RBF", "XGBoost", "CatBoost",
                          "RandomForest", "ExtraTrees"]

PROPERTIES = ["atomic_mass", "first_ionization_energy", "atomic_radius",
              "density", "electron_affinity", "fusion_heat",
              "thermal_conductivity", "valence"]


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
        rows[sym] = {
            "atomic_mass": el.atomic_weight,
            "first_ionization_energy": ion1,
            "atomic_radius": el.atomic_radius,
            "density": el.density,
            "electron_affinity": el.electron_affinity,
            "fusion_heat": el.fusion_heat,
            "thermal_conductivity": el.thermal_conductivity,
            "valence": float(valence),
        }
    tbl = pd.DataFrame.from_dict(rows, orient="index")[PROPERTIES]
    n_missing = tbl.isna().sum().sum()
    tbl = tbl.fillna(tbl.median(numeric_only=True))
    return tbl, int(n_missing)


def hamidieh_features_for_composition(comp, elem_tbl):
    els = list(comp.get_el_amt_dict().keys())
    amts = np.array([comp.get_el_amt_dict()[e] for e in els], dtype=float)
    p = amts / amts.sum()
    n = len(els)
    feats = {}
    for prop in PROPERTIES:
        t = elem_tbl.loc[els, prop].values.astype(float)
        w = t / t.sum() if t.sum() != 0 else np.full(n, 1.0 / n)
        mean = t.mean()
        wmean = float(np.sum(p * t))
        gmean = float(np.prod(np.power(t, 1.0 / n))) if np.all(t > 0) else np.nan
        wgmean = float(np.prod(np.power(t, p))) if np.all(t > 0) else np.nan
        w_safe = np.clip(w, 1e-12, None)
        entropy = float(-np.sum(w_safe * np.log(w_safe)))
        a = p * w
        a_safe = np.clip(a / a.sum(), 1e-12, None) if a.sum() != 0 else np.full(n, 1.0 / n)
        wentropy = float(-np.sum(a_safe * np.log(a_safe)))
        i_max, i_min = int(np.argmax(t)), int(np.argmin(t))
        rng = float(t[i_max] - t[i_min])
        wrange = float(p[i_max] * t[i_max] - p[i_min] * t[i_min])
        std = float(np.sqrt(np.mean((t - mean) ** 2)))
        wstd = float(np.sqrt(np.sum(p * (t - wmean) ** 2)))
        feats[f"ham_mean_{prop}"] = mean
        feats[f"ham_wmean_{prop}"] = wmean
        feats[f"ham_gmean_{prop}"] = gmean
        feats[f"ham_wgmean_{prop}"] = wgmean
        feats[f"ham_entropy_{prop}"] = entropy
        feats[f"ham_wentropy_{prop}"] = wentropy
        feats[f"ham_range_{prop}"] = rng
        feats[f"ham_wrange_{prop}"] = wrange
        feats[f"ham_std_{prop}"] = std
        feats[f"ham_wstd_{prop}"] = wstd
    feats["ham_n_elements"] = float(n)
    return feats


def featurize_table(df, elem_tbl):
    rows = []
    bad = 0
    for formula in df["reduced_formula"].values:
        try:
            comp = Composition(formula)
            rows.append(hamidieh_features_for_composition(comp, elem_tbl))
        except Exception:
            rows.append(None)
            bad += 1
    feat_df = pd.DataFrame(rows)
    keep = feat_df.notna().all(axis=1)
    print(f"  Featurized {keep.sum()}/{len(df)} rows ({bad} formula-parse failures, "
          f"{(~keep).sum() - bad} rows with a NaN feature after parsing).")
    return feat_df, keep


def load_table(fname, group_col):
    df = pd.read_csv(proc / fname, low_memory=False)
    y = df["tc_K"].values.astype(float)
    raw_group = df[group_col].astype(str).fillna("")
    groups = np.where(raw_group == "", "SINGLETON_" + df.index.astype(str), raw_group)
    return df, y, groups


def fit_panel(X_tr, y_tr, X_te, d_in):
    preds = {}
    classical = make_classical_models(d_in)
    for name in REPRESENTATIVE_MODELS:
        model = classical[name]
        try:
            fit_classical(name, model, X_tr, y_tr)
            preds[name] = np.asarray(model.predict(X_te)).reshape(-1)
        except Exception as e:
            print(f"    [WARN] {name} failed: {e}")
    return preds


def run_indistribution(name, X, y, groups, n_splits=5):
    print(f"\n=== [Hamidieh features] In-distribution GroupKFold CV: {name} ===")
    gkf = GroupKFold(n_splits=n_splits)
    oof = {m: np.full(len(y), np.nan) for m in REPRESENTATIVE_MODELS}
    for fold_i, (tr_idx, te_idx) in enumerate(gkf.split(X, y, groups=groups)):
        scaler = StandardScaler().fit(X[tr_idx])
        X_tr, X_te = scaler.transform(X[tr_idx]), scaler.transform(X[te_idx])
        preds = fit_panel(X_tr, y[tr_idx], X_te, X.shape[1])
        for m, p in preds.items():
            oof[m][te_idx] = p
    rows = []
    for m, p in oof.items():
        valid = ~np.isnan(p)
        met = compute_full_metrics(y[valid], p[valid], y[valid], X.shape[1])
        met["model"] = m
        rows.append(met)
    summary = pd.DataFrame(rows).sort_values("R2", ascending=False)
    print(summary[["model", "R2", "MAE", "RMSE"]].to_string(index=False))
    return summary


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
    return float(np.percentile(boot_r2, 2.5)), float(np.percentile(boot_r2, 97.5))


def run_crossdb(train_name, X_train_full, y_train_full, test_name,
                 X_test_full, y_test_full, overlap_mask_test, groups_test):
    print(f"\n=== [Hamidieh features] Cross-database: {train_name} -> {test_name} ===")
    scaler = StandardScaler().fit(X_train_full)
    X_tr = scaler.transform(X_train_full)
    X_te = scaler.transform(X_test_full)
    preds = fit_panel(X_tr, y_train_full, X_te, X_train_full.shape[1])
    novel_mask = ~overlap_mask_test
    rows = []
    for m, p in preds.items():
        met = compute_full_metrics(y_test_full[novel_mask], p[novel_mask],
                                    y_train_full, X_train_full.shape[1])
        met["model"] = m
        rows.append(met)
    summary = pd.DataFrame(rows).sort_values("R2", ascending=False)
    print(summary[["model", "R2", "MAE", "RMSE"]].to_string(index=False))
    best_model = summary.iloc[0]["model"]
    best_r2 = float(summary.iloc[0]["R2"])
    ci_lo, ci_hi = cluster_bootstrap_r2(y_test_full[novel_mask], preds[best_model][novel_mask],
                                         groups_test[novel_mask])
    print(f"  Best: {best_model}, R2={best_r2:.3f}, 95% CI=[{ci_lo:.3f}, {ci_hi:.3f}] "
          f"(n={int(novel_mask.sum())})")
    return summary, {"direction": f"{train_name}_to_{test_name}", "best_model": best_model,
                      "R2_point": best_r2, "R2_ci_lower": ci_lo, "R2_ci_upper": ci_hi,
                      "n_novel_rows": int(novel_mask.sum())}


official_df, y_off, groups_off = load_table("supercon_official_MODELING_FINAL.csv", "reference_number")
s2_df, y_s2, groups_s2 = load_table("supercon2_MODELING_FINAL.csv", "reference_doi")

all_formulas = pd.concat([official_df["reduced_formula"], s2_df["reduced_formula"]])
all_symbols = sorted({el.symbol for f in all_formulas for el in Composition(f).elements})
print(f"Building element-property table for {len(all_symbols)} distinct elements...")
elem_tbl, n_missing_props = build_element_property_table(all_symbols)
elem_tbl.to_csv(models_dir / "hamidieh_element_property_table.csv")
print(f"  {n_missing_props} missing property values imputed with the column median.")

print("Featurizing official SuperCon...")
feat_off, keep_off = featurize_table(official_df, elem_tbl)
print("Featurizing SuperCon2...")
feat_s2, keep_s2 = featurize_table(s2_df, elem_tbl)

official_df = official_df.loc[keep_off].reset_index(drop=True)
y_off, groups_off = y_off[keep_off.values], groups_off[keep_off.values]
X_off = feat_off.loc[keep_off].reset_index(drop=True).values.astype(float)

s2_df = s2_df.loc[keep_s2].reset_index(drop=True)
y_s2, groups_s2 = y_s2[keep_s2.values], groups_s2[keep_s2.values]
X_s2 = feat_s2.loc[keep_s2].reset_index(drop=True).values.astype(float)

overlap_off = official_df["in_other_db"].values.astype(bool)
overlap_s2 = s2_df["in_other_db"].values.astype(bool)
n_features = X_off.shape[1]
print(f"Hamidieh-style feature count: {n_features} "
      f"(expected 81 = 8 properties x 10 statistics + 1 element-count feature)")
with open(models_dir / "hamidieh_feature_names.json", "w") as f:
    json.dump(list(feat_off.columns), f, indent=2)

indist_off = run_indistribution("official", X_off, y_off, groups_off)
indist_s2 = run_indistribution("supercon2", X_s2, y_s2, groups_s2)

_, boot_off_to_s2 = run_crossdb("official", X_off, y_off, "supercon2", X_s2, y_s2,
                                 overlap_s2, groups_s2)
_, boot_s2_to_off = run_crossdb("supercon2", X_s2, y_s2, "official", X_off, y_off,
                                 overlap_off, groups_off)

indist_off.to_csv(models_dir / "hamidieh_indist_official.csv", index=False)
indist_s2.to_csv(models_dir / "hamidieh_indist_supercon2.csv", index=False)
with open(models_dir / "hamidieh_crossdb_headline_bootstrap.json", "w") as f:
    json.dump([boot_off_to_s2, boot_s2_to_off], f, indent=2)

print("\nDone. Wrote hamidieh_element_property_table.csv, hamidieh_feature_names.json, "
      "hamidieh_indist_{official,supercon2}.csv, "
      "hamidieh_crossdb_headline_bootstrap.json to models/.")

"""
Standalone fix for a real bug in 07_deep_dive_suite.py's feature-group
ablation (Section B): the column filter checked for
f"{MAGPIE_PREFIX}{stat}_" (trailing underscore) but the real Magpie column
format is "MagpieData <stat> <Property>" (a space, not an underscore), so
every "ablation" silently kept all 132 features and reproduced the
full-model R2 identically across every row. Fixed here (space instead of
underscore) and reruns ONLY this section, overwriting the wrong
ablation_feature_groups.csv the main deep-dive job produced.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

base = Path(__file__).resolve().parent.parent
proc = base / "data" / "processed"
models_dir = base / "models"
MAGPIE_PREFIX = "MagpieData "
MAGPIE_STATS = ["mean", "avg_dev", "range", "minimum", "maximum", "mode"]


def load_table(fname, group_col):
    df = pd.read_csv(proc / fname, low_memory=False)
    feat_cols = [c for c in df.columns if c.startswith(MAGPIE_PREFIX)]
    X = df[feat_cols].values.astype(float)
    y = df["tc_K"].values.astype(float)
    return df, X, y, feat_cols


official_df, X_off, y_off, feat_cols = load_table("supercon_official_MODELING_FINAL.csv", "reference_number")
s2_df, X_s2, y_s2, _ = load_table("supercon2_MODELING_FINAL.csv", "reference_doi")
overlap_s2 = s2_df["in_other_db"].values.astype(bool)
overlap_off = official_df["in_other_db"].values.astype(bool)
novel_mask_s2 = ~overlap_s2
novel_mask_off = ~overlap_off

DIRECTIONS = {
    "official_to_supercon2": dict(X_train=X_off, y_train=y_off, X_test=X_s2[novel_mask_s2], y_test=y_s2[novel_mask_s2]),
    "supercon2_to_official": dict(X_train=X_s2, y_train=y_s2, X_test=X_off[novel_mask_off], y_test=y_off[novel_mask_off]),
}


def r2(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return 1 - ss_res / ss_tot if ss_tot > 0 else np.nan


def fit_lgb(X_tr, y_tr):
    m = lgb.LGBMRegressor(n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.8,
                           colsample_bytree=0.8, random_state=0, n_jobs=-1, verbosity=-1, min_child_samples=5)
    m.fit(X_tr, y_tr)
    return m


ablation_rows = []
for label, d in DIRECTIONS.items():
    for stat_to_drop in [None] + MAGPIE_STATS:
        if stat_to_drop is None:
            keep_idx = list(range(len(feat_cols)))
            name = "full_model"
        else:
            keep_idx = [i for i, f in enumerate(feat_cols) if f"{MAGPIE_PREFIX}{stat_to_drop} " not in f]
            name = f"no_{stat_to_drop}_statistic"
        scaler = StandardScaler().fit(d["X_train"][:, keep_idx])
        X_tr = scaler.transform(d["X_train"][:, keep_idx])
        X_te = scaler.transform(d["X_test"][:, keep_idx])
        m = fit_lgb(X_tr, d["y_train"])
        pred = m.predict(X_te)
        this_r2 = r2(d["y_test"], pred)
        ablation_rows.append(dict(direction=label, ablation=name, n_features=len(keep_idx), R2=this_r2))

ablation_df = pd.DataFrame(ablation_rows).sort_values(["direction", "R2"], ascending=[True, False])
ablation_df.to_csv(models_dir / "ablation_feature_groups.csv", index=False)
print("=== Feature-group (Magpie statistic) ablation, novel-subset R2 (FIXED) ===")
print(ablation_df.to_string(index=False))
print("\nOverwrote models/ablation_feature_groups.csv with the corrected result.")

"""
20_shap_interaction_heatmap.py -- pairwise SHAP interaction-value heatmap
for the top-10 SHAP-important features, official-to-SuperCon2 direction
(LightGBM), restricted to this one direction because SHAP interaction
values are a TreeExplainer-specific capability -- the SuperCon2-to-official
winner (SVR, RBF kernel) has no equivalent native interaction decomposition,
and this is stated honestly rather than forced with an unsupported method.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
import shap

sys.path.insert(0, str(Path(__file__).parent))
from plot_common import FIGDIR, MODELS, savefig, clean_feature_name
import matplotlib.pyplot as plt

base = Path(__file__).resolve().parent.parent
proc = base / "data" / "processed"
MAGPIE_PREFIX = "MagpieData "


def load_table(fname):
    df = pd.read_csv(proc / fname, low_memory=False)
    feat_cols = [c for c in df.columns if c.startswith(MAGPIE_PREFIX)]
    X = df[feat_cols].values.astype(float)
    y = df["tc_K"].values.astype(float)
    overlap = df["in_other_db"].values.astype(bool)
    return X, y, ~overlap, feat_cols


X_off, y_off, _, feat_cols = load_table("supercon_official_MODELING_FINAL.csv")
X_s2, y_s2, novel_s2, _ = load_table("supercon2_MODELING_FINAL.csv")

scaler = StandardScaler().fit(X_off)
X_tr = scaler.transform(X_off)
X_te = scaler.transform(X_s2[novel_s2])

model = lgb.LGBMRegressor(n_estimators=500, max_depth=6, learning_rate=0.05,
                           subsample=0.8, colsample_bytree=0.8, random_state=0,
                           n_jobs=-1, verbosity=-1, min_child_samples=5)
model.fit(X_tr, y_off)

# top-10 SHAP features (reuse already-saved importance ranking)
shap_imp = pd.read_csv(Path(MODELS) / "shap_importance_official_to_supercon2.csv")
top10 = shap_imp["feature"].head(10).tolist()
top10_idx = [feat_cols.index(f) for f in top10]

# Interaction values are O(n * p^2); restrict to a modest sample of the
# novel test set for tractability (this is a diagnostic over a
# representative sample, not a claim about every single row).
rng = np.random.default_rng(0)
sample_n = min(300, X_te.shape[0])
sample_idx = rng.choice(X_te.shape[0], size=sample_n, replace=False)
X_sample = X_te[sample_idx]

explainer = shap.TreeExplainer(model)
interaction_values = explainer.shap_interaction_values(X_sample)  # (n, p, p)

# Mean |interaction| matrix restricted to the top-10 features
inter_sub = interaction_values[:, top10_idx, :][:, :, top10_idx]
mean_abs_inter = np.abs(inter_sub).mean(axis=0)

labels = [clean_feature_name(f) for f in top10]
inter_df = pd.DataFrame(mean_abs_inter, index=labels, columns=labels)
inter_df.to_csv(Path(MODELS) / "shap_interaction_top10_official_to_supercon2.csv")
print(inter_df.round(3).to_string())

fig, ax = plt.subplots(figsize=(13.0, 11.5))
im = ax.imshow(mean_abs_inter, cmap="viridis")
ax.set_xticks(range(len(labels)))
ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=13)
ax.set_yticks(range(len(labels)))
ax.set_yticklabels(labels, fontsize=13)
for i in range(len(labels)):
    for j in range(len(labels)):
        ax.text(j, i, f"{mean_abs_inter[i, j]:.2f}", ha="center", va="center", fontsize=12,
                color="white" if mean_abs_inter[i, j] < mean_abs_inter.max() * 0.6 else "black")
cbar = fig.colorbar(im, ax=ax, label="Mean |SHAP interaction value| (K)", fraction=0.046, pad=0.04)
cbar.ax.tick_params(labelsize=12)
cbar.set_label("Mean |SHAP interaction value| (K)", fontsize=13)
ax.set_title("Pairwise SHAP interaction magnitude (statistical attribution, not a physical-mechanism claim)\n"
             "Official SuperCon to SuperCon2 (LightGBM), novel-subset sample ($n$=300), top-10 features", fontsize=14)
fig.tight_layout()
savefig(fig, "fig_shap_interaction.png")
print("saved fig_shap_interaction.png")

"""
17_uq_calibration_plot.py -- builds the uncertainty-calibration scatter plot
(predicted uncertainty vs. actual absolute error) for the three UQ methods
already summarized only as correlation numbers in uq_summary.json / Table 4.

Refits GPR, the 5-member deep ensemble, and the MC-Dropout BNN exactly as in
07_deep_dive_suite.py (identical seeds, architectures, training length, GPR
subsample cap) so the per-row (uncertainty, error) pairs used here reproduce
the same correlation numbers already reported, then saves those per-row
arrays to CSV (not previously saved) and plots them.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel

sys.path.insert(0, str(Path(__file__).parent))
from plot_common import FIGDIR, MODELS, savefig, direction_label, DIRECTION_COLORS, panel_grid
import matplotlib.pyplot as plt

torch.manual_seed(0)
np.random.seed(0)

base = Path(__file__).resolve().parent.parent
proc = base / "data" / "processed"
MAGPIE_PREFIX = "MagpieData "


def load_table(fname):
    df = pd.read_csv(proc / fname, low_memory=False)
    feat_cols = [c for c in df.columns if c.startswith(MAGPIE_PREFIX)]
    X = df[feat_cols].values.astype(float)
    y = df["tc_K"].values.astype(float)
    overlap = df["in_other_db"].values.astype(bool)
    return X, y, ~overlap


X_off, y_off, novel_off = load_table("supercon_official_MODELING_FINAL.csv")
X_s2, y_s2, novel_s2 = load_table("supercon2_MODELING_FINAL.csv")
p = X_off.shape[1]

DIRECTIONS = {
    "official_to_supercon2": dict(X_train=X_off, y_train=y_off, X_test=X_s2[novel_s2], y_test=y_s2[novel_s2]),
    "supercon2_to_official": dict(X_train=X_s2, y_train=y_s2, X_test=X_off[novel_off], y_test=y_off[novel_off]),
}


class ANN(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class MCDropoutBNN(nn.Module):
    def __init__(self, d_in, prob=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, 128), nn.ReLU(), nn.Dropout(prob),
                                  nn.Linear(128, 64), nn.ReLU(), nn.Dropout(prob), nn.Linear(64, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


METHOD_COLORS = {"GPR": "#1b9e77", "Deep Ensemble": "#d95f02", "MC-Dropout": "#7570b3"}
rows = []

for label, d in DIRECTIONS.items():
    scaler = StandardScaler().fit(d["X_train"])
    X_tr = scaler.transform(d["X_train"])
    X_te = scaler.transform(d["X_test"])
    y_tr, y_te = d["y_train"], d["y_test"]

    cap = 3000
    rng = np.random.default_rng(0)
    if len(y_tr) > cap:
        idx = rng.choice(len(y_tr), size=cap, replace=False)
        X_tr_gpr, y_tr_gpr = X_tr[idx], y_tr[idx]
    else:
        X_tr_gpr, y_tr_gpr = X_tr, y_tr
    gpr = GaussianProcessRegressor(kernel=RBF(length_scale=1.0) + WhiteKernel(noise_level=0.1),
                                    normalize_y=True, n_restarts_optimizer=2, random_state=0)
    gpr.fit(X_tr_gpr, y_tr_gpr)
    gpr_mean, gpr_std = gpr.predict(X_te, return_std=True)
    gpr_err = np.abs(y_te - gpr_mean)
    for s, e in zip(gpr_std, gpr_err):
        rows.append(dict(direction=label, method="GPR", uncertainty=s, abs_error=e))

    Xt_tr = torch.tensor(X_tr, dtype=torch.float32)
    yt_tr = torch.tensor(y_tr, dtype=torch.float32)
    Xt_te = torch.tensor(X_te, dtype=torch.float32)
    ensemble_preds = []
    for seed in range(5):
        torch.manual_seed(seed)
        m = ANN(p)
        opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
        for _ in range(250):
            opt.zero_grad(); loss = nn.functional.mse_loss(m(Xt_tr), yt_tr); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            ensemble_preds.append(m(Xt_te).numpy())
    ensemble_preds = np.array(ensemble_preds)
    epistemic_mean = ensemble_preds.mean(axis=0)
    epistemic_std = ensemble_preds.std(axis=0)
    epistemic_err = np.abs(y_te - epistemic_mean)
    for s, e in zip(epistemic_std, epistemic_err):
        rows.append(dict(direction=label, method="Deep Ensemble", uncertainty=s, abs_error=e))

    torch.manual_seed(0)
    mc_model = MCDropoutBNN(p)
    opt_mc = torch.optim.Adam(mc_model.parameters(), lr=1e-3, weight_decay=1e-4)
    for _ in range(250):
        opt_mc.zero_grad(); loss = nn.functional.mse_loss(mc_model(Xt_tr), yt_tr); loss.backward(); opt_mc.step()
    mc_model.train()
    with torch.no_grad():
        mc_preds = torch.stack([mc_model(Xt_te) for _ in range(50)], dim=0).numpy()
    mc_mean = mc_preds.mean(axis=0)
    mc_std = mc_preds.std(axis=0)
    mc_err = np.abs(y_te - mc_mean)
    for s, e in zip(mc_std, mc_err):
        rows.append(dict(direction=label, method="MC-Dropout", uncertainty=s, abs_error=e))

    print(f"{label}: GPR corr={np.corrcoef(gpr_std, gpr_err)[0,1]:.3f}, "
          f"DeepEnsemble corr={np.corrcoef(epistemic_std, epistemic_err)[0,1]:.3f}, "
          f"MCDropout corr={np.corrcoef(mc_std, mc_err)[0,1]:.3f}")

uq_df = pd.DataFrame(rows)
uq_df.to_csv(Path(MODELS) / "uq_calibration_points.csv", index=False)
print(f"saved {Path(MODELS) / 'uq_calibration_points.csv'} ({len(uq_df)} rows)")

fig = plt.figure(figsize=(7.5, 11))
axes = panel_grid(fig, 2)
for ax, direction in zip(axes, DIRECTIONS):
    sub = uq_df[uq_df["direction"] == direction]
    for method, color in METHOD_COLORS.items():
        m = sub[sub["method"] == method]
        ax.scatter(m["uncertainty"], m["abs_error"], s=8, alpha=0.35, color=color, label=method)
    ax.set_xlabel("Predicted uncertainty (K)")
    ax.set_ylabel("Absolute error (K)")
    ax.set_title(direction_label(direction))
    ax.legend(frameon=True, edgecolor="black", fancybox=False, fontsize=9.5, loc="upper right")
fig.suptitle("Uncertainty calibration: predicted uncertainty vs. actual error, novel subset", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.97])
savefig(fig, "fig_uq_calibration.png")
print("saved fig_uq_calibration.png")

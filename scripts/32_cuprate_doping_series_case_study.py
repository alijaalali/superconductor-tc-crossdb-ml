"""Compares the cross-database surrogate's predicted Tc along the real YBa2Cu3Oy oxygen-doping series against the independently measured Tc(y) curve for this compound family.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from pymatgen.core import Composition
from matminer.featurizers.composition import ElementProperty

BASE = Path(__file__).resolve().parent.parent
PROC = BASE / "data" / "processed"
MODELS = BASE / "models"
MAGPIE_PREFIX = "MagpieData "

REAL_YBCO_TC = {
    6.00: 0.0,
    6.41: 59.0,
    6.60: 60.0,
    6.80: 86.5,
    6.92: 92.5,
    6.98: 90.0,
}


def main():
    df = pd.read_csv(PROC / "supercon2_MODELING_FINAL.csv", low_memory=False)
    feat_cols = [c for c in df.columns if c.startswith(MAGPIE_PREFIX)]
    X = df[feat_cols].values.astype(float)
    y_tc = df["tc_K"].values.astype(float)

    scaler = StandardScaler().fit(X)
    X_std = scaler.transform(X)
    cap = 8000
    rng = np.random.default_rng(0)
    if len(y_tc) > cap:
        idx = rng.choice(len(y_tc), size=cap, replace=False)
        X_fit, y_fit = X_std[idx], y_tc[idx]
    else:
        X_fit, y_fit = X_std, y_tc
    surrogate = SVR(kernel="rbf", C=10.0, epsilon=0.1)
    surrogate.fit(X_fit, y_fit)

    n_boot = 20
    boot_models = []
    for b in range(n_boot):
        rb = np.random.default_rng(100 + b)
        bidx = rb.choice(len(y_fit), size=len(y_fit), replace=True)
        m = SVR(kernel="rbf", C=10.0, epsilon=0.1)
        m.fit(X_fit[bidx], y_fit[bidx])
        boot_models.append(m)

    ep = ElementProperty.from_preset("magpie")

    rows = []
    for y_oxygen, real_tc in REAL_YBCO_TC.items():
        formula = f"Ba2.0000Y1.0000Cu3.0000O{y_oxygen:.4f}"
        comp = Composition(formula)
        feats = np.array(ep.featurize(comp), dtype=float).reshape(1, -1)
        x_std = scaler.transform(feats)[0]
        point = float(surrogate.predict(x_std.reshape(1, -1))[0])
        boot_preds = np.array([m.predict(x_std.reshape(1, -1))[0] for m in boot_models])
        rows.append({
            "y_oxygen": y_oxygen, "real_Tc_K": real_tc,
            "predicted_Tc_K": point, "predicted_Tc_std": float(boot_preds.std()),
            "residual_predicted_minus_real": point - real_tc,
        })

    out = pd.DataFrame(rows)
    out.to_csv(MODELS / "cuprate_doping_series_case_study.csv", index=False)
    print(out.to_string(index=False))

    corr = float(np.corrcoef(out["y_oxygen"], out["real_Tc_K"])[0, 1])
    pred_corr = float(np.corrcoef(out["y_oxygen"], out["predicted_Tc_K"])[0, 1])
    mae = float(np.mean(np.abs(out["residual_predicted_minus_real"])))
    summary = {
        "n_points": len(out),
        "real_Tc_vs_y_pearson_r": corr,
        "predicted_Tc_vs_y_pearson_r": pred_corr,
        "MAE_predicted_vs_real_K": mae,
        "max_abs_residual_K": float(out["residual_predicted_minus_real"].abs().max()),
    }
    with open(MODELS / "cuprate_doping_series_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

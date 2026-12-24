"""
Surrogate-guided cuprate candidate search, restricted to the real
Y(1-x)Ca(x)Ba2Cu3Oy solid solution: cation ratio fixed at the true 2:1:3
Ba:Y:Cu stoichiometry, oxygen content and Ca-doping as the only free
parameters within their established phase-stability ranges, and a real
charge-balance constraint on the required average Cu oxidation state.
Two-objective NSGA-II search (maximize predicted Tc, minimize Williams-plot
leverage), with predictive uncertainty from a bootstrap-resampled SVR
ensemble. Every reported value is a pure ML-surrogate prediction; no new
DFT or experimental work is performed or implied.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from pymatgen.core import Composition
from matminer.featurizers.composition import ElementProperty
from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize as pymoo_minimize

base = Path(__file__).resolve().parent.parent
proc = base / "data" / "processed"
models_dir = base / "models"
MAGPIE_PREFIX = "MagpieData "


def load_table(fname):
    df = pd.read_csv(proc / fname, low_memory=False)
    feat_cols = [c for c in df.columns if c.startswith(MAGPIE_PREFIX)]
    X = df[feat_cols].values.astype(float)
    y = df["tc_K"].values.astype(float)
    return X, y, feat_cols


X_s2, y_s2, feat_cols = load_table("supercon2_MODELING_FINAL.csv")
p = X_s2.shape[1]

scaler = StandardScaler().fit(X_s2)
X_s2_std = scaler.transform(X_s2)
cap = 8000
rng_fit = np.random.default_rng(0)
if len(y_s2) > cap:
    idx = rng_fit.choice(len(y_s2), size=cap, replace=False)
    X_fit, y_fit = X_s2_std[idx], y_s2[idx]
else:
    X_fit, y_fit = X_s2_std, y_s2
surrogate = SVR(kernel="rbf", C=10.0, epsilon=0.1)
surrogate.fit(X_fit, y_fit)

# Bootstrap ensemble for predictive uncertainty (20 members, resampled
# training rows, same kernel/hyperparameters as the point-estimate surrogate).
N_BOOT_MODELS = 20
boot_models = []
for b in range(N_BOOT_MODELS):
    rb = np.random.default_rng(100 + b)
    bidx = rb.choice(len(y_fit), size=len(y_fit), replace=True)
    m = SVR(kernel="rbf", C=10.0, epsilon=0.1)
    m.fit(X_fit[bidx], y_fit[bidx])
    boot_models.append(m)

XtX_inv = np.linalg.pinv(X_s2_std.T @ X_s2_std)
n_train = X_s2_std.shape[0]
h_star = 3 * p / n_train


def leverage(x_std_row):
    return float(x_std_row @ XtX_inv @ x_std_row)


ep = ElementProperty.from_preset("magpie")

BA_COEFF, Y_COEFF, CU_COEFF = 2.0, 1.0, 3.0
CU_VALENCE_MIN, CU_VALENCE_MAX = 2.0, 3.3


def required_cu_valence(y_oxygen, x_ca):
    """Charge balance: 2*Ba(+2) + (1-x)*Y(+3) + x*Ca(+2) + 3*avg_Cu_valence
    = y*O(-2). Solve for avg_Cu_valence."""
    cation_charge_fixed = 2 * BA_COEFF + (1 - x_ca) * Y_COEFF * 3 + x_ca * Y_COEFF * 2
    anion_charge = y_oxygen * 2
    return (anion_charge - cation_charge_fixed) / (CU_COEFF)


def build_composition(y_oxygen, x_ca):
    formula = (f"Ba{BA_COEFF:.4f}Y{(1 - x_ca) * Y_COEFF:.4f}"
               f"Ca{x_ca * Y_COEFF:.4f}Cu{CU_COEFF:.4f}O{y_oxygen:.4f}")
    return Composition(formula)


def featurize(y_oxygen, x_ca):
    comp = build_composition(y_oxygen, x_ca)
    feats = np.array(ep.featurize(comp), dtype=float).reshape(1, -1)
    return scaler.transform(feats)[0], comp.reduced_formula


def predict_with_uncertainty(x_std):
    point = surrogate.predict(x_std.reshape(1, -1))[0]
    boot_preds = np.array([m.predict(x_std.reshape(1, -1))[0] for m in boot_models])
    return float(point), float(boot_preds.std()), boot_preds


class YBCOChargeConstrainedProblem(ElementwiseProblem):
    def __init__(self):
        super().__init__(n_var=2, n_obj=2, n_constr=1,
                          xl=np.array([6.0, 0.0]), xu=np.array([7.0, 0.20]))

    def _evaluate(self, v, out, *args, **kwargs):
        y_oxygen, x_ca = v
        cu_val = required_cu_valence(y_oxygen, x_ca)
        constraint_violation = max(CU_VALENCE_MIN - cu_val, cu_val - CU_VALENCE_MAX, 0.0)
        try:
            x_std, _ = featurize(y_oxygen, x_ca)
            pred_tc, unc, _ = predict_with_uncertainty(x_std)
            lev = leverage(x_std)
        except Exception:
            pred_tc, lev = -1e6, 1e6
        out["F"] = [-pred_tc, lev]
        out["G"] = [constraint_violation]


problem = YBCOChargeConstrainedProblem()
algorithm = NSGA2(pop_size=60)
result = pymoo_minimize(problem, algorithm, ("n_gen", 40), seed=0, verbose=True)

rows = []
if result.X is not None:
    X_arr = np.atleast_2d(result.X)
    F_arr = np.atleast_2d(result.F)
    for v, obj in zip(X_arr, F_arr):
        y_oxygen, x_ca = v
        x_std, formula = featurize(y_oxygen, x_ca)
        pred_tc, unc, _ = predict_with_uncertainty(x_std)
        lev = leverage(x_std)
        cu_val = required_cu_valence(y_oxygen, x_ca)
        rows.append(dict(
            formula=formula, oxygen_y=y_oxygen, ca_doping_x=x_ca,
            required_avg_Cu_valence=cu_val, predicted_Tc_K=pred_tc,
            predicted_Tc_uncertainty_std_K=unc, leverage=lev,
            inside_applicability_domain=bool(lev <= h_star),
            at_oxygen_upper_bound=bool(y_oxygen > 6.98),
            at_ca_upper_bound=bool(x_ca > 0.198),
        ))

pareto_df = pd.DataFrame(rows).drop_duplicates(subset="formula").sort_values(
    "predicted_Tc_K", ascending=False)
pareto_df.to_csv(models_dir / "inverse_design_v2_cuprate_pareto.csv", index=False)

# Real experimentally optimal YBCO (y=6.92, x=0, ambient Tc ~92-93 K,
# Jorgensen et al. 1990) -- the honest comparison baseline.
x_opt_std, opt_formula = featurize(6.92, 0.0)
opt_pred, opt_unc, _ = predict_with_uncertainty(x_opt_std)
opt_lev = leverage(x_opt_std)

best = pareto_df.iloc[0] if len(pareto_df) else None

summary = {
    "h_star_applicability_domain_threshold": h_star,
    "real_optimal_YBCO_y6.92_x0": {
        "formula": opt_formula, "predicted_Tc_K": opt_pred,
        "predicted_Tc_uncertainty_std_K": opt_unc, "leverage": opt_lev,
        "experimental_reference_Tc_K": "approximately 92-93 (Jorgensen et al. 1990)",
    },
    "best_pareto_candidate": best.to_dict() if best is not None else None,
    "n_pareto_candidates_total": len(pareto_df),
    "n_at_oxygen_boundary": int(pareto_df["at_oxygen_upper_bound"].sum()) if len(pareto_df) else 0,
    "n_at_ca_boundary": int(pareto_df["at_ca_upper_bound"].sum()) if len(pareto_df) else 0,
}
with open(models_dir / "inverse_design_v2_summary.json", "w") as f:
    json.dump(summary, f, indent=2, default=str)

print(f"h* = {h_star:.4f}")
print("Real optimal YBCO (y=6.92, x=0):", json.dumps(summary["real_optimal_YBCO_y6.92_x0"], indent=2))
print(pareto_df.to_string(index=False))
print(f"\n{len(pareto_df)} unique Pareto candidates saved to inverse_design_v2_cuprate_pareto.csv")
print(f"Boundary-sensitivity: {summary['n_at_oxygen_boundary']} at oxygen upper bound, "
      f"{summary['n_at_ca_boundary']} at Ca-doping upper bound (out of {len(pareto_df)}).")

"""
22_inverse_design_nsga2.py -- a scoped, honestly-caveated inverse-design
step: use the already-trained, already-validated SuperCon2-to-official
surrogate (SVR RBF, full SuperCon2 training set -- this paper's one robust
cross-database transfer direction, cuprate family specifically) inside a
real multi-objective genetic algorithm (NSGA-II, via pymoo) to search for
candidate cuprate stoichiometries predicted to have higher Tc while staying
inside the model's own applicability domain.

Scope, deliberately narrow and stated as such:
  - Search space: continuous stoichiometric coefficients of the SAME FOUR
    elements as the most common cuprate composition in the SuperCon2
    training data (Ba2YCu3O7, 91 rows -- classic YBCO), bounded to
    0.3x-3.0x of each element's original coefficient. This is a real,
    chemically interpretable, directly buildable composition space (every
    candidate is an actual Ba-Y-Cu-O stoichiometry), not an abstract
    descriptor-space search that wouldn't map back to a real material.
  - Objectives: (1) maximize the surrogate's predicted Tc, (2) minimize
    Williams-plot leverage against the SuperCon2 training set (stay inside
    the applicability domain rather than extrapolating into untested
    feature space).
  - No new DFT/atomistic/experimental work is performed or implied --
    every candidate reported here is a pure ML-surrogate prediction.
"""
import sys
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

sys.path.insert(0, str(Path(__file__).parent))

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

# Fit the surrogate exactly as the headline SuperCon2-to-official result does
# (SVR RBF, capped at 8,000 rows for tractability, same cap used everywhere
# else in this paper's SVR fits).
scaler = StandardScaler().fit(X_s2)
X_s2_std = scaler.transform(X_s2)
cap = 8000
rng = np.random.default_rng(0)
if len(y_s2) > cap:
    idx = rng.choice(len(y_s2), size=cap, replace=False)
    X_fit, y_fit = X_s2_std[idx], y_s2[idx]
else:
    X_fit, y_fit = X_s2_std, y_s2
surrogate = SVR(kernel="rbf", C=10.0, epsilon=0.1)
surrogate.fit(X_fit, y_fit)

# Williams-plot leverage reference (hat matrix) against the FULL SuperCon2
# training feature space, same formula used in 06_core_additions.py.
XtX_inv = np.linalg.pinv(X_s2_std.T @ X_s2_std)
n_train = X_s2_std.shape[0]
h_star = 3 * p / n_train


def leverage(x_std_row):
    return float(x_std_row @ XtX_inv @ x_std_row)


ep = ElementProperty.from_preset("magpie")

PARENT_ELEMENTS = ["Ba", "Y", "Cu", "O"]
PARENT_COEFFS = np.array([2.0, 1.0, 3.0, 7.0])
LOWER = PARENT_COEFFS * 0.3
UPPER = PARENT_COEFFS * 3.0


def featurize_candidate(coeffs):
    formula = "".join(f"{el}{c:.4f}" for el, c in zip(PARENT_ELEMENTS, coeffs))
    comp = Composition(formula)
    feats = ep.featurize(comp)
    x = np.array(feats, dtype=float).reshape(1, -1)
    x_std = scaler.transform(x)[0]
    return x_std, comp.reduced_formula


class CuprateDesignProblem(ElementwiseProblem):
    def __init__(self):
        super().__init__(n_var=4, n_obj=2, n_constr=0, xl=LOWER, xu=UPPER)

    def _evaluate(self, coeffs, out, *args, **kwargs):
        try:
            x_std, _ = featurize_candidate(coeffs)
        except Exception:
            out["F"] = [1e6, 1e6]
            return
        pred_tc = surrogate.predict(x_std.reshape(1, -1))[0]
        lev = leverage(x_std)
        out["F"] = [-pred_tc, lev]  # pymoo minimizes -> minimize -Tc (maximize Tc), minimize leverage


problem = CuprateDesignProblem()
algorithm = NSGA2(pop_size=40)
result = pymoo_minimize(problem, algorithm, ("n_gen", 30), seed=0, verbose=True)

rows = []
for coeffs, obj in zip(result.X, result.F):
    x_std, formula = featurize_candidate(coeffs)
    pred_tc = -obj[0]
    lev = obj[1]
    rows.append(dict(formula=formula,
                      Ba=coeffs[0], Y=coeffs[1], Cu=coeffs[2], O=coeffs[3],
                      predicted_Tc_K=pred_tc, leverage=lev,
                      inside_applicability_domain=bool(lev <= h_star)))

pareto_df = pd.DataFrame(rows).drop_duplicates(subset="formula").sort_values("predicted_Tc_K", ascending=False)
pareto_df.to_csv(models_dir / "inverse_design_cuprate_pareto.csv", index=False)
print(f"h* (applicability-domain threshold) = {h_star:.4f}")
print(f"Parent composition Ba2YCu3O7: predicted Tc = "
      f"{surrogate.predict(featurize_candidate(PARENT_COEFFS)[0].reshape(1, -1))[0]:.2f} K, "
      f"leverage = {leverage(featurize_candidate(PARENT_COEFFS)[0]):.4f}")
print(pareto_df.to_string(index=False))
print(f"\n{len(pareto_df)} unique Pareto-front candidates saved to inverse_design_cuprate_pareto.csv")

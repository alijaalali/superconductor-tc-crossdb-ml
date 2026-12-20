"""
21_physics_baseline_matthias.py -- a physics/empirical baseline comparison,
restricted honestly to the conventional (phonon-mediated, BCS-type)
superconductor families where it has a real historical basis: Matthias's
empirical valence-electron-concentration (VEC) rule (B.T. Matthias, Phys.
Rev. 97, 74 (1955)), which reports favorable conditions for
superconductivity near 5 and 7 valence electrons per atom for elemental/
simple superconductors.

This is NOT a first-principles (DFT) calculation -- no new atomistic work is
done, consistent with this program's standing rule. The functional FORM
(a sum of two peaks centered at VEC=5 and VEC=7) and the PEAK LOCATIONS are
fixed from the literature, not fit to our data; only the peak amplitudes
and widths (4 free parameters total) are calibrated by least squares on
each direction's training database, restricted to the elemental-BCS,
A15-type, and MgB2-type families (the families Matthias's rule was
originally built from). The resulting curve is then evaluated zero-shot on
the matching novel-subset test families in the other database, exactly
the same protocol used for every ML model in this paper, so it is a fair,
like-for-like physics-vs-ML comparison restricted to the subset of
chemistry where a literature physical heuristic actually exists.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

sys.path.insert(0, str(Path(__file__).parent))
from family_lib import add_family_column

base = Path(__file__).resolve().parent.parent
proc = base / "data" / "processed"
models_dir = base / "models"
MAGPIE_PREFIX = "MagpieData "
VEC_COL = "MagpieData mean NValence"
CONVENTIONAL_FAMILIES = {"elemental_BCS", "A15_type", "MgB2_type"}


def load_table(fname):
    df = pd.read_csv(proc / fname, low_memory=False)
    df = add_family_column(df)
    y = df["tc_K"].values.astype(float)
    vec = df[VEC_COL].values.astype(float)
    overlap = df["in_other_db"].values.astype(bool)
    fam = df["superconductor_family"].values
    return y, vec, ~overlap, fam


def r2(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    return 1 - ss_res / ss_tot if ss_tot > 0 else np.nan


def matthias_curve(vec, A1, w1, A2, w2):
    """Fixed peak locations (VEC=5, VEC=7) per Matthias (1955); only
    amplitude and width are data-calibrated."""
    return (A1 * np.exp(-((vec - 5.0) ** 2) / (2 * w1 ** 2))
            + A2 * np.exp(-((vec - 7.0) ** 2) / (2 * w2 ** 2)))


y_off, vec_off, novel_off, fam_off = load_table("supercon_official_MODELING_FINAL.csv")
y_s2, vec_s2, novel_s2, fam_s2 = load_table("supercon2_MODELING_FINAL.csv")

DIRECTIONS = {
    "official_to_supercon2": dict(
        vec_train=vec_off, y_train=y_off, fam_train=fam_off,
        vec_test=vec_s2[novel_s2], y_test=y_s2[novel_s2], fam_test=fam_s2[novel_s2]),
    "supercon2_to_official": dict(
        vec_train=vec_s2, y_train=y_s2, fam_train=fam_s2,
        vec_test=vec_off[novel_off], y_test=y_off[novel_off], fam_test=fam_off[novel_off]),
}

rows = []
for direction, d in DIRECTIONS.items():
    train_mask = np.isin(d["fam_train"], list(CONVENTIONAL_FAMILIES))
    test_mask = np.isin(d["fam_test"], list(CONVENTIONAL_FAMILIES))
    n_train = train_mask.sum()
    n_test = test_mask.sum()
    if n_train < 10 or n_test < 5:
        print(f"{direction}: too few conventional-family rows (train={n_train}, test={n_test}), skipping")
        continue

    vec_tr, y_tr = d["vec_train"][train_mask], d["y_train"][train_mask]
    vec_te, y_te = d["vec_test"][test_mask], d["y_test"][test_mask]

    p0 = [y_tr.max(), 1.0, y_tr.max(), 1.0]
    try:
        popt, _ = curve_fit(matthias_curve, vec_tr, y_tr, p0=p0, maxfev=20000,
                             bounds=([0, 0.1, 0, 0.1], [2000, 10, 2000, 10]))
    except RuntimeError as e:
        print(f"{direction}: curve_fit failed ({e}), skipping")
        continue

    pred_train = matthias_curve(vec_tr, *popt)
    pred_test = matthias_curve(vec_te, *popt)
    r2_train = r2(y_tr, pred_train)
    r2_test = r2(y_te, pred_test)
    mae_test = np.mean(np.abs(y_te - pred_test))

    rows.append(dict(direction=direction, n_train=int(n_train), n_test=int(n_test),
                      A1=popt[0], w1=popt[1], A2=popt[2], w2=popt[3],
                      r2_train_fit=r2_train, r2_test_novel=r2_test, mae_test_novel=mae_test))
    print(f"{direction}: n_train={n_train}, n_test={n_test}, "
          f"fit R2={r2_train:.3f}, novel-subset R2={r2_test:.3f}, MAE={mae_test:.2f} K")

baseline_df = pd.DataFrame(rows)
baseline_df.to_csv(models_dir / "physics_baseline_matthias.csv", index=False)
print(baseline_df.to_string(index=False))

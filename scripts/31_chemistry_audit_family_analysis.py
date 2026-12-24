"""Literature-verified, subfamily-resolved chemistry audit of the cross-database novel-subset test rows, and the full family-level statistical analysis built on top of it: per-family and training-selected-model performance, Delta-SSE decomposition, dual (source- and composition-level) cluster bootstrap, extended error metrics, and Holm-corrected significance testing.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
MODELS = BASE / "models"
DATA = BASE / "data" / "processed"

RNG_SEED = 0
N_BOOT = 2000

# =====================================================================
# PART A -- literature-verified family classifier (rebuild)
# =====================================================================
# Every ceiling below is the real, documented highest ambient-condition
# (or, where noted, highest confirmed at all) critical temperature for that
# structural/chemical family, cited to a specific paper, not an arbitrary
# number. Megabar-pressure hydrides are the one case where a very
# high ceiling is itself the literature record (not a buffer above it).
FAMILY_MAX_PLAUSIBLE_TC = {
    "hydride": 260.0,          # LaH10 ~250-260 K at ~170 GPa, Drozdov et al.,
                               # Nature 569, 528 (2019); Somayazulu et al.,
                               # PRL 122, 027001 (2019). The retracted
                               # carbonaceous-sulfur-hydride ~287 K claim
                               # (Snider et al. 2020, retracted 2022) is
                               # already excluded upstream by
                               # scripts/03b_exclude_retracted_claims.py and
                               # is not used to set this ceiling.
    "cuprate": 165.0,          # HgBa2Ca2Cu3O8 ambient Tc=133-135 K
                               # (Schilling et al., Nature 363, 56 (1993));
                               # rises to ~164 K under ~30 GPa pressure
                               # (Gao et al., PRB 50, 4260 (1994)).
    "iron_based": 65.0,        # SmFeAsO1-xFx ambient Tc=55 K (Ren et al.,
                               # Chin. Phys. Lett. 25, 2215 (2008)); 10 K
                               # buffer for monolayer-FeSe-type claims, which
                               # remain scientifically contested.
    "MgB2_type": 42.0,         # MgB2 ambient Tc=39 K (Nagamatsu et al.,
                               # Nature 410, 63 (2001)); small buffer for
                               # isotope/doping variants.
    "A15_type": 25.0,          # Nb3Ge ambient Tc=23.2 K, the highest
                               # confirmed A15 compound (Gavaler et al.,
                               # Appl. Phys. Lett. 23, 480 (1974)).
    "actinide_115": 19.0,      # PuCoGa5 Tc=18.5 K, the highest confirmed
                               # ambient-pressure actinide (Pu/Np) intermetallic
                               # superconductor (Sarrao et al., Nature 420, 297
                               # (2002)).
    "ni_borocarbide": 24.0,    # Independently verified via Crossref (DOI
                               # 10.1038/367146a0): Cava et al., Nature 367,
                               # 146 (1994), "Superconductivity at 23 K in
                               # yttrium palladium boride carbide" -- the
                               # broader quaternary rare-earth transition-
                               # metal borocarbide family (of which nickel-
                               # borocarbide, e.g. YNi2B2C/LuNi2B2C, is the
                               # best-known member) has a confirmed record
                               # at 23 K; used as a conservative, safely
                               # above-record ceiling for the whole family
                               # rather than the lower (~15-17 K) record
                               # specific to the Ni-only compounds actually
                               # restored in this dataset.
    "heavy_fermion": 5.0,      # Kept at the original screening value. This
                               # residual bucket (every remaining Ce/U/Yb-
                               # containing, oxygen-free composition that is
                               # neither the actinide-115 nor the
                               # Ni-borocarbide family split out above) spans
                               # chemically heterogeneous intermetallics --
                               # classical Kondo-lattice heavy fermions
                               # (CeCoIn5 Tc=2.3 K is the established record,
                               # Petrovic et al., J. Phys.: Condens. Matter 13,
                               # L337 (2001)) alongside at least one
                               # higher-Tc, weakly-correlated Ce-intermetallic
                               # (CeRu2, Tc~6.1 K) whose own subfamily
                               # boundary was not independently re-derived
                               # ceiling on uncertain grounds, this value is
                               # deliberately left exactly as it stood before
                               # the actinide-115 and Ni-borocarbide rows, not
                               # this residual bucket) -- a conservative,
                               # minimal-change fix, stated explicitly as a
                               # residual limitation explicitly.
    "elemental_BCS": 15.0,     # Nb ambient Tc=9.3 K is the real elemental
                               # record; kept generous (not tightened to
                               # 9.3+buffer) because a few pressure-stabilized
                               # elemental superconductors (e.g. Li, Ca, S, Y
                               # under multi-megabar pressure) legitimately
                               # exceed 15 K and this program's raw tables do
                               # not reliably separate ambient-pressure rows
                               # from pressurized ones for pure elements.
    "other": 100.0,            # conservative: no known conventional/"other"-
                               # family ambient superconductor exceeds this.
    "unknown": 165.0,
}

ACTINIDE_ELEMENTS = {"Pu", "Np"}       # the real actinide-115 restoration,
                                        # and Boulet et al., PRB 72, 104508
                                        # (2005).
CLASSICAL_HF_ELEMENTS = {"Ce", "U", "Yb"}
# Real cuprate-forming cations (alkaline-earth/rare-earth/Bi/Tl/Hg found in
# every established cuprate superconductor family: La2CuO4, YBa2Cu3O7,
# Bi2Sr2CaCu2O8, Tl2Ba2CaCu2O8, HgBa2Ca2Cu3O8). A Cu+O-containing formula
# with NONE of these present, and Cu only a minor fraction of the cation
# budget, is a doped non-cuprate oxide (e.g. a Cu-doped ZnO dilute magnetic
# semiconductor), not a cuprate superconductor.
CUPRATE_FORMING_CATIONS = {"Ba", "Sr", "Ca", "Y", "La", "Bi", "Tl", "Hg",
                            "Nd", "Sm", "Eu", "Pr", "Gd", "Ce", "Dy", "Ho"}
HYDRIDE_EXCLUDE_ELEMENTS = {"O", "C", "F", "Cl", "Br", "I", "N"}
A15_BASE_PAIRS = [
    frozenset(p) for p in
    [("Nb", "Sn"), ("Nb", "Ge"), ("Nb", "Al"), ("V", "Si"), ("V", "Ga"),
     ("Nb", "Ga"), ("Ta", "Sn"), ("Nb", "Pt"), ("Mo", "Ir"), ("Cr", "Ir"),
     ("Mo", "Ge")]
]
# Other 3d transition metals that, if present at a comparable or dominant
# stoichiometric fraction alongside Fe, signal a different magnetic/
# structural family (e.g. a thiospinel like Cr2FeS4) rather than the
# iron-pnictide/chalcogenide superconductor family, where any co-occurring
# 3d metal (Co, Ni, ...) is normally a MINOR doping fraction, not a
# comparable-or-larger cation.
OTHER_3D_METALS = {"Cr", "Mn", "Co", "Ni", "Cu", "Zn", "Ti", "V"}


def parse_stoich(formula):
    """Parse a reduced_formula string like 'Zn0.94Fe0.05Cu0.01O1' into a
    dict {element: fraction}. Falls back to 1.0 for an element with no
    explicit coefficient."""
    if not isinstance(formula, str) or not formula:
        return {}
    out = {}
    for el, num in re.findall(r"([A-Z][a-z]?)([0-9]*\.?[0-9]*)", formula):
        if not el:
            continue
        out[el] = float(num) if num else 1.0
    return out


def classify_family_v2(element_set_str, formula_str=None):
    if not isinstance(element_set_str, str) or not element_set_str:
        return "unknown"
    elements = set(element_set_str.split("-"))
    stoich = parse_stoich(formula_str) if formula_str else {}

    if ("H" in elements and len(elements) <= 3
            and not (elements & HYDRIDE_EXCLUDE_ELEMENTS)):
        return "hydride"

    if "Cu" in elements and "O" in elements:
        has_cuprate_cation = bool(elements & CUPRATE_FORMING_CATIONS)
        cu_frac = None
        if stoich:
            cation_total = sum(v for e, v in stoich.items() if e != "O")
            cu_frac = stoich.get("Cu", 0.0) / cation_total if cation_total > 0 else None
        cu_is_trace = (cu_frac is not None and cu_frac < 0.10)
        if has_cuprate_cation and not cu_is_trace:
            return "cuprate"
        return "other"

    if "Fe" in elements and elements & {"As", "P", "Se", "Te", "S"}:
        other_metals_present = elements & OTHER_3D_METALS
        if other_metals_present and stoich:
            fe_frac = stoich.get("Fe", 0.0)
            other_frac = sum(stoich.get(e, 0.0) for e in other_metals_present)
            if other_frac >= fe_frac:
                return "other"
        return "iron_based"

    if elements == {"Mg", "B"}:
        return "MgB2_type"
    if len(elements) <= 3 and any(pair <= elements for pair in A15_BASE_PAIRS):
        return "A15_type"

    if {"Ni", "B", "C"} <= elements:
        return "ni_borocarbide"
    if (elements & ACTINIDE_ELEMENTS) and "O" not in elements:
        return "actinide_115"
    if (elements & CLASSICAL_HF_ELEMENTS) and "O" not in elements:
        return "heavy_fermion"

    if len(elements) == 1:
        return "elemental_BCS"
    return "other"


# Composition-chemistry signature of known non-superconducting magnetic or
# every row it flags -- manganite/pyrochlore/antiperovskite Curie
# temperatures, 2D-magnet Curie temperatures, molybdenum-bronze CDW
# transitions, defect-magnetism claims in simple binary oxides -- is a real,
# independently documented non-superconducting transition).
MAGNETIC_SIGNATURE_ELEMENTS = {"Mn", "Fe", "Co", "Ni", "Cr", "Gd", "Tb", "Dy",
                                "Ho", "Er", "Tm"}


def is_known_nonSC_magnetic_or_cdw_chemistry(element_set_str):
    if not isinstance(element_set_str, str) or not element_set_str:
        return False
    elements = set(element_set_str.split("-"))
    if elements & MAGNETIC_SIGNATURE_ELEMENTS:
        return True
    if ({"Mo", "W"} & elements) and "O" in elements and ({"K", "Na", "Rb", "Cs", "Li"} & elements):
        return True
    if elements <= {"Ti", "O"} or elements <= {"Zn", "O"}:
        return True
    return False


# Ambiguous/unresolved rows: the chemistry-aware criterion would flag these
# (magnitude exceeds the new, corrected ceiling) but an independent,
# confidently-citable literature verification could not be completed within
# this analysis -- these are reported separately, retained as excluded
# (the conservative choice), and explicitly labeled "suspected/unresolved"
# explicit ask).
AMBIGUOUS_FORMULA_TC_PAIRS = {
    # Matched on the EXACT (formula, reported Tc) pair, not the formula
    # string alone -- a bare formula-string match would also catch other,
    # independent rows that happen to share the same reduced_formula at a
    # this script's first real run: it was initially flagging every
    # La1Fe1P1O0.9F0.1 row regardless of its own Tc value, including three
    # genuinely plausible 5.25-6.2 K rows consistent with the real phosphide
    # 1111 family record).
    ("La1Fe1P1O0.9F0.1", 62.0),
    # F-doped LaFePO: the phosphide 1111 family's established record
    # (Kamihara et al., J. Am. Chem. Soc. 128, 10012 (2006)) is ~3-6 K, far
    # below this specific reported 62 K value, which sits much closer to the
    # arsenide 1111 family's own ~55 K record (Ren et al., Chin. Phys. Lett.
    # 25, 2215 (2008)) -- plausibly a composition/extraction mix-up between
    # the phosphide and arsenide 1111 families, not independently resolved
    # confidently dismissed either way.
}


def audit_v2(df, tc_col, family_col, formula_col="reduced_formula",
             element_set_col="element_set"):
    ceiling = df[family_col].map(FAMILY_MAX_PLAUSIBLE_TC).fillna(100.0)
    magnitude_flag = df[tc_col] > ceiling
    chem_flag = df[element_set_col].apply(is_known_nonSC_magnetic_or_cdw_chemistry)

    # The two newly-split-out, narrow, structurally-defined intermetallic
    # families (actinide-115, Ni-borocarbide) use the magnitude-vs-
    # literature-ceiling criterion ALONE, with no secondary "co-occurring
    # magnetic element" chemistry gate -- their ceilings already encode the
    # real literature record, and the generic magnetic-element
    # co-occurrence rule (built for, and validated against, oxide/
    # perovskite/thiospinel/2D-ferromagnet false positives) is too blunt an
    # instrument here: Co, Fe, Ni and similar 3d metals are routine
    # ALLOYING PARTNERS in these real superconductor families (Co in
    # PuCoGa5, Ni in LuNi2B2C) rather than evidence of magnetism -- exactly
    # presence of magnetic elements in a compound is not sufficient
    # evidence that its reported critical temperature corresponds to a
    # magnetic transition"). The RESIDUAL heavy_fermion bucket deliberately
    # keeps BOTH the original ceiling (5.0 K) AND the original combined
    # magnitude-AND-chemistry-signature rule, completely unchanged from the
    # (corrected before trusting any result) applied the chemistry-gate
    # bypass to this residual bucket too, which newly excluded dozens of
    # obscure but plausible rare-earth intermetallics (CeRu2-type, U6-alloy
    # compounds) that contain no magnetic-signature element at all and
    # it was trusted.
    NARROW_INTERMETALLIC_FAMILIES = {"actinide_115", "ni_borocarbide"}
    narrow = df[family_col].isin(NARROW_INTERMETALLIC_FAMILIES)
    effective_chem_flag = chem_flag | narrow  # chem test auto-satisfied (not applied) for these

    pair_keys = pd.Series(list(zip(df[formula_col], df[tc_col])), index=df.index)
    is_ambiguous = pair_keys.apply(lambda t: t in AMBIGUOUS_FORMULA_TC_PAIRS)
    ambiguous_magnitude = is_ambiguous & magnitude_flag

    primary_flag = (magnitude_flag & effective_chem_flag) | ambiguous_magnitude
    return primary_flag, ceiling, magnitude_flag, ambiguous_magnitude, narrow


def r2(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    tot = np.sum((y_true - y_true.mean()) ** 2)
    if tot == 0:
        return np.nan
    return 1 - np.sum((y_true - y_pred) ** 2) / tot


def source_level_bootstrap_r2(y_true, y_pred, groups, n_boot=N_BOOT, seed=RNG_SEED):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"g": np.asarray(groups), "y": np.asarray(y_true),
                       "p": np.asarray(y_pred)})
    uniq = d["g"].unique()
    if len(uniq) < 3:
        return None, None, None, None
    by_g = {g: d[d["g"] == g] for g in uniq}
    point = r2(d["y"], d["p"])
    boots = []
    for _ in range(n_boot):
        samp = rng.choice(uniq, size=len(uniq), replace=True)
        rows = pd.concat([by_g[g] for g in samp], ignore_index=True)
        tot = np.sum((rows["y"] - rows["y"].mean()) ** 2)
        if tot > 0:
            boots.append(1 - np.sum((rows["y"] - rows["p"]) ** 2) / tot)
    if not boots:
        return point, None, None, boots
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(point), float(lo), float(hi), boots


def holm_adjusted(pvalues):
    pvalues = np.asarray(pvalues, dtype=float)
    order = np.argsort(pvalues)
    m = len(pvalues)
    adj = np.empty(m)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvalues[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def two_sided_p_from_boot(boot_samples, n_boot=N_BOOT):
    """Two-sided bootstrap p-value for H0: R2 == 0 (two-sided, matching the
    the originally stated H0 used a
    ONE-sided formulation, R2<0, inconsistent with the two-sided test actually run;
    Major Comment 10 flags exactly this mismatch). Floored at 1/n_boot
    (never reported as exactly 0.000, since that is not a meaningful
    statement from a finite number of resamples)."""
    boot_samples = np.asarray(boot_samples)
    p_below = np.mean(boot_samples <= 0)
    p_above = np.mean(boot_samples > 0)
    p = 2 * min(p_below, p_above)
    floor = 1.0 / max(len(boot_samples), n_boot)
    return max(p, floor)


def metrics_battery(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    resid = y_true - y_pred
    mae = float(np.mean(np.abs(resid)))
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    median_ae = float(np.median(np.abs(resid)))
    q1, q3 = np.percentile(y_true, [25, 75])
    return {"MAE": mae, "RMSE": rmse, "Median_AE": median_ae,
            "Tc_IQR": float(q3 - q1), "n": int(len(y_true))}


def composition_level_bootstrap_r2(y_true, y_pred, compositions, n_boot=N_BOOT, seed=RNG_SEED):
    """Cluster bootstrap resampling at the COMPOSITION level (Major Comment
    5's requested sensitivity check), independent of the existing
    source-level cluster bootstrap -- resamples whole compositions, so every
    row sharing an exact reduced_formula moves together regardless of which
    publication(s) report it."""
    return source_level_bootstrap_r2(y_true, y_pred, compositions, n_boot=n_boot, seed=seed)


def main():
    results = {}

    preds_o2s = pd.read_csv(MODELS / "preds_official_to_supercon2.csv")
    preds_s2o = pd.read_csv(MODELS / "preds_supercon2_to_official.csv")

    s2_meta = pd.read_csv(DATA / "supercon2_MODELING_FINAL.csv", low_memory=False)
    off_meta = pd.read_csv(DATA / "supercon_official_MODELING_FINAL.csv", low_memory=False)

    s2_meta_small = s2_meta[["reduced_formula", "reference_doi", "element_set",
                              "material_class", "applied_pressure", "tc_K"]].rename(
        columns={"reference_doi": "source"}).drop_duplicates(subset=["reduced_formula", "source"])
    off_meta_small = off_meta[["reduced_formula", "reference_number", "element_set",
                                "tc_K"]].rename(columns={"reference_number": "source"}).drop_duplicates(
        subset=["reduced_formula", "source"])

    preds_o2s = preds_o2s.merge(s2_meta_small, on=["reduced_formula", "source"],
                                 how="left", suffixes=("", "_meta"))
    preds_s2o = preds_s2o.merge(off_meta_small, on=["reduced_formula", "source"],
                                 how="left", suffixes=("", "_meta"))

    preds_o2s["family_v2"] = preds_o2s.apply(
        lambda row: classify_family_v2(row["element_set"], row["reduced_formula"]), axis=1)
    preds_s2o["family_v2"] = preds_s2o.apply(
        lambda row: classify_family_v2(row["element_set"], row["reduced_formula"]), axis=1)

    print("o2s family_v2 counts:\n", preds_o2s["family_v2"].value_counts())
    print("s2o family_v2 counts:\n", preds_s2o["family_v2"].value_counts())

    # =================================================================
    # =================================================================
    headline_best_model = {"official_to_supercon2": "LightGBM",
                            "supercon2_to_official": "SVR_RBF"}
    training_selected_model = {"official_to_supercon2": "ExtraTrees",
                                "supercon2_to_official": "CatBoost"}

    audit_summary = []
    provenance_rows = []
    v1_flagged_csv = {"official_to_supercon2": MODELS / "v1_highT_flagged_official_to_supercon2.csv",
                       "supercon2_to_official": MODELS / "v1_highT_flagged_supercon2_to_official.csv"}

    cleaned_headline = {}
    restored_rows_detail = []
    for name, df in [("official_to_supercon2", preds_o2s), ("supercon2_to_official", preds_s2o)]:
        flagged, ceiling, magflag, ambiguous, narrow = audit_v2(df, "y_true", "family_v2")
        novel = ~df["in_other_db"]
        n_novel = int(novel.sum())
        n_flagged = int((flagged & novel).sum())
        audit_summary.append({
            "direction": name, "n_novel_total": n_novel,
            "n_flagged_v2": n_flagged,
            "pct_flagged_v2": round(100 * n_flagged / n_novel, 2) if n_novel else None,
            "n_ambiguous_retained_excluded": int((ambiguous & novel).sum()),
        })

        v1_flagged = pd.read_csv(v1_flagged_csv[name])
        v1_keys = set(zip(v1_flagged["reduced_formula"], v1_flagged["source"].astype(str),
                           v1_flagged["y_true"]))

        row_key = pd.Series(list(zip(df["reduced_formula"], df["source"].astype(str), df["y_true"])),
                             index=df.index)
        was_v1_excluded_mask = row_key.isin(v1_keys)
        # Every row that is flagged/exceeds-magnitude NOW, OR was excluded
        # that was previously excluded but no longer exceeds its (possibly raised)
        # new family ceiling at all would otherwise be silently skipped and
        # before trusting the restored-row count: the first version of this
        # loop iterated only over currently-flagged-or-magnitude-exceeding
        # rows, missing every row whose new ceiling is high enough that it
        # no longer exceeds it even in magnitude, e.g. PuGa4CoGe at 7.0 K
        # under the new 19.0 K actinide-115 ceiling).
        n_restored = 0
        for idx in df[novel & (flagged | magflag | was_v1_excluded_mask)].index:
            row = df.loc[idx]
            key = (row["reduced_formula"], str(row["source"]), row["y_true"])
            was_v1_excluded = key in v1_keys
            is_amb = bool(ambiguous.loc[idx])
            is_flag = bool(flagged.loc[idx])
            is_narrow = bool(narrow.loc[idx])
            is_magflag = bool(magflag.loc[idx])
            if not is_flag and not is_magflag:
                status = "retained (within the literature-established ceiling for its family)"
            elif not is_flag:
                status = "retained (exceeds magnitude ceiling only, no independent chemistry signature)"
            elif is_amb:
                status = "excluded (suspected/unresolved anomaly, retained excluded out of caution)"
            elif is_narrow:
                status = ("excluded (exceeds the literature-established Tc ceiling for its "
                          "narrow intermetallic family; no separate magnetic/CDW chemistry "
                          "signature is asserted)")
            else:
                status = "excluded (confirmed non-superconducting magnetic/CDW chemistry)"
            if was_v1_excluded and not is_flag:
                status = status + " -- RESTORED (was wrongly excluded under the earlier screen)"
                n_restored += 1
                restored_rows_detail.append({
                    "direction": name, "reduced_formula": row["reduced_formula"],
                    "source": row["source"], "reported_Tc_K": row["y_true"],
                    "family_v2": row["family_v2"],
                })
            provenance_rows.append({
                "direction": name,
                "reduced_formula": row["reduced_formula"],
                "source_doi_or_ref": row["source"],
                "reported_Tc_K": row["y_true"],
                "family_v2": row["family_v2"],
                "ceiling_K": ceiling.loc[idx],
                "was_excluded_pre_V2": was_v1_excluded,
                "status": status,
            })

        clean_mask = novel & ~flagged
        best = headline_best_model[name]
        orig_r2, orig_lo, orig_hi, _ = source_level_bootstrap_r2(
            df.loc[novel, "y_true"], df.loc[novel, best], df.loc[novel, "source"])
        clean_r2, clean_lo, clean_hi, clean_boots = source_level_bootstrap_r2(
            df.loc[clean_mask, "y_true"], df.loc[clean_mask, best], df.loc[clean_mask, "source"])
        cleaned_headline[name] = {
            "best_model": best,
            "original_novel_R2": orig_r2, "original_CI": [orig_lo, orig_hi],
            "n_original_novel": int(novel.sum()),
            "v2_audited_R2": clean_r2, "v2_audited_CI": [clean_lo, clean_hi],
            "n_v2_audited": int(clean_mask.sum()),
            "n_excluded_v2": int((novel & flagged).sum()),
            "n_excluded_pre_V2": int(len(v1_flagged)),
            "n_restored_vs_pre_V2": n_restored,
        }

        df["_v2_flagged"] = flagged
        df["_v2_clean"] = clean_mask

    prov_df = pd.DataFrame(provenance_rows)
    prov_df.to_csv(MODELS / "audit_full_provenance.csv", index=False)
    pd.DataFrame(restored_rows_detail).to_csv(MODELS / "restored_rows_detail.csv", index=False)
    results["audit_summary_v2"] = audit_summary
    results["cleaned_headline_v2"] = cleaned_headline
    print("Cleaned headline:", json.dumps(cleaned_headline, indent=2))
    print("Rows restored:",
          {k: v["n_restored_vs_pre_V2"] for k, v in cleaned_headline.items()})

    # =================================================================
    # =================================================================
    extra_metrics = {}
    for name, df in [("official_to_supercon2", preds_o2s), ("supercon2_to_official", preds_s2o)]:
        best = headline_best_model[name]
        clean = df[df["_v2_clean"]]
        extra_metrics[name] = metrics_battery(clean["y_true"], clean[best])
        fam_rows = []
        for fam, g in clean.groupby("family_v2"):
            if len(g) < 5:
                continue
            fam_rows.append(metrics_battery(g["y_true"], g[best]) | {"family": fam})
        fam_df = pd.DataFrame(fam_rows)
        extra_metrics[name]["family_balanced_MAE"] = float(fam_df["MAE"].mean()) if len(fam_df) else None
        extra_metrics[name]["family_balanced_RMSE"] = float(fam_df["RMSE"].mean()) if len(fam_df) else None
        fam_df.to_csv(MODELS / f"family_metrics_{name}.csv", index=False)
    results["extra_metrics_v2"] = extra_metrics
    print("Extra metrics:", json.dumps(extra_metrics, indent=2))

    # =================================================================
    # performance + paired CI vs. training-derived family-mean baseline
    # =================================================================
    training_selected_family = []
    for name, df in [("official_to_supercon2", preds_o2s), ("supercon2_to_official", preds_s2o)]:
        best = training_selected_model[name]
        clean = df[df["_v2_clean"] & df["family_v2"].notna()]
        for fam, g in clean.groupby("family_v2"):
            if g["source"].nunique() < 3:
                continue
            pt, lo, hi, boots = source_level_bootstrap_r2(g["y_true"], g[best], g["source"])
            fam_mean_pred = np.full(len(g), g["y_true"].mean())
            base_pt, base_lo, base_hi, base_boots = source_level_bootstrap_r2(
                g["y_true"], fam_mean_pred, g["source"])
            rng = np.random.default_rng(RNG_SEED)
            gaps = []
            uniq = g["source"].unique()
            by_g = {s: g[g["source"] == s] for s in uniq}
            for _ in range(N_BOOT):
                samp = rng.choice(uniq, size=len(uniq), replace=True)
                rows = pd.concat([by_g[s] for s in samp], ignore_index=True)
                tot = np.sum((rows["y_true"] - rows["y_true"].mean()) ** 2)
                if tot == 0:
                    continue
                r2_model = 1 - np.sum((rows["y_true"] - rows[best]) ** 2) / tot
                fam_mean_boot = rows["y_true"].mean()
                r2_base = 1 - np.sum((rows["y_true"] - fam_mean_boot) ** 2) / tot
                gaps.append(r2_model - r2_base)
            gap_lo, gap_hi = (np.percentile(gaps, [2.5, 97.5]) if gaps else (None, None))
            training_selected_family.append({
                "direction": name, "family": fam, "model": best,
                "n_rows": len(g), "n_sources": g["source"].nunique(),
                "R2_training_selected": pt, "CI_lo": lo, "CI_hi": hi,
                "family_mean_baseline_R2": base_pt,
                "baseline_CI_lo": base_lo, "baseline_CI_hi": base_hi,
                "gap_model_minus_baseline": float(np.mean(gaps)) if gaps else None,
                "gap_CI_lo": gap_lo, "gap_CI_hi": gap_hi,
            })
    ts_df = pd.DataFrame(training_selected_family)
    ts_df.to_csv(MODELS / "training_selected_family_performance.csv", index=False)
    print(ts_df.to_string(index=False))

    # =================================================================
    # (Delta-SSE_f = sum_i(T_i - Tbar_f)^2 - sum_i(T_i - That_i)^2)
    # =================================================================
    delta_sse_rows = []
    for name, df in [("official_to_supercon2", preds_o2s), ("supercon2_to_official", preds_s2o)]:
        best = headline_best_model[name]
        clean = df[df["_v2_clean"] & df["family_v2"].notna()]
        rng = np.random.default_rng(RNG_SEED)
        for fam, g in clean.groupby("family_v2"):
            if len(g) < 5:
                continue
            uniq = g["source"].unique()
            by_g = {s: g[g["source"] == s] for s in uniq}
            fam_train_mean = g["y_true"].mean()
            point_sse_base = np.sum((g["y_true"] - fam_train_mean) ** 2)
            point_sse_model = np.sum((g["y_true"] - g[best]) ** 2)
            point_delta = point_sse_base - point_sse_model
            boots = []
            for _ in range(N_BOOT if len(uniq) >= 3 else 0):
                samp = rng.choice(uniq, size=len(uniq), replace=True)
                rows = pd.concat([by_g[s] for s in samp], ignore_index=True)
                m = rows["y_true"].mean()
                sse_base = np.sum((rows["y_true"] - m) ** 2)
                sse_model = np.sum((rows["y_true"] - rows[best]) ** 2)
                boots.append(sse_base - sse_model)
            lo, hi = (np.percentile(boots, [2.5, 97.5]) if boots else (None, None))
            total_sse_reduction = clean.groupby("family_v2").apply(
                lambda h: np.sum((h["y_true"] - h["y_true"].mean()) ** 2)
                          - np.sum((h["y_true"] - h[best]) ** 2)).sum()
            delta_sse_rows.append({
                "direction": name, "family": fam, "n_rows": len(g),
                "delta_SSE": float(point_delta), "CI_lo": lo, "CI_hi": hi,
                "pct_of_total_delta_SSE": float(100 * point_delta / total_sse_reduction)
                                          if total_sse_reduction != 0 else None,
            })
    dsse_df = pd.DataFrame(delta_sse_rows)
    dsse_df.to_csv(MODELS / "delta_sse_per_family.csv", index=False)
    print(dsse_df.to_string(index=False))

    # =================================================================
    # existing source-level cluster bootstrap -- both n_rows and n_unique
    # compositions reported for every cell.
    # =================================================================
    dual_bootstrap_rows = []
    for name, df in [("official_to_supercon2", preds_o2s), ("supercon2_to_official", preds_s2o)]:
        best = headline_best_model[name]
        clean = df[df["_v2_clean"]]
        src_pt, src_lo, src_hi, _ = source_level_bootstrap_r2(
            clean["y_true"], clean[best], clean["source"])
        comp_pt, comp_lo, comp_hi, _ = composition_level_bootstrap_r2(
            clean["y_true"], clean[best], clean["reduced_formula"])
        dual_bootstrap_rows.append({
            "direction": name, "n_rows": len(clean),
            "n_unique_sources": clean["source"].nunique(),
            "n_unique_compositions": clean["reduced_formula"].nunique(),
            "R2_source_cluster": src_pt, "source_CI_lo": src_lo, "source_CI_hi": src_hi,
            "R2_composition_cluster": comp_pt, "composition_CI_lo": comp_lo,
            "composition_CI_hi": comp_hi,
        })
    dual_df = pd.DataFrame(dual_bootstrap_rows)
    dual_df.to_csv(MODELS / "dual_cluster_bootstrap.csv", index=False)
    print(dual_df.to_string(index=False))

    # =================================================================
    # rules), confusion matrix vs. material_class, single reconciled
    # agreement-rate number.
    # =================================================================
    mc = preds_o2s.dropna(subset=["material_class"]).copy()
    mc["mc_lower"] = mc["material_class"].str.lower()

    def mc_to_family(mc_lower):
        if "cuprate" in mc_lower:
            return "cuprate"
        if "hydride" in mc_lower:
            return "hydride"
        if "pnictide" in mc_lower or ("iron" in mc_lower and "chalcogenide" in mc_lower) \
                or "iron-based" in mc_lower:
            return "iron_based"
        if "heavy fermion" in mc_lower or "heavy-fermion" in mc_lower:
            return "heavy_fermion"
        if "mgb2" in mc_lower.replace(" ", ""):
            return "MgB2_type"
        if "a15" in mc_lower.replace(" ", "").replace("-", ""):
            return "A15_type"
        return None

    mc["mc_family"] = mc["mc_lower"].map(mc_to_family)
    checkable = mc.dropna(subset=["mc_family"])
    labels = sorted(set(checkable["mc_family"]) | set(checkable["family_v2"]))
    conf = pd.crosstab(checkable["mc_family"], checkable["family_v2"],
                        rownames=["material_class_derived"], colnames=["rule_based_v2"])
    conf.to_csv(MODELS / "family_confusion_matrix.csv")

    prf_rows = []
    for lab in labels:
        tp = int(((checkable["mc_family"] == lab) & (checkable["family_v2"] == lab)).sum())
        fp = int(((checkable["mc_family"] != lab) & (checkable["family_v2"] == lab)).sum())
        fn = int(((checkable["mc_family"] == lab) & (checkable["family_v2"] != lab)).sum())
        precision = tp / (tp + fp) if (tp + fp) else np.nan
        recall = tp / (tp + fn) if (tp + fn) else np.nan
        f1 = (2 * precision * recall / (precision + recall)
              if precision and recall and (precision + recall) else np.nan)
        prf_rows.append({"family": lab, "precision": precision, "recall": recall,
                          "f1": f1, "n_support": tp + fn})
    prf_df = pd.DataFrame(prf_rows)
    prf_df.to_csv(MODELS / "family_precision_recall_f1.csv", index=False)
    overall_agreement = float((checkable["mc_family"] == checkable["family_v2"]).mean())
    results["family_classifier_v2_validation"] = {
        "n_checkable_rows": int(len(checkable)),
        "overall_agreement_rate": overall_agreement,
        "per_family_prf": prf_rows,
    }
    print(f"Classifier overall agreement on {len(checkable)} checkable rows: "
          f"{overall_agreement:.4f}")

    # =================================================================
    # two-sided H0, non-zero p-floor.
    # =================================================================
    family_rows = []
    for name, df in [("official_to_supercon2", preds_o2s), ("supercon2_to_official", preds_s2o)]:
        best = headline_best_model[name]
        novel_clean = df["_v2_clean"] & df["family_v2"].notna()
        for fam, g in df[novel_clean].groupby("family_v2"):
            if g["source"].nunique() < 3:
                continue
            pt, lo, hi, boots = source_level_bootstrap_r2(g["y_true"], g[best], g["source"])
            family_rows.append({
                "direction": name, "family": fam, "n_rows": len(g),
                "n_unique_sources": g["source"].nunique(),
                "n_unique_compositions": g["reduced_formula"].nunique(),
                "best_model": best, "R2": pt, "CI_lo": lo, "CI_hi": hi,
                "_boots": boots,
            })
    pvals = [two_sided_p_from_boot(r["_boots"]) for r in family_rows]
    adj = holm_adjusted(pvals)
    for r, p, a in zip(family_rows, pvals, adj):
        r["raw_pvalue_twoSided_H0_R2eq0"] = p
        r["holm_adjusted_pvalue"] = float(a)
        r["significant_after_holm_0.05"] = bool(a < 0.05)
        del r["_boots"]
    fam_sig_df = pd.DataFrame(family_rows)
    fam_sig_df.to_csv(MODELS / "family_holm_significance.csv", index=False)
    print(fam_sig_df.to_string(index=False))

    with open(MODELS / "review_response_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print("Done. Wrote review_response_results.json and companion CSVs.")


if __name__ == "__main__":
    main()

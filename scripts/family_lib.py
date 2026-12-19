"""
Rule-based superconductor-family classifier, built from each row's own
`element_set` (pipe-free, dash-joined sorted element symbols, e.g.
"Ba-Cu-La-O"), the only composition-derived field present identically in
both official SuperCon and SuperCon2's cleaned tables. This is a documented
heuristic, not a verified ground-truth label -- same honesty standard as
the extraction_context proxy used for SuperCon2's curation-confidence
stratification (HANDOFF.md Section 4, addition #2).

Priority order (first matching rule wins, applied top to bottom):
  1. hydride           -- contains H, <=4 distinct elements (binary/ternary
                           superhydrides like LaH10, H3S, YH6/YH9).
  2. cuprate           -- contains Cu AND O.
  3. iron_based        -- contains Fe AND at least one of {As,P,Se,Te,S}
                           (pnictide/chalcogenide iron-based superconductors).
  4. MgB2_type         -- element set is exactly {Mg, B}.
  5. A15_type          -- element set (ignoring light dopants, <=3 elements
                           total) contains one of a short list of known A15
                           base pairs (Nb-Sn, Nb-Ge, Nb-Al, V-Si, V-Ga,
                           Nb-Ga, Ta-Sn, Nb-Pt, Mo-Ir, Cr-Ir, Mo-Ge).
  6. heavy_fermion     -- contains Ce, U, Pu, Np, or Yb, has NO oxygen (heavy-
                           fermion superconductors are O-free intermetallics;
                           this also keeps Ce-doped cuprates out of this
                           bucket, since those are already caught by rule 2).
  7. elemental_BCS     -- exactly one distinct element (classic elemental
                           low-Tc superconductors: Nb, Pb, Hg, Sn, ...).
  8. other             -- everything else (the largest bucket; mostly
                           conventional binary/ternary intermetallics,
                           borides, carbides, nitrides not caught above).

Cross-checked where possible against SuperCon2's own (independently
extracted, multi-label, 11.6% missing) `material_class` field -- see
`validate_against_material_class()` below, run once in the Step 4 script
and reported, not hidden, so the heuristic's real agreement rate with an
independent label is known rather than assumed.
"""
import pandas as pd

A15_BASE_PAIRS = [
    frozenset(p) for p in
    [("Nb", "Sn"), ("Nb", "Ge"), ("Nb", "Al"), ("V", "Si"), ("V", "Ga"),
     ("Nb", "Ga"), ("Ta", "Sn"), ("Nb", "Pt"), ("Mo", "Ir"), ("Cr", "Ir"),
     ("Mo", "Ge")]
]
HEAVY_FERMION_ELEMENTS = {"Ce", "U", "Pu", "Np", "Yb"}


def classify_family(element_set_str):
    if not isinstance(element_set_str, str) or not element_set_str:
        return "unknown"
    elements = set(element_set_str.split("-"))

    if "H" in elements and len(elements) <= 4:
        return "hydride"
    if "Cu" in elements and "O" in elements:
        return "cuprate"
    if "Fe" in elements and elements & {"As", "P", "Se", "Te", "S"}:
        return "iron_based"
    if elements == {"Mg", "B"}:
        return "MgB2_type"
    if len(elements) <= 3 and any(pair <= elements for pair in A15_BASE_PAIRS):
        return "A15_type"
    if elements & HEAVY_FERMION_ELEMENTS and "O" not in elements:
        return "heavy_fermion"
    if len(elements) == 1:
        return "elemental_BCS"
    return "other"


def add_family_column(df, element_set_col="element_set"):
    df = df.copy()
    df["superconductor_family"] = df[element_set_col].map(classify_family)
    return df


def validate_against_material_class(df):
    """Cross-check on SuperCon2 rows that have both our rule-based family
    and their own independently-extracted `material_class` field. Returns a
    small agreement-rate report (printed by the caller), not a silent pass."""
    sub = df.dropna(subset=["material_class"]).copy()
    sub["material_class_lower"] = sub["material_class"].str.lower()

    def rough_match(row):
        fam, mc = row["superconductor_family"], row["material_class_lower"]
        checks = {
            "cuprate": "cuprate" in mc,
            "iron_based": ("pnictide" in mc) or ("chalcogenide" in mc and "iron" in mc) or ("iron-pnictide" in mc),
            "hydride": "hydride" in mc,
            "elemental_BCS": "alloy" in mc,
        }
        return checks.get(fam, None)  # None = no independent check possible for this family

    sub["rough_match"] = sub.apply(rough_match, axis=1)
    checkable = sub.dropna(subset=["rough_match"])
    return {
        "n_rows_with_material_class": len(sub),
        "n_checkable_families": len(checkable),
        "agreement_rate": float(checkable["rough_match"].mean()) if len(checkable) else None,
    }

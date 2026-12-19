"""
Step 2: parse Tc values robustly (both databases), flag cross-database
composition overlap, build 132-descriptor Magpie composition features for
every unique composition, and compute source-concentration Gini
coefficients. Never guesses an ambiguous Tc value -- every excluded row is
counted and reasoned, never guessed.

Inputs (data/processed/, from script 01):
  - supercon_official_clean.csv
  - supercon2_clean.csv

Outputs (data/processed/):
  - supercon_official_MODELING_READY.csv
  - supercon2_MODELING_READY.csv
  - magpie_features.csv            (one row per unique reduced_formula, both DBs combined)
  - data_quality_report.md
"""
import csv
import re
import sys
from collections import Counter

import numpy as np
import pandas as pd
from pymatgen.core import Composition
from matminer.featurizers.composition import ElementProperty

PROC = "../data/processed"

# --- Tc value parsing ------------------------------------------------------

NUM = r"\d+(?:\.\d+)?"  # exactly one optional decimal point -- never a bare "[\d.]+", which
                        # can silently swallow a garbled multi-dot extraction artifact like "0.71.4"
RANGE_RE = re.compile(rf"^\s*({NUM})\s*(?:to|-|–|—|~|∼)\s*({NUM})\s*K?\s*$", re.IGNORECASE)
UNCERTAINTY_PAREN_RE = re.compile(rf"^\s*({NUM})\s*\(\s*{NUM}\s*\)\s*K?\s*$")
UNCERTAINTY_PM_RE = re.compile(rf"^\s*({NUM})\s*(?:\+/-|\+-|±)\s*{NUM}\s*K?\s*$")
APPROX_RE = re.compile(rf"^\s*(?:~|∼|about|near)\s*({NUM})\s*K?\s*$", re.IGNORECASE)
SIMPLE_RE = re.compile(rf"^\s*({NUM})\s*K?\s*$", re.IGNORECASE)
BELOW_ABOVE_RE = re.compile(rf"^\s*(?:below|above|>|<)\s*({NUM})", re.IGNORECASE)
MULTI_VALUE_RE = re.compile(rf"{NUM}\s*(?:,|and)\s*{NUM}", re.IGNORECASE)


def parse_tc_official(raw):
    """Official SuperCon's own Tc columns are already clean numeric strings
    (confirmed in script 01's inspection) -- a direct float parse."""
    try:
        v = float(raw)
        return v, "direct_numeric"
    except (ValueError, TypeError):
        return None, "unparseable"


def parse_tc_supercon2(raw):
    """SuperCon2's free-text-extracted Tc field needs real parsing. Every
    rule below is documented and every excluded row is counted -- no value
    is ever guessed."""
    s = raw.strip()

    # Multi-value rows (e.g. "26 and 33.5 K", "0.70, 3.11, and 1.40 K") report
    # more than one transition/sample in one cell -- no single defined value
    # to assign without guessing which one applies. Exclude, don't guess.
    if MULTI_VALUE_RE.search(s):
        return None, "multi_value_excluded"

    # "below X" / "above X" / ">X" / "<X" is an inequality bound, not a point
    # measurement of Tc -- exclude, don't treat the bound as the value.
    if BELOW_ABOVE_RE.match(s):
        return None, "censored_bound_excluded"

    m = UNCERTAINTY_PAREN_RE.match(s)
    if m:
        return float(m.group(1)), "uncertainty_paren_stripped"

    m = UNCERTAINTY_PM_RE.match(s)
    if m:
        return float(m.group(1)), "uncertainty_pm_stripped"

    m = RANGE_RE.match(s)
    if m:
        lo, hi = float(m.group(1)), float(m.group(2))
        return (lo + hi) / 2.0, "range_midpoint"

    m = APPROX_RE.match(s)
    if m:
        return float(m.group(1)), "approx_value"

    m = SIMPLE_RE.match(s)
    if m:
        return float(m.group(1)), "simple_value"

    return None, "unparseable_other"


def gini(values):
    """Standard Gini coefficient of a list of per-source row counts."""
    arr = np.sort(np.array(values, dtype=float))
    n = len(arr)
    if n == 0 or arr.sum() == 0:
        return 0.0
    cum = np.cumsum(arr)
    return (n + 1 - 2 * np.sum(cum) / cum[-1]) / n


def main():
    official = pd.read_csv(f"{PROC}/supercon_official_clean.csv", dtype=str, keep_default_na=False)
    sc2 = pd.read_csv(f"{PROC}/supercon2_clean.csv", dtype=str, keep_default_na=False)

    # --- Parse Tc values ---
    off_tc, off_method = zip(*official["tc_value_raw"].map(parse_tc_official))
    official["tc_K"] = off_tc
    official["tc_parse_method"] = off_method
    off_fail = Counter(m for v, m in zip(off_tc, off_method) if v is None)
    official = official[official["tc_K"].notna()].copy()

    sc2_tc, sc2_method = zip(*sc2["tc_value_raw"].map(parse_tc_supercon2))
    sc2["tc_K"] = sc2_tc
    sc2["tc_parse_method"] = sc2_method
    sc2_fail = Counter(m for v, m in zip(sc2_tc, sc2_method) if v is None)
    sc2 = sc2[sc2["tc_K"].notna()].copy()

    official["tc_K"] = official["tc_K"].astype(float)
    sc2["tc_K"] = sc2["tc_K"].astype(float)

    # --- Cross-database overlap flag (reduced formula, from script 01) ---
    official_formulas = set(official["reduced_formula"])
    sc2_formulas = set(sc2["reduced_formula"])
    overlap_formulas = official_formulas & sc2_formulas

    official["in_other_db"] = official["reduced_formula"].isin(overlap_formulas)
    sc2["in_other_db"] = sc2["reduced_formula"].isin(overlap_formulas)

    # --- Source-concentration Gini coefficient ---
    off_counts = official.groupby("reference_number").size().values
    sc2_counts = sc2.groupby("reference_doi").size().values
    off_gini = gini(off_counts)
    sc2_gini = gini(sc2_counts)

    # --- Magpie composition features (one row per unique reduced_formula, both DBs) ---
    all_formulas = sorted(official_formulas | sc2_formulas)
    ep = ElementProperty.from_preset("magpie")
    feat_rows = []
    magpie_fail = []
    for formula in all_formulas:
        try:
            comp = Composition(formula)
            feats = ep.featurize(comp)
            feat_rows.append([formula] + feats)
        except Exception as e:
            magpie_fail.append((formula, str(e)))
    feat_cols = ["reduced_formula"] + ep.feature_labels()
    magpie_df = pd.DataFrame(feat_rows, columns=feat_cols)
    magpie_df.to_csv(f"{PROC}/magpie_features.csv", index=False)

    official.to_csv(f"{PROC}/supercon_official_MODELING_READY.csv", index=False)
    sc2.to_csv(f"{PROC}/supercon2_MODELING_READY.csv", index=False)

    report = f"""# Data-quality report, Step 2 (Tc parsing, overlap flag, Magpie features, Gini)

Generated by `scripts/02_featurize_and_quality.py`.

## Tc parsing yield
- Official SuperCon: {len(official)} rows kept with a usable Tc value
  (from {len(official) + sum(off_fail.values())} input rows);
  failures: {dict(off_fail)}.
- SuperCon2: {len(sc2)} rows kept with a usable Tc value
  (from {len(sc2) + sum(sc2_fail.values())} input rows);
  failures: {dict(sc2_fail)}. Breakdown of KEPT rows by parse method:
  {dict(Counter(sc2['tc_parse_method']))}.
- Excluded-row categories are a principled, documented choice, not a
  modeling weakness: `multi_value_excluded` (more than one Tc reported in
  one cell, no way to know which applies without guessing),
  `censored_bound_excluded` ("below X"/"above X", an inequality, not a
  point measurement). Both counts are reported here and must be stated in
  the project's data-cleaning description, documented
  handling of `~`, `±`, and range notation.

## Cross-database composition overlap (confirms the Step-1 finding, now applied as a usable flag)
- {len(overlap_formulas)} reduced formulas appear in both databases among
  the Tc-parseable rows kept here.
- Official SuperCon: {int(official['in_other_db'].sum())} of {len(official)}
  rows ({official['in_other_db'].mean():.1%}) are flagged `in_other_db=True`.
- SuperCon2: {int(sc2['in_other_db'].sum())} of {len(sc2)} rows
  ({sc2['in_other_db'].mean():.1%}) are flagged `in_other_db=True`.
- This flag is what Step 3's cross-database held-out test will use to
  build the genuinely non-overlapping test set (train on one database's
  rows, test only on the other database's rows whose composition does NOT
  appear in the training database).

## Source-concentration Gini coefficient (same diagnostic as papers 23/29/30)
- Official SuperCon ({len(off_counts)} unique reference numbers): Gini = {off_gini:.3f}
- SuperCon2 ({len(sc2_counts)} unique source DOIs): Gini = {sc2_gini:.3f}
- A higher value means a training set's apparent size is more concentrated
  in a handful of unusually productive source papers -- this is exactly
  why the source-level cluster bootstrap (not a row-level one) is the
  correct uncertainty-quantification design for both databases, per
  standing practice.

## Magpie composition features
- Built for all {len(all_formulas)} unique reduced formulas across both
  databases (132 Magpie descriptors per composition, matminer `magpie`
  preset, same featurization convention as papers 17/23-26/30).
- Featurization failures: {len(magpie_fail)} (examples:
  {magpie_fail[:10]}).
"""
    with open(f"{PROC}/data_quality_report.md", "w") as f:
        f.write(report)
    print(report)


if __name__ == "__main__":
    main()

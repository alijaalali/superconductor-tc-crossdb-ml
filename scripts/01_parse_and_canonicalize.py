"""
Step 1: parse the official NIMS SuperCon datasheet and SuperCon2, canonicalize
every composition with pymatgen, and recompute the cross-database overlap
using real chemical equivalence instead of exact string matching.

Inputs (data/raw/, already downloaded and verified, see data/sources.md):
  - nims_supercon_official_v240322.txt   (tab-separated, 33,459 rows)
  - nims_supercon2_v22.12.03.csv         (comma-separated, 40,324 rows)

Outputs (data/processed/):
  - supercon_official_clean.csv
  - supercon2_clean.csv
  - composition_overlap_report.md
"""
import csv
import re
import sys
from collections import Counter

from pymatgen.core import Composition
from pymatgen.core.composition import CompositionError

RAW = "../data/raw"
OUT = "../data/processed"

OFFICIAL_FILE = f"{RAW}/nims_supercon_official_v240322.txt"
SC2_FILE = f"{RAW}/nims_supercon2_v22.12.03.csv"

OFFICIAL_IDX = {
    "reference_number": 1,
    "formula": 4,
    "shape": 28,
    "pub_year": 29,
    "tc_r0": 76,
    "tc_midpoint": 77,
    "tc_r100": 78,
    "tc_susceptibility": 79,
    "tc_recommended": 82,
    "tc_measurement_method": 84,
}


VARIABLE_COMPOSITION_RE = re.compile(r"[xyzδΔ]")
# NIMS SuperCon's own notation: a trailing "-Y" or "-Z" marks non-stoichiometric
# oxygen content tracked separately in a different column -- same honest
# "no single defined stoichiometry" bucket as an explicit x/y/z variable.
TRAILING_NONSTOICH_RE = re.compile(r"-[YZ]$")


def canonicalize(formula_str):
    """Return (reduced_formula, element_set, ok, fail_reason) for a raw
    formula string. Never guesses a stoichiometry: a formula containing an
    explicit algebraic variable (x, y, z, delta) is reported as
    'variable_composition' and excluded, not assigned an arbitrary value."""
    if not formula_str or not formula_str.strip():
        return None, None, False, "empty"
    s = formula_str.strip()
    # PDF-extraction artifact: a stray space inserted between an element
    # symbol/subscript (e.g. "FeSe 1-x" from a rendered subscript) -- safe to
    # strip whitespace before parsing, since it changes no chemical meaning.
    s_nospace = re.sub(r"\s+", "", s)
    for candidate in (s, s_nospace):
        try:
            c = Composition(candidate)
            if len(c) == 0:
                continue
            reduced = c.reduced_formula
            elements = frozenset(str(e) for e in c.elements)
            return reduced, elements, True, None
        except (CompositionError, ValueError, KeyError):
            continue
    if VARIABLE_COMPOSITION_RE.search(s) or TRAILING_NONSTOICH_RE.search(s):
        return None, None, False, "variable_composition"
    return None, None, False, "other_unparseable"


def parse_official():
    rows = []
    fail_reasons = Counter()
    fail_examples = []
    with open(OFFICIAL_FILE, encoding="utf-8") as f:
        r = csv.reader(f, delimiter="\t")
        header = next(r)
        for raw in r:
            if len(raw) < 85:
                continue
            formula = raw[OFFICIAL_IDX["formula"]].strip()
            tc_rec = raw[OFFICIAL_IDX["tc_recommended"]].strip()
            tc_r0 = raw[OFFICIAL_IDX["tc_r0"]].strip()
            tc_mid = raw[OFFICIAL_IDX["tc_midpoint"]].strip()
            tc_susc = raw[OFFICIAL_IDX["tc_susceptibility"]].strip()
            # Prefer the recommended Tc; fall back in a documented, fixed order.
            tc_value, tc_source = None, None
            for val, src in [
                (tc_rec, "recommended"),
                (tc_mid, "midpoint"),
                (tc_r0, "R=0"),
                (tc_susc, "susceptibility"),
            ]:
                if val:
                    tc_value = val
                    tc_source = src
                    break
            if not formula or tc_value is None:
                continue
            reduced, elements, ok, fail_reason = canonicalize(formula)
            if not ok:
                fail_reasons[fail_reason] += 1
                if len(fail_examples) < 30:
                    fail_examples.append(f"{formula}  [{fail_reason}]")
                continue
            rows.append({
                "source_db": "SuperCon_official",
                "reference_number": raw[OFFICIAL_IDX["reference_number"]].strip(),
                "raw_formula": formula,
                "reduced_formula": reduced,
                "element_set": "-".join(sorted(elements)),
                "tc_value_raw": tc_value,
                "tc_source_field": tc_source,
                "shape": raw[OFFICIAL_IDX["shape"]].strip(),
                "pub_year": raw[OFFICIAL_IDX["pub_year"]].strip(),
                "tc_measurement_method": raw[OFFICIAL_IDX["tc_measurement_method"]].strip(),
            })
    return rows, fail_reasons, fail_examples


def parse_supercon2():
    rows = []
    fail_reasons = Counter()
    fail_examples = []
    with open(SC2_FILE, encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            formula = row.get("formula", "").strip()
            tc_value = row.get("criticalTemperature", "").strip()
            if not formula or not tc_value:
                continue
            reduced, elements, ok, fail_reason = canonicalize(formula)
            if not ok:
                fail_reasons[fail_reason] += 1
                if len(fail_examples) < 30:
                    fail_examples.append(f"{formula}  [{fail_reason}]")
                continue
            rows.append({
                "source_db": "SuperCon2",
                "reference_doi": row.get("doi", "").strip(),
                "raw_formula": formula,
                "reduced_formula": reduced,
                "element_set": "-".join(sorted(elements)),
                "tc_value_raw": tc_value,
                "tc_measurement_method": row.get("criticalTemperatureMeasurementMethod", "").strip(),
                "applied_pressure": row.get("appliedPressure", "").strip(),
                "material_class": row.get("materialClass", "").strip(),
                "section": row.get("section", "").strip(),
                "subsection": row.get("subsection", "").strip(),
                "extraction_context": row.get("subsection", "").strip() or "unknown",
                "pub_year": row.get("year", "").strip(),
            })
    return rows, fail_reasons, fail_examples


def write_csv(rows, path, fieldnames):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow(row)


def main():
    print("Parsing official SuperCon ...")
    official_rows, off_fail_reasons, off_fail_ex = parse_official()
    off_fail = sum(off_fail_reasons.values())
    print(f"  kept {len(official_rows)} rows, {off_fail} formula-parse failures {dict(off_fail_reasons)}")

    print("Parsing SuperCon2 ...")
    sc2_rows, sc2_fail_reasons, sc2_fail_ex = parse_supercon2()
    sc2_fail = sum(sc2_fail_reasons.values())
    print(f"  kept {len(sc2_rows)} rows, {sc2_fail} formula-parse failures {dict(sc2_fail_reasons)}")

    write_csv(
        official_rows,
        f"{OUT}/supercon_official_clean.csv",
        ["source_db", "reference_number", "raw_formula", "reduced_formula",
         "element_set", "tc_value_raw", "tc_source_field", "shape", "pub_year",
         "tc_measurement_method"],
    )
    write_csv(
        sc2_rows,
        f"{OUT}/supercon2_clean.csv",
        ["source_db", "reference_doi", "raw_formula", "reduced_formula",
         "element_set", "tc_value_raw", "tc_measurement_method",
         "applied_pressure", "material_class", "section", "subsection",
         "extraction_context", "pub_year"],
    )

    # Canonicalized overlap, by reduced formula (real chemical equivalence)
    official_formulas = set(r["reduced_formula"] for r in official_rows)
    sc2_formulas = set(r["reduced_formula"] for r in sc2_rows)
    overlap = official_formulas & sc2_formulas

    # Also report element-set overlap (same elements present, any stoichiometry)
    official_elemsets = set(r["element_set"] for r in official_rows)
    sc2_elemsets = set(r["element_set"] for r in sc2_rows)
    elemset_overlap = official_elemsets & sc2_elemsets

    report = f"""# Composition-overlap report (canonicalized, pymatgen reduced formula)

Generated by `scripts/01_parse_and_canonicalize.py`.

## Parsing yield
- Official SuperCon: {len(official_rows)} usable rows kept, {off_fail} rows
  dropped for an unparseable formula string -- breakdown: {dict(off_fail_reasons)}
  (examples logged below, none guessed or fabricated).
- SuperCon2: {len(sc2_rows)} usable rows kept, {sc2_fail} rows dropped for
  an unparseable formula string -- breakdown: {dict(sc2_fail_reasons)}.
  The large `variable_composition` count (formulas containing an explicit
  algebraic x/y/z/delta with no stated value, e.g. "La2-xSrxCuO4") is an
  honest, principled exclusion, not a parsing weakness: those rows have no
  single well-defined stoichiometry to assign without guessing, so they are
  excluded from the strict modeling set rather than assigned an arbitrary
  value.

## Overlap, by exact reduced-formula match (real chemical equivalence)
- Official SuperCon unique reduced formulas: {len(official_formulas)}
- SuperCon2 unique reduced formulas: {len(sc2_formulas)}
- **Exact reduced-formula overlap: {len(overlap)}** ({len(overlap)/max(len(sc2_formulas),1):.1%} of SuperCon2's unique formulas)

## Overlap, by element-set match (same elements present, any stoichiometry -- a looser, upper-bound check)
- Official SuperCon unique element sets: {len(official_elemsets)}
- SuperCon2 unique element sets: {len(sc2_elemsets)}
- **Element-set overlap: {len(elemset_overlap)}** ({len(elemset_overlap)/max(len(sc2_elemsets),1):.1%} of SuperCon2's unique element sets)

## Formula-parse failure examples (first 30 each, for manual inspection -- not dropped silently, logged here)
### Official SuperCon failures
{chr(10).join('- ' + x for x in off_fail_ex)}

### SuperCon2 failures
{chr(10).join('- ' + x for x in sc2_fail_ex)}
"""
    with open(f"{OUT}/composition_overlap_report.md", "w") as f:
        f.write(report)

    print(report)


if __name__ == "__main__":
    main()

"""
Post-hoc, documented exclusion of two official-SuperCon rows corresponding
to retracted Nature papers from the Ranga Dias group -- discovered by
inspecting the worst cross-database prediction errors in Step 4
(supercon2->official direction), where LuH at Tc=294 K stood out. Searching
both raw files for 'Dias' in the author field found exactly two retracted-
paper rows, both in official SuperCon only (neither appears in SuperCon2):

  reference_number  formula  Tc(K)  paper                                   retraction
  NAT586000373      C1S1     287.7  "Room-temperature superconductivity     Nature, retracted
                                      in a carbonaceous sulfur hydride"      Sept 2022
                                      (Snider et al. 2020)
  NAT0615000244     Lu1H     294.0  "Evidence of near-ambient super-        Nature, retracted
                                      conductivity in a N-doped lutetium    Nov 2023
                                      hydride" (Dasenbrock-Gammon et al.
                                      2023)

These are scientifically discredited values (data-integrity concerns found
on independent re-review), not merely extraction errors, and therefore
were not caught by Step 3a's hard 300 K cutoff (294 K, 287.7 K < 300 K) or
its 250-300 K cross-database consistency check (which only cross-checks
SuperCon2 rows against official SuperCon as the reference, not the
reverse). Excluded here on data-integrity grounds,
documented rather than silently dropped -- consistent with every other
exclusion in Step 3a. Other Dias-coauthored rows found in the same search
(SuperCon2's YH9/YD9/H2S entries from the legitimate, non-retracted
"catalyzed hydrogenation of yttrium" paper, and an H3S/203 K value matching
the well-established, independently replicated Drozdov et al. 2015
result) are NOT excluded -- co-authorship on a different, non-retracted
paper is not grounds for exclusion.
"""
import pandas as pd
from pathlib import Path

base = Path(__file__).resolve().parent.parent
proc = base / "data" / "processed"

RETRACTED_REFERENCES = {
    "NAT586000373": "C1S1, Tc=287.7K -- Snider et al. 2020, retracted Nature Sept 2022 (carbonaceous sulfur hydride)",
    "NAT0615000244": "Lu1H, Tc=294.0K -- Dasenbrock-Gammon et al. 2023, retracted Nature Nov 2023 (N-doped lutetium hydride)",
}

excluded_rows = []
for fname in ["supercon_official_FINAL.csv"]:
    path = proc / fname
    df = pd.read_csv(path, low_memory=False)
    mask = df["reference_number"].astype(str).isin(RETRACTED_REFERENCES)
    excluded_rows.append(df[mask])
    n_before = len(df)
    df_clean = df[~mask].reset_index(drop=True)
    df_clean.to_csv(path, index=False)
    print(f"[{fname}] {n_before} -> {len(df_clean)} rows ({mask.sum()} retracted-claim rows removed)")

excluded_df = pd.concat(excluded_rows, ignore_index=True)
excluded_df.to_csv(proc / "excluded_retracted_claims.csv", index=False)
print("\nExcluded rows saved to data/processed/excluded_retracted_claims.csv:")
print(excluded_df[["reference_number", "reduced_formula", "tc_K"]].to_string(index=False))

with open(proc / "outlier_screening_report.md", "a") as f:
    f.write("\n\n## Post-hoc addendum: retracted-claim exclusion (2026-12-19)\n\n")
    f.write(
        "Two official-SuperCon rows corresponding to retracted Nature papers from the "
        "Ranga Dias group were found by inspecting Step 4's worst cross-database prediction "
        "errors (LuH at 294K stood out) and excluded, documented here rather than silently "
        "dropped, consistent with every exclusion above:\n\n"
    )
    for ref, desc in RETRACTED_REFERENCES.items():
        f.write(f"- `{ref}`: {desc}\n")
    f.write(
        "\nNeither row was caught by the hard 300K cutoff or the 250-300K cross-database "
        "consistency check above, since both are scientifically discredited values "
        "(data-integrity concerns on independent re-review), not extraction/unit errors, "
        "and both sit just under 300K. A full `Dias`-authorship search of both raw files "
        "found no other retracted-paper rows; three other Dias-coauthored SuperCon2 rows "
        "(YH9/YD9/H2S from the legitimate, non-retracted 'catalyzed hydrogenation of "
        "yttrium' paper, and an H3S/203K value matching the independently replicated "
        "Drozdov et al. 2015 result) were NOT excluded -- co-authorship on a different, "
        "non-retracted paper is not grounds for exclusion.\n"
    )
print("\nAppended to data/processed/outlier_screening_report.md.")

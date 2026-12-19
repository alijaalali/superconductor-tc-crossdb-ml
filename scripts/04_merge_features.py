"""
Step 3b, part 1: left-join the Step 3a outlier-screened tables with the
Magpie composition-descriptor table (Step 2) on `reduced_formula`,
producing the final modeling-ready tables for the 23-model benchmark.

Rows whose composition has no Magpie features (mostly the "A"-placeholder
alkali-site formulas documented in the Step 2 milestone, matminer's
featurizer correctly refusing a non-element) are dropped here, not
upstream -- flagged and counted explicitly, nothing silently lost.
"""
import pandas as pd
from pathlib import Path

base = Path(__file__).resolve().parent.parent
proc = base / "data" / "processed"

magpie = pd.read_csv(proc / "magpie_features.csv")
assert magpie["reduced_formula"].is_unique

for name, fname, out_stub in [("official", "supercon_official_FINAL.csv", "supercon_official"),
                               ("supercon2", "supercon2_FINAL.csv", "supercon2")]:
    df = pd.read_csv(proc / fname)
    n_before = len(df)
    merged = df.merge(magpie, on="reduced_formula", how="left")
    magpie_cols = [c for c in magpie.columns if c != "reduced_formula"]
    has_features = merged[magpie_cols[0]].notna()
    n_dropped = (~has_features).sum()
    merged_clean = merged[has_features].reset_index(drop=True)

    out_path = proc / f"{out_stub}_MODELING_FINAL.csv"
    merged_clean.to_csv(out_path, index=False)
    print(f"[{name}] {n_before} rows -> {len(merged_clean)} rows with Magpie "
          f"features ({n_dropped} dropped, no Magpie match) -> {out_path.name}")
    print(f"[{name}] columns: {merged_clean.shape[1]} "
          f"({len(magpie_cols)} Magpie descriptors + "
          f"{merged_clean.shape[1] - len(magpie_cols)} metadata/label columns)")

print("\nDone. Wrote supercon_official_MODELING_FINAL.csv and "
      "supercon2_MODELING_FINAL.csv to data/processed/.")

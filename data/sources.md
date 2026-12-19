# Data sources

## 1. Official NIMS SuperCon Datasheet
- **File**: `raw/nims_supercon_official_v240322.txt`
- **Source**: NIMS Materials Data Repository, "MDR SuperCon Datasheet, Ver.240322"
- **DOI**: https://doi.org/10.48505/nims.4487
- **Format**: tab-separated text, 33,459 rows. Columns used here: chemical
  formula, reference number (source identifier), and $T_c$ fields.
- **License**: open to the public; cite the versioned DOI above.

## 2. SuperCon2
- **File**: `raw/nims_supercon2_v22.12.03.csv`
- **Source**: NIMS Materials Data Repository, "Supercon 2 Dataset", built via
  an automated text-extraction pipeline (Grobid-superconductors) applied to
  arXiv preprints.
- **DOI**: https://doi.org/10.48505/nims.3735
- **Format**: comma-separated, 40,324 rows. Columns used here: formula,
  criticalTemperature, source DOI, section/subsection (extraction context),
  materialClass.
- **License**: CC BY 4.0.

## 3. Stanev 2018 snapshot
- **File**: `raw/stanev_supercon_2018_snapshot.csv`
- **Source**: a smaller, earlier public snapshot of the official SuperCon
  database, composition and $T_c$ only, used here only as a secondary
  reference point.

## Processed files
- `processed/supercon_official_FINAL.csv` and `processed/supercon2_FINAL.csv`:
  the two source tables after composition canonicalization, $T_c$ parsing,
  and outlier/retraction screening (see `scripts/01_parse_and_canonicalize.py`
  through `scripts/03b_exclude_retracted_claims.py`).
- `processed/magpie_features.csv`: 132 Magpie composition descriptors
  (matminer) for every unique canonicalized composition across both
  databases.
- `processed/excluded_retracted_claims.csv`: two rows excluded because they
  correspond to superconductivity claims later retracted by the publishing
  journal, with the reason for each exclusion documented explicitly.

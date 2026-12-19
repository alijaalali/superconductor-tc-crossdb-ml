# Cross-database benchmark of superconductor critical-temperature prediction

This repository benchmarks machine-learning models of superconducting
critical temperature ($T_c$) trained on one database and tested on a second,
independently built database, in both directions. Twenty-three model
families (classical/ensemble regressors and neural-network architectures)
are trained on composition-only descriptors, and every reported result is
scored only on compositions that are genuinely absent from the training
database, after chemical canonicalization removes near-duplicate overlap
between the two sources.

## Data

- `data/raw/` -- the two source databases as downloaded, unmodified:
  `nims_supercon_official_v240322.txt` (expert-curated) and
  `nims_supercon2_v22.12.03.csv` (automated text-extraction pipeline), plus
  a smaller reference snapshot, `stanev_supercon_2018_snapshot.csv`. See
  `data/sources.md` for provenance, license, and citation details.
- `data/processed/` -- cleaned, canonicalized, outlier-screened tables
  (`supercon_official_FINAL.csv`, `supercon2_FINAL.csv`), the Magpie
  composition-descriptor table (`magpie_features.csv`), and a documented
  list of two rows excluded for citing retracted publications
  (`excluded_retracted_claims.csv`).

## Pipeline

Run in order from the repository root:

1. `scripts/01_parse_and_canonicalize.py` -- parses both raw databases,
   canonicalizes every composition with pymatgen, and measures the real
   (chemically equivalent, not exact-string) overlap between them.
2. `scripts/02_featurize_and_quality.py` -- parses $T_c$ values, builds
   Magpie composition descriptors, and reports source-concentration
   statistics.
3. `scripts/03_outlier_screening.py` -- removes non-superconducting rows,
   physically implausible $T_c$ values, and composition-level
   inconsistencies between the two databases.
4. `scripts/03b_exclude_retracted_claims.py` -- identifies and excludes
   rows corresponding to retracted publications, with full documentation
   of what was excluded and why.
5. `scripts/04_merge_features.py` -- joins the screened tables to the
   Magpie feature table to produce the final modeling-ready tables.
6. `scripts/05_train_benchmark.py` -- the 23-model-family benchmark: in-
   distribution cross-validation on each database, plus the core
   bidirectional cross-database test on genuinely novel compositions.
7. `scripts/06_core_additions.py` and `scripts/07_deep_dive_suite.py` --
   the full diagnostic suite: superconductor-family subgroup analysis,
   attribution (SHAP, permutation importance, Sobol, local gradient),
   uncertainty quantification, representation analysis (PCA/t-SNE/UMAP),
   bias-variance decomposition, Cook's-distance influence screening,
   learning curves, a synthetic-noise robustness stress test, a
   hyperparameter sensitivity sweep, and a Pareto accuracy/cost frontier.
8. `scripts/07b_fix_ablation.py` -- a standalone corrected rerun of the
   feature-group ablation.
9. `scripts/08_family_bootstrap_and_matched.py` -- per-family
   cluster-bootstrap confidence intervals and a family-matched
   (cuprate-only) retraining experiment.
10. `scripts/09_build_main_figures.py`, `scripts/10_build_remaining_figures.py`,
    `scripts/11_graphical_abstract_version1.py`,
    `scripts/11b_graphical_abstract_version2.py`, and
    `scripts/12_build_si_tables.py` -- figure and table generation from the
    already-computed result files; these do not re-run any modeling.

Shared library modules: `scripts/model_zoo.py` (the 23 model definitions),
`scripts/metrics_lib.py` (the full error-metric battery), `scripts/family_lib.py`
(the rule-based superconductor-family classifier), and
`scripts/plot_common.py` (shared plotting conventions).

## Environment

Python 3.11; numpy, pandas, scikit-learn, xgboost, lightgbm, catboost,
torch, shap, SALib, pymatgen, matminer, matplotlib. No commercial software
was used.

## License

The code in this repository is provided for reproducibility. The source
databases retain their own original licenses; see `data/sources.md`.

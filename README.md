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
    `scripts/11b_graphical_abstract_version2.py`,
    `scripts/12_build_si_tables.py`, `scripts/13_replot_pareto.py`,
    `scripts/14_replot_pdp.py`, and `scripts/15_replot_misc_figures.py` --
    figure and table generation from the already-computed result files;
    these do not re-run any modeling.
11. `scripts/16_check_log_target.py` -- a sanity check confirming the
    modeling target is on a linear, not log, $T_c$ scale.
12. `scripts/17_uq_calibration_plot.py` and
    `scripts/18_cumulative_error_plot.py` -- an uncertainty-calibration
    scatter plot and a cumulative-error-frequency plot, both pure
    post-processing of already-saved predictions.
13. `scripts/19_leakage_granularity_ladder.py` -- a within-database
    validation-design check: the same in-distribution winner model refit
    under random row-level, source-grouped, and family-grouped
    cross-validation, to show how much apparent accuracy depends on how
    strictly held-out data is defined.
14. `scripts/20_shap_interaction_heatmap.py` -- pairwise SHAP
    interaction-value heatmap for the top-10 SHAP-important features,
    official-to-SuperCon2 direction.
15. `scripts/21_physics_baseline_matthias.py` -- a physics-based
    baseline comparison restricted to conventional (phonon-mediated)
    superconductor families, using Matthias's empirical
    valence-electron-concentration rule with literature-fixed peak
    locations and only amplitude/width calibrated on the training data.
16. `scripts/22_inverse_design_nsga2.py` -- a scoped NSGA-II
    multi-objective search over cuprate stoichiometries using the
    validated SuperCon2-to-official surrogate, maximizing predicted $T_c$
    while minimizing applicability-domain leverage; every candidate is a
    pure ML-surrogate prediction, with no new DFT or experimental work.
17. `scripts/24_hamidieh_feature_robustness.py` -- a feature-engineering
    robustness check: rebuilds an independent, previously published
    81-feature elemental-ratio-statistic descriptor scheme and reruns the
    core bidirectional cross-database test with it on a representative
    6-model panel, to confirm the central result does not depend on the
    Magpie descriptor choice.
18. `scripts/25_highT_implausible_audit.py` -- a chemistry-aware audit of
    the novel-subset test rows: flags and excludes a composition whose
    reported value exceeds a documented, family-specific physical ceiling
    AND carries an independent chemical signature of a known,
    non-superconducting magnetic or charge-density-wave transition;
    reruns the headline benchmark on the audited data.
19. `scripts/26_inverse_design_chemistry_constrained.py` -- a
    chemically constrained version of the surrogate-guided cuprate search:
    restricts the NSGA-II search space to the real, charge-balanced
    Y$_{1-x}$Ca$_x$Ba$_2$Cu$_3$O$_y$ solid solution rather than letting
    every element coefficient float independently.
20. `scripts/27_cuprate_matched_rerun.py` and
    `scripts/30_cuprate_matched_check_consistent_config.py` -- the
    family-matched cuprate-only retraining check (train on cuprate-only
    rows, test on the other database's cuprate-only novel subset),
    compared against the full, all-chemistry-trained model's cuprate
    subgroup, and a random training-size-matched (not cuprate-specific)
    control, all refit under the exact hyperparameter configuration used
    for the headline benchmark so only the training data varies.
21. `scripts/28_confirmatory_leakage_bias_variance_williams_sobol.py` --
    a confirmatory (training-side-only, pre-registered) model-selection
    check; composition-grouped and compositional-series-grouped
    cross-validation; a bias-variance decomposition on the audited novel
    subset; a disaggregated Williams applicability-domain rejection; and
    a Sobol sensitivity analysis with bootstrap confidence intervals and
    a composition-constrained sampling scheme.
22. `scripts/29_hamidieh_family_uq_calibration_table5.py` -- the
    family-specific breakdown under the independent 81-feature scheme; a
    full uncertainty-calibration suite (coverage, interval width,
    risk-coverage curves) for all three uncertainty estimators; and a
    paired bootstrap comparison of the cuprate-only-trained model against
    the full aggregate model on identical test rows.
23. `scripts/31_chemistry_audit_family_analysis.py` -- rebuilds the
    chemistry-aware audit with literature-verified, subfamily-resolved
    family ceilings (actinide-115 and nickel-borocarbide split out of a
    single, broader intermetallic bucket), then recomputes every
    downstream family-level statistic on the corrected audited subset:
    training-selected-model family performance paired against a
    family-mean baseline, each family's contribution to the pooled
    squared-error reduction, a composition-level cluster bootstrap
    alongside the existing source-level one, an extended error-metric
    battery, and Holm-corrected family-direction significance testing.
24. `scripts/32_cuprate_doping_series_case_study.py` -- compares the
    cross-database surrogate's predicted $T_c$ along the real
    YBa$_2$Cu$_3$O$_y$ oxygen-doping series against the independently
    measured $T_c(y)$ curve for this compound family.
25. `scripts/33_composition_leakage_distance_analysis.py` -- novel-subset
    performance stratified by element-set distance to the nearest
    training composition, and a simple nearest-neighbor composition
    baseline compared against the full model benchmark.
26. `scripts/34_fig8_2d_point_interval.py` -- the cuprate family-matched-
    vs-aggregate-training comparison as a 2D point-and-interval plot.
27. `scripts/35_fig7_family_forest_plot.py` -- the family-breakdown
    figure as a horizontal forest plot with confidence intervals, sample
    sizes, and significance markers.
28. `scripts/36_fig5_parity_density.py` -- the predicted-vs-measured
    parity plot with a hexbin density underlay for the dominant
    overlapping-composition population.

Sample-level predictions for every model on both external test sets are
in `models/preds_official_to_supercon2.csv` and
`models/preds_supercon2_to_official.csv`, so every reported metric can be
recomputed directly without retraining.

Shared library modules: `scripts/model_zoo.py` (the 23 model definitions),
`scripts/metrics_lib.py` (the full error-metric battery), `scripts/family_lib.py`
(the rule-based superconductor-family classifier), and
`scripts/plot_common.py` (shared plotting conventions).

## Environment

Python 3.11; numpy, pandas, scikit-learn, xgboost, lightgbm, catboost,
torch, shap, SALib, pymatgen, matminer, mendeleev, matplotlib, pymoo,
scipy. No commercial software was used.

## License

The code in this repository is provided for reproducibility. The source
databases retain their own original licenses; see `data/sources.md`.

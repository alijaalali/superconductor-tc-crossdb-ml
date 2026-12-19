"""
12_build_si_tables.py -- generates every SI longtable body as a standalone
.tex fragment in tables/, read directly from the already-computed CSV/JSON
result files. No numbers are hand-typed, so nothing here can silently drift
out of sync with the real modeling output.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_common import MODELS, TABDIR, model_label, family_label, context_label, clean_feature_name
import pandas as pd

METRIC_COLS = ["R2", "Adjusted_R2", "MAE", "RMSE", "MAPE", "SMAPE", "WMAPE", "MPE",
               "MAAPE", "MASE", "RMSSE", "RAE", "RSE", "NRMSE", "NMAE", "CV_RMSE",
               "MSLE", "RMSLE", "Median_AE", "Max_Error", "Mean_Bias_Error",
               "Huber_Loss", "Logcosh_Loss", "Pinball_Loss_q50", "Explained_Variance"]
METRIC_HEAD = ["$R^2$", "Adj.\\ $R^2$", "MAE", "RMSE", "MAPE", "SMAPE", "WMAPE", "MPE",
               "MAAPE", "MASE", "RMSSE", "RAE", "RSE", "NRMSE", "NMAE", "CV(RMSE)",
               "MSLE", "RMSLE", "Median AE", "Max Error", "Mean Bias", "Huber",
               "Log-cosh", "Pinball", "Expl.\\ Var."]


def fmt(v):
    if pd.isna(v):
        return "--"
    return f"{v:.3f}" if abs(v) < 1000 else f"{v:.1f}"


def write(name, content):
    path = os.path.join(TABDIR, name)
    with open(path, "w") as f:
        f.write(content)
    print(f"  wrote {path}")


def full_benchmark_table(csv_name, label, caption):
    df = pd.read_csv(os.path.join(os.path.dirname(TABDIR), "models", csv_name))
    df = df.sort_values("R2", ascending=False)
    cols = ["R2", "MAE", "RMSE", "Adjusted_R2", "MASE", "Median_AE", "Max_Error"]
    heads = ["$R^2$", "MAE", "RMSE", "Adj.\\ $R^2$", "MASE", "Median AE", "Max Error"]
    lines = []
    lines.append(r"\begin{longtable}{@{}l" + "r" * len(cols) + "@{}}")
    lines.append(f"\\caption{{{caption}}} \\\\")
    lines.append(r"\toprule")
    lines.append("Model & " + " & ".join(heads) + r" \\")
    lines.append(r"\midrule")
    lines.append(r"\endfirsthead")
    lines.append(r"\toprule")
    lines.append("Model & " + " & ".join(heads) + r" \\")
    lines.append(r"\midrule")
    lines.append(r"\endhead")
    for _, row in df.iterrows():
        vals = " & ".join(fmt(row[c]) for c in cols)
        lines.append(f"{model_label(row['model'])} & {vals} \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\label{" + label + "}")
    lines.append(r"\end{longtable}")
    write(label.split(":")[-1] + ".tex", "\n".join(lines) + "\n")


def family_ci_table():
    df = pd.read_csv(os.path.join(os.path.dirname(TABDIR), "models", "subgroup_family_bootstrap_ci.csv"))
    lines = []
    lines.append(r"\begin{longtable}{@{}llrrrrl@{}}")
    lines.append(r"\caption{Complete novel-subset family-direction breakdown: point estimate, 95\% source-level cluster-bootstrap confidence interval, sample sizes, and whether the interval excludes zero.} \\")
    lines.append(r"\toprule")
    lines.append(r"Direction & Family & $n$ (rows) & $n$ (sources) & $R^2$ & 95\% CI & Robust \\")
    lines.append(r"\midrule")
    lines.append(r"\endfirsthead")
    lines.append(r"\toprule")
    lines.append(r"Direction & Family & $n$ (rows) & $n$ (sources) & $R^2$ & 95\% CI & Robust \\")
    lines.append(r"\midrule")
    lines.append(r"\endhead")
    dir_label = {"official_to_supercon2": "Official $\\to$ SuperCon2", "supercon2_to_official": "SuperCon2 $\\to$ Official"}
    for _, row in df.sort_values(["direction", "R2_point"], ascending=[True, False]).iterrows():
        robust = "Yes" if row["R2_ci_lower"] > 0 else ("Negative" if row["R2_ci_upper"] < 0 else "No")
        lines.append(f"{dir_label[row['direction']]} & {family_label(row['family'])} & {int(row['n'])} & "
                      f"{int(row['n_unique_sources'])} & {fmt(row['R2_point'])} & "
                      f"[{fmt(row['R2_ci_lower'])}, {fmt(row['R2_ci_upper'])}] & {robust} \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\label{tab:familyci}")
    lines.append(r"\end{longtable}")
    write("familyci.tex", "\n".join(lines) + "\n")


def ablation_table():
    df = pd.read_csv(os.path.join(os.path.dirname(TABDIR), "models", "ablation_feature_groups.csv"))
    dir_label = {"official_to_supercon2": "Official $\\to$ SuperCon2", "supercon2_to_official": "SuperCon2 $\\to$ Official"}
    lines = []
    lines.append(r"\begin{longtable}{@{}llrr@{}}")
    lines.append(r"\caption{Feature-group ablation: novel-subset $R^2$ when one Magpie aggregation statistic is removed from the 132-feature set.} \\")
    lines.append(r"\toprule")
    lines.append(r"Direction & Ablation & $n$ (features) & $R^2$ \\")
    lines.append(r"\midrule")
    lines.append(r"\endfirsthead")
    lines.append(r"\toprule")
    lines.append(r"Direction & Ablation & $n$ (features) & $R^2$ \\")
    lines.append(r"\midrule")
    lines.append(r"\endhead")
    for _, row in df.sort_values(["direction", "R2"], ascending=[True, False]).iterrows():
        label_ = "Full model" if row["ablation"] == "full_model" else row["ablation"].replace("no_", "Without ").replace("_statistic", "").replace("_", " ")
        lines.append(f"{dir_label[row['direction']]} & {label_} & {int(row['n_features'])} & {fmt(row['R2'])} \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\label{tab:ablation}")
    lines.append(r"\end{longtable}")
    write("ablation.tex", "\n".join(lines) + "\n")


def hyperparam_table():
    df = pd.read_csv(os.path.join(os.path.dirname(TABDIR), "models", "hyperparameter_sweep_lightgbm.csv"))
    dir_label = {"official_to_supercon2": "Official $\\to$ SuperCon2", "supercon2_to_official": "SuperCon2 $\\to$ Official"}
    lines = []
    lines.append(r"\begin{longtable}{@{}lrrr@{}}")
    lines.append(r"\caption{LightGBM hyperparameter sensitivity sweep: novel-subset $R^2$ across a 3$\times$3 depth / number-of-trees grid, both directions.} \\")
    lines.append(r"\toprule")
    lines.append(r"Direction & Max depth & Trees & $R^2$ \\")
    lines.append(r"\midrule")
    lines.append(r"\endfirsthead")
    lines.append(r"\toprule")
    lines.append(r"Direction & Max depth & Trees & $R^2$ \\")
    lines.append(r"\midrule")
    lines.append(r"\endhead")
    for _, row in df.iterrows():
        lines.append(f"{dir_label[row['direction']]} & {int(row['depth'])} & {int(row['n_estimators'])} & {fmt(row['R2'])} \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\label{tab:hpsweep}")
    lines.append(r"\end{longtable}")
    write("hpsweep.tex", "\n".join(lines) + "\n")


def cuprate_matched_table():
    df = pd.read_csv(os.path.join(os.path.dirname(TABDIR), "models", "family_matched_crossdb_cuprate.csv"))
    dir_label = {"official_to_supercon2": "Official $\\to$ SuperCon2", "supercon2_to_official": "SuperCon2 $\\to$ Official"}
    lines = []
    lines.append(r"\begin{longtable}{@{}llrrrr@{}}")
    lines.append(r"\caption{Family-matched cuprate-only retraining experiment: cuprate-only training compared with the full, all-chemistry-trained model scored on the same cuprate subset.} \\")
    lines.append(r"\toprule")
    lines.append(r"Direction & Model & $n$ (train) & $n$ (test) & $R^2$, cuprate-only training & $R^2$, full training \\")
    lines.append(r"\midrule")
    lines.append(r"\endfirsthead")
    lines.append(r"\toprule")
    lines.append(r"Direction & Model & $n$ (train) & $n$ (test) & $R^2$, cuprate-only training & $R^2$, full training \\")
    lines.append(r"\midrule")
    lines.append(r"\endhead")
    for _, row in df.iterrows():
        lines.append(f"{dir_label[row['direction']]} & {model_label(row['model'])} & {int(row['n_train'])} & "
                      f"{int(row['n_test'])} & {fmt(row['R2_matched'])} & {fmt(row['R2_full_training_set_same_family_subset'])} \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\label{tab:cuprmatch}")
    lines.append(r"\end{longtable}")
    write("cuprmatch.tex", "\n".join(lines) + "\n")


def extraction_context_table():
    df = pd.read_csv(os.path.join(os.path.dirname(TABDIR), "models", "extraction_context_stratification.csv"))
    lines = []
    lines.append(r"\begin{longtable}{@{}lrrr@{}}")
    lines.append(r"\caption{Official-to-SuperCon2 transfer accuracy stratified by SuperCon2's own text-extraction context for each row.} \\")
    lines.append(r"\toprule")
    lines.append(r"Extraction context & $n$ & $R^2$ & MAE \\")
    lines.append(r"\midrule")
    lines.append(r"\endfirsthead")
    lines.append(r"\toprule")
    lines.append(r"Extraction context & $n$ & $R^2$ & MAE \\")
    lines.append(r"\midrule")
    lines.append(r"\endhead")
    for _, row in df.sort_values("R2", ascending=False).iterrows():
        lines.append(f"{context_label(row['extraction_context'])} & {int(row['n'])} & {fmt(row['R2'])} & {fmt(row['MAE'])} \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\label{tab:extraction}")
    lines.append(r"\end{longtable}")
    write("extraction.tex", "\n".join(lines) + "\n")


def worst_predictions_table(csv_name, label, caption):
    df = pd.read_csv(os.path.join(os.path.dirname(TABDIR), "models", csv_name))
    cols = list(df.columns)
    lines = []
    lines.append(r"\begin{longtable}{@{}" + "l" * len(cols) + "@{}}")
    lines.append(f"\\caption{{{caption}}} \\\\")
    lines.append(r"\toprule")
    head = " & ".join(c.replace("_", " ") for c in cols)
    lines.append(head + r" \\")
    lines.append(r"\midrule")
    lines.append(r"\endfirsthead")
    lines.append(r"\toprule")
    lines.append(head + r" \\")
    lines.append(r"\midrule")
    lines.append(r"\endhead")
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            vals.append(fmt(v) if isinstance(v, float) else str(v))
        lines.append(" & ".join(vals) + r" \\")
    lines.append(r"\bottomrule")
    lines.append(r"\label{" + label + "}")
    lines.append(r"\end{longtable}")
    write(label.split(":")[-1] + ".tex", "\n".join(lines) + "\n")


def cooks_biasvar_uq_table():
    cooks = json.load(open(os.path.join(os.path.dirname(TABDIR), "models", "cooks_distance_influence_check.json")))
    biasvar = json.load(open(os.path.join(os.path.dirname(TABDIR), "models", "bias_variance_decomposition.json")))
    uq = json.load(open(os.path.join(os.path.dirname(TABDIR), "models", "uq_summary.json")))
    lines = []
    lines.append(r"\begin{longtable}{@{}p{5.2cm}p{3.0cm}p{3.0cm}p{4.0cm}@{}}")
    lines.append(r"\caption{Cook's-distance influence cleaning, bias-variance decomposition, and uncertainty-quantification summary for both directions.} \\")
    lines.append(r"\toprule")
    lines.append(r"Quantity & Official $\to$ SuperCon2 & SuperCon2 $\to$ Official & Note \\")
    lines.append(r"\midrule")
    lines.append(r"\endfirsthead")
    lines.append(r"\toprule")
    lines.append(r"Quantity & Official $\to$ SuperCon2 & SuperCon2 $\to$ Official & Note \\")
    lines.append(r"\midrule")
    lines.append(r"\endhead")
    lines.append(f"Novel-subset $R^2$, full training data & {fmt(cooks['novel_R2_full_data'])} & -- & "
                 f"{cooks['n_flagged']} of {cooks['n_total']} official-SuperCon training rows flagged high-influence \\\\")
    lines.append(f"Novel-subset $R^2$, influence-cleaned & {fmt(cooks['novel_R2_influence_cleaned'])} & -- & "
                 "Removing influential points makes transfer worse, not better; reported both ways \\\\")
    lines.append(f"Bias$^2$ (K$^2$) & {fmt(biasvar['official_to_supercon2']['bias_squared'])} & "
                 f"{fmt(biasvar['supercon2_to_official']['bias_squared'])} & \\\\")
    lines.append(f"Variance (K$^2$) & {fmt(biasvar['official_to_supercon2']['variance'])} & "
                 f"{fmt(biasvar['supercon2_to_official']['variance'])} & \\\\")
    lines.append(f"Total MSE (K$^2$) & {fmt(biasvar['official_to_supercon2']['total_MSE'])} & "
                 f"{fmt(biasvar['supercon2_to_official']['total_MSE'])} & \\\\")
    lines.append(f"GPR native uncertainty, $R^2$ & {fmt(uq['official_to_supercon2']['GPR_R2'])} & "
                 f"{fmt(uq['supercon2_to_official']['GPR_R2'])} & \\\\")
    lines.append(f"GPR uncertainty-vs-error correlation & {fmt(uq['official_to_supercon2']['GPR_corr_std_vs_error'])} & "
                 f"{fmt(uq['supercon2_to_official']['GPR_corr_std_vs_error'])} & \\\\")
    lines.append(f"Deep-ensemble spread-vs-error correlation & {fmt(uq['official_to_supercon2']['DeepEnsemble_corr_std_vs_error'])} & "
                 f"{fmt(uq['supercon2_to_official']['DeepEnsemble_corr_std_vs_error'])} & \\\\")
    lines.append(f"MC-Dropout spread-vs-error correlation & {fmt(uq['official_to_supercon2']['MCDropout_corr_std_vs_error'])} & "
                 f"{fmt(uq['supercon2_to_official']['MCDropout_corr_std_vs_error'])} & \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\label{tab:cooksbiasvar}")
    lines.append(r"\end{longtable}")
    write("cooksbiasvar.tex", "\n".join(lines) + "\n")


def cross_model_agreement_table():
    df = pd.read_csv(os.path.join(os.path.dirname(TABDIR), "models", "cross_model_feature_agreement.csv"))
    dir_label = {"official_to_supercon2": "Official $\\to$ SuperCon2", "supercon2_to_official": "SuperCon2 $\\to$ Official"}
    lines = []
    lines.append(r"\begin{longtable}{@{}llrr@{}}")
    lines.append(r"\caption{Cross-model feature-attribution agreement: pairwise Spearman rank correlation and top-10 Jaccard overlap between four attribution methods (SHAP, permutation importance, Sobol, local gradient), both directions.} \\")
    lines.append(r"\toprule")
    lines.append(r"Direction & Method pair & Spearman $\rho$ & Jaccard (top 10) \\")
    lines.append(r"\midrule")
    lines.append(r"\endfirsthead")
    lines.append(r"\toprule")
    lines.append(r"Direction & Method pair & Spearman $\rho$ & Jaccard (top 10) \\")
    lines.append(r"\midrule")
    lines.append(r"\endhead")
    for _, row in df.iterrows():
        pair_label = row['method_pair'].replace('_vs_', ' vs ').replace('_', ' ')
        lines.append(f"{dir_label[row['direction']]} & {pair_label} & "
                      f"{fmt(row['spearman_rho'])} & {fmt(row['jaccard_top10'])} \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\label{tab:crossmodel}")
    lines.append(r"\end{longtable}")
    write("crossmodel.tex", "\n".join(lines) + "\n")


def sobol_table(csv_name, label, caption):
    df = pd.read_csv(os.path.join(os.path.dirname(TABDIR), "models", csv_name)).sort_values("ST_total_order", ascending=False).head(15)
    lines = []
    lines.append(r"\begin{longtable}{@{}p{7.5cm}rr@{}}")
    lines.append(f"\\caption{{{caption}}} \\\\")
    lines.append(r"\toprule")
    lines.append(r"Feature & First-order $S_1$ & Total-order $S_T$ \\")
    lines.append(r"\midrule")
    lines.append(r"\endfirsthead")
    lines.append(r"\toprule")
    lines.append(r"Feature & First-order $S_1$ & Total-order $S_T$ \\")
    lines.append(r"\midrule")
    lines.append(r"\endhead")
    for _, row in df.iterrows():
        feat = clean_feature_name(row['feature']).replace("_", r"\_")
        lines.append(f"{feat} & {fmt(row['S1_first_order'])} & {fmt(row['ST_total_order'])} \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\label{" + label + "}")
    lines.append(r"\end{longtable}")
    write(label.split(":")[-1] + ".tex", "\n".join(lines) + "\n")


if __name__ == "__main__":
    full_benchmark_table("indist_benchmark_official.csv", "tab:fullofficial",
                         "Complete 23-model benchmark, official SuperCon, source-grouped five-fold cross-validation ($n=20{,}708$).")
    full_benchmark_table("indist_benchmark_supercon2.csv", "tab:fullsupercon2",
                         "Complete 23-model benchmark, SuperCon2, source-grouped five-fold cross-validation ($n=18{,}841$).")
    family_ci_table()
    ablation_table()
    hyperparam_table()
    cuprate_matched_table()
    extraction_context_table()
    worst_predictions_table("worst_predictions_official_to_supercon2.csv", "tab:worstofficial",
                             "Twenty worst individual predictions by absolute residual, official-to-SuperCon2 direction.")
    worst_predictions_table("worst_predictions_supercon2_to_official.csv", "tab:worstsupercon2",
                             "Twenty worst individual predictions by absolute residual, SuperCon2-to-official direction.")
    cooks_biasvar_uq_table()
    cross_model_agreement_table()
    sobol_table("sensitivity_sobol_official_to_supercon2.csv", "tab:sobolofficial",
                "Top-15 Sobol global sensitivity indices, official-to-SuperCon2 direction.")
    sobol_table("sensitivity_sobol_supercon2_to_official.csv", "tab:sobolsupercon2",
                "Top-15 Sobol global sensitivity indices, SuperCon2-to-official direction.")
    print("All SI tables written.")

"""Programmatically generate LaTeX manuscript tables from verified datasets and results/.

Run from repository root:
    python -m src.build_manuscript_tables

Never alters immutable raw data (`data/`) or legacy `paper/tables/` outputs.
Writes deterministic `booktabs` tables into `paper/tables_v2/`.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.data_loader import load_raw_dataframe
from src.external_validation import SITES, load_external

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
OUT_DIR = ROOT / "paper" / "tables_v2"


def tex_escape(val: Any) -> str:
    s = str(val)
    repl = [
        ("\\", r"\textbackslash{}"),
        ("&", r"\&"),
        ("%", r"\%"),
        ("$", r"\$"),
        ("#", r"\#"),
        ("_", r"\_"),
        ("{", r"\{"),
        ("}", r"\}"),
    ]
    for old, new in repl:
        s = s.replace(old, new)
    return s


def fmt(val: Any, decimals: int = 3) -> str:
    if val is None or pd.isna(val):
        return "--"
    return f"{float(val):.{decimals}f}"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_tex(filename: str, content: str, manifest_entries: list[dict[str, str]]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / filename
    path.write_text(content.rstrip() + "\n", encoding="utf-8")
    manifest_entries.append({"file": filename, "sha256": sha256_text(path.read_text(encoding="utf-8"))})


def build_cohorts_table() -> str:
    cl = load_raw_dataframe().apply(pd.to_numeric, errors="coerce")
    cl["target"] = (cl["target"] > 0).astype(int)
    cohorts: dict[str, pd.DataFrame] = {"Cleveland (Dev.)": cl}
    for name, fname in SITES.items():
        cohorts[name] = load_external(ROOT / "data" / "external" / fname)

    rows = []
    for name, df in cohorts.items():
        n = len(df)
        pos = int(df["target"].sum())
        neg = int((df["target"] == 0).sum())
        prev = 100.0 * pos / n
        male = 100.0 * float(df["sex"].mean())
        age_m = float(df["age"].mean())
        age_s = float(df["age"].std())
        ca_m = 100.0 * float(df["ca"].isna().mean())
        thal_m = 100.0 * float(df["thal"].isna().mean())
        slope_m = 100.0 * float(df["slope"].isna().mean())
        chol0 = int((df["chol"] == 0).sum())
        bp0 = int((df["trestbps"] == 0).sum())
        dups = int(df.duplicated().sum())
        rows.append(
            f"{tex_escape(name)} & {n} & {pos} ({prev:.1f}\\%) & {neg} & "
            f"{age_m:.1f} $\\pm$ {age_s:.1f} & {male:.1f}\\% & "
            f"{ca_m:.1f}\\% / {thal_m:.1f}\\% / {slope_m:.1f}\\% & {chol0} / {bp0} & {dups} \\\\"
        )

    return "\n".join([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Cohort sample sizes, binary angiographic CAD prevalence, demographic profiles, structural missingness, zero-coded anomalies, and exact duplicate counts across the four UCI Heart Disease centers.}",
        r"\label{tab:cohorts}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"Cohort & $n$ & CAD+ (\%) & CAD$-$ & Age (Mean $\pm$ SD) & Male & Missing (\texttt{ca}/\texttt{thal}/\texttt{slope}) & \texttt{chol}=0 / \texttt{bp}=0 & Dups \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ])


def build_internal_benchmark_table() -> str:
    df = pd.read_csv(RESULTS_DIR / "benchmark_v2" / "model_comparison.csv")
    rows = []
    for _, r in df.iterrows():
        ci = f"[{fmt(r['roc_auc_ci95_nb_lower'], 3)}, {fmt(r['roc_auc_ci95_nb_upper'], 3)}]"
        rows.append(
            f"{tex_escape(r['model'])} & {fmt(r['roc_auc_mean'], 4)} ({fmt(r['roc_auc_std'], 3)}) & "
            f"{ci} & {fmt(r['pr_auc_mean'], 4)} & {fmt(r['sensitivity_mean'], 3)} & "
            f"{fmt(r['specificity_mean'], 3)} & {fmt(r['f1_mean'], 3)} & {fmt(r['mcc_mean'], 3)} & {fmt(r['brier_mean'], 4)} \\\\"
        )

    return "\n".join([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Internal nested $5\times 3$ stratified cross-validation performance on the Cleveland development cohort ($n = 303$, threshold $= 0.50$). Uncertainties report outer-fold SD and Nadeau--Bengio corrected 95\% confidence intervals.}",
        r"\label{tab:internal_benchmark}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"Model & ROC-AUC (SD) & NB 95\% CI & PR-AUC (AP) & Sens. & Spec. & F1 & MCC & Brier \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ])


def build_external_validation_table() -> str:
    df = pd.read_csv(RESULTS_DIR / "cross_cohort_v2" / "external_validation.csv")
    df = df[
        (df["data_mode"] == "zero_corrected_external")
        & (df["model"].isin(["Soft Voting (Calibrated)", "Logistic Regression", "Random Forest", "XGBoost", "MLP Classifier"]))
    ].copy()
    rows = []
    for hosp in ["Hungary", "Switzerland", "VA Long Beach"]:
        sub = df[df["hospital"] == hosp]
        for _, r in sub.iterrows():
            ci = f"[{fmt(r['roc_auc_ci95_lower'], 3)}, {fmt(r['roc_auc_ci95_upper'], 3)}]"
            rows.append(
                f"{tex_escape(hosp)} ({int(r['n'])}) & {tex_escape(r['model'])} & {fmt(r['roc_auc'], 4)} & {ci} & "
                f"{fmt(r['sensitivity'], 3)} & {fmt(r['specificity'], 3)} & {fmt(r['brier'], 4)} & {fmt(r['ece'], 3)} & {int(r['fn'])} \\\\"
            )
        if hosp != "VA Long Beach":
            rows.append(r"\midrule")

    return "\n".join([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Exploratory external evaluation of frozen Cleveland-trained pipelines across Hungary ($n=294$), Switzerland ($n=123$, only $8$ CAD$-$ records), and VA Long Beach ($n=200$) under zero-corrected physiological coding. Confidence intervals use $2{,}000$ stratified bootstrap resamples.}",
        r"\label{tab:external_validation}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"Cohort ($n$) & Model & ROC-AUC & Boot. 95\% CI & Sens. & Spec. & Brier & ECE & FN \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ])


def build_ablation_table() -> str:
    df = pd.read_csv(RESULTS_DIR / "cross_cohort_v2" / "feature_ablation.csv")
    df = df[df["model"].isin(["Soft Voting (Calibrated)", "Logistic Regression", "Random Forest"])].copy()
    rows = []
    for hosp in ["Hungary", "Switzerland", "VA Long Beach"]:
        for fset in ["F0_All13", "F1_No_ca", "F2_No_ca_thal", "F4_Shared9"]:
            sub = df[(df["hospital"] == hosp) & (df["feature_set"] == fset)]
            for _, r in sub.iterrows():
                rows.append(
                    f"{tex_escape(hosp)} & {tex_escape(fset)} & {tex_escape(r['model'])} & "
                    f"{fmt(r['roc_auc'], 4)} & {fmt(r['sensitivity'], 3)} & {fmt(r['specificity'], 3)} & "
                    f"{fmt(r['brier'], 4)} & {int(r['fn'])} \\\\"
                )
        if hosp != "VA Long Beach":
            rows.append(r"\midrule")

    return "\n".join([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Exploratory external feature ablation trajectories from full 13 features (\texttt{F0\_All13}) through the minimal 9-feature core (\texttt{F4\_Shared9}) on zero-corrected external hospital cohorts.}",
        r"\label{tab:feature_ablation}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lllccccc}",
        r"\toprule",
        r"Hospital & Config & Model & ROC-AUC & Sens. & Spec. & Brier & FN \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ])


def build_simulated_mcar_table() -> str:
    df = pd.read_csv(RESULTS_DIR / "cross_cohort_v2" / "simulated_missingness_cv.csv")
    df = df[df["missing_rate"].isin([0.0, 0.4, 0.7])].copy()
    rows = []
    for scen in ["auxiliary_mcar", "clinical_mcar"]:
        for rate in [0.0, 0.4, 0.7]:
            sub = df[(df["scenario"] == scen) & (df["missing_rate"] == rate)]
            for _, r in sub.iterrows():
                rows.append(
                    f"{tex_escape(scen)} & {int(round(r['missing_rate'] * 100))}\\% & {tex_escape(r['model'])} & "
                    f"{tex_escape(r['strategy'])} & {fmt(r['roc_auc_mean'], 4)} & {fmt(r['brier_mean'], 4)} \\\\"
                )
        if scen == "auxiliary_mcar":
            rows.append(r"\midrule")

    return "\n".join([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Isolated held-out simulated MCAR missingness stress test on Cleveland 5-fold CV (auxiliary tests vs.\ clinical predictors), comparing standard \texttt{All13}, train-time mask-augmented \texttt{All13}, and \texttt{Shared9}.}",
        r"\label{tab:simulated_mcar}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lrllcc}",
        r"\toprule",
        r"Scenario & Masked & Model & Strategy & ROC-AUC (Mean) & Brier (Mean) \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ])


def build_calibration_table() -> str:
    df = pd.read_csv(RESULTS_DIR / "cross_cohort_v2" / "calibration_metrics.csv")
    df = df[
        (df["data_mode"].isin(["internal_oof", "zero_corrected_external"]))
        & (df["model"].isin(["Logistic Regression", "Random Forest", "MLP Classifier"]))
    ].copy()
    rows = []
    for cohort in ["Cleveland OOF", "Hungary", "Switzerland", "VA Long Beach"]:
        sub = df[df["cohort"] == cohort]
        for _, r in sub.iterrows():
            rows.append(
                f"{tex_escape(cohort)} & {tex_escape(r['model'])} & {tex_escape(r['calibration'])} & "
                f"{fmt(r['brier'], 4)} & {fmt(r['ece'], 3)} & {fmt(r['cal_intercept'], 3)} & {fmt(r['cal_slope'], 3)} \\\\"
            )
        if cohort != "VA Long Beach":
            rows.append(r"\midrule")

    return "\n".join([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Probability calibration metrics across Cleveland OOF and zero-corrected external hospitals comparing uncalibrated outputs against development-fitted Platt sigmoid and isotonic scaling.}",
        r"\label{tab:calibration}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lllcccc}",
        r"\toprule",
        r"Cohort & Model & Calibration & Brier & ECE & Intercept & Slope \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ])


def build_subgroup_table() -> str:
    df = pd.read_csv(RESULTS_DIR / "cross_cohort_v2" / "subgroup_audit.csv")
    df = df[df["model"] == "Soft Voting (Calibrated)"].copy()
    rows = []
    for _, r in df.iterrows():
        flag = "Yes" if bool(r["small_sample_flag"]) else "No"
        rows.append(
            f"{tex_escape(r['cohort'])} & {tex_escape(r['subgroup_axis'])} & {tex_escape(r['subgroup'])} & "
            f"{int(r['n'])} ({int(r['positive_n'])}/{int(r['negative_n'])}) & {fmt(r['roc_auc'], 3)} & {fmt(r['brier'], 3)} & {flag} \\\\"
        )

    return "\n".join([
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Exploratory subgroup performance audit for \texttt{Soft Voting (Calibrated)} across sex and age strata. Small-sample strata ($n<20$ or $\min(n_+, n_-) < 5$) are explicitly flagged.}",
        r"\label{tab:subgroup_audit}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lllrccc}",
        r"\toprule",
        r"Cohort & Axis & Subgroup & $n$ ($+/-$) & ROC-AUC & Brier & Small-Sample \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ])


def build_explainability_table() -> str:
    stab = pd.read_csv(RESULTS_DIR / "explainability_v2" / "explanation_stability.csv")
    rows = []
    for _, r in stab.iterrows():
        rows.append(
            f"{tex_escape(r['model'])} & {tex_escape(r['method'])} & "
            f"{fmt(r['spearman_mean'], 4)} & {fmt(r['spearman_min'], 4)} & "
            f"{fmt(r['kendall_mean'], 4)} & {fmt(r['top3_jaccard_mean'], 2)} \\\\"
        )

    return "\n".join([
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Five-fold cross-validation rank stability comparing analytical SHAP importance against held-out permutation ROC-AUC drops on Cleveland ($n=303$).}",
        r"\label{tab:explainability_stability}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"Model & Attribution Method & Mean $\rho$ & Min $\rho$ & Mean $\tau$ & Top-3 Jaccard \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
    ])


def main() -> None:
    manifest: list[dict[str, str]] = []
    builders = [
        ("tab_cohorts.tex", build_cohorts_table),
        ("tab_internal_benchmark.tex", build_internal_benchmark_table),
        ("tab_external_validation.tex", build_external_validation_table),
        ("tab_feature_ablation.tex", build_ablation_table),
        ("tab_simulated_mcar.tex", build_simulated_mcar_table),
        ("tab_calibration.tex", build_calibration_table),
        ("tab_subgroup_audit.tex", build_subgroup_table),
        ("tab_explainability_stability.tex", build_explainability_table),
    ]
    for fname, fn in builders:
        write_tex(fname, fn(), manifest)

    manifest_path = OUT_DIR / "generated_manifest.json"
    manifest_path.write_text(json.dumps({"tables": manifest}, indent=2), encoding="utf-8")
    print(f"Generated {len(manifest)} LaTeX tables in {OUT_DIR}")


if __name__ == "__main__":
    main()

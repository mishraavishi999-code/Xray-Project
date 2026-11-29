"""Generate a versioned `results/manifest.json` shared by backend, frontend, and manuscript.

Run from repository root:
    python -m src.build_results_manifest

Security & Privacy Guardrail:
- Indexes ONLY public aggregate CSV/JSON/PNG/SVG research summaries and manuscript files.
- Explicitly EXCLUDES all row-level patient prediction CSVs (`out_of_fold_predictions.csv`,
  `external_predictions.csv`, `simulated_missingness_raw.csv`, `paired_predictions.csv`,
  `all_predictions.csv`) from public download artifacts.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
MANIFEST_PATH = RESULTS_DIR / "manifest.json"
MANIFEST_VERSION = "results_manifest_v2.0"
MODEL_VERSION = "v2.0.0"

ROW_LEVEL_EXCLUDED_FILES = {
    "out_of_fold_predictions.csv",
    "external_predictions.csv",
    "simulated_missingness_raw.csv",
    "paired_predictions.csv",
    "all_predictions.csv",
    "ensemble_out_of_fold_predictions.csv",
    "ablation_predictions.csv",
}

EXPERIMENTS: list[dict[str, Any]] = [
    {
        "experiment_id": "benchmark_v2",
        "title": "Internal Nested Cross-Validation Benchmark (8 Classifiers + Calibrated Soft Voting)",
        "evaluation_scope": "internal_cv",
        "cohort": "UCI Cleveland",
        "sample_size": 303,
        "model_version": MODEL_VERSION,
        "feature_configuration": "All13",
        "primary_metric_definition": "Mean outer-fold ROC-AUC across 5 stratified outer folds (inner 3-fold tuning); PR-AUC = Average Precision.",
        "uncertainty_method": "Nadeau & Bengio (2003) corrected resampled 95% CI (df=4) + 2,000-rep pooled OOF bootstrap CI.",
        "directory": "benchmark_v2",
    },
    {
        "experiment_id": "cross_cohort_v2",
        "title": "Exploratory Cross-Hospital Validation, Feature Ablation, MCAR & Calibration Suite",
        "evaluation_scope": "external_exploratory",
        "cohort": "Hungary (n=294), Switzerland (n=123), VA Long Beach (n=200); MCAR on Cleveland CV (n=303)",
        "sample_size": 617,
        "model_version": MODEL_VERSION,
        "feature_configuration": "F0_All13..F4_Shared9 (raw & zero-corrected)",
        "primary_metric_definition": "ROC-AUC, Sensitivity, Specificity at prespecified threshold 0.50; Brier score & 10-bin ECE.",
        "uncertainty_method": "2,000-resample stratified patient bootstrap 95% CI conditional on frozen Cleveland pipelines.",
        "directory": "cross_cohort_v2",
    },
    {
        "experiment_id": "explainability_v2",
        "title": "Modular Analytical SHAP, 5-Fold Permutation Importance & Cross-Cohort Shift",
        "evaluation_scope": "internal_and_exploratory_explainability",
        "cohort": "Cleveland OOF (n=303) + Hungary (n=294), Switzerland (n=123), VA Long Beach (n=200)",
        "sample_size": 303,
        "model_version": MODEL_VERSION,
        "feature_configuration": "All13",
        "primary_metric_definition": "Mean |SHAP| aggregated to 13 clinical predictors (log_odds or probability scale); 30-repeat permutation ROC-AUC drop.",
        "uncertainty_method": "Pairwise Spearman rho, Kendall tau, and Top-3 Jaccard overlap across 5 outer CV folds.",
        "directory": "explainability_v2",
    },
]

FIGURE_METADATA: dict[str, dict[str, str]] = {
    "benchmark_v2/figures/roc_curves.svg": {
        "caption": "Pooled out-of-fold ROC curves on UCI Cleveland (n = 303, 5 outer × 3 inner folds).",
        "interpretation": "MLP Classifier, Soft Voting (Calibrated), Logistic Regression, and K-Nearest Neighbors cluster near 0.91–0.92 ROC-AUC, while the Dummy baseline lies at 0.50.",
    },
    "benchmark_v2/figures/pr_curves.svg": {
        "caption": "Pooled out-of-fold Precision-Recall curves (Average Precision) relative to Cleveland prevalence (0.459).",
        "interpretation": "All active classifiers achieve ~0.89–0.92 Average Precision, more than double the 0.459 prevalence baseline.",
    },
    "benchmark_v2/figures/confusion_matrices.svg": {
        "caption": "Pooled out-of-fold confusion matrices evaluated at prespecified decision threshold 0.50.",
        "interpretation": "Support Vector Machine and Logistic Regression achieve the highest thresholded accuracy and specificity while maintaining ~0.79–0.81 sensitivity.",
    },
    "benchmark_v2/figures/metric_comparison.svg": {
        "caption": "Comparison of outer-fold mean ROC-AUC and Average Precision across all nine benchmark candidates.",
        "interpretation": "Narrow metric differences among the top five models highlight comparable internal discrimination on n = 303.",
    },
    "benchmark_v2/figures/fold_distributions.svg": {
        "caption": "Outer-fold distributions of ROC-AUC and Brier score across the 5 stratified folds.",
        "interpretation": "Fold-to-fold spread (~0.88–0.96 ROC-AUC) underscores small-sample variability and motivates Nadeau-Bengio variance correction.",
    },
    "cross_cohort_v2/figures/hospital_metric_heatmaps.svg": {
        "caption": "Cross-hospital ROC-AUC and Brier score heatmaps for frozen Cleveland pipelines (zero-corrected externals).",
        "interpretation": "MLP Classifier leads internal CV but drops sharply externally (0.604 Switzerland, 0.646 VA), whereas Soft Voting (Calibrated), Logistic Regression, and Random Forest transfer more reliably.",
    },
    "cross_cohort_v2/figures/generalization_performance.svg": {
        "caption": "External ROC-AUC and Brier scores with 95% bootstrap confidence intervals across Hungary, Switzerland, and VA Long Beach.",
        "interpretation": "Confidence intervals are widest in Switzerland (n = 123, only 8 disease-negative patients), illustrating finite-sample uncertainty.",
    },
    "cross_cohort_v2/figures/feature_ablation_curves.svg": {
        "caption": "Exploratory external sensitivity and ROC-AUC trajectories from F0_All13 through F4_Shared9.",
        "interpretation": "Removing poorly collected predictors (ca, thal, slope, fbs) raises sensitivity across hospitals while reducing specificity.",
    },
    "cross_cohort_v2/figures/missingness_robustness_curves.svg": {
        "caption": "Simulated held-out MCAR missingness curves on Cleveland 5-fold CV (strictly separated from external hospitals).",
        "interpretation": "Train-time masking improves Brier error for Logistic Regression and Random Forest under 70% auxiliary missingness, whereas MLP degrades.",
    },
    "cross_cohort_v2/figures/calibration_reliability_diagrams.svg": {
        "caption": "Reliability curves comparing uncalibrated, sigmoid (Platt), and isotonic calibration fitted strictly on Cleveland.",
        "interpretation": "Sigmoid scaling improves internal Cleveland calibration for Random Forest and Logistic Regression, while external hospitals retain positive intercepts from prevalence shift.",
    },
    "cross_cohort_v2/figures/false_negative_analysis.svg": {
        "caption": "False-negative counts comparing raw All13, zero-corrected All13, and zero-corrected Shared9.",
        "interpretation": "Reclassifying chol=0/trestbps=0 as missing and dropping missing-prone predictors substantially lowers missed disease-positive cases externally.",
    },
    "explainability_v2/figures/global_shap_and_permutation.svg": {
        "caption": "Global aggregated SHAP importance versus 5-fold held-out permutation ROC-AUC drops (non-causal).",
        "interpretation": "Both methods identify ca, thal, cp, oldpeak, and thalach as primary drivers of model reliance.",
    },
    "explainability_v2/figures/shap_stability_folds.svg": {
        "caption": "Pairwise Spearman rank correlation and Top-3 Jaccard stability across 5 outer CV folds.",
        "interpretation": "Global SHAP rankings (rho = 0.85–0.95) are substantially more stable across folds than permutation ROC-AUC rankings (rho = 0.42–0.65).",
    },
    "explainability_v2/figures/cohort_explanation_shift.svg": {
        "caption": "Attribution share (%) across Cleveland OOF, Hungary, VA Long Beach, and heavily imputed Switzerland.",
        "interpretation": "Median-imputing ca = 0.0 for ~99% missing external records retains ~18% attribution share (-0.552 log-odds offset), explaining reduced All13 sensitivity.",
    },
    "explainability_v2/figures/local_waterfall_cases.svg": {
        "caption": "Representative Cleveland True Positive and False Negative patient-level Logistic Regression attributions.",
        "interpretation": "Shows signed positive and negative clinical contributions summed from the Cleveland training baseline.",
    },
    "explainability_v2/figures/lr_log_odds_coefficients.svg": {
        "caption": "Standardized log-odds weights for the final Cleveland Logistic Regression model.",
        "interpretation": "Positive coefficients push predicted risk upward; higher thalach lowers predicted risk.",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_results_manifest() -> dict[str, Any]:
    downloads: list[dict[str, Any]] = []

    for exp in EXPERIMENTS:
        exp_dir = RESULTS_DIR / exp["directory"]
        if not exp_dir.is_dir():
            continue

        # Index public aggregate CSV/JSON files only (strictly exclude row-level patient predictions)
        for file_path in sorted(exp_dir.iterdir()):
            if not file_path.is_file():
                continue
            if file_path.name in ROW_LEVEL_EXCLUDED_FILES:
                continue
            if file_path.suffix.lower() not in (".csv", ".json"):
                continue

            rel = str(file_path.relative_to(RESULTS_DIR)).replace("\\", "/")
            artifact_id = f"{exp['experiment_id']}__{file_path.stem}_{file_path.suffix.lstrip('.')}"
            row_count = None
            if file_path.suffix.lower() == ".csv":
                row_count = int(len(pd.read_csv(file_path)))

            downloads.append({
                "artifact_id": artifact_id,
                "experiment_id": exp["experiment_id"],
                "kind": "aggregate_table" if file_path.suffix.lower() == ".csv" else "metadata_json",
                "filename": file_path.name,
                "relative_path": rel,
                "format": file_path.suffix.lstrip(".").lower(),
                "size_bytes": int(file_path.stat().st_size),
                "row_count": row_count,
                "contains_row_level_patient_data": False,
                "sha256": sha256_file(file_path),
            })

        # Index PNG + SVG publication figures
        fig_dir = exp_dir / "figures"
        if fig_dir.is_dir():
            for fig_path in sorted(fig_dir.iterdir()):
                if not fig_path.is_file() or fig_path.suffix.lower() not in (".png", ".svg"):
                    continue
                rel = str(fig_path.relative_to(RESULTS_DIR)).replace("\\", "/")
                svg_key = rel.replace(".png", ".svg")
                fmeta = FIGURE_METADATA.get(svg_key, {})
                artifact_id = f"{exp['experiment_id']}__fig_{fig_path.stem}_{fig_path.suffix.lstrip('.')}"
                downloads.append({
                    "artifact_id": artifact_id,
                    "experiment_id": exp["experiment_id"],
                    "kind": "figure",
                    "filename": fig_path.name,
                    "relative_path": rel,
                    "format": fig_path.suffix.lstrip(".").lower(),
                    "size_bytes": int(fig_path.stat().st_size),
                    "row_count": None,
                    "contains_row_level_patient_data": False,
                    "caption": fmeta.get("caption", ""),
                    "plain_language_interpretation": fmeta.get("interpretation", ""),
                    "sha256": sha256_file(fig_path),
                })

    # Include manuscript files from paper/ if present
    manuscript_assets = []
    for rel_paper, aid, fmt in [
        ("paper/manuscript.md", "manuscript_markdown", "md"),
        ("paper/main.tex", "manuscript_latex", "tex"),
        ("paper/main.pdf", "manuscript_pdf", "pdf"),
    ]:
        p = ROOT / rel_paper
        if p.is_file():
            manuscript_assets.append({
                "artifact_id": aid,
                "filename": p.name,
                "relative_path": rel_paper,
                "format": fmt,
                "size_bytes": int(p.stat().st_size),
                "sha256": sha256_file(p),
            })

    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "model_version": MODEL_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "excluded_row_level_files": sorted(ROW_LEVEL_EXCLUDED_FILES),
        "privacy_guarantee": "No row-level patient data or individual prediction logs are exposed in downloadable research artifacts.",
        "experiments": EXPERIMENTS,
        "figure_metadata": FIGURE_METADATA,
        "aggregate_downloads": downloads,
        "manuscript_assets": manuscript_assets,
        "disclaimer": (
            "Educational research prototype only; external hospital findings are exploratory "
            "and not independent confirmatory clinical validation."
        ),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {MANIFEST_PATH} with {len(downloads)} public aggregate artifacts and {len(manuscript_assets)} manuscript asset(s).")
    return manifest


if __name__ == "__main__":
    build_results_manifest()

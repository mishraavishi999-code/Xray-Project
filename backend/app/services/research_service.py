"""Read-only research results, manifest, manuscript, and demo case service."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import pandas as pd

from backend.app.config import Settings

ROOT_DIR = Path(__file__).resolve().parents[3]


def _df_to_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert DataFrame to JSON-safe records, turning NaN/Inf into None."""
    records = df.to_dict(orient="records")
    cleaned: list[dict[str, Any]] = []
    for row in records:
        out: dict[str, Any] = {}
        for k, v in row.items():
            if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                out[k] = None
            else:
                out[k] = v
        cleaned.append(out)
    return cleaned


def _extract_markdown_section(md_text: str, heading_pattern: str) -> str:
    """Extract a markdown section body starting at heading_pattern until next same/higher heading."""
    lines = md_text.splitlines()
    start_idx = None
    heading_level = 1
    rx = re.compile(heading_pattern, re.IGNORECASE)
    for idx, line in enumerate(lines):
        if rx.match(line.strip()):
            start_idx = idx + 1
            heading_level = len(line.strip().split(" ", 1)[0])
            break
    if start_idx is None:
        return ""

    collected: list[str] = []
    for line in lines[start_idx:]:
        stripped = line.strip()
        if stripped.startswith("#"):
            lvl = len(stripped.split(" ", 1)[0])
            if lvl <= heading_level:
                break
        collected.append(line)
    return "\n".join(collected).strip()


class ResearchDataService:
    """Serves serialized research CSV/JSON outputs, manifest, manuscript, and figures."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.results_dir = settings.results_dir.resolve()
        self.paper_dir = (ROOT_DIR / "paper").resolve()

    def _read_csv(self, rel_path: str) -> list[dict[str, Any]]:
        path = (self.results_dir / rel_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Missing research CSV: {path}")
        return _df_to_records(pd.read_csv(path))

    def _read_json(self, rel_path: str) -> dict[str, Any]:
        path = (self.results_dir / rel_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Missing research JSON: {path}")
        return json.loads(path.read_text(encoding="utf-8"))

    def get_manifest(self) -> dict[str, Any]:
        return self._read_json("manifest.json")

    def get_summary(self) -> dict[str, Any]:
        bench_info = self._read_json("benchmark_v2/experiment_info.json")
        cross_info = self._read_json("cross_cohort_v2/experiment_info.json")
        expl_json = self._read_json("explainability_v2/explainability_summary.json")
        bench_table = self._read_csv("benchmark_v2/model_comparison.csv")
        ext_table = self._read_csv("cross_cohort_v2/external_validation.csv")
        missing_audit = self._read_csv("external_validation/feature_missingness.csv")
        zero_audit = self._read_csv("missingness_robustness/zero_value_audit.csv")
        stability_rows = self._read_csv("explainability_v2/explanation_stability.csv")
        cohort_shap_rows = self._read_csv("explainability_v2/cohort_shap_comparison.csv")
        global_shap_rows = self._read_csv("explainability_v2/global_shap_importance.csv")

        def _find_stab(slug: str, method: str) -> float | None:
            for row in stability_rows:
                if row["slug"] == slug and row["method"] == method:
                    return row["spearman_mean"]
            return None

        ca_hungary = next(
            (r for r in cohort_shap_rows if r["slug"] == "logistic_regression" and r["cohort"] == "Hungary" and r["feature"] == "ca"),
            None,
        )
        max_add_err = max((r.get("max_fold_additivity_error") or 0.0) for r in global_shap_rows)

        return {
            "benchmark_info": bench_info,
            "cross_cohort_info": cross_info,
            "top_internal_models": bench_table[:5],
            "external_key_models": [
                r
                for r in ext_table
                if r["data_mode"] == "zero_corrected_external"
                and r["model"] in ("Soft Voting (Calibrated)", "Logistic Regression", "Random Forest", "MLP Classifier")
            ],
            "cohort_missingness_audit": missing_audit,
            "zero_value_audit": zero_audit,
            "explainability_overview": {
                "supported_shap_models": expl_json["supported_shap_models"],
                "unsupported_shap_models": expl_json["unsupported_shap_models"],
                "caveat": expl_json["caveat"],
                "highlights": {
                    "lr_shap_5fold_spearman": _find_stab("logistic_regression", "shap_mean_abs"),
                    "rf_shap_5fold_spearman": _find_stab("random_forest", "shap_mean_abs"),
                    "hungary_lr_ca_mean_abs_shap": ca_hungary["mean_abs_shap"] if ca_hungary else None,
                    "hungary_lr_ca_share_pct": ca_hungary["share_pct"] if ca_hungary else None,
                    "max_oof_additivity_error": max_add_err,
                },
            },
            "disclaimer": self.settings.disclaimer,
        }

    def get_metrics(self) -> dict[str, Any]:
        return {
            "benchmark_v2_summary": self._read_csv("benchmark_v2/model_comparison.csv"),
            "benchmark_v2_folds": self._read_csv("benchmark_v2/fold_metrics.csv"),
            "legacy_research_benchmark": self._read_csv("research_benchmark/model_comparison.csv"),
            "legacy_ensemble_comparison": self._read_csv("ensemble_experiment/ensemble_vs_baselines.csv"),
            "experiment_info": self._read_json("benchmark_v2/experiment_info.json"),
            "disclaimer": self.settings.disclaimer,
        }

    def get_external_validation(self) -> dict[str, Any]:
        return {
            "external_validation": self._read_csv("cross_cohort_v2/external_validation.csv"),
            "paired_ensemble_vs_baselines": self._read_csv("cross_cohort_v2/paired_ensemble_vs_baselines.csv"),
            "subgroup_audit": self._read_csv("cross_cohort_v2/subgroup_audit.csv"),
            "legacy_external_metrics": self._read_csv("external_validation/external_metrics.csv"),
            "legacy_bootstrap_intervals": self._read_csv("external_statistics/bootstrap_intervals.csv"),
            "legacy_zero_correction_deltas": self._read_csv("zero_correction/paired_differences.csv"),
            "experiment_info": self._read_json("cross_cohort_v2/experiment_info.json"),
            "disclaimer": self.settings.disclaimer,
        }

    def get_ablation(self) -> dict[str, Any]:
        return {
            "feature_ablation": self._read_csv("cross_cohort_v2/feature_ablation.csv"),
            "paired_ablation_vs_all13": self._read_csv("cross_cohort_v2/paired_ablation_vs_all13.csv"),
            "simulated_mcar_missingness": self._read_csv("cross_cohort_v2/simulated_missingness_cv.csv"),
            "legacy_feature_ablation": self._read_csv("feature_ablation/ablation_metrics.csv"),
            "legacy_missingness_robustness": self._read_csv("missingness_robustness/external_comparison.csv"),
            "disclaimer": self.settings.disclaimer,
        }

    def get_calibration(self) -> dict[str, Any]:
        return {
            "calibration_metrics": self._read_csv("cross_cohort_v2/calibration_metrics.csv"),
            "reliability_bins": self._read_csv("cross_cohort_v2/calibration_reliability_bins.csv"),
            "legacy_oof_diagnostics": self._read_csv("research_benchmark/calibration_diagnostics.csv"),
            "disclaimer": self.settings.disclaimer,
        }

    def list_figures(self) -> dict[str, Any]:
        manifest = self.get_manifest()
        figs = [a for a in manifest.get("aggregate_downloads", []) if a["kind"] == "figure"]
        return {
            "manifest_version": manifest["manifest_version"],
            "count": len(figs),
            "figures": figs,
            "disclaimer": self.settings.disclaimer,
        }

    def resolve_figure_path(self, group: str, filename: str) -> Path:
        allowed_groups = {"benchmark_v2", "cross_cohort_v2", "explainability_v2"}
        if group not in allowed_groups:
            raise KeyError(f"Unsupported figure group: {group}")
        base_dir = (self.results_dir / group / "figures").resolve()
        candidate = (base_dir / filename).resolve()
        try:
            candidate.relative_to(base_dir)
        except ValueError as exc:
            raise KeyError("Invalid figure path.") from exc
        if not candidate.is_file() or candidate.suffix.lower() not in (".png", ".svg"):
            raise FileNotFoundError(f"Figure not found: {group}/{filename}")
        return candidate

    def resolve_download_artifact(self, artifact_id: str) -> tuple[Path, str, str]:
        """Resolve only whitelisted public aggregate artifacts or manuscript files."""
        manifest = self.get_manifest()
        excluded = set(manifest.get("excluded_row_level_files", []))
        if artifact_id in excluded or any(ex in artifact_id for ex in ("out_of_fold_predictions", "external_predictions", "simulated_missingness_raw", "paired_predictions", "all_predictions")):
            raise PermissionError("Row-level patient prediction files are excluded from public download.")

        for entry in manifest.get("aggregate_downloads", []):
            if entry["artifact_id"] == artifact_id:
                candidate = (self.results_dir / entry["relative_path"]).resolve()
                candidate.relative_to(self.results_dir)
                if candidate.name in excluded:
                    raise PermissionError("Row-level patient prediction files cannot be downloaded.")
                if not candidate.is_file():
                    raise FileNotFoundError(f"Missing artifact file: {candidate}")
                fmt = entry["format"]
                media = {
                    "csv": "text/csv",
                    "json": "application/json",
                    "png": "image/png",
                    "svg": "image/svg+xml",
                }.get(fmt, "application/octet-stream")
                return candidate, entry["filename"], media

        for m_entry in manifest.get("manuscript_assets", []):
            if m_entry["artifact_id"] == artifact_id:
                candidate = (ROOT_DIR / m_entry["relative_path"]).resolve()
                candidate.relative_to(self.paper_dir)
                if not candidate.is_file():
                    raise FileNotFoundError(f"Missing manuscript file: {candidate}")
                fmt = m_entry["format"]
                media = {
                    "md": "text/markdown",
                    "tex": "application/x-tex",
                    "pdf": "application/pdf",
                }.get(fmt, "application/octet-stream")
                return candidate, m_entry["filename"], media

        raise KeyError(f"Unknown or non-public artifact_id: {artifact_id}")

    def get_manuscript(self) -> dict[str, Any]:
        md_path = self.paper_dir / "manuscript.md"
        if not md_path.is_file():
            raise FileNotFoundError("Missing paper/manuscript.md")
        text = md_path.read_text(encoding="utf-8")
        manifest = self.get_manifest()
        return {
            "title": "Cross-Hospital Generalization, Feature Availability, and Explainability in Heart Disease Classification",
            "pdf_available": (self.paper_dir / "main.pdf").is_file(),
            "latex_available": (self.paper_dir / "main.tex").is_file(),
            "markdown_available": True,
            "word_count": len(text.split()),
            "sections": {
                "abstract": _extract_markdown_section(text, r"^#\s+Abstract$"),
                "objectives": _extract_markdown_section(text, r"^##\s+1\.1\s+Research Objectives$"),
                "methods": _extract_markdown_section(text, r"^#\s+3\.\s+Materials and Methods$"),
                "results": _extract_markdown_section(text, r"^#\s+4\.\s+Results$"),
                "limitations": _extract_markdown_section(text, r"^##\s+5\.5\s+Study Limitations$"),
                "conclusion": _extract_markdown_section(text, r"^#\s+6\.\s+Conclusion$"),
            },
            "manuscript_assets": manifest.get("manuscript_assets", []),
            "disclaimer": self.settings.disclaimer,
        }

    def get_demo_cases(self) -> dict[str, Any]:
        """Return clearly labeled synthetic educational demo vignettes (never real patients)."""
        cases = [
            {
                "case_id": "synthetic_high_risk_complete",
                "title": "Synthetic High-Risk Profile (Complete 13 Features)",
                "is_synthetic_demo": True,
                "source_note": "Synthetic educational vignette constructed within UCI schema bounds; NOT a real patient record.",
                "expected_behavior": "Demonstrates multi-predictor risk elevation (asymptomatic cp=4, reversible thal=7, ca=2, exercise angina=1).",
                "clinical_inputs": {
                    "age": 61, "sex": 1, "cp": 4, "trestbps": 146, "chol": 268,
                    "fbs": 0, "restecg": 2, "thalach": 124, "exang": 1, "oldpeak": 2.4,
                    "slope": 2, "ca": 2, "thal": 7,
                },
            },
            {
                "case_id": "synthetic_low_risk_complete",
                "title": "Synthetic Low-Risk Profile (Complete 13 Features)",
                "is_synthetic_demo": True,
                "source_note": "Synthetic educational vignette constructed within UCI schema bounds; NOT a real patient record.",
                "expected_behavior": "Demonstrates protective attributes (normal thal=3, ca=0, high thalach=172, no exercise angina).",
                "clinical_inputs": {
                    "age": 43, "sex": 0, "cp": 2, "trestbps": 116, "chol": 192,
                    "fbs": 0, "restecg": 0, "thalach": 172, "exang": 0, "oldpeak": 0.0,
                    "slope": 1, "ca": 0, "thal": 3,
                },
            },
            {
                "case_id": "synthetic_missing_auxiliary_tests",
                "title": "Synthetic External-Clinic Profile (Missing ca, thal, slope, fbs)",
                "is_synthetic_demo": True,
                "source_note": "Synthetic educational vignette simulating a resource-constrained hospital missing specialized imaging/lab fields; NOT a real patient record.",
                "expected_behavior": "Demonstrates missing-feature handling (All13 imputation vs. Shared9 exclusion without silent zero replacement).",
                "clinical_inputs": {
                    "age": 56, "sex": 1, "cp": 4, "trestbps": 142, "chol": 235,
                    "fbs": None, "restecg": 1, "thalach": 134, "exang": 1, "oldpeak": 1.6,
                    "slope": None, "ca": None, "thal": None,
                },
            },
            {
                "case_id": "synthetic_zero_coded_cholesterol",
                "title": "Synthetic Zero-Coded Cholesterol Anomaly Case (chol=0)",
                "is_synthetic_demo": True,
                "source_note": "Synthetic educational vignette illustrating Switzerland/VA-style chol=0 coding artifact; NOT a real patient record.",
                "expected_behavior": "Triggers physiological zero warning and reclassifies chol=0 to NaN when zero-correction is enabled.",
                "clinical_inputs": {
                    "age": 59, "sex": 1, "cp": 4, "trestbps": 138, "chol": 0,
                    "fbs": None, "restecg": 0, "thalach": 130, "exang": 1, "oldpeak": 1.8,
                    "slope": 2, "ca": None, "thal": None,
                },
            },
        ]
        return {
            "is_synthetic_demo_collection": True,
            "cases": cases,
            "disclaimer": self.settings.disclaimer,
        }

"""Phase 8 integration, manifest, parity, privacy, and anti-hardcoding checks."""
from __future__ import annotations

import hashlib
import json
import re
import unittest
from pathlib import Path

import pandas as pd

from backend.app.config import get_settings
from backend.app.services.research_service import ResearchDataService

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"


class TestPhase8ManifestAndParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.settings = get_settings()
        cls.service = ResearchDataService(cls.settings)
        cls.manifest = cls.service.get_manifest()

    def test_manifest_schema_checksums_and_row_level_exclusions(self) -> None:
        self.assertEqual(self.manifest["manifest_version"], "results_manifest_v2.0")
        self.assertEqual(self.manifest["model_version"], "v2.0.0")
        self.assertGreaterEqual(len(self.manifest["experiments"]), 3)
        self.assertGreaterEqual(len(self.manifest["aggregate_downloads"]), 50)
        self.assertGreaterEqual(len(self.manifest["manuscript_assets"]), 1)

        excluded = set(self.manifest["excluded_row_level_files"])
        self.assertIn("out_of_fold_predictions.csv", excluded)
        self.assertIn("external_predictions.csv", excluded)

        for entry in self.manifest["aggregate_downloads"]:
            self.assertFalse(entry["contains_row_level_patient_data"])
            self.assertNotIn(entry["filename"], excluded)
            path = (RESULTS_DIR / entry["relative_path"]).resolve()
            self.assertTrue(path.is_file(), f"Missing manifest artifact: {path}")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(entry["sha256"], digest, f"Checksum mismatch for {entry['artifact_id']}")

        for m_entry in self.manifest["manuscript_assets"]:
            path = (ROOT / m_entry["relative_path"]).resolve()
            self.assertTrue(path.is_file(), f"Missing manuscript asset: {path}")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(m_entry["sha256"], digest)

    def test_public_downloads_and_row_level_blocking(self) -> None:
        path, filename, media = self.service.resolve_download_artifact("benchmark_v2__model_comparison_csv")
        self.assertTrue(path.is_file())
        self.assertEqual(filename, "model_comparison.csv")
        self.assertEqual(media, "text/csv")

        m_path, m_name, m_media = self.service.resolve_download_artifact("manuscript_markdown")
        self.assertTrue(m_path.is_file())
        self.assertEqual(m_name, "manuscript.md")
        self.assertEqual(m_media, "text/markdown")

        for blocked_id in (
            "out_of_fold_predictions",
            "external_predictions",
            "simulated_missingness_raw",
            "benchmark_v2__out_of_fold_predictions_csv",
        ):
            with self.assertRaises(PermissionError):
                self.service.resolve_download_artifact(blocked_id)

        with self.assertRaises(KeyError):
            self.service.resolve_download_artifact("non_existent_artifact_xyz")

    def test_manuscript_sections_and_summary_highlights_parity(self) -> None:
        manuscript = self.service.get_manuscript()
        self.assertTrue(manuscript["markdown_available"])
        self.assertGreater(manuscript["word_count"], 2000)
        for sec_key in ("abstract", "objectives", "methods", "results", "limitations", "conclusion"):
            self.assertGreater(len(manuscript["sections"][sec_key]), 50, f"Empty section: {sec_key}")

        summary = self.service.get_summary()
        highlights = summary["explainability_overview"]["highlights"]
        stab_df = pd.read_csv(RESULTS_DIR / "explainability_v2" / "explanation_stability.csv")
        lr_row = stab_df[(stab_df["slug"] == "logistic_regression") & (stab_df["method"] == "shap_mean_abs")].iloc[0]
        rf_row = stab_df[(stab_df["slug"] == "random_forest") & (stab_df["method"] == "shap_mean_abs")].iloc[0]
        self.assertAlmostEqual(highlights["lr_shap_5fold_spearman"], float(lr_row["spearman_mean"]), places=10)
        self.assertAlmostEqual(highlights["rf_shap_5fold_spearman"], float(rf_row["spearman_mean"]), places=10)

        cohort_df = pd.read_csv(RESULTS_DIR / "explainability_v2" / "cohort_shap_comparison.csv")
        hu_ca = cohort_df[
            (cohort_df["slug"] == "logistic_regression")
            & (cohort_df["cohort"] == "Hungary")
            & (cohort_df["feature"] == "ca")
        ].iloc[0]
        self.assertAlmostEqual(highlights["hungary_lr_ca_share_pct"], float(hu_ca["share_pct"]), places=10)

    def test_service_metrics_match_source_csvs_exactly(self) -> None:
        metrics_payload = self.service.get_metrics()["benchmark_v2_summary"]
        bench_csv = pd.read_csv(RESULTS_DIR / "benchmark_v2" / "model_comparison.csv")
        self.assertEqual(len(metrics_payload), len(bench_csv))
        for api_row, (_, csv_row) in zip(metrics_payload, bench_csv.iterrows()):
            self.assertEqual(api_row["model"], csv_row["model"])
            self.assertAlmostEqual(api_row["roc_auc_mean"], float(csv_row["roc_auc_mean"]), places=10)
            self.assertAlmostEqual(api_row["brier_mean"], float(csv_row["brier_mean"]), places=10)

        ext_payload = self.service.get_external_validation()["external_validation"]
        ext_csv = pd.read_csv(RESULTS_DIR / "cross_cohort_v2" / "external_validation.csv")
        self.assertEqual(len(ext_payload), len(ext_csv))
        for api_row, (_, csv_row) in zip(ext_payload, ext_csv.iterrows()):
            self.assertEqual(api_row["hospital"], csv_row["hospital"])
            self.assertEqual(api_row["fn"], int(csv_row["fn"]))
            self.assertAlmostEqual(api_row["brier"], float(csv_row["brier"]), places=10)

        abl_payload = self.service.get_ablation()["feature_ablation"]
        abl_csv = pd.read_csv(RESULTS_DIR / "cross_cohort_v2" / "feature_ablation.csv")
        self.assertEqual(len(abl_payload), len(abl_csv))

        cal_payload = self.service.get_calibration()["calibration_metrics"]
        cal_csv = pd.read_csv(RESULTS_DIR / "cross_cohort_v2" / "calibration_metrics.csv")
        self.assertEqual(len(cal_payload), len(cal_csv))

    def test_frontend_landing_and_research_have_no_hardcoded_study_metrics(self) -> None:
        home_src = (ROOT / "frontend" / "src" / "app" / "page.tsx").read_text(encoding="utf-8")
        research_src = (ROOT / "frontend" / "src" / "app" / "research" / "page.tsx").read_text(encoding="utf-8")

        # Known headline metric decimals from benchmark/ablation/SHAP outputs must come from API state, never JSX string literals
        forbidden_literals = ["0.9039", "0.9001", "0.896", "0.862", "0.958", "0.961", "0.312", "22.2%", "64.7%", "32.1%", "82.6%"]
        for tok in forbidden_literals:
            self.assertNotIn(tok, home_src, f"Found hardcoded metric literal '{tok}' in frontend/src/app/page.tsx")
            self.assertNotIn(tok, research_src, f"Found hardcoded metric literal '{tok}' in frontend/src/app/research/page.tsx")

        # Ensure research page invokes manifest, manuscript, and download APIs
        self.assertIn("getResearchManifest", research_src)
        self.assertIn("getManuscript", research_src)
        self.assertIn("downloadUrl", research_src)


if __name__ == "__main__":
    unittest.main()

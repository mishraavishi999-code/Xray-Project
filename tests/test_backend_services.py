"""Offline unit and parity tests for CardioLens AI backend services."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from backend.app.config import Settings
from backend.app.services.artifact_store import ArtifactIntegrityError, TrustedArtifactStore
from backend.app.services.clinical_validation import (
    ClinicalInputError,
    validate_and_prepare_clinical_record,
)
from backend.app.services.inference_service import InferenceService
from backend.app.services.research_service import ResearchDataService

ROOT = Path(__file__).resolve().parents[1]


class TestArtifactStoreAndValidation(unittest.TestCase):
    def test_loads_all_16_trusted_artifacts(self) -> None:
        settings = Settings()
        store = TrustedArtifactStore(settings.artifacts_dir)
        store.load_all()
        self.assertTrue(store.loaded)
        self.assertEqual(len(store.artifacts), 16)
        self.assertIsNotNone(store.linear_reference)

    def test_rejects_tampered_checksum_or_untrusted_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            manifest = {
                "models": [
                    {
                        "model_id": "bad_model",
                        "artifact_path": "artifacts/api_v1/logistic_regression/pipeline.joblib",
                        "sha256": "0" * 64,
                    }
                ]
            }
            (tmp_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            store = TrustedArtifactStore(tmp_dir)
            with self.assertRaises(ArtifactIntegrityError):
                store.load_all()

    def test_clinical_validation_rejects_bad_categories_and_flags_zeros_not_silent(self) -> None:
        features = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"]
        with self.assertRaises(ClinicalInputError):
            validate_and_prepare_clinical_record({"cp": 5}, features)
        with self.assertRaises(ClinicalInputError):
            validate_and_prepare_clinical_record({"thal": 4}, features)
        with self.assertRaises(ClinicalInputError):
            validate_and_prepare_clinical_record({"age": 12}, features)
        with self.assertRaises(ClinicalInputError):
            validate_and_prepare_clinical_record({"unknown_field": 1}, features)

        # Zero-coded chol=0 and missing ca/thal must not silently turn into zero
        prep = validate_and_prepare_clinical_record(
            {"age": 59, "sex": 1, "cp": 4, "trestbps": 138, "chol": 0, "restecg": 0, "thalach": 130, "exang": 1, "oldpeak": 1.8, "ca": None, "thal": None},
            features,
            treat_implausible_zeros_as_missing=True,
        )
        df = prep["dataframe"]
        self.assertTrue(pd.isna(df.iloc[0]["chol"]))
        self.assertTrue(pd.isna(df.iloc[0]["ca"]))
        self.assertTrue(pd.isna(df.iloc[0]["thal"]))
        self.assertFalse(prep["missing_info"]["silent_zero_replacement"])
        self.assertIn("chol", prep["missing_info"]["zero_corrected_to_missing"])
        self.assertTrue(any("chol=0.0" in w for w in prep["warnings"]))


class TestInferenceAndOfflineParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.settings = Settings()
        cls.store = TrustedArtifactStore(cls.settings.artifacts_dir)
        cls.store.load_all()
        cls.inference = InferenceService(cls.store, cls.settings)
        cls.research = ResearchDataService(cls.settings)

    def test_predictions_match_offline_pipelines_exactly(self) -> None:
        sample = {
            "age": 60, "sex": 1, "cp": 4, "trestbps": 145, "chol": 250,
            "fbs": 0, "restecg": 2, "thalach": 132, "exang": 1, "oldpeak": 2.2,
            "slope": 2, "ca": 2, "thal": 7,
        }
        for model_id in (
            "soft_voting_calibrated",
            "logistic_regression",
            "random_forest",
            "logistic_regression_shared9",
            "random_forest_shared9",
            "logistic_regression_sigmoid",
        ):
            api_res = self.inference.predict(sample, model_id=model_id)
            meta = self.store.get_model(model_id).metadata
            offline_pipe = joblib.load(ROOT / meta["artifact_path"])
            feats = meta["feature_names"]
            offline_prob = float(offline_pipe.predict_proba(pd.DataFrame([{f: sample[f] for f in feats}])[feats])[0, 1])

            self.assertAlmostEqual(api_res["estimated_probability"], offline_prob, places=12)
            self.assertEqual(api_res["predicted_class"], int(offline_prob >= 0.5))
            self.assertEqual(api_res["feature_configuration"], meta["feature_set"])
            self.assertIn("not clinically validated", api_res["disclaimer"].lower())

    def test_missing_features_parity_and_shared9_ignoring(self) -> None:
        missing_case = {
            "age": 56, "sex": 1, "cp": 4, "trestbps": 142, "chol": 235,
            "fbs": None, "restecg": 1, "thalach": 134, "exang": 1, "oldpeak": 1.6,
            "slope": None, "ca": None, "thal": None,
        }
        res_all = self.inference.predict(missing_case, model_id="logistic_regression")
        self.assertEqual(set(res_all["missing_features_info"]["imputed_by_pipeline"]), {"fbs", "slope", "ca", "thal"})

        res_sh9 = self.inference.predict(missing_case, model_id="logistic_regression_shared9")
        self.assertEqual(res_sh9["feature_configuration"], "Shared9")
        self.assertEqual(res_sh9["missing_features_info"]["imputed_by_pipeline"], [])
        self.assertEqual(set(res_sh9["missing_features_info"]["ignored_by_reduced_feature_model"]), {"fbs", "slope", "ca", "thal"})

    def test_explain_supported_and_unavailable_models(self) -> None:
        sample = {
            "age": 60, "sex": 1, "cp": 4, "trestbps": 145, "chol": 250,
            "fbs": 0, "restecg": 2, "thalach": 132, "exang": 1, "oldpeak": 2.2,
            "slope": 2, "ca": 2, "thal": 7,
        }
        for model_id in ("logistic_regression", "random_forest", "xgboost", "logistic_regression_shared9", "random_forest_shared9"):
            exp = self.inference.explain(sample, model_id=model_id)
            self.assertTrue(exp["explanation"]["available"])
            self.assertEqual(exp["explanation"]["status"], "available")
            self.assertLess(exp["explanation"]["additivity_check_abs_diff"], 1e-4)

        for unsupported in ("soft_voting_calibrated", "mlp_classifier", "logistic_regression_sigmoid"):
            exp = self.inference.explain(sample, model_id=unsupported)
            self.assertFalse(exp["explanation"]["available"])
            self.assertEqual(exp["explanation"]["status"], "unavailable")
            self.assertEqual(exp["explanation"]["contributions"], [])

    def test_compare_and_unavailable_model_error(self) -> None:
        sample = {"age": 55, "sex": 1, "cp": 3, "trestbps": 130, "chol": 220, "fbs": 0, "restecg": 0, "thalach": 155, "exang": 0, "oldpeak": 0.5, "slope": 1, "ca": 0, "thal": 3}
        cmp = self.inference.compare_predictions(sample)
        self.assertEqual(cmp["summary"]["n_models"], 5)
        with self.assertRaises(KeyError):
            self.inference.predict(sample, model_id="nonexistent_model")

    def test_research_service_reads_real_results_and_demo_labels(self) -> None:
        summary = self.research.get_summary()
        csv_top = pd.read_csv(self.settings.results_dir / "benchmark_v2" / "model_comparison.csv").iloc[0]
        self.assertEqual(summary["top_internal_models"][0]["model"], csv_top["model"])
        self.assertAlmostEqual(summary["top_internal_models"][0]["roc_auc_mean"], float(csv_top["roc_auc_mean"]), places=10)

        self.assertGreaterEqual(len(self.research.get_metrics()["benchmark_v2_summary"]), 9)
        self.assertEqual(len(self.research.get_external_validation()["external_validation"]), 54)
        self.assertEqual(len(self.research.get_ablation()["feature_ablation"]), 60)
        self.assertEqual(len(self.research.get_calibration()["calibration_metrics"]), 105)
        figs = self.research.list_figures()
        self.assertEqual(figs["count"], 32)  # (5 + 6 + 5) * 2 formats (PNG + SVG)
        with self.assertRaises(KeyError):
            self.research.resolve_figure_path("benchmark_v2", "../../etc/passwd")

        demos = self.research.get_demo_cases()
        self.assertTrue(demos["is_synthetic_demo_collection"])
        self.assertTrue(all(c["is_synthetic_demo"] for c in demos["cases"]))


if __name__ == "__main__":
    unittest.main()

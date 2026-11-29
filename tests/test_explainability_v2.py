"""Automated tests for Phase 5 modular explainability engine and outputs."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.explainability_v2 import (
    ModelExplainabilityEngine,
    SHAP_SUPPORTED_SLUGS,
    aggregate_shap_to_clinical,
    map_transformed_column_to_clinical,
)
from src.models.benchmark_registry import ALL_CLINICAL_FEATURES

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "explainability_v2"
FIG_DIR = OUT_DIR / "figures"


class TestExplainabilityEngine(unittest.TestCase):
    def test_one_hot_mapping_and_aggregation_preserves_sum(self) -> None:
        t_names = [
            "num__age", "num__trestbps", "num__chol", "num__thalach", "num__oldpeak", "num__ca",
            "bin__sex", "bin__fbs", "bin__exang",
            "nom__cp_1.0", "nom__cp_4.0", "nom__restecg_0.0", "nom__restecg_2.0",
            "nom__slope_1.0", "nom__slope_2.0", "nom__thal_3.0", "nom__thal_7.0",
        ]
        self.assertEqual(map_transformed_column_to_clinical("nom__cp_4.0"), "cp")
        self.assertEqual(map_transformed_column_to_clinical("num__ca"), "ca")
        self.assertEqual(map_transformed_column_to_clinical("bin__exang"), "exang")

        rng = np.random.default_rng(7)
        mat = rng.normal(size=(4, len(t_names)))
        agg = aggregate_shap_to_clinical(mat, t_names, ALL_CLINICAL_FEATURES)
        self.assertEqual(agg.shape, (4, 13))
        np.testing.assert_allclose(agg.sum(axis=1), mat.sum(axis=1), atol=1e-12)

    def test_supported_and_unavailable_models_and_additivity(self) -> None:
        engine = ModelExplainabilityEngine()
        patient = {
            "age": 60, "sex": 1, "cp": 4, "trestbps": 145, "chol": 250,
            "fbs": 0, "restecg": 2, "thalach": 132, "exang": 1, "oldpeak": 2.2,
            "slope": 2, "ca": 2, "thal": 7,
        }
        for slug in SHAP_SUPPORTED_SLUGS:
            res = engine.explain_patient(slug, patient)
            self.assertEqual(res["status"], "available")
            self.assertEqual(len(res["contributions"]), 13)
            self.assertLess(res["additivity_check_abs_diff"], 1e-4)
            total_contrib = sum(c["contribution"] for c in res["contributions"])
            self.assertAlmostEqual(res["base_value"] + total_contrib, res["raw_model_output"], places=4)
            self.assertIn("do not prove causation", res["caveat"].lower())

        for unsupported in ("soft_voting_calibrated", "mlp_classifier", "support_vector_machine", "k_nearest_neighbors", "dummy_classifier"):
            res = engine.explain_patient(unsupported, patient)
            self.assertEqual(res["status"], "unavailable")
            self.assertEqual(res["contributions"], [])
            self.assertGreaterEqual(res["predicted_probability"], 0.0)
            self.assertLessEqual(res["predicted_probability"], 1.0)

    def test_missing_clinical_features_supported_in_local_explanation(self) -> None:
        engine = ModelExplainabilityEngine()
        patient_missing = {
            "age": 57, "sex": 1, "cp": 4, "trestbps": 140, "chol": np.nan,
            "fbs": np.nan, "restecg": 0, "thalach": 142, "exang": 1, "oldpeak": 1.5,
            "slope": np.nan, "ca": np.nan, "thal": np.nan,
        }
        res = engine.explain_patient("logistic_regression", patient_missing)
        self.assertEqual(res["status"], "available")
        self.assertLess(res["additivity_check_abs_diff"], 1e-6)
        missing_flags = {c["feature"]: c["is_missing"] for c in res["contributions"]}
        self.assertTrue(missing_flags["ca"])
        self.assertTrue(missing_flags["thal"])
        self.assertFalse(missing_flags["age"])


class TestPhase5Outputs(unittest.TestCase):
    def test_outputs_and_figures_exist(self) -> None:
        expected_files = (
            "permutation_importance_folds.csv",
            "permutation_importance_summary.csv",
            "shap_folds.csv",
            "global_shap_importance.csv",
            "explanation_stability.csv",
            "cohort_shap_comparison.csv",
            "cohort_rank_correlations.csv",
            "logistic_regression_coefficients.csv",
            "local_examples.json",
            "explainability_summary.json",
        )
        for fn in expected_files:
            self.assertTrue((OUT_DIR / fn).is_file(), f"Missing {fn}")

        g = pd.read_csv(OUT_DIR / "global_shap_importance.csv")
        self.assertEqual(len(g), 4 * 13)
        self.assertTrue((g["max_fold_additivity_error"] < 1e-4).all())

        summary_json = json.loads((OUT_DIR / "explainability_summary.json").read_text(encoding="utf-8"))
        self.assertIn("do not prove causation", summary_json["caveat"].lower())

        for stem in (
            "global_shap_and_permutation",
            "shap_stability_folds",
            "cohort_explanation_shift",
            "local_waterfall_cases",
            "lr_log_odds_coefficients",
        ):
            self.assertTrue((FIG_DIR / f"{stem}.png").is_file())
            self.assertTrue((FIG_DIR / f"{stem}.svg").is_file())


if __name__ == "__main__":
    unittest.main()

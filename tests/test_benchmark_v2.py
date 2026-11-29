"""Automated tests for Phase 3 reproducible multi-model benchmarking & artifacts."""
from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.data_loader import load_raw_dataframe
from src.models.benchmark_registry import (
    ALL_CLINICAL_FEATURES,
    CONTINUOUS_FEATURES,
    build_benchmark_preprocessor,
    build_model_pipeline,
    get_benchmark_registry,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results" / "benchmark_v2"
FIGURES_DIR = RESULTS_DIR / "figures"
ARTIFACTS_DIR = ROOT / "artifacts" / "benchmark_v2"


class TestBenchmarkRegistryAndPreprocessing(unittest.TestCase):
    def test_registry_contains_all_required_models_and_scaling_flags(self) -> None:
        specs = get_benchmark_registry(seed=42)
        names = [s.name for s in specs]
        expected = [
            "Dummy Classifier",
            "Logistic Regression",
            "Random Forest",
            "Support Vector Machine",
            "K-Nearest Neighbors",
            "Gradient Boosting",
            "XGBoost",
            "MLP Classifier",
        ]
        self.assertEqual(names, expected)
        scaling_map = {s.name: s.needs_scaling for s in specs}
        self.assertFalse(scaling_map["Dummy Classifier"])
        self.assertTrue(scaling_map["Logistic Regression"])
        self.assertFalse(scaling_map["Random Forest"])
        self.assertTrue(scaling_map["Support Vector Machine"])
        self.assertTrue(scaling_map["K-Nearest Neighbors"])
        self.assertFalse(scaling_map["Gradient Boosting"])
        self.assertFalse(scaling_map["XGBoost"])
        self.assertTrue(scaling_map["MLP Classifier"])

    def test_model_appropriate_preprocessing_and_zero_leakage(self) -> None:
        df = load_raw_dataframe()
        train = df.iloc[:200][ALL_CLINICAL_FEATURES].copy()
        extreme_test = df.iloc[200:240][ALL_CLINICAL_FEATURES].copy()
        extreme_test["chol"] = 9999.0
        extreme_test["age"] = 120.0

        scaled_prep = build_benchmark_preprocessor(needs_scaling=True)
        scaled_prep.fit(train)
        unscaled_prep = build_benchmark_preprocessor(needs_scaling=False)
        unscaled_prep.fit(train)

        # Scaled continuous features must have ~0 mean / ~1 std on train, ignoring extreme_test
        train_scaled = scaled_prep.transform(train)
        self.assertAlmostEqual(float(train_scaled[:, 0].mean()), 0.0, places=6)
        self.assertAlmostEqual(float(train_scaled[:, 0].std()), 1.0, places=6)

        # Unscaled continuous features retain raw scale
        train_unscaled = unscaled_prep.transform(train)
        self.assertAlmostEqual(float(train_unscaled[:, 0].mean()), float(train["age"].mean()), places=6)

        # Transforming extreme_test must not mutate fitted scaler statistics
        _ = scaled_prep.transform(extreme_test)
        scaler = scaled_prep.named_transformers_["num"].named_steps["scale"]
        self.assertAlmostEqual(float(scaler.mean_[0]), float(train["age"].mean()), places=6)
        self.assertAlmostEqual(float(scaler.mean_[2]), float(train["chol"].median() if train["chol"].isna().any() else train["chol"].mean()), places=6)

    def test_external_data_not_referenced_in_benchmark_v2(self) -> None:
        src_text = (ROOT / "src" / "benchmark_v2.py").read_text(encoding="utf-8")
        self.assertNotIn("data/external", src_text)
        self.assertNotIn("processed.hungarian", src_text)
        self.assertNotIn("processed.switzerland", src_text)
        self.assertNotIn("processed.va", src_text)


class TestBenchmarkV2OutputsAndArtifacts(unittest.TestCase):
    def test_results_files_and_schemas(self) -> None:
        self.assertTrue((RESULTS_DIR / "fold_metrics.csv").is_file())
        self.assertTrue((RESULTS_DIR / "out_of_fold_predictions.csv").is_file())
        self.assertTrue((RESULTS_DIR / "model_comparison.csv").is_file())
        self.assertTrue((RESULTS_DIR / "best_hyperparameters.json").is_file())
        self.assertTrue((RESULTS_DIR / "experiment_info.json").is_file())

        folds = pd.read_csv(RESULTS_DIR / "fold_metrics.csv")
        self.assertEqual(len(folds), 45)  # 8 registry models + 1 calibrated soft-voting x 5 folds
        self.assertTrue(folds["roc_auc"].between(0.0, 1.0).all())
        self.assertTrue(folds["pr_auc"].between(0.0, 1.0).all())
        self.assertTrue(folds["brier"].between(0.0, 1.0).all())
        self.assertTrue(folds["mcc"].between(-1.0, 1.0).all())
        self.assertTrue((folds["fit_time_sec"] > 0).all())
        self.assertTrue((folds["predict_time_sec"] >= 0).all())

        oof = pd.read_csv(RESULTS_DIR / "out_of_fold_predictions.csv")
        self.assertEqual(len(oof), 9 * 303)
        self.assertFalse(oof.duplicated(["model", "original_row"]).any())
        self.assertTrue(oof["probability"].between(0.0, 1.0).all())

        summary = pd.read_csv(RESULTS_DIR / "model_comparison.csv")
        self.assertEqual(len(summary), 9)
        # Verify Nadeau-Bengio CI half-width is strictly wider than naive i.i.d. 5-fold SE for non-zero SD
        lr = summary[summary["model"] == "Logistic Regression"].iloc[0]
        nb_half = (lr["roc_auc_ci95_nb_upper"] - lr["roc_auc_ci95_nb_lower"]) / 2.0
        naive_half = 1.96 * lr["roc_auc_std"] / np.sqrt(5.0)
        self.assertGreater(nb_half, naive_half)
        self.assertLessEqual(lr["roc_auc_oof_ci95_boot_lower"], lr["roc_auc_oof"])
        self.assertGreaterEqual(lr["roc_auc_oof_ci95_boot_upper"], lr["roc_auc_oof"])

        info = json.loads((RESULTS_DIR / "experiment_info.json").read_text(encoding="utf-8"))
        self.assertFalse(info["external_data_used_for_selection"])
        self.assertEqual(info["primary_selection_metric"], "roc_auc")

    def test_figures_saved_as_png_and_svg(self) -> None:
        for stem in ("roc_curves", "pr_curves", "confusion_matrices", "metric_comparison", "fold_distributions"):
            png = FIGURES_DIR / f"{stem}.png"
            svg = FIGURES_DIR / f"{stem}.svg"
            self.assertTrue(png.is_file(), f"Missing {png}")
            self.assertTrue(svg.is_file(), f"Missing {svg}")
            self.assertGreater(png.stat().st_size, 1000)
            self.assertGreater(svg.stat().st_size, 1000)

    def test_serialized_artifacts_checksum_and_missing_value_inference(self) -> None:
        manifest_path = ARTIFACTS_DIR / "manifest.json"
        self.assertTrue(manifest_path.is_file())
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["training_samples"], 303)
        self.assertEqual(len(manifest["models"]), 9)
        self.assertIn("not external clinical validation", manifest["disclaimer"].lower())

        sample_with_missing = pd.DataFrame([{
            "age": 58, "sex": 1, "cp": 4, "trestbps": 140, "chol": 240,
            "fbs": 0, "restecg": 2, "thalach": 135, "exang": 1, "oldpeak": 1.8,
            "slope": np.nan, "ca": np.nan, "thal": np.nan,
        }])[ALL_CLINICAL_FEATURES]

        for entry in manifest["models"]:
            art_file = ROOT / entry["artifact_path"]
            self.assertTrue(art_file.is_file(), f"Missing {art_file}")
            digest = hashlib.sha256(art_file.read_bytes()).hexdigest()
            self.assertEqual(digest, entry["sha256"])

            pipe = joblib.load(art_file)
            p1 = float(pipe.predict_proba(sample_with_missing)[0, 1])
            p2 = float(pipe.predict_proba(sample_with_missing)[0, 1])
            self.assertGreaterEqual(p1, 0.0)
            self.assertLessEqual(p1, 1.0)
            self.assertAlmostEqual(p1, p2, places=12)


if __name__ == "__main__":
    unittest.main()

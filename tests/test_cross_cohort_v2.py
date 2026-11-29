"""Automated tests for Phase 4 cross-cohort generalization, calibration & robustness."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.cross_cohort_metrics import (
    _fast_ap,
    _fast_roc_auc,
    build_subset_preprocessor,
    calibration_intercept_slope,
    expected_calibration_error,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "cross_cohort_v2"
FIG_DIR = OUT_DIR / "figures"


class TestPhase4MetricsHelpers(unittest.TestCase):
    def test_subset_preprocessor_handles_shared9_missing_inputs(self) -> None:
        shared9 = ["age", "sex", "cp", "trestbps", "chol", "restecg", "thalach", "exang", "oldpeak"]
        df = pd.DataFrame([
            {"age": 55, "sex": 1, "cp": 4, "trestbps": 140, "chol": 250, "restecg": 0, "thalach": 140, "exang": 1, "oldpeak": 1.5},
            {"age": 62, "sex": 0, "cp": 2, "trestbps": 125, "chol": 210, "restecg": 2, "thalach": 162, "exang": 0, "oldpeak": 0.0},
        ])
        prep = build_subset_preprocessor(shared9, needs_scaling=True)
        prep.fit(df)
        test_missing = pd.DataFrame([
            {"age": 59, "sex": np.nan, "cp": np.nan, "trestbps": np.nan, "chol": np.nan, "restecg": 1, "thalach": 150, "exang": 0, "oldpeak": 0.4}
        ])
        out = prep.transform(test_missing)
        self.assertFalse(np.isnan(out).any())

    def test_calibration_intercept_slope_small_class_guard(self) -> None:
        y = np.array([1, 1, 1, 1, 1, 0, 0])  # only 2 negatives -> non-estimable
        p = np.linspace(0.2, 0.9, len(y))
        inter, slope, note = calibration_intercept_slope(y, p, min_per_class=5)
        self.assertTrue(np.isnan(inter))
        self.assertTrue(np.isnan(slope))
        self.assertIn("non_estimable", note)

    def test_ece_bounds(self) -> None:
        y = np.array([0, 0, 1, 1])
        p = np.array([0.1, 0.2, 0.8, 0.9])
        ece = expected_calibration_error(y, p, n_bins=5)
        self.assertGreaterEqual(ece, 0.0)
        self.assertLessEqual(ece, 1.0)

    def test_fast_auc_and_ap_match_sklearn_with_ties(self) -> None:
        from sklearn.metrics import average_precision_score, roc_auc_score

        rng = np.random.default_rng(123)
        y = rng.integers(0, 2, size=80)
        p = np.round(rng.uniform(0, 1, size=80), 1)  # force ties
        self.assertAlmostEqual(_fast_roc_auc(y, p), float(roc_auc_score(y, p)), places=12)
        self.assertAlmostEqual(_fast_ap(y, p), float(average_precision_score(y, p)), places=12)


class TestPhase4CrossCohortOutputs(unittest.TestCase):
    def test_all_csv_and_json_outputs_exist_and_are_valid(self) -> None:
        required = (
            "external_validation.csv",
            "external_predictions.csv",
            "feature_ablation.csv",
            "paired_ablation_vs_all13.csv",
            "simulated_missingness_cv.csv",
            "simulated_missingness_raw.csv",
            "calibration_metrics.csv",
            "calibration_reliability_bins.csv",
            "paired_ensemble_vs_baselines.csv",
            "subgroup_audit.csv",
            "experiment_info.json",
        )
        for name in required:
            p = OUT_DIR / name
            self.assertTrue(p.is_file(), f"Missing {p}")

        ext = pd.read_csv(OUT_DIR / "external_validation.csv")
        # 9 models x 3 hospitals x 2 data modes = 54 rows
        self.assertEqual(len(ext), 54)
        self.assertEqual(set(ext["data_mode"].unique()), {"raw_external", "zero_corrected_external"})

        abl = pd.read_csv(OUT_DIR / "feature_ablation.csv")
        # 5 feature configs x 4 models x 3 hospitals = 60 rows
        self.assertEqual(len(abl), 60)

        sim = pd.read_csv(OUT_DIR / "simulated_missingness_cv.csv")
        # 2 scenarios x 6 missing rates x 3 models x 3 strategies = 108 rows
        self.assertEqual(len(sim), 108)

        cal = pd.read_csv(OUT_DIR / "calibration_metrics.csv")
        # Cleveland OOF (5 models x 3 methods = 15) + External (5 models x 3 methods x 3 sites x 2 modes = 90) = 105 rows
        self.assertEqual(len(cal), 105)

        paired = pd.read_csv(OUT_DIR / "paired_ensemble_vs_baselines.csv")
        # 4 cohorts x 4 baselines = 16 rows
        self.assertEqual(len(paired), 16)
        self.assertTrue(paired["mcnemar_p_value"].between(0.0, 1.0).all())

        sub = pd.read_csv(OUT_DIR / "subgroup_audit.csv")
        # 4 cohorts x 4 models x 5 subgroups = 80 rows
        self.assertEqual(len(sub), 80)
        switz_fem = sub[(sub["cohort"] == "Switzerland") & (sub["subgroup"] == "Female")]
        self.assertTrue(switz_fem["small_sample_flag"].all())
        self.assertTrue(switz_fem["roc_auc"].isna().all())

        info = json.loads((OUT_DIR / "experiment_info.json").read_text(encoding="utf-8"))
        self.assertIn("exploratory", info["exploratory_disclosure"].lower())

    def test_all_six_phase4_figures_saved_png_and_svg(self) -> None:
        stems = (
            "hospital_metric_heatmaps",
            "generalization_performance",
            "feature_ablation_curves",
            "missingness_robustness_curves",
            "calibration_reliability_diagrams",
            "false_negative_analysis",
        )
        for stem in stems:
            png = FIG_DIR / f"{stem}.png"
            svg = FIG_DIR / f"{stem}.svg"
            self.assertTrue(png.is_file(), f"Missing {png}")
            self.assertTrue(svg.is_file(), f"Missing {svg}")
            self.assertGreater(png.stat().st_size, 1000)
            self.assertGreater(svg.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()

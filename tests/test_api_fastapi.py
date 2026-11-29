"""FastAPI HTTP integration tests (requires fastapi, pydantic, httpx installed)."""
from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path

import joblib
import pandas as pd

HAS_FASTAPI = importlib.util.find_spec("fastapi") is not None and importlib.util.find_spec("httpx") is not None
ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(HAS_FASTAPI, "fastapi and httpx must be installed in .venv to run HTTP TestClient tests")
class TestFastAPIEndpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from fastapi.testclient import TestClient
        from backend.app.main import create_app

        cls.app = create_app()
        cls.client_ctx = TestClient(cls.app)
        cls.client = cls.client_ctx.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.client_ctx.__exit__(None, None, None)

    def test_health_models_schema_and_demo_cases(self) -> None:
        r = self.client.get("/api/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["loaded_models_count"], 16)
        self.assertFalse(r.json()["runtime_training_enabled"])

        models_resp = self.client.get("/api/models")
        self.assertEqual(models_resp.status_code, 200)
        self.assertEqual(models_resp.json()["count"], 16)

        self.assertEqual(self.client.get("/api/models/soft_voting_calibrated").status_code, 200)
        self.assertEqual(self.client.get("/api/models/does_not_exist").status_code, 404)
        self.assertEqual(self.client.get("/api/schema").status_code, 200)

        demo = self.client.get("/api/demo-cases")
        self.assertEqual(demo.status_code, 200)
        self.assertTrue(demo.json()["is_synthetic_demo_collection"])

    def test_predict_compare_explain_and_validation_errors(self) -> None:
        payload = {
            "model_id": "logistic_regression",
            "features": {
                "age": 61, "sex": 1, "cp": 4, "trestbps": 146, "chol": 268,
                "fbs": 0, "restecg": 2, "thalach": 124, "exang": 1, "oldpeak": 2.4,
                "slope": 2, "ca": 2, "thal": 7,
            },
        }
        r = self.client.post("/api/predict", json=payload)
        self.assertEqual(r.status_code, 200)
        body = r.json()
        pipe = joblib.load(ROOT / "artifacts" / "api_v1" / "logistic_regression" / "pipeline.joblib")
        expected = float(pipe.predict_proba(pd.DataFrame([payload["features"]]))[0, 1])
        self.assertAlmostEqual(body["estimated_probability"], expected, places=12)

        exp = self.client.post("/api/explain", json=payload)
        self.assertEqual(exp.status_code, 200)
        self.assertTrue(exp.json()["explanation"]["available"])

        unavail = self.client.post("/api/explain", json={**payload, "model_id": "soft_voting_calibrated"})
        self.assertEqual(unavail.status_code, 200)
        self.assertEqual(unavail.json()["explanation"]["status"], "unavailable")

        cmp = self.client.post("/api/predict/compare", json={"features": payload["features"]})
        self.assertEqual(cmp.status_code, 200)
        self.assertEqual(cmp.json()["summary"]["n_models"], 5)

        # Missing features & invalid category checks
        missing_payload = {
            "model_id": "random_forest_shared9",
            "features": {"age": 56, "sex": 1, "cp": 4, "trestbps": 142, "chol": 0, "restecg": 1, "thalach": 134, "exang": 1, "oldpeak": 1.6},
        }
        mr = self.client.post("/api/predict", json=missing_payload)
        self.assertEqual(mr.status_code, 200)
        self.assertEqual(mr.json()["feature_configuration"], "Shared9")

        bad = self.client.post("/api/predict", json={"features": {"cp": 9}})
        self.assertEqual(bad.status_code, 422)

    def test_research_endpoints(self) -> None:
        for ep in (
            "/api/research/summary",
            "/api/research/metrics",
            "/api/research/external-validation",
            "/api/research/ablation",
            "/api/research/calibration",
            "/api/research/figures",
            "/api/research/manifest",
            "/api/research/manuscript",
        ):
            resp = self.client.get(ep)
            self.assertEqual(resp.status_code, 200, f"Failed {ep}")

        dl_ok = self.client.get("/api/research/download/benchmark_v2__model_comparison_csv")
        self.assertEqual(dl_ok.status_code, 200)
        self.assertIn("text/csv", dl_ok.headers.get("content-type", ""))

        dl_blocked = self.client.get("/api/research/download/external_predictions")
        self.assertEqual(dl_blocked.status_code, 403)


if __name__ == "__main__":
    unittest.main()

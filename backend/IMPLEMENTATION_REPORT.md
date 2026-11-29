# CardioLens AI — Phase 6 Backend Implementation Report

**Date:** 2026-11-30  
**Scope:** Modular FastAPI backend (`backend/app/`), trusted artifact packaging (`artifacts/api_v1/`), strict Pydantic v2 validation, and automated verification.

---

## 1. Architecture & Implemented Components

1. **Serving Artifact Export (`src/export_api_artifacts.py` -> `artifacts/api_v1/`)**:
   - Exported **16 SHA-256 checksummed pipelines** fitted strictly on UCI Cleveland (`n = 303`):
     - 9 `All13` pipelines (`dummy_classifier`, `logistic_regression`, `random_forest`, `support_vector_machine`, `k_nearest_neighbors`, `gradient_boosting`, `xgboost`, `mlp_classifier`, `soft_voting_calibrated`).
     - 4 `Shared9` reduced-feature pipelines (`logistic_regression_shared9`, `random_forest_shared9`, `xgboost_shared9`, `soft_voting_calibrated_shared9`) excluding `ca`, `thal`, `slope`, `fbs`.
     - 3 `All13` inner 3-fold `sigmoid`-calibrated pipelines (`logistic_regression_sigmoid`, `random_forest_sigmoid`, `xgboost_sigmoid`).
   - Packaged `cleveland_linear_reference.joblib` inside `artifacts/api_v1/` so `LinearExplainer` operates without reading raw CSVs at runtime.
2. **Trusted Startup Loading (`backend/app/services/artifact_store.py`)**:
   - Loads artifacts once during FastAPI `lifespan` startup (`runtime_training_enabled: false`).
   - Verifies every path resolves inside `artifacts/api_v1/` and checks SHA-256 digests before `joblib.load`. No upload or user-model deserialization endpoints exist.
3. **Clinical Validation & Missingness Guards (`backend/app/services/clinical_validation.py`, `backend/app/schemas.py`)**:
   - Enforces strict UCI domain codes (`sex`, `cp`, `fbs`, `restecg`, `exang`, `slope`, `ca`, `thal`) and clinical numeric bounds via Pydantic `ConfigDict(extra="forbid")` + domain validators.
   - Missing (`null`) values are preserved as `NaN` (never silently replaced with `0`), imputed by Cleveland-fitted pipeline transformers (`All13`) or ignored (`Shared9`).
   - `chol=0` and `trestbps=0` trigger explicit warnings and optional reclassification to `NaN`.
4. **Inference, Explainability & Research Services (`backend/app/services/`)**:
   - `inference_service.py`: Supports `/api/predict`, `/api/predict/compare`, and `/api/explain`, aggregating one-hot SHAP attributions back to clinical variables and returning explicit `status: "unavailable"` for non-supported architectures.
   - `research_service.py`: Reads live CSV/JSON outputs from `results/` (zero hardcoded metrics) and provides labeled synthetic demo vignettes (`is_synthetic_demo: true`).
5. **Privacy & Logging (`backend/app/main.py`)**:
   - Request middleware logs only HTTP method, URL path, status code, and latency—never patient clinical payloads or inputs.

---

## 2. Verification Results & Environment Blocker

- **Artifact Export (`python -m src.export_api_artifacts`)**: **PASS** (`exit code 0`), exported 16 verified artifacts.
- **Bytecode Compile Check (`python -m compileall -q backend src/export_api_artifacts.py tests`)**: **PASS** (`exit code 0`), verifying syntax across all `backend/app/` modules, schemas, and routers.
- **Offline Service & Parity Tests (`python -m unittest -v tests.test_backend_services`)**: **PASS** (`8/8` tests OK), verifying:
  - Loading all 16 trusted artifacts and rejecting tampered SHA-256 manifests;
  - Clinical validation errors and explicit non-silent missing/zero handling;
  - **Exact `1e-12` prediction parity** between `InferenceService.predict` and direct offline `joblib.load(...).predict_proba(...)` across `All13`, `Shared9`, and `sigmoid`-calibrated models;
  - SHAP additivity (`< 1e-4`) on `All13` and `Shared9` compatible models and explicit `status: "unavailable"` on `soft_voting_calibrated`, `mlp_classifier`, and `logistic_regression_sigmoid`;
  - Exact numeric parity between `ResearchDataService` and `results/` CSVs, plus path-traversal rejection and synthetic demo labeling.
- **FastAPI HTTP `TestClient` Integration & Live Uvicorn Startup (`tests/test_api_fastapi.py`)**: **SKIPPED / BLOCKED IN SANDBOX** (`3` HTTP tests skipped) because `fastapi`, `uvicorn`, `pydantic`, and `httpx` are not installed in `.venv` and PyPI access is unavailable inside the offline sandbox (while `BypassSandbox: true` is restricted by policy).

### Next Action Required for Live Server Execution
From an online local shell in the repository root, install `backend/requirements-api.txt` into `.venv` and run:

```powershell
.venv\Scripts\python.exe -m pip install -r backend\requirements-api.txt
.venv\Scripts\python.exe -m unittest -v tests.test_api_fastapi
.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

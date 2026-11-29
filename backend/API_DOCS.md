# CardioLens AI — Backend API Documentation

> **Disclaimer:** CardioLens AI is an educational research prototype trained on historical 1988 UCI Cleveland data (`n = 303`). It is **not** clinically validated and must never be used for medical diagnosis or patient care.

---

## 1. Running the API Locally

Install the FastAPI dependencies into `.venv` and launch Uvicorn from the repository root:

```powershell
.venv\Scripts\python.exe -m pip install -r backend\requirements-api.txt
.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Interactive OpenAPI documentation is automatically served at:
- Swagger UI: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`
- OpenAPI JSON: `http://127.0.0.1:8000/openapi.json`

### Environment Configuration

| Variable | Default | Description |
|---|---|---|
| `CARDIOLENS_ARTIFACTS_DIR` | `artifacts/api_v1` | Path to SHA-256 verified model manifest & pipelines |
| `CARDIOLENS_RESULTS_DIR` | `results` | Path to serialized research CSV/JSON outputs |
| `CARDIOLENS_CORS_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` | Comma-separated allowed CORS origins |
| `CARDIOLENS_DEFAULT_THRESHOLD` | `0.5` | Prespecified reference decision cutoff |
| `CARDIOLENS_DEFAULT_MODEL_ID` | `soft_voting_calibrated` | Default model when `model_id` is omitted |
| `CARDIOLENS_LOG_LEVEL` | `INFO` | Application logging level (non-PII metadata only) |

---

## 2. Endpoint Reference

### System & Metadata

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/health` | Service status, loaded artifact count (`16`), `runtime_training_enabled: false`, disclaimer |
| `GET` | `/api/models` | List all 16 serving artifacts (`All13`, `Shared9`, and `sigmoid`-calibrated variants) |
| `GET` | `/api/models/{model_id}` | Metadata, calibration status, feature set, and SHA-256 checksum for a specific model (`404` if missing) |
| `GET` | `/api/schema` | Clinical feature bounds, categorical codes, `All13` vs. `Shared9` sets, `silent_zero_replacement: false` |
| `GET` | `/api/demo-cases` | Four clearly labeled synthetic educational vignettes (`is_synthetic_demo: true`) |

### Inference & Explainability

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/predict` | Single-model risk prediction with validation warnings, missing-feature handling, and explanation availability |
| `POST` | `/api/predict/compare` | Side-by-side predictions across multiple models (`All13` & `Shared9`) plus probability spread summary |
| `POST` | `/api/explain` | Prediction + exact local SHAP contributions mapped to original clinical variables (or explicit `status: "unavailable"`) |

#### Request Schema (`POST /api/predict`, `POST /api/explain`)

```json
{
  "model_id": "logistic_regression",
  "classification_threshold": 0.5,
  "treat_implausible_zeros_as_missing": true,
  "features": {
    "age": 61,
    "sex": 1,
    "cp": 4,
    "trestbps": 146,
    "chol": 268,
    "fbs": 0,
    "restecg": 2,
    "thalach": 124,
    "exang": 1,
    "oldpeak": 2.4,
    "slope": 2,
    "ca": 2,
    "thal": 7
  }
}
```

- **Missing Clinical Measurements**: Any optional/unavailable feature should be passed as `null` or omitted. Values are **never** silently replaced with zero; `All13` pipelines impute via Cleveland-fitted `SimpleImputer`, while `Shared9` models ignore `ca`, `thal`, `slope`, `fbs`.
- **Implausible Zeros**: `chol=0` or `trestbps=0` triggers an explicit validation warning and, when `treat_implausible_zeros_as_missing=true` (default), is reclassified as `NaN` prior to pipeline imputation.
- **Validation Errors (`422`)**: Extra unknown fields, invalid categorical codes (e.g., `cp=9`, `thal=4`), or out-of-range measurements return structured JSON error responses.

### Research Evidence (Read-Only from `results/`)

| Method | Path | Source Files |
|---|---|---|
| `GET` | `/api/research/summary` | `benchmark_v2`, `cross_cohort_v2`, `explainability_v2`, missingness & zero-value audits |
| `GET` | `/api/research/metrics` | `benchmark_v2/model_comparison.csv`, `fold_metrics.csv`, plus legacy `research_benchmark` & `ensemble_experiment` |
| `GET` | `/api/research/external-validation` | `cross_cohort_v2/external_validation.csv`, `paired_ensemble_vs_baselines.csv`, `subgroup_audit.csv`, legacy external tables |
| `GET` | `/api/research/ablation` | `cross_cohort_v2/feature_ablation.csv`, `paired_ablation_vs_all13.csv`, `simulated_missingness_cv.csv` |
| `GET` | `/api/research/calibration` | `cross_cohort_v2/calibration_metrics.csv`, `calibration_reliability_bins.csv` |
| `GET` | `/api/research/figures` | Lists all 32 PNG/SVG figures across `benchmark_v2`, `cross_cohort_v2`, and `explainability_v2` |
| `GET` | `/api/research/figures/{group}/{filename}` | Serves verified PNG/SVG figure files with path-traversal protection |

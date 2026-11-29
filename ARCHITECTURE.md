# ARCHITECTURE.md — CardioLens AI System Architecture

## 1. High-Level Architecture

CardioLens AI enforces a strict **offline-training / online-artifact-serving** boundary so that web inference never fits models or preprocessors at request or startup time, and all reported metrics on the website and manuscript trace directly to serialized research outputs.

```text
+-------------------------------------------------------------------+
| 1. OFFLINE ML RESEARCH & ARTIFACT PIPELINE (Python / src/)        |
|  - Preserved research scripts: research_benchmark,                |
|    ensemble_experiment, external_validation, feature_ablation,    |
|    missingness_robustness, zero_correction, external_statistics,  |
|    permutation_explainability, calibration_diagnostics            |
|  - Modular inference & calibration extensions (src/inference/):   |
|    leakage-free post-hoc calibration, multi-model SHAP analysis,  |
|    offline trainer exporting versioned artifacts + manifest.json  |
+---------------------------------+---------------------------------+
                                  |
         Reads results/ & artifacts/ (read-only at runtime)
                                  v
+-------------------------------------------------------------------+
| 2. INFERENCE & RESEARCH API (FastAPI + Pydantic v2 / backend/)    |
|  - Loads pre-trained pipelines, calibrators, and SHAP explainers  |
|    once at startup via lifespan context (no runtime training).    |
|  - Validates clinical inputs, handles missing optional fields,    |
|    flags/handles implausible zeros (chol=0, trestbps=0), computes |
|    local SHAP attributions (with deterministic linear/fallback).  |
|  - Serves verified CSV/JSON results from results/ to frontend.    |
+---------------------------------+---------------------------------+
                                  |
                         HTTP JSON (/api/v1/*)
                                  v
+-------------------------------------------------------------------+
| 3. INTERACTIVE RESEARCH WEB APP (Next.js + TS / frontend/)        |
|  - Tailwind CSS + shadcn/ui component system                      |
|  - GSAP ScrollTrigger + Motion (with prefers-reduced-motion)      |
|  - Plotly / Recharts interactive clinical & calibration charts    |
|  - Risk & SHAP Workbench + Cross-Hospital Robustness Explorer     |
+-------------------------------------------------------------------+

+-------------------------------------------------------------------+
| 4. REPRODUCIBLE MANUSCRIPT PIPELINE (LaTeX + BibTeX / paper/)     |
|  - paper/main.tex + paper/references.bib                          |
|  - paper/build_tables.py syncing CSVs -> LaTeX booktabs tables    |
|  - Preserves paper/manuscript.md, paper/figures/, paper/tables/   |
+-------------------------------------------------------------------+
```

---

## 2. Modular Directory Layout & Responsibilities

| Domain | Directory / Files | Responsibility | Preservation Rule |
|---|---|---|---|
| **Raw Data** | `data/heart_cleveland.csv`, `data/external/*` | Source UCI Cleveland (303) & external cohorts (294, 123, 200) | Immutable |
| **Data Processing** | `src/data_loader.py`, `src/preprocessing.py`, `src/split.py` | Raw loading, target binarization, stratified CV splits, `ColumnTransformer` specs | Reused without breaking existing callers |
| **Research & Experimentation** | `src/models/research/`, `src/*_experiment.py`, `src/external_*.py`, `src/feature_ablation.py`, `src/missingness_robustness.py`, `src/zero_correction.py`, `src/calibration_diagnostics.py`, `src/permutation_explainability.py`, `results/` | Nested CV benchmark, ensembles, cross-hospital robustness, feature ablation, zero correction, bootstrap CIs, calibration & permutation studies | Existing `results/` never overwritten; new studies write to new subdirs (`results/calibration_study/`, `results/shap_analysis/`) |
| **Model Training & Inference** | `src/inference/` (new) + `artifacts/` (new) | Offline training on Cleveland only, leakage-free CV calibration, SHAP explainer packaging, `manifest.json` with SHA-256 checksums & schema | Never fits on external data; never trains during web requests |
| **Backend API** | `backend/app/` (`main.py`, `config.py`, `schemas.py`, `routers/`, `services/`) | FastAPI + Pydantic v2 inference, real-time local SHAP, read-only research data endpoints | Local-only; zero patient PII persistence or outbound telemetry |
| **Frontend** | `frontend/src/` (`app/`, `components/`, `lib/`, `types/`) | Next.js App Router, TypeScript, Tailwind CSS, shadcn/ui, Motion, GSAP ScrollTrigger, Plotly/Recharts | Fetches all metrics from API; prominent research-only disclaimer; `prefers-reduced-motion` compliant |
| **Manuscript** | `paper/` (`main.tex`, `references.bib`, `build_tables.py`, `figures/`, `tables/`, `manuscript.md`) | Reproducible LaTeX paper synced with `results/` CSVs & figures | No fabricated citations or metrics |
| **Tests** | `tests/` + `frontend/e2e/` | `pytest` (leakage, calibration, SHAP additivity, artifact parity, API contracts, paper sync) + Playwright E2E | Automated gate after every phase |
| **Legacy (Deprecated)** | `app.py`, `src/evaluation.py`, `src/explainability.py`, `figures/`, `research_submission_audit.zip` | Prior INT4203 coursework files (broken imports after commit `12fb2f1`) | Retained for provenance; not imported by CardioLens runtime |

---

## 3. Data Flow, Preprocessing Contract & Explainability Fallback

### 3.1 Dual Preprocessing Specification Awareness
Audit confirmed two preprocessing specs in existing scripts:
- **Benchmark spec** (`research_benchmark.py`, `ensemble_experiment.py`): `slope`, `sex`, `fbs`, `exang` one-hot encoded alongside `cp`, `restecg`, `thal`.
- **External-validation spec** (`external_validation.py`, `feature_ablation.py`, `missingness_robustness.py`, `zero_correction.py`, `preprocessing.py`): `cp`, `restecg`, `thal` one-hot encoded; `sex`, `fbs`, `exang` binary-imputed; `age, trestbps, chol, thalach, oldpeak, slope, ca` continuous-scaled.

New CardioLens inference artifacts (`src/inference/`) will record their exact `preprocessing_spec` and `feature_schema` inside `artifacts/manifest.json` so inference inputs and SHAP mappings are 100% deterministic.

### 3.2 Inference & Zero-Value Guard Flow (`/api/v1/predict`)
1. Client sends 13 clinical fields (with optional `null` for unmeasured `ca`, `thal`, `slope`, `fbs`, etc.), requested `model_id` (`logistic_regression`, `random_forest`, `xgboost`), `feature_strategy` (`All13_standard`, `Shared9_standard`, `All13_mask_augmented`), `calibration_mode` (`uncalibrated`, `sigmoid`, `isotonic`), and `treat_implausible_zeros_as_missing` boolean.
2. Pydantic v2 validates clinical ranges; if `chol == 0` or `trestbps == 0` is supplied, the response attaches an explicit data-quality warning (and converts to `NaN` prior to imputation when zero-correction is enabled).
3. Pre-loaded `Pipeline` predicts probability without refitting; pre-loaded calibrator adjusts probability if selected.
4. **Explainability & Fallback**:
   - Primary path: `shap.TreeExplainer` (Random Forest, XGBoost) or `shap.LinearExplainer` (Logistic Regression), verified functional on Windows `.venv` (`shap==0.51.0`). One-hot column SHAP values are summed back to original clinical predictors for readable waterfall charts.
   - Deterministic fallback path (if a host blocks native SHAP/LLVM extensions via Code Integrity): exact log-odds linear decomposition (`coef * (x_i - E[x_i])`) for Logistic Regression, and `scikit-learn` / `treeinterpreter`-style tree path contribution or permutation perturbation fallback for tree ensembles—labeled explicitly in the API metadata (`explainer_backend`).

### 3.3 Security & Privacy Boundaries
- Strict local execution: no external HTTP calls, telemetry, or third-party inference APIs.
- No patient identifiers in API schemas; no request-body logging of patient clinical inputs.
- CORS restricted to configured local frontend origins (`http://localhost:3000`, `http://127.0.0.1:3000`).

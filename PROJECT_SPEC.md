# PROJECT_SPEC.md — CardioLens AI

## 1. Vision & Scope

**CardioLens AI** is a research-backed, explainable heart disease risk classification platform paired with a scientifically rigorous, reproducible research manuscript. Built as an additive extension of the existing `Xray-Project` UCI Heart Disease codebase, it unifies:

1. **Reproducible ML Research Core**: Classical tabular model benchmarking, cross-hospital external validation, missing clinical feature robustness (ablation & train-time masking), zero-value data-quality auditing, post-hoc probability calibration, and multi-model SHAP/permutation explainability.
2. **Production-Style Inference & Analytics Backend**: A FastAPI + Pydantic v2 service serving pre-trained, versioned, leakage-free model artifacts (`All13` and `Shared9` / missing-feature-capable pipelines), real-time local SHAP explanations, and live read-only access to serialized research benchmark/validation outputs.
3. **Interactive Research Demonstration Website**: A Next.js (App Router, TypeScript, Tailwind CSS, shadcn/ui) web application featuring GSAP ScrollTrigger and Motion storytelling, interactive Plotly/Recharts scientific figures, and a live Patient Risk & Explainability Workbench.
4. **Reproducible LaTeX Research Manuscript**: A publication-grade LaTeX + BibTeX paper (`paper/main.tex`, `paper/references.bib`) synchronized with verified experimental tables and figures.

> **Disclaimer**: CardioLens AI is strictly an **educational research prototype**, not a clinically validated medical device or diagnostic system.

---

## 2. Existing Repository Baseline (Observed at Phase 0)

- **Datasets (`data/`)**:
  - `data/heart_cleveland.csv` — 303 records (13 predictors + binary `target`), 6 missing values (`ca`: 4, `thal`: 2).
  - `data/external/processed.hungarian.data` — 294 records (106 positive), 782 missing values.
  - `data/external/processed.switzerland.data` — 123 records (115 positive, 8 negative), 273 missing values, 123 zero-coded `chol` values.
  - `data/external/processed.va.data` — 200 records (149 positive), 698 missing values, 49 zero-coded `chol` and 1 zero-coded `trestbps`.
- **Validated Research Scripts (`src/` & `results/`)**:
  - `src/research_benchmark.py` + `src/models/research/`: 7 models (Logistic Regression, SVM RBF, Random Forest, Extra Trees, XGBoost, CatBoost, LightGBM) via 5x3 nested stratified CV on Cleveland.
  - `src/calibration_diagnostics.py`: Pooled out-of-fold calibration diagnostics.
  - `src/ensemble_experiment.py`: Soft voting and stacking (4 base models) on identical 5 outer folds.
  - `src/external_validation.py`: Cleveland-trained Logistic Regression and Random Forest evaluated on Hungary, Switzerland, VA Long Beach (`All 13` vs `Shared 9`).
  - `src/feature_ablation.py`: 6 feature subsets (`A0_All13` through `A5_Shared9`) x 2 models x 3 hospitals = 36 evaluations.
  - `src/missingness_robustness.py`: `All13_standard` vs `Shared9_standard` vs `All13_mask_augmented`.
  - `src/zero_correction.py`: 12 paired comparisons correcting implausible zeros in `chol` and `trestbps` to `NaN`.
  - `src/external_statistics.py`: 2,000 stratified patient bootstrap 95% CIs and threshold sweep (`0.10`–`0.90`).
  - `src/permutation_explainability.py`: 30-repeat permutation importance on 80/20 split (LR & RF).
- **Legacy Modules with Broken Imports on HEAD (`12fb2f1`)**:
  - `app.py` (Streamlit), `src/evaluation.py`, and `src/explainability.py` reference `src.models.logistic_regression`, `src/models/random_forest`, and `src/models/xgboost_model` deleted in commit `12fb2f1`. Moreover, `app.py` executes pre-split imputation and runtime model training, which violates CardioLens AI requirements and will be superseded by the FastAPI + Next.js architecture.

---

## 3. Functional Requirements

### FR-1: Offline Training, Calibration & Artifact Registry
- Export reproducible, versioned production-demo artifacts trained **only on Cleveland** (no external hospital data):
  - `All13` (13 clinical features) and `Shared9` (9 consistently available features: `age`, `sex`, `cp`, `trestbps`, `chol`, `restecg`, `thalach`, `exang`, `oldpeak`) pipelines for key benchmark models (Logistic Regression, Random Forest, XGBoost, plus optional CatBoost/SVM if needed).
  - Post-hoc probability calibration evaluation (uncalibrated vs. sigmoid/Platt vs. isotonic) using **out-of-fold / nested inner CV** strictly within Cleveland training data—never fitted on evaluation folds or external hospitals.
  - Unified preprocessing audit comparing `research_benchmark.py` (`slope` categorical) vs. `external_validation.py` (`slope` continuous) cleanly documented without altering prior results.
  - Serialized artifacts in `artifacts/` (`joblib` pipelines + `manifest.json` with schema version, feature metadata, training timestamp, git commit, Python/package versions, seed, and calibration metadata).

### FR-2: Explainability & Fairness Diagnostics
- Compute leakage-free global and local SHAP explanations:
  - `TreeExplainer` for Random Forest / XGBoost / CatBoost / Extra Trees.
  - `LinearExplainer` for Logistic Regression.
  - Preserve `permutation_explainability.py` results and extend with structured JSON summaries for the API/UI.
- Subgroup performance & SHAP reliance breakdown (e.g., sex, age bands `<50`, `50-60`, `>60`) on Cleveland OOF/holdout predictions, explicitly framed as descriptive diagnostics.
- Real-time single-patient SHAP explanation endpoint returning per-feature contributions in log-odds or probability space (clearly labeled with units and baseline expected value).

### FR-3: FastAPI + Pydantic Backend (`backend/`)
- **Endpoints**:
  - `GET /api/v1/health`: Service status, loaded artifact versions, disclaimer.
  - `GET /api/v1/metadata`: Clinical feature schema, valid ranges, encoding descriptions, available models/feature sets, synthetic demo presets (explicitly flagged `is_synthetic_demo: true`).
  - `POST /api/v1/predict`: Accepts validated clinical inputs (supporting nullable/missing optional features such as `ca`, `thal`, `slope`, `fbs`, plus implausible-zero warning flags for `chol=0` / `trestbps=0`), selects requested model + feature configuration (`All13`, `Shared9`, or `All13_mask_augmented`) and optional calibration mode, runs inference on pre-loaded artifacts (zero training), and returns risk probability, threshold classification, calibration metadata, missing-feature handling notice, and per-feature SHAP contributions.
  - `GET /api/v1/research/summary`: Serves real experimental outputs parsed directly from `results/` (`research_benchmark`, `ensemble_experiment`, `external_validation`, `feature_ablation`, `missingness_robustness`, `zero_correction`, `external_statistics`, `calibration`, `explainability`).
  - `GET /api/v1/research/dataset-audit`: Serves per-hospital sample counts, target prevalence, missingness percentages, and zero-value audit counts directly from `results/` and `data/`.
- Enforce strict Pydantic validation, CORS restricted to configured local origins, no external network calls, and zero patient data persistence/logging of PII.

### FR-4: Next.js + TypeScript + Tailwind + shadcn/ui Frontend (`frontend/`)
- **Pages / Sections**:
  1. **Hero & Scientific Thesis**: Editorial clinical-research landing with GSAP ScrollTrigger / Motion narrative (fully respecting `prefers-reduced-motion`), clear "Educational Research Prototype — Not for Clinical Diagnosis" banner.
  2. **Cohort & Data Quality Explorer**: Interactive missingness heatmap and zero-value audit across Cleveland (303), Hungary (294), Switzerland (123), and VA Long Beach (200).
  3. **Internal Benchmark & Calibration Lab**: Interactive Plotly/Recharts comparison of all 7 classical models + ensembles (ROC-AUC, PR-AUC, F1, Sensitivity, Specificity, Brier score) and reliability/calibration curves.
  4. **Cross-Hospital Generalization & Robustness Studio**: Interactive exploration of Cleveland-to-external performance drops, `All13` vs. `Shared9` sensitivity/specificity trade-offs, 6-step feature ablation (`A0`–`A5`), mask-augmented training, invalid-zero correction deltas, and 2,000-resample bootstrap 95% CIs + threshold sweep.
  5. **Interactive Risk & SHAP Workbench**: Clinical input form (supporting missing values for `ca`, `thal`, `slope`, `fbs`, explicit synthetic preset loader with clear label, implausible-zero guardrails), live FastAPI prediction, calibrated probability gauge, and interactive per-patient SHAP waterfall/bar chart.
  6. **Ethics, Limitations & Manuscript Hub**: Subgroup analysis, dataset limitations (1988 single-center development cohort, Switzerland n=8 negative class), and links to reproducible methodology.

### FR-5: Reproducible LaTeX & BibTeX Manuscript (`paper/`)
- Author `paper/main.tex` and `paper/references.bib` expanding `paper/manuscript.md` into a structured, reproducible scientific paper (Abstract, Introduction, Related Work, Materials & Methods, Experimental Results, Calibration & Explainability, Discussion & Limitations, Conclusion, References).
- Automate verified table/figure synchronization from `results/` and new calibration/SHAP experiments so manuscript numbers match serialized CSV/JSON outputs exactly.

### FR-6: Automated Verification (`tests/` & `frontend/e2e/`)
- Python `pytest` suite covering data loading, leakage-prevention invariants, preprocessing & zero-correction logic, calibration fit isolation, artifact loading/inference parity, and FastAPI endpoint contracts.
- Frontend TypeScript typecheck, lint/build, and Playwright E2E tests covering navigation, real API-backed charts, prediction + SHAP workbench flow (including missing-feature & synthetic-preset labels), and reduced-motion/accessibility checks.

# IMPLEMENTATION_PLAN.md — CardioLens AI Phased Roadmap

This plan respects all existing validated experiments in `Xray-Project` (`src/`, `results/`, `data/`, `paper/`) and executes work in gated phases. At the end of every phase, tests are run, results reported, logs/milestones updated, and execution pauses for review.

---

## Phase 0 — Repository Inspection & Governance Setup (CURRENT PHASE)
- **Objective**: Audit existing codebase, data, results, git history, and runtime environment; create governance and planning artifacts without modifying existing code, data, or experiment outputs.
- **Deliverables**:
  - `AGENTS.md`, `PROJECT_SPEC.md`, `RESEARCH_PROTOCOL.md`, `ARCHITECTURE.md`, `IMPLEMENTATION_PLAN.md`, `TASKS.md`, `RESEARCH_LOG.md`.
- **Exit Criteria**:
  - All 7 governance/planning files created.
  - Existing research registry (`src.models.research.registry`) and module compilation verified non-destructively.
  - Known baseline issues (broken imports in `app.py`/`evaluation.py`/`explainability.py`, missing `fastapi`/`pytest`/`playwright`/`pdflatex`, preprocessing taxonomy differences) documented accurately.

---

## Phase 1 — Scientific ML Extensions, Calibration, SHAP & Artifact Export
- **Objective**: Close the scientific gaps (leakage-free post-hoc calibration, multi-model SHAP + subgroup analysis, and offline serialized inference artifacts) while keeping all existing `results/` untouched.
- **Planned Work**:
  1. **Environment Prep (Python)**: Add `pytest`, `fastapi`, `uvicorn`, `pydantic`, `httpx` to a dedicated additive `requirements-app.txt` / `.venv` (and document exact versions).
  2. **Leakage-Free Calibration Experiment (`src/calibration_experiment.py`)**:
     - Run internal nested calibration comparison on Cleveland (`uncalibrated`, `sigmoid`, `isotonic`) for Logistic Regression, Random Forest, XGBoost, and SVM RBF (`SEED=42`), computing ROC-AUC, Brier, Log Loss, ECE, calibration slope/intercept, and reliability curve bin coordinates.
     - Evaluate Cleveland-fitted calibrated models on external cohorts (raw & zero-corrected) strictly as exploratory evaluation, saving outputs to `results/calibration_study/`.
  3. **SHAP & Subgroup Fairness Analysis (`src/shap_analysis.py`)**:
     - Compute leakage-free `LinearExplainer` (Logistic Regression) and `TreeExplainer` (Random Forest, XGBoost) global + local SHAP values on Cleveland 80/20 held-out test split and aggregate one-hot attributions back to the 13 clinical features.
     - Compute descriptive subgroup reliance & performance summaries (`sex`, `age <50 / 50-60 / >60`), saving CSV/JSON/PNG outputs to `results/shap_analysis/`.
  4. **Offline Artifact Export Pipeline (`src/export_artifacts.py`)**:
     - Train versioned deployment-demo pipelines strictly on Cleveland (`All13_standard`, `Shared9_standard`, `All13_mask_augmented`) for Logistic Regression, Random Forest, and XGBoost (both uncalibrated and internally calibrated variants), plus pre-computed SHAP explainers/backgrounds.
     - Serialize to `artifacts/` with `manifest.json` (git commit, seed, schema, metrics provenance, SHA256 checksums, non-clinical disclaimer).
  5. **ML & Leakage Unit Tests (`tests/test_ml_pipeline.py`)**:
     - Verify data loader invariants (303 Cleveland, 294 Hungary, 123 Switzerland, 200 VA), zero data leakage (external records never in fit), missing-value & zero-correction transforms, calibration probability bounds, SHAP additivity (`base + sum(shap) ≈ prediction`), and serialized artifact parity.
- **Phase Gate**: Summarize changes, run `pytest`, update `RESEARCH_LOG.md` & `TASKS.md`, report issues, stop.

---

## Phase 2 — FastAPI & Pydantic Backend Service
- **Objective**: Build a production-style, local, read-only-artifact inference and research-data API.
- **Planned Work**:
  1. **Schemas (`backend/app/schemas.py`)**: Strict Pydantic v2 models for clinical inputs (`age`, `sex`, `cp`, `trestbps`, `chol`, `fbs`, `restecg`, `thalach`, `exang`, `oldpeak`, `slope`, `ca`, `thal`), nullable optional fields, zero-correction toggle/warnings, model/strategy/calibration selector, prediction + SHAP attribution response, and research analytics endpoints.
  2. **Services (`backend/app/services/`)**:
     - `inference.py`: Startup-loaded artifacts from `artifacts/manifest.json`; zero runtime model training; clinical range & implausible-zero warnings; missing-feature routing (`All13` vs `Shared9` vs `All13_mask_augmented`).
     - `explainability.py`: Real-time single-patient SHAP explanation mapped cleanly to clinical features with base value and directionality.
     - `research_data.py`: Direct parsers for `results/*/*.csv`, `results/*/experiment_info.json`, and dataset missingness/zero audits—zero hardcoded metrics.
  3. **Routers & App (`backend/app/main.py`, `backend/app/routers/`)**: `/api/v1/health`, `/api/v1/metadata`, `/api/v1/predict`, `/api/v1/research/summary`, `/api/v1/research/dataset-audit`, `/api/v1/research/calibration`, `/api/v1/research/explainability`.
  4. **API Tests (`tests/test_api.py`)**: FastAPI `TestClient` suite validating startup artifact loading, valid/missing/zero-coded predictions, SHAP sum checks, synthetic demo preset flags, disclaimers, error handling (422), and exact numerical parity between `/api/v1/research/*` and `results/` CSV files.
- **Phase Gate**: Summarize changes, run `pytest`, update `RESEARCH_LOG.md` & `TASKS.md`, report issues, stop.

---

## Phase 3 — Next.js, TypeScript, Tailwind & shadcn/ui Frontend
- **Objective**: Build the CardioLens AI research demonstration website with rich scientific visualizations and accessible animations.
- **Planned Work**:
  1. **Scaffold (`frontend/`)**: Next.js (App Router, TypeScript), Tailwind CSS, shadcn/ui components, `gsap` (ScrollTrigger), `motion` (Framer Motion), `plotly.js` / `react-plotly.js` or `recharts` (lightweight, SSR-safe dynamic imports).
  2. **Design System & Accessibility**: High-clarity medical-research aesthetic (crisp typography, high-contrast semantic risk palette, persistent "Educational Research Prototype" banner, `prefers-reduced-motion` hook disabling/simplifying GSAP ScrollTrigger & Motion transitions, keyboard-accessible controls).
  3. **Views & Interactive Modules**:
     - *Overview / Scientific Narrative*: GSAP ScrollTrigger story introducing the 4-hospital generalization problem (n=920).
     - *Cohort & Data Quality Explorer*: Interactive missingness matrix & zero-value audit (`chol=0`, `trestbps=0`).
     - *Internal Benchmark & Calibration Lab*: 7-model nested CV + ensemble comparison, calibration reliability curves, ECE/Brier diagnostics.
     - *Cross-Hospital Robustness Studio*: `All13` vs. `Shared9`, 6-step ablation (`A0`–`A5`), mask-augmented training, zero-correction paired deltas, 2,000-resample bootstrap CIs, and descriptive threshold sweep.
     - *Interactive Risk & SHAP Workbench*: Clinical form connected to FastAPI `/api/v1/predict`, missing-feature simulation (`ca`/`thal`/`slope`/`fbs` set to Unknown), clearly labeled synthetic demo presets, implausible-zero warning badge, and interactive local SHAP waterfall/bar chart + global SHAP/permutation views.
  4. **Verification**: `npm run typecheck`, `npm run lint`, `npm run build`.
- **Phase Gate**: Summarize changes, run frontend build/checks + backend tests, update `RESEARCH_LOG.md` & `TASKS.md`, report issues, stop.

---

## Phase 4 — Reproducible LaTeX & BibTeX Research Manuscript
- **Objective**: Produce a publication-grade, reproducible LaTeX manuscript synchronized with all verified experimental tables and figures.
- **Planned Work**:
  1. **Bibliographic Verification (`paper/references.bib`)**: Verify all citations (Detrano et al. 1989, UCI Heart Disease dataset, Lundberg & Lee 2017 SHAP, Riley et al. 2024 BMJ Part 1 & 2, Collins et al. 2024 TRIPOD+AI, Steyerberg/Van Calster calibration references, dataset shift review) using verified DOIs/metadata only.
  2. **Automated Table & Figure Sync (`paper/build_tables.py`)**: Script generating `.tex` booktabs tables directly from `results/` CSVs (internal benchmark, ensemble comparison, external validation, feature ablation, missingness robustness, zero correction, calibration study, SHAP summary) plus publication-ready vector/high-DPI figures.
  3. **LaTeX Manuscript (`paper/main.tex`)**: Complete structured scientific paper incorporating all Phase 0–1 findings (including calibration and SHAP analyses), explicit exploratory vs. confirmatory framing, and limitations.
  4. **Verification**: Automated table-consistency test (`tests/test_paper_sync.py`) verifying every number in generated `.tex` tables matches `results/` CSVs; compile with `pdflatex`/`bibtex` if available on system, or log TeX compiler availability cleanly.
- **Phase Gate**: Summarize changes, run `pytest`, update `RESEARCH_LOG.md` & `TASKS.md`, report issues, stop.

---

## Phase 5 — End-to-End Integration, Playwright Testing & Final Polish
- **Objective**: Verify full-stack integration (FastAPI + Next.js + artifacts + research figures) with automated Playwright browser tests and final audit.
- **Planned Work**:
  1. **Playwright E2E Suite (`frontend/e2e/`)**:
     - Verify educational prototype disclaimer visibility.
     - Verify research charts load real API data (cross-check rendered values against API responses).
     - Test Patient Risk & SHAP Workbench: load labeled synthetic preset, toggle missing `ca`/`thal`, test `chol=0` warning, submit prediction, verify SHAP explanation renders without runtime errors.
     - Test `prefers-reduced-motion: reduce` and responsive mobile/desktop viewports + basic accessibility checks.
  2. **Final Repo Audit & Docs**: Update `README.md`, `RESEARCH_LOG.md`, `TASKS.md`, and verify clean workspace (no stray secrets, no modified raw datasets, all tests passing).
- **Phase Gate**: Final test report, log update, unresolved issues summary, stop.

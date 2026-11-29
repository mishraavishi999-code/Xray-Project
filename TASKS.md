# TASKS.md — CardioLens AI Milestones & Task Tracker

## Milestone 0 & 1: Repository Audit & Architecture (Completed)
- [x] Inspect repository layout, git commit history (`12fb2f1`), datasets (`data/`), and research scripts (`src/`)
- [x] Inspect existing experimental outputs (`results/`, `paper/tables/`, `paper/figures/`, `paper/manuscript.md`, `research_submission_audit.zip`)
- [x] Verify runtime environment (`.venv` Python 3.11.9, user Python 3.11.9 & 3.12.0, Node v26.13.1, npm 11.20.0) and check missing tools (`fastapi`, `pytest`, `playwright`, `pdflatex`, `wsl`)
- [x] Verify `src/models/research/registry.py` imports, SHA-256 parity (`paper/` vs `results/`), and SHAP `0.51.0` Windows compatibility
- [x] Create `AGENTS.md`, `PROJECT_SPEC.md`, `RESEARCH_PROTOCOL.md`, `ARCHITECTURE.md`, `IMPLEMENTATION_PLAN.md`, `TASKS.md`, `RESEARCH_LOG.md`, `PROJECT_AUDIT.md`, `requirements-cardiolens.txt`

## Milestone 2: Phase 3 — Reproducible Multi-Model Benchmarking (Completed)
- [x] Define primary model-selection metric (`roc_auc`), PR-AUC (`average_precision_score`), Nadeau–Bengio CIs, and calibrated soft-voting protocol in `RESEARCH_PROTOCOL.md` before evaluation
- [x] Implement shared 8-model registry & model-appropriate preprocessing (`src/models/benchmark_registry.py`)
- [x] Implement nested 5x3 stratified CV benchmark, calibrated soft-voting ensemble, figures (PNG+SVG), and full-Cleveland artifact export (`src/benchmark_v2.py`)
- [x] Verify outputs in `results/benchmark_v2/`, serialized pipelines in `artifacts/benchmark_v2/`, and tests in `tests/test_benchmark_v2.py`
- [x] Update Methods and Internal Validation Results in `paper/manuscript.md` and log in `RESEARCH_LOG.md`

## Milestone 3: Phase 4 — Cross-Cohort Generalization & Feature Robustness (Completed)
- [x] Prespecify Phase 4 Experiments A–F in `RESEARCH_PROTOCOL.md` with explicit exploratory disclosure
- [x] Implement `src/cross_cohort_metrics.py` and `src/cross_cohort_v2.py` (frozen external validation, `F0`–`F4` ablation, isolated Cleveland MCAR robustness, development-only calibration, paired ensemble comparisons, subgroup audit)
- [x] Generate 6 publication-grade PNG+SVG visual suites and CSV/JSON tables in `results/cross_cohort_v2/`
- [x] Write and pass `tests/test_cross_cohort_v2.py` alongside `tests/test_benchmark_v2.py`
- [x] Update `paper/manuscript.md` (Results, Discussion, Limitations) and `RESEARCH_LOG.md`

## Milestone 4: Phase 5 — Explainable AI and Interpretation (Completed)
- [x] Build modular `ModelExplainabilityEngine` (`src/explainability_v2.py`) with clinical one-hot aggregation, exact additivity verification, and explicit `status="unavailable"` for unsupported architectures
- [x] Execute 5-fold held-out permutation importance, analytical OOF SHAP, cross-fold rank stability, cross-cohort attribution comparison, and local TP/TN/FN/FP JSON examples (`results/explainability_v2/`)
- [x] Export 5 publication-grade PNG+SVG explanation figures and structured frontend JSON (`explainability_summary.json`, `local_examples.json`)
- [x] Write and pass `tests/test_explainability_v2.py` (`16/16` total tests passing)
- [x] Update Explainability Methods & Results in `paper/manuscript.md` and log in `RESEARCH_LOG.md`

## Milestone 5: Phase 6 — Backend API Development (Implemented; Live HTTP Test Blocked on Offline Pip)
- [x] Export 16 versioned serving artifacts (`All13`, `Shared9`, `sigmoid`-calibrated) with SHA-256 manifest (`src/export_api_artifacts.py` -> `artifacts/api_v1/`)
- [x] Implement modular FastAPI + Pydantic v2 backend (`backend/app/`: `config.py`, `schemas.py`, `main.py`, `routers/`, `services/`) with CORS, non-PII logging, and trusted artifact loading
- [x] Write `tests/test_backend_services.py` (`8/8` passing offline service & parity checks) and `tests/test_api_fastapi.py` (`TestClient` integration tests)
- [x] Generate `backend/API_DOCS.md`, `backend/IMPLEMENTATION_REPORT.md`, and `backend/requirements-api.txt`
- [ ] Install `backend/requirements-api.txt` in `.venv` from an online shell and run live Uvicorn + `tests.test_api_fastapi` verification

## Milestone 6: Phase 7 — Frontend Web Application (Implemented; `npm install` & Live Build/Playwright Blocked Offline)
- [x] Scaffold `frontend/` (`package.json`, `tsconfig.json` strict, `next.config.ts`, `postcss.config.mjs`, `eslint.config.mjs`, `playwright.config.ts`, Midnight Navy/Slate/Teal/Coral theme + `prefers-reduced-motion`)
- [x] Implement typed `api-client.ts`, `clinical-fields.ts`, UI primitives, `CardiacNetworkHero.tsx`, `ScrollNarrative.tsx`, and Recharts scientific charts
- [x] Implement all 7 App Router pages (`/`, `/predict`, `/models`, `/compare`, `/research`, `/methodology`, `/about`) and `frontend/e2e/cardiolens.spec.ts`
- [x] Verify all 7 routes, JSON configs, and `@/` module imports statically (`unresolved=0`)
- [ ] Run `npm install`, `npm run lint`, `npm run typecheck`, `npm run build`, and Playwright browser verification from an online shell

## Milestone 7: Phase 8 — Research Dashboard, Manifest & Model Comparison Integration (Completed Offline Verification)
- [x] Generate shared versioned `results/manifest.json` (`src/build_results_manifest.py`) with SHA-256 checksums, experiment metadata (`experiment_id`, `sample_size`, `model_version`, `feature_configuration`), figure captions/interpretations, and row-level exclusion policy
- [x] Add `GET /api/research/manifest`, `GET /api/research/manuscript`, `GET /api/research/download/{artifact_id}` (403 row-level block), and live summary highlights in `backend/app/`
- [x] Upgrade `frontend/src/app/research/page.tsx` and `frontend/src/app/page.tsx` with 4-cohort comparison lab, false-negative chart, sortable tables, manifest figures, manuscript viewer, and public aggregate downloads (zero hardcoded metrics)
- [x] Verify parity, SHA-256 integrity, and anti-hardcoding checks in `tests/test_phase8_integration.py` + `VERIFICATION_REPORT_PHASE8.md` (`29 passed, 3 skipped` offline)
- [ ] Execute `tests/test_api_fastapi.py` and `frontend/e2e/cardiolens.spec.ts` live once `fastapi`/`httpx` and `npm install` complete from an online shell

## Milestone 8: Phase 9 — Reproducible Modular LaTeX Manuscript, Literature Matrix & Evidence Sync (Completed Offline Verification)
- [x] Verify 20 scholarly references & DOIs (`paper/references.bib`) and create `paper/literature_comparison_matrix.md` + `paper/research_evidence_matrix.md`
- [x] Implement automated LaTeX table builder (`src/build_manuscript_tables.py`) generating 8 deterministic `booktabs` tables + SHA-256 manifest in `paper/tables_v2/`
- [x] Author 21-section modular TRIPOD+AI manuscript (`paper/main.tex`, `paper/sections/*.tex`) synced to `results/manifest.json`
- [x] Author and pass `tests/test_paper_sync.py` (CSV parity, BibTeX keys, figure/input resolution, ref/label sync, syntax & section checks)
- [ ] Compile `paper/main.pdf` via `pdflatex` + `bibtex` once TeXLive or MiKTeX is installed locally

## Milestone 9: Phase 10 — Full System Verification & MVP Release Audit (Completed Offline Verification)
- [x] Harden FastAPI backend (`max_request_bytes=65536`, `413`, security headers, `no-store` cache policy) and update `.gitignore`
- [x] Author independent Dockerfiles (`backend/Dockerfile`, `frontend/Dockerfile`), `.dockerignore`, `docker-compose.yml`, and root `README.md`
- [x] Author & pass `tests/test_phase10_audit.py` + `FINAL_VERIFICATION_REPORT.md` (ML zero-leakage, SHA-256 artifacts, zero secrets/telemetry, Docker, routes, reduced-motion)
- [ ] Complete post-sandbox online checks: `fastapi`/`httpx` live `TestClient`, `npm install`/`build`/Playwright E2E, and `pdflatex`/`bibtex` PDF build

## Legacy Exploratory Scratch Checklist (Superseded by Completed Milestones 2–9 Above)
- [ ] Add `requirements-app.txt` and install `fastapi`, `uvicorn`, `pydantic`, `httpx`, `pytest` in `.venv`
- [ ] Implement `src/calibration_experiment.py` (leakage-free sigmoid/isotonic CV calibration + ECE/Brier/slope/reliability curves)
- [ ] Implement `src/shap_analysis.py` (leakage-free TreeExplainer + LinearExplainer global/local/subgroup SHAP analysis)
- [ ] Implement `src/export_artifacts.py` (`All13`, `Shared9`, `All13_mask_augmented` offline artifacts + `manifest.json`)
- [ ] Write & run `tests/test_ml_pipeline.py` (data invariants, leakage guards, calibration bounds, SHAP additivity, artifact parity)

## Milestone 2: FastAPI & Pydantic Backend (Phase 2)
- [ ] Build `backend/app/schemas.py` with strict clinical validation, nullable fields, zero-coding alerts, and synthetic-demo flags
- [ ] Build `backend/app/services/inference.py` and `explainability.py` (startup artifact loading, zero runtime training)
- [ ] Build `backend/app/services/research_data.py` (live reader for `results/` CSV/JSON outputs)
- [ ] Build FastAPI routers (`/health`, `/metadata`, `/predict`, `/research/*`) and lifespan loader
- [ ] Write & run `tests/test_api.py` verifying contract, error handling, SHAP consistency, and data parity

## Milestone 3: Next.js Research Demonstration Frontend (Phase 3)
- [ ] Scaffold `frontend/` (Next.js App Router, TypeScript, Tailwind CSS, shadcn/ui, Motion, GSAP ScrollTrigger, Plotly/Recharts)
- [ ] Build accessible layout, reduced-motion support, and prominent educational-prototype disclaimer
- [ ] Build Cohort & Data Quality Explorer (missingness + zero-value audit)
- [ ] Build Internal Benchmark & Calibration Lab (7 models + ensembles + reliability curves)
- [ ] Build Cross-Hospital Robustness Studio (external metrics, `A0`–`A5` ablation, mask augmentation, zero correction, bootstrap CIs, threshold sweep)
- [ ] Build Interactive Risk & SHAP Workbench (live FastAPI prediction, missing-feature toggles, synthetic demo presets, SHAP waterfall)
- [ ] Run frontend `typecheck`, `lint`, and `build`

## Milestone 4: Reproducible LaTeX & BibTeX Manuscript (Phase 4)
- [ ] Create `paper/references.bib` with verified DOIs and metadata
- [ ] Create `paper/build_tables.py` generating synchronized LaTeX tables from `results/`
- [ ] Author `paper/main.tex` integrating existing manuscript + calibration + SHAP + software reproducibility sections
- [ ] Add `tests/test_paper_sync.py` verifying LaTeX tables match `results/` CSVs exactly (and run `pdflatex`/`bibtex` if installed)

## Milestone 5: End-to-End Playwright Verification & Release Polish (Phase 5)
- [ ] Configure Playwright E2E test suite (`frontend/e2e/`) against live FastAPI + Next.js
- [ ] Test prediction + SHAP workbench, missing-feature handling, synthetic labels, charts, responsive layout, and reduced-motion mode
- [ ] Update root `README.md`, `RESEARCH_LOG.md`, and final verification report

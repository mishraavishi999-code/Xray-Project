# CardioLens AI — Explainable Multi-Cohort Heart Disease Classification Platform

> **Clinical Safety Notice:** CardioLens AI is an **educational research prototype** developed on historical 1988–1989 angiographic referral cohorts (`n = 920` across four centers). It is **not clinically validated** and must **never** be used for medical diagnosis, clinical triage, or patient care.

CardioLens AI combines a leakage-free multi-cohort ML benchmark (`Cleveland`, `Hungary`, `Switzerland`, `VA Long Beach`), a modular FastAPI + Pydantic v2 inference/research backend, a Next.js + TypeScript + Tailwind CSS + Recharts + GSAP research web platform, and a reproducible 21-section TRIPOD+AI aligned LaTeX manuscript backed by deterministic automated table and manifest pipelines.

---

## 1. Repository Architecture

- `data/` — Raw unaltered UCI Heart Disease cohorts (`heart_cleveland.csv` `n=303`, and `data/external/processed.{hungarian,switzerland,va}.data`).
- `src/` — Reproducible ML pipelines (`benchmark_v2.py`, `cross_cohort_metrics.py`, `cross_cohort_v2.py`, `explainability_v2.py`, `export_api_artifacts.py`, `build_results_manifest.py`, `build_manuscript_tables.py`).
- `artifacts/api_v1/` — `16` pre-trained, SHA-256 checksummed `scikit-learn` / `XGBoost` pipelines (`All13`, `Shared9`, and inner-CV Platt `sigmoid`-calibrated variants) + `manifest.json`. Zero runtime training occurs at API startup or inference time.
- `results/` — Versioned benchmark, cross-cohort generalization, feature ablation, MCAR robustness, calibration, and SHAP outputs + shared `results/manifest.json` (`55` public aggregate artifacts, `2` manuscript assets, `7` row-level prediction CSVs blocked from public download).
- `backend/` — Independently deployable FastAPI service (`backend/app/`, `backend/Dockerfile`, `backend/API_DOCS.md`).
- `frontend/` — Independently deployable Next.js 15 + TypeScript web application (`frontend/src/app/` routes `/`, `/predict`, `/models`, `/compare`, `/research`, `/methodology`, `/about`, `frontend/Dockerfile`, `frontend/e2e/cardiolens.spec.ts`).
- `paper/` — Modular 21-section LaTeX manuscript (`paper/main.tex`, `paper/sections/*.tex`, `paper/references.bib`), auto-generated `booktabs` tables (`paper/tables_v2/`), `literature_comparison_matrix.md`, `research_evidence_matrix.md`, and legacy `paper/manuscript.md`.
- `tests/` — Offline ML, explainability, backend service/parity, FastAPI HTTP contract, paper-sync linter, and Phase 10 QA/security audit suites.

---

## 2. Verified Key Experimental Findings

| Experiment | Model / Scope | Key Verified Outcome | Artifact Source |
|---|---|---|---|
| **Internal Nested 5x3 CV** (Cleveland, `n=303`) | `MLP Classifier` / `Soft Voting (Calibrated)` / `Logistic Regression` | ROC-AUC `0.9189` / `0.9177` (lowest Brier `0.1150`) / `0.9170` | `results/benchmark_v2/model_comparison.csv` |
| **Exploratory External** (`Hungary n=294`, `Switzerland n=123 [neg=8]`, `VA n=200`) | `Soft Voting (Calibrated)` (Zero-Corrected `All13`) vs. `MLP Classifier` | Soft Voting: `0.8956` / `0.7750` / `0.7177`; MLP collapses externally (`0.6043` Switz., `0.6461` VA) | `results/cross_cohort_v2/external_validation.csv` |
| **Missingness & Zero Sanitization** (`F0_All13` $\to$ `F4_Shared9`) | `Soft Voting (Calibrated)` on VA Long Beach | Zero-corrected `All13` FN `77` $\to$ `Shared9` FN `26` (Sens `0.483` $\to$ `0.826`, Spec `0.843` $\to$ `0.490`) | `results/cross_cohort_v2/feature_ablation.csv` |
| **Calibration (Development-Only)** | `Logistic Regression` & `Random Forest` (Platt Sigmoid) | Cleveland OOF ECE improves (`0.077 -> 0.052` LR; `0.099 -> 0.054` RF); isotonic overfits (`slope < 1`); external prevalence shift yields positive intercepts | `results/cross_cohort_v2/calibration_metrics.csv` |
| **SHAP Stability & Imputation Offset** | `Logistic Regression` & `Random Forest` | 5-fold SHAP Spearman $\rho = 0.8474$–$0.9489$ vs. permutation $\rho = 0.4231$–$0.6505$; median-imputing missing `ca=0` imposes `-0.552` log-odds (`18.0%` Hungary share) | `results/explainability_v2/` |

---

## 3. Reproducing Experiments, Artifacts & Manuscript Tables

Activate `.venv` from the repository root (`SEED = 42` deterministic across all scripts):

```powershell
# Phase 3: Internal Nested 5x3 CV Benchmark
.venv\Scripts\python.exe -m src.benchmark_v2

# Phase 4: Exploratory External Validation, Ablation, MCAR & Calibration
.venv\Scripts\python.exe -m src.cross_cohort_v2

# Phase 5: SHAP & Permutation Explainability Engine
.venv\Scripts\python.exe -m src.explainability_v2

# Phase 6/8/9: Export Serving Artifacts, Results Manifest & LaTeX Tables
.venv\Scripts\python.exe -m src.export_api_artifacts
.venv\Scripts\python.exe -m src.build_manuscript_tables
.venv\Scripts\python.exe -m src.build_results_manifest
```

### Compiling the LaTeX Manuscript (`paper/main.tex` $\to$ `paper/main.pdf`)

Requires a local TeXLive or MiKTeX installation (`pdflatex` and `bibtex`):

```powershell
cd paper
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

---

## 4. Local Development & Deployment

### Option A: Local Backend + Frontend Servers

**Backend (FastAPI, port `8000`)**:
```powershell
.venv\Scripts\pip.exe install -r backend\requirements-api.txt
.venv\Scripts\uvicorn.exe backend.app.main:app --host 127.0.0.1 --port 8000
# Health check: http://127.0.0.1:8000/api/health
```

**Frontend (Next.js 15, port `3000`)**:
```powershell
cd frontend
npm install
$env:NEXT_PUBLIC_CARDIOLENS_API_URL="http://127.0.0.1:8000"
npm run dev
```

### Option B: Independent Containers via Docker Compose

```powershell
docker compose up --build
```

- `backend/Dockerfile` serves `uvicorn backend.app.main:app` on port `8000` with healthcheck on `GET /api/health` and reads pre-trained `artifacts/api_v1/` + `results/`.
- `frontend/Dockerfile` builds and serves Next.js on port `3000` targeting `NEXT_PUBLIC_CARDIOLENS_API_URL`.

### Key Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `CARDIOLENS_ARTIFACTS_DIR` | `artifacts/api_v1` | Path to SHA-256 verified model artifacts |
| `CARDIOLENS_RESULTS_DIR` | `results` | Path to serialized experiment outputs & `manifest.json` |
| `CARDIOLENS_CORS_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` | Explicit allowed origins (no wildcard `*`) |
| `CARDIOLENS_MAX_REQUEST_BYTES` | `65536` | Payload cap (`64 KB`, returns HTTP `413` if exceeded) |
| `CARDIOLENS_DEFAULT_MODEL_ID` | `soft_voting_calibrated` | Default prediction endpoint model |
| `NEXT_PUBLIC_CARDIOLENS_API_URL` | `http://127.0.0.1:8000` | Backend base URL used by Next.js `apiClient` |

---

## 5. Verification Status

Offline Python test suites (`36` passed, `3` HTTP `TestClient` tests skipped cleanly without `fastapi`/`httpx`) confirm ML zero-leakage, SHA-256 artifact & manifest integrity, prediction parity (`1e-12`), row-level download `PermissionError`/403 guards, secret hygiene, `.gitignore` rules, Docker configs, deterministic LaTeX table parity, and frontend route/import structure. Live Uvicorn HTTP `TestClient`, `npm install`/`next build`, Playwright E2E browser runs, and `pdflatex` PDF compilation remain pending online package installation and local TeX toolchain availability (details in `FINAL_VERIFICATION_REPORT.md`).

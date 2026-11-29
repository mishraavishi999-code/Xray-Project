# PROJECT_AUDIT.md — CardioLens AI Repository Audit & Migration Plan

**Audit Date:** 2026-11-30  
**Git Branch / Baseline Commit:** `cardiolens-research-mvp` @ `12fb2f1`  
**Scope:** Non-destructive recursive audit of `Xray-Project` prior to file reorganization or new feature implementation.

---

## 1. Executive Summary

The repository contains two distinct historical layers:
1. **An earlier INT4203 coursework pipeline** (`app.py`, `src/evaluation.py`, `src/explainability.py`, `figures/`, `requirements.txt`) whose model modules (`src/models/{__init__,logistic_regression,random_forest,xgboost_model}.py`) were deleted in commit `12fb2f1`. Those three top-level scripts currently fail on import (`ModuleNotFoundError`) and exhibit scientific/engineering flaws (pre-split imputation in `app.py`, runtime training at web startup, pre-transformed CV scoring in `src/evaluation.py`).
2. **A rigorous multi-hospital research suite** (`src/models/research/`, `src/research_benchmark.py`, `src/calibration_diagnostics.py`, `src/ensemble_experiment.py`, `src/external_validation.py`, `src/feature_ablation.py`, `src/missingness_robustness.py`, `src/zero_correction.py`, `src/external_statistics.py`, `src/permutation_explainability.py`, `results/`, `paper/`) that is scientifically disciplined, leakage-conscious, and backed by serialized CSV/JSON/PNG outputs.

All scientifically valid research code, raw datasets, and serialized outputs under `data/`, `results/`, and `paper/` are preserved untouched.

---

## 2. Inventory of Existing Assets

### 2.1 Datasets & Feature Schemas (`data/`)

All four cohorts share 13 clinical predictors + 1 diagnosis target (`num`, binarized as `0 -> 0`, `1..4 -> 1`):
`age`, `sex`, `cp`, `trestbps`, `chol`, `fbs`, `restecg`, `thalach`, `exang`, `oldpeak`, `slope`, `ca`, `thal`, `target`.

| Cohort | File Path | Rows | Positives (`target=1`) | Negatives (`target=0`) | Missing (`?`) Cells | Zero-Coded Anomalies | Role |
|---|---|---:|---:|---:|---:|---|---|
| Cleveland | `data/heart_cleveland.csv` | 303 | 139 (45.9%) | 164 (54.1%) | 6 (`ca`: 4, `thal`: 2) | `oldpeak`: 99 (valid 0) | Development / Internal CV |
| Hungary | `data/external/processed.hungarian.data` | 294 | 106 (36.1%) | 188 (63.9%) | 782 (`ca`: 291, `thal`: 266, `slope`: 190, `chol`: 23, `fbs`: 8, 4 others: 1 each) | `oldpeak`: 189 (valid 0) | External evaluation only |
| Switzerland | `data/external/processed.switzerland.data` | 123 | 115 (93.5%) | 8 (6.5%) | 273 (`ca`: 118, `fbs`: 75, `thal`: 52, `slope`: 17, `oldpeak`: 6, `trestbps`: 2, 3 others: 1 each) | `chol=0`: **123** (100% implausible), `oldpeak`: 42 | External evaluation only |
| VA Long Beach | `data/external/processed.va.data` | 200 | 149 (74.5%) | 51 (25.5%) | 698 (`ca`: 198, `thal`: 166, `slope`: 102, `trestbps`: 56, `oldpeak`: 56, `thalach`: 53, `exang`: 53, `chol`: 7, `fbs`: 7) | `chol=0`: **49**, `trestbps=0`: **1**, `oldpeak`: 40 | External evaluation only |
| **Total** | | **920** | **509 (55.3%)** | **411 (44.7%)** | **1,759** | | |

- **Schema provenance**: Headerless CSVs (`na_values="?"`), column definitions centralized in `src/data_loader.py` (`COLUMN_NAMES`) and reused by `src/external_validation.py` (`load_external`).

### 2.2 Training Scripts & Preprocessing Pipelines (`src/`)

| Script | Purpose | Status on HEAD (`12fb2f1`) | Preprocessing Convention | `__main__` Guard |
|---|---|---|---|---|
| `src/data_loader.py` | Load/download Cleveland CSV & binarize `target` | Working | Raw DataFrame (`? -> NaN`) | Yes |
| `src/preprocessing.py` | `impute_missing` (EDA helper) & `build_preprocessor()` | Working | `BINARY`: `sex,fbs,exang`; `NOMINAL`: `cp,restecg,thal` (`drop='first'`); `CONTINUOUS`: `age,trestbps,chol,thalach,oldpeak,slope,ca` | Yes |
| `src/split.py` | 80/20 stratified split (`SEED=42`), 5-fold CV, `prepare_transformed_data` | Working | Calls `src.preprocessing.build_preprocessor()` | Yes |
| `src/models/research/*` | 7 estimator factories + randomized search grids (`registry.py`) | Working | Config-only (used by `research_benchmark.py`) | N/A |
| `src/research_benchmark.py` | 5x3 nested CV across 7 classifiers on Cleveland | Working | **Benchmark spec**: `CATEGORICAL` = `sex,cp,fbs,restecg,exang,slope,thal` (`handle_unknown='ignore'`, no `drop='first'`); `CONTINUOUS` = `age,trestbps,chol,thalach,oldpeak,ca` | **No** (runs on import!) |
| `src/calibration_diagnostics.py` | Pooled OOF reliability curve + Brier/LogLoss diagnostic | Working | Reads `results/research_benchmark/out_of_fold_predictions.csv` | **No** (runs on import!) |
| `src/ensemble_experiment.py` | Soft Voting & Stacking (LR, SVM, RF, CatBoost) on same 5 outer folds | Working | Matches `research_benchmark.py` (`slope` categorical) | Yes |
| `src/external_validation.py` | Train LR & RF on full Cleveland (303); evaluate `All 13` vs `Shared 9` on 3 external hospitals | Working | **External spec**: `CATEGORICAL` = `cp,restecg,thal`; `BINARY` = `sex,fbs,exang` (mode-imputed); `CONTINUOUS` includes `slope,ca` | Yes |
| `src/feature_ablation.py` | 6 feature sets (`A0_All13`..`A5_Shared9`) x 2 models x 3 external hospitals | Working | Reuses `external_validation.build_pipeline` | Yes |
| `src/missingness_robustness.py` | `All13_standard` vs `Shared9_standard` vs `All13_mask_augmented` (4 copies/row in train fold) | Working | Reuses `external_validation.build_pipeline` | Yes |
| `src/zero_correction.py` | Paired sensitivity study recoding `chol=0` & `trestbps=0` to `NaN` externally | Working | Reuses `external_validation.build_pipeline` | Yes |
| `src/external_statistics.py` | 2,000 stratified bootstrap CIs + threshold sweep (`0.10`..`0.90`) | Working | Reads `results/external_validation/external_predictions.csv` | Yes |
| `src/permutation_explainability.py` | Permutation importance (30 repeats) on 80/20 Cleveland split (LR, RF) | Working | Reuses `src.preprocessing.build_preprocessor()` | **No** (runs on import!) |
| `src/evaluation.py` | Legacy 3-model evaluation & figure generator | **Broken import** (`src.models.*` missing) | Calls `prepare_transformed_data` | Yes |
| `src/explainability.py` | Legacy SHAP `TreeExplainer` + sex/age fairness script | **Broken import** (`src.models.*` missing) | Calls `prepare_transformed_data` | Yes |

### 2.3 Model Artifacts & Versions

- **Current serialized model artifacts**: **None.** No `.joblib`, `.pkl`, `.onnx`, or `.json` model weights exist in the repository.
- **Model specs**: Defined cleanly in `src/models/research/` (`logistic_regression.py`, `svm.py`, `random_forest.py`, `extra_trees.py`, `xgboost.py`, `catboost.py`, `lightgbm.py`) and inline fixed parameters in `src/external_validation.py` and `src/ensemble_experiment.py`.
- **Legacy bytecode residue**: `src/models/__pycache__/` still contains orphaned `.pyc` files for the deleted `logistic_regression`, `random_forest`, and `xgboost_model` modules.

### 2.4 Existing Experiments & Results (`results/`)

1. **Nested Cross-Validation (`results/research_benchmark/`, `SEED=42`, 5 outer x 3 inner folds, Cleveland `n=303`)**:
   - Logistic Regression: ROC-AUC `0.9193 ± 0.0240`, PR-AUC `0.9149`, Sensitivity `0.7981`, Specificity `0.9089`, F1 `0.8366`, Brier `0.1149`.
   - Random Forest: ROC-AUC `0.9136 ± 0.0212`, Sensitivity `0.7696`, F1 `0.8129`, Brier `0.1247`.
   - CatBoost: ROC-AUC `0.9088 ± 0.0208`, Sensitivity `0.7622`, F1 `0.7997`, Brier `0.1243`.
   - SVM RBF: ROC-AUC `0.9069 ± 0.0392`, Sensitivity `0.8127`, F1 `0.8341`, Brier `0.1183`.
   - Extra Trees: ROC-AUC `0.9027 ± 0.0258`, Sensitivity `0.7839`, F1 `0.7991`, Brier `0.1291`.
   - XGBoost: ROC-AUC `0.8944 ± 0.0192`, Sensitivity `0.7693`, F1 `0.8010`, Brier `0.1309`.
   - LightGBM: ROC-AUC `0.8919 ± 0.0229`, Sensitivity `0.7550`, F1 `0.7771`, Brier `0.1407`.
   - Pooled OOF calibration diagnostics (`calibration_diagnostics.csv`): Logistic Regression Brier `0.1149` / LogLoss `0.3719`; no post-hoc calibration fitted.
2. **Ensemble Experiment (`results/ensemble_experiment/`, identical 5 outer folds)**:
   - Stacking (LR, SVM, RF, CatBoost -> LR meta): ROC-AUC `0.9163 ± 0.0271`, Brier `0.1152`.
   - Soft Voting (same 4 models): ROC-AUC `0.9160 ± 0.0257`, Brier `0.1156`.
   - Note: Ensembles used fixed hyperparameters (`experiment_info.json`), whereas individual baselines used nested tuning.
3. **External Validation (`results/external_validation/`)**:
   - `All 13` Logistic Regression ROC-AUC: Hungary `0.8735`, Switzerland `0.7217`, VA Long Beach `0.6855`.
   - `All 13` Random Forest ROC-AUC: Hungary `0.8917`, Switzerland `0.7837`, VA Long Beach `0.7381`.
   - `Shared 9` improved sensitivity across all 3 sites (e.g., LR VA Long Beach `0.5235 -> 0.7651`, FN `71 -> 35`) at the expense of specificity (`0.7647 -> 0.5294`).
4. **Feature Ablation (`results/feature_ablation/`)**:
   - 36 evaluations (`A0_All13`, `A1_No_ca`, `A2_No_thal`, `A3_No_ca_thal`, `A4_No_ca_thal_slope`, `A5_Shared9` x 2 models x 3 sites).
5. **Missingness Robustness (`results/missingness_robustness/`)**:
   - Train-time feature masking (`ca: 0.8, thal: 0.7, slope: 0.5, fbs: 0.2`; 4 copies/patient) improved RF external Brier vs `All13_standard` at all 3 sites (Hungary `0.1394 -> 0.1267`, Switzerland `0.2797 -> 0.1979`, VA Long Beach `0.2571 -> 0.1887`).
6. **Zero Correction (`results/zero_correction/`)**:
   - 12 paired comparisons recoding `chol=0` (Switzerland 123, VA 49) and `trestbps=0` (VA 1) to `NaN` improved Brier in all 8 affected evaluations (up to `-0.1402` for Switzerland `All 13` LR).
7. **External Statistics (`results/external_statistics/`)**:
   - 2,000 stratified patient bootstrap CIs (`bootstrap_intervals.csv`, `paired_feature_differences.csv`) and descriptive threshold sweep (`threshold_sweep.csv`).
8. **Permutation Explainability (`results/explainability/`)**:
   - 80/20 Cleveland split (`n_repeats=30`): LR top predictors `ca` (`0.0962`), `cp` (`0.0341`); RF top predictors `cp` (`0.0541`), `ca` (`0.0455`).

### 2.5 Existing Application / Frontend Code (`app.py`)

- `app.py` (649 lines) is a legacy Streamlit app that:
  - Fails to import on HEAD due to deleted `src.models.{random_forest,logistic_regression}`.
  - Calls `impute_missing(load_raw_dataframe())` **before** `create_train_test_split(df)` (data leakage).
  - Trains a Random Forest at app startup via `@st.cache_resource` (violates no-runtime-training rule).
  - Exposes sliders/selectboxes requiring all 13 features with no support for missing (`Unknown`) inputs or zero-value warnings.

---

## 3. Identified Issues: Leakage, Scientific Validity, Dependencies & Duplication

### 3.1 Data Leakage & Scientific Validity Issues
1. **Legacy `app.py` pre-split imputation & runtime training (High)**: Line 200 calls `impute_missing()` on all 303 rows before splitting, leaking 6 missing-value statistics across train/test, and trains on demand. **Resolution**: Replace with FastAPI serving offline-trained `artifacts/` (keep `app.py` deprecated/untouched or archived cleanly).
2. **Legacy `src/evaluation.py` & `src/explainability.py` pre-CV preprocessing (Medium)**: `prepare_transformed_data` fits the `ColumnTransformer` once on `X_train` before passing `X_train_transformed` into `GridSearchCV` / `cross_val_score`, leaking fold validation statistics into scaling/imputation inside inner CV. **Resolution**: Do not reuse those legacy scripts for CardioLens metrics; use `Pipeline([('preprocess', ...), ('model', ...)])` inside CV (as `research_benchmark.py` already does correctly).
3. **Preprocessing convention divergence across active research scripts (Medium — Documented)**:
   - `research_benchmark.py` and `ensemble_experiment.py` one-hot encode `slope`, `sex`, `fbs`, `exang` (`CATEGORICAL`).
   - `external_validation.py`, `feature_ablation.py`, `missingness_robustness.py`, `zero_correction.py`, and `preprocessing.py` treat `slope` as continuous and `sex`/`fbs`/`exang` as binary.
   - **Resolution**: Preserve existing scripts and archived `results/` as-is; standardize and explicitly record the preprocessing schema in `artifacts/manifest.json` and `results/calibration_study/experiment_info.json` for all new CardioLens experiments.
4. **Exploratory external-informed design (Methodological Disclosure)**: External missingness rates informed `Shared9`, `A0`–`A5`, `MASK_PROB`, and zero-correction rules. Must remain explicitly labeled **exploratory** across API responses, website UI, and manuscript.
5. **Missing post-hoc calibration & structured SHAP outputs (Gap)**: `calibration_diagnostics.py` only plots uncalibrated OOF predictions; no leakage-free Platt/isotonic calibration experiment or structured JSON SHAP explanation pipeline exists yet.
6. **Module import side effects (Engineering Bug)**: `src/calibration_diagnostics.py`, `src/research_benchmark.py`, and `src/permutation_explainability.py` lack `if __name__ == "__main__":` guards, causing full script execution upon accidental `import`.

### 3.2 Dependency & Environment Audit
- **Python Installations Detected**:
  - `.venv\Scripts\python.exe` — **Python 3.11.9** (active research environment)
  - `C:\Users\Avishi Mishra\AppData\Local\Programs\Python\Python311\python.exe` — Python 3.11.9
  - `C:\Users\Avishi Mishra\AppData\Local\Programs\Python\Python312\python.exe` — Python 3.12.0
  - `C:\Users\Avishi Mishra\AppData\Local\Microsoft\WindowsApps\python.exe` — WindowsApps alias
  - `py` launcher: not registered (`No installed Pythons found!`).
- **Node / Package Managers**: Node `v26.13.1`, npm `11.20.0` (`pnpm` not installed).
- **WSL2 / TeX**: WSL is not installed (`wsl --status` exited 1); `pdflatex` and `bibtex` are not on PATH.
- **SHAP Windows Code Integrity Check**: Tested `shap==0.51.0` in `.venv` (`TreeExplainer` on `RandomForestClassifier` & `XGBoost 3.2.0`, `LinearExplainer` on `LogisticRegression`) — **all succeeded (`exit code 0`) with no Windows Code Integrity restriction**. Deterministic fallback strategies (linear coefficient attribution / permutation / KernelSHAP fallback) will still be designed into the explainability service for defensive portability.
- **Dependency Gaps & Incompatibilities**:
  - `requirements.txt` (12 packages) omits `catboost`, `lightgbm`, `plotly`, `scipy` used by research scripts, while pinning `streamlit==1.50.0`.
  - `requirements-research.txt` (60 packages) pins research dependencies (`scikit-learn==1.7.2`, `xgboost==3.2.0`, `catboost==1.2.10`, `lightgbm==4.7.0`, `shap==0.51.0`, `pandas==2.3.3`, `numpy==2.3.3`), but omits backend/test tools (`fastapi`, `uvicorn`, `pydantic`, `httpx`, `pytest`, `playwright`).
  - Note: `numpy==2.3.3` + `shap==0.51.0` + `numba==0.68.1` + `llvmlite==0.50.0` are mutually compatible in `.venv` as verified by smoke tests.

### 3.3 Duplicate & Obsolete Files
- **Exact Byte Duplicates (Verified via SHA-256)**:
  - All 6 CSVs in `paper/tables/*.csv` are byte-identical to their counterparts in `results/*/*.csv` (`0dcffa39f762`, `7bbe86062ba3`, `410392a4986c`, `2e8c7727e288`, `42d00c290366`, `be20d9ad1ba7`).
  - All 7 PNGs in `paper/figures/*.png` are byte-identical to their counterparts in `results/*/*.png` (`993fcff88cd4`, `ce7115402be9`, `833ed433ce60`, `761bca17ff1c`, `b502b726a98e`, `75a3084bd730`, `749c94e4a9ea`).
  - **Action**: Keep `results/` as single source of truth; sync `paper/tables/` and `paper/figures/` via script in Phase 4 rather than editing duplicates by hand.
- **Archive / Legacy Artifacts**:
  - `research_submission_audit.zip` (2.54 MB, 94 entries): Historical submission snapshot duplicating tracked files + deleted `src/models/*.py`. Keep untracked/archived or leave untouched without committing new zips.
  - `figures/` (10 PNGs from legacy INT4203 stages 7–9, including `streamlit_app_screenshot.png`): Legacy coursework outputs; retain untouched for provenance, do not mix with `paper/figures/`.
  - `src/models/__pycache__/*.pyc`: Stale bytecode from deleted legacy models (ignored by `.gitignore`).
  - `app.py`, `src/evaluation.py`, `src/explainability.py`: Broken legacy Stage 7–9 scripts; mark deprecated in migration plan rather than deleting immediately so git provenance stays clear.

---

## 4. Target Modular Structure & Non-Breaking Migration Plan

### 4.1 Proposed Modular Separation

1. **Data Processing (`src/data/` or preserved `src/data_loader.py`, `src/preprocessing.py`, `src/split.py`)**: Pure data loading, zero-value auditing, schema constants, and leakage-free `ColumnTransformer` builders.
2. **Research & Experimentation (`src/experiments/` or preserved `src/*_experiment.py`, `src/models/research/`)**: Standalone reproducible benchmark, ablation, calibration, and SHAP studies writing strictly to versioned `results/<experiment>/`.
3. **Model Training & Inference Core (`src/inference/` + `artifacts/`)**: Offline artifact trainer/exporter (`All13`, `Shared9`, `All13_mask_augmented`, calibrated variants, SHAP explainers) writing `manifest.json` + checksum-verified `.joblib` bundles, plus deterministic prediction/explanation helpers shared by tests and backend.
4. **Backend API (`backend/app/`)**: FastAPI + Pydantic v2 service loading `artifacts/` once at startup and reading `results/` read-only.
5. **Frontend (`frontend/`)**: Next.js + TypeScript + Tailwind + shadcn/ui + Motion + GSAP ScrollTrigger + Plotly/Recharts.
6. **Experiment Artifacts (`results/` & `artifacts/`)**: `results/` for scientific tables/predictions/figures; `artifacts/` for serialized inference bundles.
7. **Manuscript (`paper/`)**: `main.tex`, `references.bib`, `build_tables.py`, `figures/`, `tables/`, and preserved `manuscript.md`.
8. **Tests (`tests/` & `frontend/e2e/`)**: `pytest` unit/leakage/API/paper-sync tests + Playwright browser E2E suite.

### 4.2 Staged Migration Plan (Zero-Breakage Strategy)

Because `README.md`, `REFACTOR_README.md`, `paper/manuscript.md`, and `results/*/experiment_info.json` reference `python -m src.<module>`, **we will preserve existing top-level `src/*.py` import paths and existing `results/` paths**:

| Step | Action | Compatibility Preservation |
|---|---|---|
| M1 (Phase 2 prep) | Add new modules in additive subpackages (`src/inference/`, `backend/`, `frontend/`, `tests/`) without moving working `src/*.py` scripts | All `python -m src.research_benchmark`, `python -m src.external_validation`, etc. commands continue working unchanged |
| M2 (Optional cleanup) | Add thin wrapper / `if __name__ == "__main__":` guards ONLY if importing an existing script is needed, OR wrap `src/` utilities cleanly in `src/inference/` without editing archived experiment scripts | Archived script hashes and `results/` remain untouched |
| M3 (Deprecation) | Keep `app.py`, `src/evaluation.py`, `src/explainability.py`, `figures/`, and `research_submission_audit.zip` flagged as **deprecated legacy coursework** in README/docs rather than deleting them destructively | Preserves full git history and coursework audit trail |
| M4 (Paper sync) | Replace manual copy-pasting between `results/` and `paper/` with `paper/build_tables.py` generating `.tex` tables alongside existing `.csv` tables | Existing `paper/manuscript.md` and `paper/tables/*.csv` remain intact |

---

## 5. Reproducible Environment Specification

- **Base research environment**: `requirements-research.txt` (preserved verbatim; `.venv` Python `3.11.9`).
- **Additive CardioLens specification**: [requirements-cardiolens.txt](file:///c:/Users/Avishi%20Mishra/Documents/Xray-Project/requirements-cardiolens.txt) documents the full pinned research stack plus planned backend/test additions (`fastapi`, `uvicorn[standard]`, `pydantic>=2.0`, `httpx`, `pytest`) for Phase 2+.
- **Frontend environment**: Node `v26.13.1`, npm `11.20.0` (package manifest `frontend/package.json` to be created in Frontend phase).

---

## 6. Smoke Test Results Executed During Audit

| Check | Command | Outcome | Observed Output |
|---|---|---|---|
| Research modules byte-compile | `python -m compileall -q src/models/research src/*.py` | **PASS** (exit 0) | No syntax/compile errors |
| Research registry import | `.venv\Scripts\python.exe -c "from src.models.research.registry import get_models; print(list(get_models()))"` | **PASS** (exit 0) | 7 models returned in order |
| Core non-legacy imports | Import `data_loader`, `preprocessing`, `split`, `registry`, `external_validation`, `calibration_diagnostics` | **PASS** (exit 0) | Note: `calibration_diagnostics` executed top-level on import (no `__main__` guard); git working tree unchanged |
| Legacy broken imports | Import `src.evaluation`, `src.explainability`, `app` | **FAIL as expected** | `ModuleNotFoundError: No module named 'src.models.logistic_regression'` / `'src.models.random_forest'` |
| Dataset & anomaly audit | Load Cleveland + 3 external cohorts via `data_loader` & `external_validation` | **PASS** (exit 0) | Shapes `(303,14)`, `(294,14)`, `(123,14)`, `(200,14)`; missing/zero counts match `feature_missingness.csv` & `zero_value_audit.csv` |
| SHAP Windows smoke test | `shap.TreeExplainer` (RF + XGBoost 3.2.0) & `shap.LinearExplainer` (LR) | **PASS** (exit 0) | `SHAP 0.51.0`; RF `(3,5,2)`, LR `(3,5)`, XGB `(3,5)` |
| `paper/` vs `results/` parity | SHA-256 comparison across 6 tables + 7 figures | **PASS** (exit 0) | 13/13 files byte-identical |

# RESEARCH_LOG.md — CardioLens AI Research & Engineering Log

All entries reflect directly observed files, tool outputs, and verified experimental artifacts. No metrics or citations are fabricated.

---

## Entry 001 — Phase 0 Repository Inspection & Baseline Audit
- **Date**: 2026-11-30
- **Git Branch / Commit**: `cardiolens-research-mvp` @ `12fb2f1` ("Checkpoint existing research refactoring before CardioLens MVP")
- **Working Tree Status**: Clean before Phase 0 documentation creation.

### 1. Observed Datasets (`data/`)
- `data/heart_cleveland.csv`: 303 records, 13 predictors + binary `target` (139 positive / 45.9%, 164 negative / 54.1%), 6 missing values (`ca`: 4, `thal`: 2).
- `data/external/processed.hungarian.data`: 294 records, 106 positive (36.1%), 782 missing values (`ca`: 291 [98.98%], `thal`: 266 [90.48%], `slope`: 190 [64.63%], `chol`: 23, `fbs`: 8, `trestbps`/`restecg`/`thalach`/`exang`: 1 each).
- `data/external/processed.switzerland.data`: 123 records, 115 positive (93.5%), 8 negative (6.5%), 273 missing values (`ca`: 118 [95.93%], `fbs`: 75 [60.98%], `thal`: 52 [42.28%], `slope`: 17, `oldpeak`: 6, `trestbps`: 2, `restecg`/`thalach`/`exang`: 1 each), plus 123 physiologically implausible zero-coded `chol` values.
- `data/external/processed.va.data`: 200 records, 149 positive (74.5%), 51 negative (25.5%), 698 missing values (`ca`: 198 [99.0%], `thal`: 166 [83.0%], `slope`: 102 [51.0%], `trestbps`: 56 [28.0%], `oldpeak`: 56 [28.0%], `thalach`: 53, `exang`: 53, `chol`: 7, `fbs`: 7), plus 49 zero-coded `chol` and 1 zero-coded `trestbps`.

### 2. Observed Existing Validated Results (`results/` & `paper/`)
- **`results/research_benchmark/`** (`SEED=42`, 5-fold outer / 3-fold inner nested CV on Cleveland, n=303):
  - Logistic Regression: ROC-AUC `0.9193 ± 0.0240`, Sensitivity `0.7981`, F1 `0.8366`, Brier `0.1149`.
  - Random Forest: ROC-AUC `0.9136 ± 0.0212`, Sensitivity `0.7696`, F1 `0.8129`, Brier `0.1247`.
  - CatBoost: ROC-AUC `0.9088 ± 0.0208`, Sensitivity `0.7622`, F1 `0.7997`, Brier `0.1243`.
  - SVM RBF: ROC-AUC `0.9069 ± 0.0392`, Sensitivity `0.8127`, F1 `0.8341`, Brier `0.1183`.
  - Extra Trees: ROC-AUC `0.9027 ± 0.0258`, Sensitivity `0.7839`, F1 `0.7991`, Brier `0.1291`.
  - XGBoost: ROC-AUC `0.8944 ± 0.0192`, Sensitivity `0.7693`, F1 `0.8010`, Brier `0.1309`.
  - LightGBM: ROC-AUC `0.8919 ± 0.0229`, Sensitivity `0.7550`, F1 `0.7771`, Brier `0.1407`.
- **`results/ensemble_experiment/`** (same 5 outer folds):
  - Stacking (4 models): ROC-AUC `0.9163 ± 0.0271`, Sensitivity `0.7839`, Brier `0.1152`.
  - Soft Voting (4 models): ROC-AUC `0.9160 ± 0.0257`, Sensitivity `0.7765`, Brier `0.1156`.
- **`results/research_benchmark/calibration_diagnostics.csv`** (pooled OOF diagnostic only, no post-hoc calibration fitted):
  - Logistic Regression pooled OOF Brier `0.1149`, Log Loss `0.3719`; SVM RBF Brier `0.1184`; CatBoost Brier `0.1243`; Random Forest Brier `0.1247`.
- **`results/external_validation/`** (Cleveland-fitted LR & RF, `All 13` vs `Shared 9`):
  - `All 13` LR external ROC-AUC: Hungary `0.8735`, Switzerland `0.7217`, VA Long Beach `0.6855`.
  - `All 13` RF external ROC-AUC: Hungary `0.8917`, Switzerland `0.7837`, VA Long Beach `0.7381`.
  - `Shared 9` improved sensitivity across all 3 sites (e.g., LR VA Long Beach `0.5235 -> 0.7651`) with specificity trade-offs (`0.7647 -> 0.5294`).
- **`results/feature_ablation/`**: 36 evaluations (`A0_All13`..`A5_Shared9` x 2 models x 3 sites).
- **`results/missingness_robustness/`**: `All13_mask_augmented` reduced RF external Brier vs `All13_standard` at all 3 sites (Hungary `0.1394 -> 0.1267`, Switzerland `0.2797 -> 0.1979`, VA Long Beach `0.2571 -> 0.1887`).
- **`results/zero_correction/`**: 12 paired comparisons replacing `chol=0` and `trestbps=0` with `NaN`; improved Brier in all 8 affected site/model/feature-set pairs (max Brier reduction `-0.1402` for Switzerland `All 13` Logistic Regression).
- **`results/external_statistics/`**: 2,000 stratified patient bootstrap CIs + descriptive threshold sweep (`0.10`–`0.90`).
- **`results/explainability/`**: Permutation importance (80/20 split, 30 repeats) for LR and RF.
- **`paper/manuscript.md`**: Complete 544-line markdown draft with 5 preliminary references, `paper/figures/` (7 PNGs), and `paper/tables/` (6 CSVs).

### 3. Findings, Gaps & Unresolved Issues Identified in Phase 0
1. **Broken Legacy Imports**: Commit `12fb2f1` removed `src/models/{__init__,logistic_regression,random_forest,xgboost_model}.py`. Consequently, `app.py`, `src/evaluation.py`, and `src/explainability.py` currently have broken imports. Furthermore, `app.py` executes pre-split `impute_missing()` and trains at startup, violating CardioLens AI non-negotiable rules.
2. **Preprocessing Convention Divergence**: `src/research_benchmark.py` and `src/ensemble_experiment.py` one-hot encode `slope` (and `sex`, `fbs`, `exang`), whereas `src/external_validation.py`, `src/feature_ablation.py`, `src/missingness_robustness.py`, `src/zero_correction.py`, and `src/preprocessing.py` treat `slope` as continuous and `sex`/`fbs`/`exang` as binary. New Phase 1 artifacts must explicitly document and standardize their preprocessor spec without altering archived results.
3. **Missing Scientific Modules**: No leakage-free post-hoc calibration study (`sigmoid`/`isotonic` fitted strictly inside training folds + ECE/slope/intercept) exists yet; no unified multi-model SHAP module or serialized `artifacts/` bundle exists yet.
4. **Environment Inventory**:
   - Available: Python `3.11.9` (`.venv` has `pandas==2.3.3`, `numpy==2.3.3`, `scikit-learn==1.7.2`, `xgboost==3.2.0`, `catboost==1.2.10`, `lightgbm==4.7.0`, `shap==0.51.0`, `plotly==7.1.0`), Node `v26.13.1`, npm `11.20.0`.
   - Missing in `.venv`: `fastapi`, `uvicorn`, `pydantic`, `httpx`, `pytest`, `playwright`.
   - Missing on system PATH: `pnpm`, `pdflatex`, `bibtex` (LaTeX compilation will require a TeX distribution or be flagged if unavailable on host).

## Entry 002 — Phase 1: Repository Audit & Architecture
- **Date**: 2026-11-30
- **Scope**: Recursive inspection of `src/`, `data/`, `results/`, `paper/`, `figures/`, `app.py`, `research_submission_audit.zip`; environment & SHAP Windows compatibility check; modular architecture & non-breaking migration plan.

### Key Findings Added Beyond Phase 0
1. **Top-Level Import Side Effects**: `src/research_benchmark.py`, `src/calibration_diagnostics.py`, and `src/permutation_explainability.py` lack `if __name__ == "__main__":` guards (importing `src.calibration_diagnostics` re-ran its diagnostic plotting cleanly without changing git-tracked files).
2. **Legacy Coursework Leakage & Broken Imports**:
   - `app.py` (line 200) calls `impute_missing()` before `create_train_test_split()` and trains Random Forest on app load.
   - `src/evaluation.py` (line 314) and `src/explainability.py` (lines 248–262) fit `ColumnTransformer` via `prepare_transformed_data()` prior to CV tuning/`cross_val_score`.
   - `app.py`, `src/evaluation.py`, and `src/explainability.py` all fail on import (`ModuleNotFoundError`) due to `src/models/{__init__,logistic_regression,random_forest,xgboost_model}.py` removal in commit `12fb2f1`.
3. **Byte-Identical Duplication**: Verified via SHA-256 that all 6 CSVs in `paper/tables/` and all 7 PNGs in `paper/figures/` are byte-identical to their counterparts in `results/`.
4. **Python & SHAP Compatibility**:
   - Python installations found: `.venv` (`3.11.9`), user `Python311` (`3.11.9`), user `Python312` (`3.12.0`), WindowsApps alias. `py` launcher and WSL2 are not installed (`wsl --status` exited 1).
   - `shap==0.51.0` tested in `.venv`: `TreeExplainer` (Random Forest & XGBoost `3.2.0`) and `LinearExplainer` (Logistic Regression) all succeeded (`exit code 0`), confirming no Windows Code Integrity block on this machine.
5. **Artifacts Created**:
   - [PROJECT_AUDIT.md](PROJECT_AUDIT.md) — Complete inventory, leakage/scientific audit, duplicate check, modular target layout, and non-breaking migration plan.
   - [ARCHITECTURE.md](ARCHITECTURE.md) — Updated with dual-preprocessor awareness, inference/zero-value guard flow, and SHAP fallback strategy.
   - [requirements-cardiolens.txt](requirements-cardiolens.txt) — Additive reproducible environment spec.

### Phase 1 Smoke Test Results
- `python -m compileall -q src/models/research src/*.py`: PASS (`exit 0`).
- `src.models.research.registry.get_models()`: PASS (`['Logistic Regression', 'SVM RBF', 'Random Forest', 'Extra Trees', 'XGBoost', 'CatBoost', 'LightGBM']`).
- Dataset schema & anomaly check: Cleveland `(303, 14)` pos=139 missing=6; Hungary `(294, 14)` pos=106 neg=188 missing=782; Switzerland `(123, 14)` pos=115 neg=8 missing=273 `chol=0`:123; VA Long Beach `(200, 14)` pos=149 neg=51 missing=698 `chol=0`:49 `trestbps=0`:1.
- SHAP `0.51.0` smoke test: RF `TreeExplainer` `(3, 5, 2)`, LR `LinearExplainer` `(3, 5)`, XGBoost `3.2.0` `TreeExplainer` `(3, 5)` — all PASS (`exit 0`).
- Legacy module import check: `src.evaluation`, `src.explainability`, `app` failed with `ModuleNotFoundError` as expected.

## Entry 003 — Phase 3: Reproducible Multi-Model Benchmarking (`benchmark_v2`)
- **Date**: 2026-11-30
- **Scope**: Shared 8-model registry (`src/models/benchmark_registry.py`), model-appropriate fold-internal `ColumnTransformer` preprocessing, 5x3 nested stratified CV on Cleveland (`n = 303`) with separately evaluated calibrated soft-voting ensemble (`src/benchmark_v2.py`), publication figures (`PNG` + `SVG`), full-cohort refit (`artifacts/benchmark_v2/`), and automated verification (`tests/test_benchmark_v2.py`).
- **Preservation**: Zero external cohort inspection (`data/external/*` untouched/unimported); existing `results/research_benchmark/` and `results/ensemble_experiment/` preserved untouched.
- **Prespecified Primary Metric** (recorded in `RESEARCH_PROTOCOL.md` before execution): Mean outer-fold ROC-AUC; PR-AUC defined explicitly as Average Precision (`average_precision_score`).

### Verified Outer-Fold Results (Cleveland, n = 303, 5 outer x 3 inner folds)
1. **MLP Classifier**: ROC-AUC `0.9189 ± 0.0265` (NB 95% CI `[0.8695, 0.9683]`, OOF `0.9120` `[0.8799, 0.9425]`), PR-AUC `0.9160`, F1 `0.8263`, MCC `0.6962`, Brier `0.1156`, fit `3.6810 s/fold`.
2. **Soft Voting (Calibrated)**: ROC-AUC `0.9177 ± 0.0251` (NB 95% CI `[0.8710, 0.9644]`, OOF `0.9156` `[0.8842, 0.9464]`), PR-AUC `0.9146`, F1 `0.8290`, MCC `0.7016`, lowest mean Brier `0.1150`, fit `6.0969 s/fold`.
3. **Logistic Regression**: ROC-AUC `0.9170 ± 0.0255` (NB 95% CI `[0.8695, 0.9646]`), PR-AUC `0.9147`, Specificity `0.9150`, F1 `0.8359`, MCC `0.7161`, Brier `0.1170`, fit `0.3084 s/fold`.
4. **K-Nearest Neighbors**: ROC-AUC `0.9166 ± 0.0225` (NB 95% CI `[0.8748, 0.9585]`), PR-AUC `0.9152`, F1 `0.8324`, MCC `0.7035`, Brier `0.1155`, fit `0.6817 s/fold`.
5. **Support Vector Machine (RBF)**: ROC-AUC `0.9114 ± 0.0279` (NB 95% CI `[0.8594, 0.9634]`), PR-AUC `0.9120`, highest Accuracy `0.8646`, Balanced Accuracy `0.8608`, Sensitivity `0.8127`, F1 `0.8456`, MCC `0.7289`, Brier `0.1155`, fit `0.5195 s/fold`.
6. **Random Forest**: ROC-AUC `0.9089 ± 0.0282`, PR-AUC `0.9087`, F1 `0.8045`, MCC `0.6553`, Brier `0.1285`, fit `4.1740 s/fold`.
7. **XGBoost**: ROC-AUC `0.9012 ± 0.0222`, PR-AUC `0.8954`, F1 `0.8059`, MCC `0.6563`, Brier `0.1276`, fit `1.2146 s/fold`.
8. **Gradient Boosting**: ROC-AUC `0.8966 ± 0.0180`, PR-AUC `0.8934`, F1 `0.7846`, MCC `0.6213`, Brier `0.1343`, fit `1.9458 s/fold`.
9. **Dummy Classifier (prior baseline)**: ROC-AUC `0.5000 ± 0.0000`, PR-AUC `0.4587`, Accuracy `0.5413`, MCC `0.0000`, Brier `0.2483`.

### Tests & Verification
- `.venv\Scripts\python.exe -m unittest -v tests.test_benchmark_v2`: 6/6 tests PASSED (`exit 0`, 2.260s) verifying registry completeness, zero-leakage preprocessing, external-data isolation, Nadeau-Bengio CI widening vs. naive i.i.d. SE, 5 PNG+SVG figure pairs, and SHA-256 + missing-value inference parity across all 9 serialized `artifacts/benchmark_v2/*/pipeline.joblib` bundles.

## Entry 004 — Phase 4: Cross-Cohort Generalization & Feature Robustness (`cross_cohort_v2`)
- **Date**: 2026-11-30
- **Scope**: Exploratory cross-hospital evaluation of frozen Cleveland pipelines (`artifacts/benchmark_v2/`), predefined feature ablation (`F0_All13`–`F4_Shared9`), isolated simulated Cleveland MCAR missingness (`0%`–`70%`), development-only post-hoc calibration (`uncalibrated`, `sigmoid`, `isotonic`), paired ensemble comparisons (2,000-rep bootstrap + McNemar), and age/sex subgroup audit (`src/cross_cohort_metrics.py`, `src/cross_cohort_v2.py` -> `results/cross_cohort_v2/`).
- **Exploratory Framing**: All external results remain explicitly exploratory (previously inspected cohorts); no deployment model or threshold (`0.50`) was selected or tuned on external data.

### Observed Key Findings
1. **Exp A (Frozen External Validation)**: Internal leader `MLP Classifier` (`0.9189` Cleveland CV) suffered severe external drop (zero-corrected ROC-AUC: Hungary `0.8337`, Switzerland `0.6043`, VA Long Beach `0.6461`; Brier `0.1713`–`0.4081`), whereas `Soft Voting (Calibrated)` (`0.8956`, `0.7750`, `0.7177`), `Random Forest` (`0.8979`, `0.7620`, `0.7321`), and `Logistic Regression` (`0.8935`, `0.7478`, `0.7029`) generalized substantially better. Zero-correction (`chol=0`, `trestbps=0 -> NaN`) lowered external FN and Brier in Switzerland and VA Long Beach.
2. **Exp B (Feature Availability `F0`–`F4`)**: Dropping `ca, thal, slope, fbs` (`F4_Shared9`) lowered VA Long Beach false negatives for `Soft Voting (Calibrated)` from `77` (`F0_All13`) to `26` (sensitivity `0.4832 -> 0.8255`, Brier `0.2852 -> 0.1780`) with specificity dropping `0.8431 -> 0.4902`.
3. **Exp C (Simulated Cleveland MCAR Missingness)**: Cleanly separated from external hospitals on Cleveland 5-fold CV. At 70% `auxiliary_mcar`, `All13_mask_augmented` improved Brier over `All13_standard` for LR (`0.1336` vs. `0.1574`) and RF (`0.1462` vs. `0.1737`), whereas MLP degraded (`0.2330` Brier).
4. **Exp D (Development-Only Calibration)**: On Cleveland OOF (`n=303`), inner-CV `sigmoid` scaling improved Brier/ECE/slope for RF (`0.1294 -> 0.1193`, slope `1.6644 -> 1.1529`) and LR (`0.1170 -> 0.1142`, slope `1.4275 -> 1.1949`), whereas `isotonic` overfit small folds (RF log loss `0.4150 -> 0.4961`). Externally, large positive calibration intercepts (`+0.70` to `+3.68`) reflected institutional prevalence shift.
5. **Exp E (Paired Ensemble vs. Baselines)**: `Soft Voting (Calibrated)` significantly outperformed `MLP Classifier` externally across all 3 sites (paired `delta_roc_auc`: `+0.0619` Hungary, `+0.1707` Switzerland, `+0.0716` VA Long Beach) and `Random Forest` on Cleveland OOF (`+0.0104` ROC-AUC, `-0.0135` Brier), while remaining comparable to `Logistic Regression` on Hungary (`+0.0021`, McNemar `p=1.0000`).
6. **Exp F (Subgroup Audit)**: Switzerland Females (`n=10`, 10 pos / 0 neg -> `roc_auc=NaN`), VA Females (`n=6`, 3/3), and Hungary `>60` (`n=9`) flagged `small_sample_flag=True`; Hungary Females (`n=81`, 12 pos) had `0.4167` external sensitivity vs. `0.6064` in Males (`n=213`).

## Entry 005 — Phase 5: Explainable AI and Interpretation (`explainability_v2`)
- **Date**: 2026-11-30
- **Scope**: Reusable modular explainability engine (`src/explainability_v2.py`), held-out 5-fold permutation importance (`n_repeats=30`), analytical OOF SHAP (`LinearExplainer` for Logistic Regression; `TreeExplainer` for Random Forest, XGBoost, Gradient Boosting), explicit `status="unavailable"` for unsupported architectures (`MLP`, `SVM`, `KNN`, `Soft Voting (Calibrated)`, `Dummy`), cross-fold rank stability, cross-cohort attribution comparison, local TP/TN/FN/FP JSON examples, and 5 PNG+SVG figures (`results/explainability_v2/`).
- **Verified Additivity & Consistency**: `max_fold_additivity_error < 1e-6` (`0.00000` rounded) across all 4 supported models over all 303 Cleveland OOF rows; one-hot dummy attributions sum cleanly to all 13 original clinical predictors.
- **Key Findings**:
  1. Top global predictors converged on `ca`, `thal`, `cp`, `oldpeak`, `thalach` (e.g., Logistic Regression `log_odds` mean `|SHAP|`: `ca=0.5509`, `thal=0.4266`, `cp=0.4139`, `oldpeak=0.2880`, `thalach=0.2750`; Random Forest `probability` space: `thal=0.1112`, `cp=0.0878`, `ca=0.0780`).
  2. Global SHAP rankings were far more stable across 5 CV folds (Spearman $\rho = 0.8474$–$0.9489$, Top-3 Jaccard `0.80`–`1.00`) than held-out permutation ROC-AUC drops ($\rho = 0.4231$–$0.6505$).
  3. Cross-cohort attribution audit revealed that median-imputing `ca=0` for ~99% missing external patients induces a constant `-0.552` log-odds offset (`18.00%`–`18.56%` attribution share in LR), explaining the sharp false-negative reductions observed when `ca` is excluded (`Phase 4 Exp B`).
- **Tests**: `.venv\Scripts\python.exe -m unittest -v tests.test_explainability_v2 tests.test_cross_cohort_v2 tests.test_benchmark_v2` -> **16/16 PASSED**.

## Entry 006 — Phase 6: Backend API Development & Serving Artifacts
- **Date**: 2026-11-30
- **Scope**: Packaged 16 SHA-256 checksummed serving artifacts (`All13`, `Shared9`, and inner-CV `sigmoid`-calibrated variants) in `artifacts/api_v1/` via `src/export_api_artifacts.py`; implemented modular FastAPI + Pydantic v2 backend (`backend/app/`) covering all 15 health, model/schema, predict/compare/explain, research, figure, and synthetic demo endpoints; authored `backend/API_DOCS.md` and `backend/IMPLEMENTATION_REPORT.md`.
- **Verified Checks**:
  - `.venv\Scripts\python.exe -m src.export_api_artifacts` -> PASS (`exit 0`, 16 artifacts exported).
  - `.venv\Scripts\python.exe -m compileall -q backend src/export_api_artifacts.py tests` -> PASS (`exit 0`).
  - `.venv\Scripts\python.exe -m unittest -v tests.test_backend_services` -> **8/8 PASSED** (SHA-256 trust verification, clinical range/category errors, explicit non-silent missing/zero handling, `1e-12` parity against offline `.joblib` pipelines, `All13` + `Shared9` SHAP additivity & unavailable status, live CSV/JSON research service parity, path-traversal protection).
- **Environment Blocker**: `fastapi`, `uvicorn`, `pydantic`, and `httpx` are not installed in `.venv` (and cannot be fetched offline inside the sandbox), so live Uvicorn startup and the 3 `TestClient` tests in `tests/test_api_fastapi.py` were skipped cleanly (`OK (skipped=3)`).

## Entry 007 — Phase 7: CardioLens AI Frontend Implementation (`frontend/`)
- **Date**: 2026-11-30
- **Scope**: Built Next.js 15 + TypeScript (`strict: true`) + Tailwind CSS v4 + shadcn-style primitives + GSAP ScrollTrigger + Motion + Recharts web application (`frontend/`) with Midnight Navy (`#060d18`), Slate (`#0c1626`), Teal (`#14b8a6`), and Coral (`#e06c64`) Swiss editorial design system and full `prefers-reduced-motion` support.
- **Implemented Routes & Assets**:
  - `/` (`frontend/src/app/page.tsx`): All 7 landing sections (cinematic hero with SVG cardiac feature topology & explicitly labeled decorative ECG motif, problem framing, sticky clinical data journey `ScrollNarrative`, live API model laboratory preview, 4-cohort external generalization preview, explainability summary, and research/methodology overview).
  - `/predict` (`frontend/src/app/predict/page.tsx`): 4-step clinical input form (`Demographics`, `Clinical Measurements`, `Cardiac Examination Results`, `Advanced Diagnostic Features`) with units, tooltips, explicit null/missing toggles, `chol=0`/`trestbps=0` warnings, synthetic demo presets (`/api/demo-cases`), and local SHAP chart (`LocalShapChart`) or explicit `"unavailable"` notice.
  - `/models` (`frontend/src/app/models/page.tsx`), `/compare` (`frontend/src/app/compare/page.tsx`), `/research` (`frontend/src/app/research/page.tsx`), `/methodology` (`frontend/src/app/methodology/page.tsx`), `/about` (`frontend/src/app/about/page.tsx`), and Playwright E2E suite (`frontend/e2e/cardiolens.spec.ts`).
- **Static Checks**: Verified `frontend/package.json`, `frontend/tsconfig.json` (`strict: true`), all 7 App Router page files, and `0` unresolved `@/` imports (`exit code 0`).
- **Environment Blocker**: `next`, `react`, `gsap`, `motion`, `recharts`, and `@playwright/test` are not cached locally in `%LOCALAPPDATA%\npm-cache` and cannot be installed offline inside the sandbox (`npm install` / `npm run lint` / `tsc` / `npm run build` / Playwright browser verification deferred until `npm install` runs from an online shell).

## Entry 008 — Phase 8: Research Dashboard, Model Comparison Lab & Manifest Integration
- **Date**: 2026-11-30
- **Scope**:
  - Built shared versioned results manifest (`src/build_results_manifest.py` -> `results/manifest.json`, `results_manifest_v2.0`, `model_version: v2.0.0`) cataloging `55` public aggregate artifacts (`32` SVG/PNG figures with captions and plain-language interpretations + CSV/JSON aggregate tables), `1` manuscript asset (`paper/manuscript.md`), and explicitly excluding `7` row-level prediction/simulated CSVs.
  - Extended `backend/app/services/research_service.py` and `backend/app/routers/research.py` with `GET /api/research/manifest`, `GET /api/research/manuscript`, `GET /api/research/download/{artifact_id}` (returning HTTP `403` for excluded row-level prediction files), and live `explainability_overview.highlights` inside `GET /api/research/summary`.
  - Wired `frontend/src/app/page.tsx` Section 6 to live `explainability_overview.highlights` (removing remaining static decimal highlights) and upgraded `frontend/src/app/research/page.tsx` with cohort/model/metric/feature-configuration/zero-mode controls, sortable benchmark tables, 4-cohort comparison (`FourCohortMetricChart`), false-negative comparison (`FalseNegativeComparisonChart`), MCAR vs. natural ablation views, manifest-backed figures with captions & interpretations, manuscript section viewer, and public aggregate download links.
- **Verified Checks**:
  - `.venv\Scripts\python.exe -m src.build_results_manifest` -> PASS (`exit 0`).
  - `.venv\Scripts\python.exe -m compileall -q backend src tests` -> PASS (`exit 0`).
  - `.venv\Scripts\python.exe -m unittest -v tests.test_phase8_integration tests.test_backend_services tests.test_api_fastapi tests.test_explainability_v2 tests.test_cross_cohort_v2 tests.test_benchmark_v2` -> **29 PASSED, 3 SKIPPED** (`exit 0`; `test_api_fastapi` skipped offline pending `fastapi`/`httpx`).
  - Frontend static validator -> PASS (`routes_missing: []`, `bad_imports: []`).
  - Full audit summary written to `VERIFICATION_REPORT_PHASE8.md`.
- **Environment Blocker**: Live FastAPI HTTP `TestClient` (`fastapi`/`httpx`) and frontend build / Playwright E2E (`frontend/node_modules`) remain blocked inside the offline sandbox and require `pip install` + `npm install` from an online shell.

## Entry 009 — Phase 9: Modular Reproducible LaTeX Manuscript, Literature Review & Evidence Traceability
- **Date**: 2026-11-30
- **Scope**:
  - Verified 20 peer-reviewed scholarly references (DOIs/official URLs via scholarly web search covering UCI Heart Disease, Detrano 1989, Mohan 2019, Badawy 2025, TRIPOD+AI 2024, Riley 2020/2021, Cawley & Talbot 2010, Nadeau & Bengio 2003, Van Calster 2019, Niculescu-Mizil & Caruana 2005, Steyerberg 2010, Sperrin 2020, Nijman 2022, Finlayson 2021, XGBoost 2016, scikit-learn 2011, Lundberg & Lee 2017, Lundberg 2020, and Ghassemi 2021) in `paper/references.bib` and `paper/literature_comparison_matrix.md`.
  - Built `paper/research_evidence_matrix.md` mapping RQ1–RQ5 to scripts, `results/` CSV/JSON artifacts, PNG/SVG figures, `paper/tables_v2/*.tex` files, and manuscript sections.
  - Built automated deterministic LaTeX table generator (`src/build_manuscript_tables.py` -> 8 `booktabs` tables + `generated_manifest.json` in `paper/tables_v2/`) and authored modular 21-section manuscript (`paper/main.tex`, `paper/sections/*.tex`) aligned with TRIPOD+AI.
  - Rebuilt `results/manifest.json` via `src.build_results_manifest` (`55` aggregate downloads + `2` manuscript assets: `paper/manuscript.md` and `paper/main.tex`).
- **Verified Checks**:
  - `tests.test_paper_sync` -> **3/3 PASSED** (deterministic builder-to-disk SHA-256 sync, exact CSV value parity, `\input`, `\includegraphics`, `references.bib` citation keys, `\ref`/`\label` resolution, unescaped `&` prose guard, balanced LaTeX environments, all 21 required sections).
  - Full Python verification suite (7 test modules) -> **32 PASSED, 3 SKIPPED** (`exit 0`; `tests.test_api_fastapi` skipped offline pending `fastapi`/`httpx`).
- **Environment Blocker**: Neither `pdflatex`, `xelatex`, `lualatex`, `bibtex`, `biber`, `latexmk`, nor `tectonic` (nor MiKTeX/TeXLive Windows directories) is installed on this host, so PDF compilation (`paper/main.pdf`) remains pending local TeX toolchain availability.

## Entry 010 — Phase 10: Full System Verification, Security Hardening & MVP Release Audit
- **Date**: 2026-11-30
- **Scope**:
  - Hardened `backend/app/config.py` and `backend/app/main.py` with `max_request_bytes = 65536` (`413 Payload Too Large`), `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, and `Cache-Control: no-store` on clinical prediction/explanation endpoints.
  - Updated `.gitignore`, added independent deployment manifests (`backend/Dockerfile`, `frontend/Dockerfile`, `docker-compose.yml`, `.dockerignore`), replaced the legacy root `README.md`, authored `tests/test_phase10_audit.py`, and compiled the honest offline/blocker summary in `FINAL_VERIFICATION_REPORT.md`.
- **Verified Checks**:
  - `.venv\Scripts\python.exe -m compileall -q backend src tests` -> PASS (`exit 0`).
  - Full 8-module `unittest` run (`tests.test_phase10_audit`, `tests.test_paper_sync`, `tests.test_phase8_integration`, `tests.test_backend_services`, `tests.test_api_fastapi`, `tests.test_explainability_v2`, `tests.test_cross_cohort_v2`, `tests.test_benchmark_v2`) -> **36 PASSED, 3 SKIPPED** (`exit 0`).
- **Remaining Blockers**: Live FastAPI HTTP `TestClient` (`fastapi`/`httpx` missing offline), live Next.js build/Playwright browser E2E (`frontend/node_modules` missing offline), and LaTeX PDF compilation (`pdflatex`/`bibtex` not installed on host).







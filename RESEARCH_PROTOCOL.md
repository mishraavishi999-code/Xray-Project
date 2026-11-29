# RESEARCH_PROTOCOL.md — CardioLens AI Experimental & Biostatistical Protocol

## 1. Study Objectives & Research Questions

CardioLens AI investigates classical machine learning classification for binary coronary artery disease presence across multi-hospital tabular cohorts, focusing on:
1. Comparative discrimination and probabilistic error across 7 classical classifiers and 2 ensembles under nested CV.
2. Cross-hospital domain shift from Cleveland to Hungary, Switzerland, and VA Long Beach.
3. Feature availability ablation (`A0`–`A5`) and missingness-augmented training (`All13_mask_augmented`).
4. Physiological data-quality correction (zero-coded `chol` and `trestbps` treated as missing).
5. Post-hoc probability calibration (within-development-cohort only) and local/global SHAP + permutation explainability.

---

## 2. Cohorts & Outcome Definition

| Cohort | Source File | N | Positive (`target=1`) | Negative (`target=0`) | Initially Missing Cells | Role |
|---|---|---:|---:|---:|---:|---|
| Cleveland | `data/heart_cleveland.csv` | 303 | 139 (45.9%) | 164 (54.1%) | 6 (`ca`: 4, `thal`: 2) | Development & internal validation only |
| Hungary | `data/external/processed.hungarian.data` | 294 | 106 (36.1%) | 188 (63.9%) | 782 | External evaluation only |
| Switzerland | `data/external/processed.switzerland.data` | 123 | 115 (93.5%) | 8 (6.5%) | 273 (+123 `chol=0`) | External evaluation only (interpret cautiously: 8 negatives) |
| VA Long Beach | `data/external/processed.va.data` | 200 | 149 (74.5%) | 51 (25.5%) | 698 (+49 `chol=0`, 1 `trestbps=0`) | External evaluation only |
| **Total** | | **920** | **509** | **411** | **1,759** | |

- **Target binarization**: Original UCI `num` (`0` = `<50%` narrowing, `1–4` = `>50%` narrowing) binarized as `0` vs. `>0 -> 1`.
- **Note**: Recorded diagnosis outcome in historical cohorts (1988); not a prospective incidence risk model.

---

## 3. Leakage-Prevention Contract

| Pipeline Step | Permitted Fitting Scope | Forbidden Scope |
|---|---|---|
| Missing-value imputation (`SimpleImputer`) | Training fold / Cleveland training set only | Full Cleveland pre-split, test fold, external cohorts |
| Scaling (`StandardScaler`) | Training fold / Cleveland training set only | Full Cleveland pre-split, test fold, external cohorts |
| One-hot encoding (`OneHotEncoder`) | Training fold / Cleveland training set only | External cohorts |
| Hyperparameter search (`RandomizedSearchCV`) | Inner CV folds inside each outer training fold | Outer test folds, external cohorts |
| Post-hoc calibration (`CalibratedClassifierCV`) | Internal CV on Cleveland training data only | Evaluation fold, pooled OOF predictions, external cohorts |
| Masking augmentation (`All13_mask_augmented`) | Copies generated exclusively from current training fold rows | Validation/test rows, external cohorts |
| Threshold selection (`0.5` prespecified) | Prespecified (`0.5`) or selected strictly via internal CV | External threshold sweeps (descriptive only!) |

---

## 4. Preprocessing Taxonomy Audit (Existing Codebase)

Inspection during Phase 0 identified two distinct preprocessing conventions across existing scripts:
1. **Benchmark convention** (`src/research_benchmark.py`, `src/ensemble_experiment.py`):
   - `CATEGORICAL = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'thal']` (mode-imputed + OneHotEncoded)
   - `CONTINUOUS = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak', 'ca']` (median-imputed + StandardScaled)
2. **External validation convention** (`src/external_validation.py`, `src/feature_ablation.py`, `src/missingness_robustness.py`, `src/zero_correction.py`, and `src/preprocessing.py`):
   - `CATEGORICAL = {'cp', 'restecg', 'thal'}` (mode-imputed + OneHotEncoded)
   - `BINARY = {'sex', 'fbs', 'exang'}` (mode-imputed / passthrough)
   - `CONTINUOUS` = remaining features including `slope` and `ca` (median-imputed + StandardScaled)

**Protocol Decision**:
- Existing archived results in `results/` remain untouched with their exact original provenance.
- New Phase 1–2 calibration, SHAP, and inference-artifact experiments must explicitly record which preprocessor specification they use in `manifest.json` / `experiment_info.json`, and ensure exact schema alignment between Cleveland training and external/live inference.

---

## 5. Phase 3 Protocol: Reproducible Multi-Model Benchmarking (`results/benchmark_v2/` & `artifacts/benchmark_v2/`)

Prespecified prior to executing Phase 3 experiments (never informed by external cohorts):

### 5.1 Primary Model-Selection Metric & Evaluation Definitions
- **Primary Model-Selection Criterion**: **Mean outer-fold ROC-AUC** across the 5 stratified outer folds on Cleveland (`n = 303`).
- **Secondary Calibration Criterion**: **Mean outer-fold Brier score** (lower is better) alongside threshold-dependent metrics evaluated at the prespecified exploratory cutoff `0.50` (never tuned on external data).
- **Explicit PR-AUC Definition**: **Average Precision (`sklearn.metrics.average_precision_score`)**, defined as $\mathrm{AP} = \sum_n (R_n - R_{n-1}) P_n$, where $P_n$ and $R_n$ are precision and recall at threshold $n$. Baseline AP equals the Cleveland positive-class prevalence (`139 / 303 = 0.4587`).
- **Complete Metric Suite**: `roc_auc`, `pr_auc` (Average Precision), `accuracy`, `balanced_accuracy`, `sensitivity` (recall for class 1), `specificity` (`TN / (TN + FP)`), `precision` (PPV), `f1`, `mcc` (Matthews Correlation Coefficient), `brier` (Brier score), `fit_time_sec` (fold inner-search/fit wall time), and `predict_time_sec` / `predict_time_ms_per_sample`.

### 5.2 Shared Model Registry & Model-Appropriate Preprocessing
All candidates share identical outer folds (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`) and inner tuning folds (`StratifiedKFold(n_splits=3, shuffle=True, random_state=42 + fold)`), with `ColumnTransformer` fitted exclusively inside each training fold:
- **Feature Taxonomy (`benchmark_v2` standardized)**:
  - Continuous/ordinal numeric (`6`): `age`, `trestbps`, `chol`, `thalach`, `oldpeak`, `ca` -> `SimpleImputer(strategy='median')` (+ `StandardScaler()` only for scale-sensitive models).
  - Binary (`3`): `sex`, `fbs`, `exang` -> `SimpleImputer(strategy='most_frequent')` (kept as 0/1 numeric indicators without redundant dummy expansion).
  - Nominal categorical (`4`): `cp`, `restecg`, `slope`, `thal` -> `SimpleImputer(strategy='most_frequent')` + `OneHotEncoder(handle_unknown='ignore', sparse_output=False)`.
- **Registered Models (`src/models/benchmark_registry.py`)**:
  1. `Dummy Classifier` (`DummyClassifier(strategy='prior')`, unscaled) — baseline reference.
  2. `Logistic Regression` (`LogisticRegression(max_iter=3000, random_state=42)`, scaled).
  3. `Random Forest` (`RandomForestClassifier(random_state=42, n_jobs=1)`, unscaled).
  4. `Support Vector Machine` (`SVC(kernel='rbf', probability=True, random_state=42)`, scaled — inner Platt scaling inside `SVC`).
  5. `K-Nearest Neighbors` (`KNeighborsClassifier()`, scaled).
  6. `Gradient Boosting` (`GradientBoostingClassifier(random_state=42)`, unscaled).
  7. `XGBoost` (`XGBClassifier(random_state=42, eval_metric='logloss', n_jobs=1)`, unscaled).
  8. `MLP Classifier` (`MLPClassifier(max_iter=1500, early_stopping=True, random_state=42)`, scaled).

### 5.3 Separately Evaluated Soft-Voting Ensemble (`Soft Voting (Calibrated)`)
- Base estimators: `Logistic Regression`, `Random Forest`, `Support Vector Machine`, `XGBoost` (diverse linear, bagging, kernel, and boosting families).
- Probability comparability: Within each outer training fold, each base estimator is wrapped with `CalibratedClassifierCV(cv=3, method='sigmoid')` (using internal CV on the outer training fold only) before equal-weight soft voting (`VotingClassifier(voting='soft')`). Evaluated on the exact same 5 outer folds without touching external cohorts.

### 5.4 Uncertainty Estimation for Correlated CV Folds
Because K=5 CV folds share ~75% of training observations across pairs of folds, treating fold metrics as independent i.i.d. observations underestimates variance. Therefore, `benchmark_v2` reports:
1. **Outer-fold Mean ± SD and Min–Max** (`K = 5`).
2. **Nadeau & Bengio (2003) corrected resampled t-interval (95% CI)**:
   $\mathrm{SE}_{\mathrm{NB}} = s_{\mathrm{folds}} \sqrt{\frac{1}{K} + \frac{n_{\mathrm{test}}}{n_{\mathrm{train}}}}$, using $t_{0.975,\, K-1=4}$ (noting wide bounds with `df = 4`).
3. **Pooled Out-of-Fold Stratified Patient Bootstrap 95% CI** (`2,000` resamples on `n = 303` OOF predictions), explicitly labeled conditional on the OOF predictions.

### 5.5 Final Development-Cohort Refit & Artifact Serialization
After internal nested-CV evaluation is complete, each candidate pipeline (and `Soft Voting (Calibrated)`) is refitted on the complete Cleveland development cohort (`n = 303`) using the exact same inner 3-fold stratified CV tuning protocol (`random_state=42`) and exported to `artifacts/benchmark_v2/` (`pipeline.joblib`, `metadata.json`, `manifest.json`) without ever inspecting external cohorts.

---

## 6. Phase 4 Protocol: Cross-Cohort Generalization & Feature Robustness (`results/cross_cohort_v2/`)

**Exploratory vs. Confirmatory Disclosure**: Because Hungary, Switzerland, and VA Long Beach missing-value rates and zero-coded cholesterol anomalies were previously inspected when formulating `Shared9`, feature-ablation subsets, masking augmentation, and zero-correction rules, **all external evaluations in Phase 4 are explicitly exploratory cross-cohort robustness analyses**, not independent confirmatory validation on untouched unseen cohorts. **No external cohort outcome is used to select deployment models, tune hyperparameters, or optimize decision thresholds** (`threshold = 0.50` prespecified).

### 6.1 Experiment A: External Validation of Frozen Cleveland Pipelines
- Evaluate all 9 frozen pipelines serialized in `artifacts/benchmark_v2/` (trained strictly on Cleveland `n = 303`) independently on Hungary (`n = 294`), Switzerland (`n = 123`), and VA Long Beach (`n = 200`).
- Report metrics under both `raw_external` (original `? -> NaN`) and `zero_corrected_external` (`chol == 0` and `trestbps == 0` recoded as `NaN`, keeping `oldpeak == 0` untouched), with 2,000-resample stratified patient-level bootstrap 95% CIs conditional on the frozen Cleveland pipelines.

### 6.2 Experiment B: Feature Availability Ablation (`F0`–`F4`)
- Evaluated models: `MLP Classifier`, `Soft Voting (Calibrated)`, `Logistic Regression`, `Random Forest`.
- Predefined feature sets fitted strictly on Cleveland (`n = 303`, using Phase 3 `benchmark_registry` preprocessing & 3-fold inner CV without inspecting external outcomes):
  - `F0_All13`: All 13 clinical predictors (reference).
  - `F1_No_ca`: Excludes `ca` (missing 98.98% Hungary, 95.93% Switzerland, 99.00% VA).
  - `F2_No_ca_thal`: Excludes `ca`, `thal` (missing `thal`: 90.48% Hungary, 42.28% Switzerland, 83.00% VA).
  - `F3_No_ca_thal_slope`: Excludes `ca`, `thal`, `slope` (missing `slope`: 64.63% Hungary, 13.82% Switzerland, 51.00% VA).
  - `F4_Shared9`: Excludes `ca`, `thal`, `slope`, `fbs` (shared 9-feature core; `fbs` missing 60.98% in Switzerland).
- Paired bootstrap differences (`delta = F_k - F0_All13`, 2,000 resamples) reported for ROC-AUC, sensitivity, specificity, and Brier score.

### 6.3 Experiment C: Simulated Missingness Robustness (Separated from Natural Hospital Missingness)
- Conducted **exclusively on Cleveland 5-fold outer validation folds (`n = 303`)** with controlled MCAR masking (`p_miss in {0.0, 0.1, 0.2, 0.3, 0.5, 0.7}`, 10 deterministic MCAR seeds per fold) so simulated missingness is isolated from natural cross-hospital confounding.
- Scenarios: `auxiliary_mcar` (masking `{ca, thal, slope, fbs}`) and `clinical_mcar` (masking all non-demographic predictors while keeping `age` and `sex` observed).
- Strategies compared (`Logistic Regression`, `Random Forest`, `MLP Classifier`): `All13_standard`, `Shared9_standard`, and `All13_mask_augmented` (train-fold-only augmentation: `1 intact + 3 masked copies`, `{ca: 0.8, thal: 0.7, slope: 0.5, fbs: 0.2}`).

### 6.4 Experiment D: Model Calibration (Development-Cohort Fitted Only)
- Methods: `uncalibrated`, `sigmoid` (Platt scaling), and `isotonic`, fitted via 3-fold `CalibratedClassifierCV` strictly inside Cleveland training folds (internal 5-fold outer CV) and on Cleveland `n = 303` only (frozen external evaluation).
- Models: `Logistic Regression`, `Random Forest`, `MLP Classifier`, `Support Vector Machine`, `XGBoost`.
- Metrics: `brier`, `log_loss`, 10-bin Expected Calibration Error (`ece`), plus MLE logistic recalibration `cal_intercept` ($\alpha$) and `cal_slope` ($\beta$) where both classes have $\ge 5$ observations and non-degenerate variance (marked `NaN` when non-estimable).

### 6.5 Experiment E: Paired Ensemble vs. Strongest Individual Baselines
- Compares `Soft Voting (Calibrated)` against `MLP Classifier`, `Logistic Regression`, `Support Vector Machine`, and `Random Forest` using paired predictions on Cleveland OOF (`n = 303`) and zero-corrected external cohorts (2,000-resample paired stratified bootstrap 95% CIs + McNemar test at `threshold = 0.50`).

### 6.6 Experiment F: Age & Recorded-Sex Subgroup Audit
- Evaluates `MLP Classifier`, `Soft Voting (Calibrated)`, `Logistic Regression`, and `Random Forest` across `sex` (`Female`, `Male`) and `age` (`<50`, `50-60`, `>60`) in Cleveland OOF and external hospitals (zero-corrected), flagging `n < 20` or `min(pos, neg) < 5` (`small_sample_flag = True`) and suppressing undefined metrics/CIs.

---

## 7. Planned SHAP Explainability Extension (`results/shap_analysis/`)
- Leakage-free global/local/subgroup `TreeExplainer` + `LinearExplainer` analyses for `All13`, `Shared9`, and `All13_mask_augmented` pipelines.

---

## 8. Exploratory vs. Confirmatory Labeling Policy

Because external hospitals (Hungary, Switzerland, VA Long Beach) were inspected during prior ablation, masking, and zero-audit design:
- `All13` vs. `Shared9` comparisons, `A0`–`A5` ablation, `All13_mask_augmented` masking rates, `chol=0`/`trestbps=0` corrections, and `external_statistics.py` bootstrap CIs are all labeled **exploratory** in both the web UI and `paper/main.tex`.
- Conditional bootstrap 95% CIs reflect patient resampling uncertainty conditional on fixed Cleveland-fitted models, not training-sample or site-sampling uncertainty.
- No clinical threshold optimization on external hospitals is permitted; `threshold = 0.5` is the prespecified reference, with threshold sweeps presented strictly as descriptive sensitivity curves.

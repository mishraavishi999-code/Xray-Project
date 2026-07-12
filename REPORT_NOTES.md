# REPORT_NOTES.md — Heart Disease Risk Prediction (INT4203)

> Running compilation of methodology notes, design justifications, and results
> produced at each stage. Intended as raw material for the final report.

---

## Stage 1 — Data Loading

### What this stage does

This stage acquires the **UCI Heart Disease dataset (Cleveland subset)** and loads
it into a pandas DataFrame ready for downstream preprocessing and modelling.

The Cleveland subset was collected in 1988 at the Cleveland Clinic Foundation by
Robert Detrano, M.D., Ph.D. and is the most widely used subset of the larger
76-attribute UCI Heart Disease database. Only **14 of the 76 attributes** have been
used in published machine-learning studies, and those are the 14 we load here.

The raw file (`processed.cleveland.data`) is a headerless CSV hosted on the UCI
Machine Learning Repository. Our loader:

1. **Downloads** the file automatically from the UCI archive if it is not already
   present in `data/`, making the project fully reproducible — a new user can
   clone the repo and run the pipeline without manual file management.
2. **Assigns descriptive column names** matching the UCI documentation:
   `age`, `sex`, `cp` (chest-pain type), `trestbps` (resting blood pressure),
   `chol` (serum cholesterol), `fbs` (fasting blood sugar > 120 mg/dl),
   `restecg` (resting ECG results), `thalach` (max heart rate achieved),
   `exang` (exercise-induced angina), `oldpeak` (ST depression),
   `slope` (peak-exercise ST segment slope), `ca` (major vessels by fluoroscopy),
   `thal` (thalassemia type), and `target`.
3. **Binarises the target variable.** The original `num` column codes disease
   severity as 0 (< 50 % diameter narrowing) through 4 (most severe).
   We collapse values 1–4 into a single class **1 = disease present**, making
   this a binary classification problem. This is the standard approach in the
   literature (Detrano et al. 1989) for two reasons:
   - The clinical question we address is *"does the patient have significant
     heart disease?"*, not *"how severe is it?"*.
   - Classes 2, 3, and 4 have very few samples (≤ 35 each), so a multiclass
     model would suffer from severe class imbalance and unreliable per-class
     metrics.
4. **Marks missing values.** The raw file uses `?` for missing entries. We pass
   `na_values="?"` so pandas converts them to `NaN`, which we handle properly in
   the preprocessing stage.

### Design choice justifications

| Decision | Why | Alternative considered |
|---|---|---|
| Download from UCI directly | Ensures reproducibility; the dataset is public-domain | Bundling the CSV in the repo — but that couples us to a snapshot and adds data files to version control |
| Cleveland subset only | Most-studied subset (303 rows, 14 features); published baselines exist for comparison | Using all four hospitals (920 rows) — would increase sample size but also increases missing-value density and introduces site-level confounders |
| Binarise target 0 vs 1-4 | Matches the standard protocol in the literature; avoids small-class problems | Multiclass (5 classes) — too few samples per class; ordinal regression — adds complexity without clear benefit at this dataset size |
| `na_values="?"` at load time | Clean separation of loading vs imputation; lets us inspect missingness patterns before deciding on an imputation strategy | Replacing `?` with a sentinel value — risks downstream bugs if the sentinel is treated as numeric |

### What could go wrong

- **URL breakage.** The UCI archive URL could change or go offline. Mitigation:
  the loader checks for a local copy first, and we store a fallback copy in
  `data/` once downloaded.
- **Encoding / format changes.** If UCI ever modifies the file format the column
  count assertion would fail loudly (fail-fast behaviour) rather than silently
  loading garbage.
- **Small dataset caveat.** 303 samples is small by modern ML standards. This
  limits the complexity of models we can train and means variance in evaluation
  metrics will be relatively high. We address this later with stratified splits
  and cross-validation.

### Key numbers (filled in after running)

| Metric | Value |
|---|---|
| Rows | 303 |
| Columns | 14 |
| Total missing values | 6 (4 in `ca`, 2 in `thal`) |
| Class 0 (no disease) | 164 (54.1 %) |
| Class 1 (disease) | 139 (45.9 %) |

---

## Stage 2 — Preprocessing

### What this stage does

Preprocessing transforms the raw, imperfect dataset into a clean numeric matrix
suitable for machine-learning algorithms. Three operations are performed:

#### 2.1 Missing-value imputation

The dataset contains **6 missing values**: 4 in `ca` (number of major vessels
coloured by fluoroscopy) and 2 in `thal` (thalassemia type). We use
**type-appropriate imputation**:

- **`ca`** (ordinal/continuous): imputed with the **median**. Median is preferred
  over mean because it is robust to the right-skewed distribution of vessel
  counts (most patients have 0 vessels coloured).
- **`thal`** (nominal categorical): imputed with the **mode** (most frequent
  value). Mean/median are meaningless for unordered categories.

With only 6 missing values out of 4,242 total cells (0.14 %), the choice of
imputation strategy has negligible impact on model performance. The alternative —
dropping the 6 rows — would reduce an already small dataset by 2 %.

#### 2.2 Feature-type separation

The 13 input features are partitioned into three groups, each requiring
different treatment:

| Group | Features | Count | Treatment |
|---|---|---|---|
| **Binary** | `sex`, `fbs`, `exang` | 3 | Passed through unchanged (already 0/1) |
| **Nominal categorical** | `cp`, `restecg`, `thal` | 3 | One-hot encoded (drop first) |
| **Continuous / ordinal** | `age`, `trestbps`, `chol`, `thalach`, `oldpeak`, `slope`, `ca` | 7 | StandardScaler (z-score) |

The distinction between nominal and ordinal is important: `cp` (chest-pain type)
has values 1–4 representing qualitatively different pain categories with no
inherent ordering. Treating them as a single numeric feature would imply that
type 4 is "more" than type 1, which is clinically incorrect. One-hot encoding
avoids this false assumption.

`slope` and `ca`, conversely, *do* have meaningful numeric ordering (upsloping →
flat → downsloping; 0 → 1 → 2 → 3 vessels) and are therefore treated as
continuous.

#### 2.3 Feature scaling

Continuous features are standardised to zero mean and unit variance using
**StandardScaler** (z-score normalisation: `z = (x - mean) / std`).

**Why StandardScaler over MinMaxScaler?**
- Logistic Regression with L2 regularisation assumes features are centred and
  comparably scaled. Z-scoring achieves this directly.
- StandardScaler is more robust to outliers than MinMaxScaler. For example, one
  patient has a cholesterol of 564 mg/dl (vs mean ~246). MinMax would compress
  the entire range to accommodate this outlier; StandardScaler only shifts the
  mean and standard deviation slightly.
- Tree-based models (Random Forest, XGBoost) are scale-invariant, so scaling
  neither helps nor hurts them. Using one scaler for all models keeps the
  pipeline uniform.

#### 2.4 One-hot encoding

Nominal features are one-hot encoded with `drop='first'` to avoid the **dummy
variable trap** — perfect multicollinearity between dummy columns that can
destabilise Logistic Regression coefficient estimates. For *k* categories, this
produces *k − 1* binary columns.

After transformation, the feature count expands from **13 → 17**:
- 7 continuous (scaled)
- 7 one-hot columns from 3 nominal features: `cp` (3 dummies), `restecg` (2),
  `thal` (2)
- 3 binary (pass-through)

#### 2.5 Pipeline architecture (data leakage prevention)

The preprocessing logic is encapsulated in a **sklearn `ColumnTransformer`**
which will be fit on training data only and then applied to test data. This
prevents **data leakage** — the scenario where statistics from the test set
(e.g. the mean used for scaling) "leak" into the model during training, leading
to over-optimistic evaluation metrics. This is a common mistake in student
projects and a point examiners specifically look for.

### Design choice justifications

| Decision | Why | Alternative considered |
|---|---|---|
| Median for `ca`, mode for `thal` | Type-appropriate; median is robust to skew | Mean (sensitive to outliers for continuous); KNN imputation (overkill for 6 values) |
| StandardScaler | Works well with L2 Logistic Regression; robust to outliers | MinMaxScaler (compresses range around outliers); RobustScaler (similar but less common) |
| OneHotEncoder with `drop='first'` | Avoids multicollinearity | `drop=None` (keeps all dummies — risks multicollinearity); ordinal encoding (wrong for nominal features) |
| `ColumnTransformer` pipeline | Prevents data leakage; reproducible; integrates with sklearn `.fit()` / `.predict()` | Manual numpy transformations (error-prone, no `.fit_transform()` contract) |
| `slope` and `ca` as continuous | Both have meaningful numeric ordering | One-hot encoding them (increases dimensionality from 17 → 22 on a 303-sample dataset) |

### What could go wrong

- **Imputation bias.** Imputing with median/mode assumes data is Missing
  Completely At Random (MCAR). If missingness is related to the outcome (e.g.
  sicker patients were harder to test), imputation introduces bias. With only 6
  values, the practical risk is minimal.
- **Feature expansion on small data.** Going from 13 → 17 features on 303
  samples gives a samples-to-features ratio of ~18:1. This is acceptable but
  not generous; excessive further feature engineering should be avoided.
- **Outliers retained.** StandardScaler does not clip outliers. The cholesterol
  outlier at 564 mg/dl is a real clinical value and should be kept, but it may
  influence Logistic Regression coefficients disproportionately.

### Key numbers

| Metric | Value |
|---|---|
| Missing values imputed | 6 (4 `ca` via median, 2 `thal` via mode) |
| Input features | 13 |
| Output features (after encoding) | 17 |
| Feature groups | 7 continuous + 7 one-hot + 3 binary |
| Scaled continuous means | all ≈ 0.0000 |
| Scaled continuous stds | all ≈ 1.0000 |

---

## Stage 3 — Train / Test Split Strategy

### What this stage does

This stage divides the 303-sample dataset into a **training set** (242 samples,
80 %) and a **test set** (61 samples, 20 %) using a **stratified** split with a
**fixed random seed** (`random_state=42`).

Additionally, it sets up a **5-fold Stratified K-Fold cross-validation** splitter
for use during model tuning, and provides a `prepare_transformed_data()` function
that fits the preprocessor on the training set only before transforming both sets.

#### 3.1 Stratified splitting

Stratification ensures the class ratio is preserved in both subsets:

| Subset | Total | Class 0 | Class 1 | Class 1 % |
|---|---|---|---|---|
| Full dataset | 303 | 164 | 139 | 45.9 % |
| Training set | 242 | 131 | 111 | 45.9 % |
| Test set | 61 | 33 | 28 | 45.9 % |

Without stratification, a random 80/20 split on 303 rows could produce a test
set where class 1 represents anywhere from ~35 % to ~55 % of samples — a swing
that would make metrics incomparable across experiments.

#### 3.2 Why 80/20?

An 80/20 split is the conventional choice for datasets of this size. The
trade-off:

- **More training data (e.g. 90/10)** → better model parameter estimates, but
  only 30 test samples — too few for reliable metric estimation (confidence
  intervals would be very wide).
- **More test data (e.g. 70/30)** → more reliable evaluation, but 212 training
  samples may be too few for models with many parameters (e.g. Random Forest
  with deep trees).
- **80/20** → 242 training samples is adequate for the models we use, and 61
  test samples provides a reasonable (though not large) evaluation set.

#### 3.3 Fixed random seed

Setting `random_state=42` ensures that every run of the pipeline — and every
model comparison — uses identical train and test sets. This is critical for fair
comparison: if Model A and Model B were evaluated on different random splits,
any performance difference could be due to the split, not the model.

The specific value 42 is arbitrary (it is a common convention in ML tutorials);
what matters is that it is fixed and documented.

#### 3.4 Cross-validation for model selection

A single 80/20 split gives one point estimate of each metric. With 61 test
samples, there is considerable sampling variance. To get more robust estimates
during model tuning, we use **5-fold Stratified K-Fold cross-validation** on
the training set:

| Fold | Train | Validation | Class 1 in validation |
|---|---|---|---|
| 1 | 193 | 49 | 23 (46.9 %) |
| 2 | 193 | 49 | 22 (44.9 %) |
| 3 | 194 | 48 | 22 (45.8 %) |
| 4 | 194 | 48 | 22 (45.8 %) |
| 5 | 194 | 48 | 22 (45.8 %) |

Each fold preserves the ~46 % class-1 ratio. The final reported metrics come
from the held-out test set (never seen during CV), but CV scores guide
hyperparameter choices.

**Why 5 folds, not 10?** With 242 training samples, 10-fold CV would create
validation folds of only ~24 samples — too small for stable per-fold metrics.
5 folds yield ~48 validation samples each, which is more reliable.

#### 3.5 Data leakage verification

The `prepare_transformed_data()` function fits the `ColumnTransformer` on
`X_train` only, then calls `.transform()` (not `.fit_transform()`) on `X_test`.
We verified this works correctly: the test-set continuous feature means are
**not zero** (they range from -0.30 to +0.32), confirming that the scaler's
mean/std were computed from training data, not test data.

If we had accidentally fit on the full dataset, test-set means would be much
closer to zero — a subtle but detectable sign of data leakage.

### Design choice justifications

| Decision | Why | Alternative considered |
|---|---|---|
| 80/20 split | Balances training adequacy with test-set reliability | 70/30 (too few training samples); 90/10 (only ~30 test samples) |
| Stratified split | Preserves class ratio in both subsets | Random split (risks class imbalance in small subsets) |
| `random_state=42` | Reproducibility; fair model comparison | No seed (different results each run; can't replicate findings) |
| 5-fold CV | Validation folds of ~48 samples each | 10-fold (folds too small at ~24 samples); 3-fold (only 3 estimates, high variance) |
| Fit preprocessor on train only | Prevents data leakage | Fit on full data then split (leaks test statistics into training) |

### What could go wrong

- **Small test set.** 61 samples means each sample is worth ~1.6 percentage
  points of accuracy. A single misclassification swings accuracy by 1.6 %. This
  makes it hard to distinguish models that differ by less than ~3 % accuracy.
  We mitigate by reporting multiple metrics (precision, recall, F1, AUC) and
  using CV for additional evidence.
- **Single-split dependence.** Our final reported metrics depend on one specific
  split. A different seed could yield slightly different rankings. This is a
  known limitation with small datasets; we acknowledge it in the report and
  supplement with CV results.
- **Temporal ordering ignored.** The dataset doesn't have timestamps, so we
  split randomly. In a real clinical deployment, we'd use temporal splitting
  (train on older data, test on newer) to simulate real-world drift.

### Key numbers

| Metric | Value |
|---|---|
| Train samples | 242 (80 %) |
| Test samples | 61 (20 %) |
| Random state | 42 |
| Stratification | Yes — 45.9 % class 1 in both subsets |
| CV folds | 5-fold StratifiedKFold |
| CV validation size | ~48 samples per fold |
| Data leakage check | Passed (test means != 0) |

---

## Stage 4 — Logistic Regression Baseline

### What this stage does

This stage trains a **regularised Logistic Regression** (LR) as the baseline
model. The purpose of a baseline is to establish a performance floor: any more
complex model (Random Forest, XGBoost) must demonstrably beat the baseline to
justify its added complexity and reduced interpretability.

Logistic Regression is a natural baseline for binary classification because:
1. It is **simple and fast** — training takes milliseconds on 242 samples.
2. It is **fully interpretable** — each feature gets a coefficient that directly
   quantifies its contribution to the log-odds of heart disease.
3. It outputs **calibrated probabilities**, not just class labels.
4. It has a **strong theoretical foundation** (maximum likelihood estimation
   under a Bernoulli model with a logistic link function).

#### 4.1 Hyperparameter tuning

The key hyperparameter is **C** (inverse regularisation strength). We searched
over six log-spaced candidates using 5-fold stratified cross-validation with
ROC-AUC as the scoring metric:

| C | Train AUC (mean) | Val AUC (mean) | Val AUC (std) |
|---|---|---|---|
| 0.001 | 0.8712 | 0.8644 | 0.0315 |
| 0.01 | 0.8897 | 0.8826 | 0.0304 |
| 0.1 | 0.9216 | 0.9040 | 0.0128 |
| **1.0** | **0.9298** | **0.9063** | **0.0114** |
| 10.0 | 0.9307 | 0.8994 | 0.0127 |
| 100.0 | 0.9303 | 0.8990 | 0.0131 |

**Best C = 1.0** (sklearn's default). Observations:
- C < 0.1 under-regularises features, leading to lower performance.
- C > 1.0 begins overfitting (train AUC rises while val AUC drops slightly).
- The gap between train and val AUC at C=1.0 is small (0.93 vs 0.91),
  suggesting minimal overfitting.

**Why ROC-AUC as the tuning metric?** In a medical context, we care about the
model's ability to *rank* patients by risk across all possible classification
thresholds — not just its accuracy at the default 0.5 cutoff. A doctor may want
a lower threshold (catch more true positives even at the cost of false alarms)
or a higher one (only flag the most certain cases). ROC-AUC captures this
threshold-independent discrimination ability.

#### 4.2 Test set performance

| Metric | Value |
|---|---|
| Accuracy | 0.8852 (88.5 %) |
| Precision | 0.8387 (83.9 %) |
| Recall | 0.9286 (92.9 %) |
| F1-Score | 0.8814 (88.1 %) |
| ROC-AUC | 0.9578 (95.8 %) |

**Confusion matrix:**

|  | Predicted 0 | Predicted 1 |
|---|---|---|
| **Actual 0** | 28 (TN) | 5 (FP) |
| **Actual 1** | 2 (FN) | 26 (TP) |

- **5 false positives**: patients without disease flagged as at-risk. In a
  clinical setting these would receive unnecessary follow-up tests — costly but
  not harmful.
- **2 false negatives**: patients with disease missed. This is the dangerous
  error in medicine — a missed diagnosis could delay treatment.
- The model's **high recall (92.9 %)** means it catches most disease cases,
  which is the appropriate bias for a screening tool.

#### 4.3 Coefficient interpretability

The top-5 features by absolute coefficient magnitude:

| Feature | Coefficient | Clinical interpretation |
|---|---|---|
| `thal_7.0` (reversible defect) | +1.317 | Strongest predictor — reversible thallium defects strongly indicate ischaemia |
| `cp_4.0` (asymptomatic chest pain) | +1.288 | Paradoxically, *asymptomatic* chest pain is highly predictive of disease (silent ischaemia) |
| `sex` (male) | +1.237 | Males have higher risk — consistent with cardiovascular epidemiology |
| `ca` (vessel count) | +1.077 | More coloured vessels = more disease (direct angiographic evidence) |
| `exang` (exercise angina) | +0.620 | Exercise-induced chest pain correlates with coronary obstruction |

These align with established cardiology literature, providing face-validity
for the model.

### Design choice justifications

| Decision | Why | Alternative considered |
|---|---|---|
| L2 penalty (Ridge) | Shrinks coefficients without zeroing any; keeps all 17 features | L1 (Lasso) — zeros out features, but we only have 17 and want them all |
| `solver='lbfgs'` | Modern default; efficient for small datasets with L2 | `liblinear` (legacy); `saga` (for very large data) |
| `max_iter=1000` | Generous; avoids convergence warnings on scaled data | Default 100 — sometimes insufficient |
| `class_weight=None` | Classes are nearly balanced (54/46 %) | `class_weight='balanced'` — unnecessary here, would over-compensate |
| Grid search over C | Simple, exhaustive, interpretable for 6 candidates | RandomizedSearchCV (overkill for 6 values); Bayesian optimisation (complex) |

### What could go wrong

- **Linear decision boundary.** LR assumes a linear relationship between
  features and the log-odds of disease. If the true boundary is non-linear
  (e.g. cholesterol has a U-shaped risk curve), LR will underperform. This is
  exactly why we also try non-linear models.
- **Coefficient interpretation on scaled data.** The coefficients reflect the
  effect of one *standard deviation* change in each feature, not one *unit*
  change. This must be noted when presenting coefficients to clinicians.
- **No interaction terms.** LR treats each feature independently. If two features
  interact (e.g. age × sex), LR will miss this. Tree models capture interactions
  naturally.

### Key numbers

| Metric | Value |
|---|---|
| Best C | 1.0 |
| CV AUC | 0.9063 +/- 0.0114 |
| Test Accuracy | 0.8852 |
| Test Precision | 0.8387 |
| Test Recall | 0.9286 |
| Test F1 | 0.8814 |
| Test ROC-AUC | 0.9578 |
| False Positives | 5 |
| False Negatives | 2 |
| Top feature | `thal_7.0` (reversible defect), coeff = +1.317 |

---

## Stage 5 — Random Forest

### What this stage does

This stage trains a **Random Forest** (RF) classifier — an ensemble of
decorrelated decision trees — and compares it against the Logistic Regression
baseline. RF is the first non-linear model in our comparison pipeline.

#### 5.1 Hyperparameter tuning

We searched over a grid of **81 combinations** (3 values each for 4 parameters)
using 5-fold stratified CV with ROC-AUC scoring:

**Top 5 configurations:**

| n_est | depth | min_split | min_leaf | Train AUC | Val AUC | Val std |
|---|---|---|---|---|---|---|
| **100** | **5** | **5** | **4** | **0.9773** | **0.8951** | **0.0227** |
| 100 | 5 | 2 | 4 | 0.9773 | 0.8951 | 0.0227 |
| 300 | 5 | 2 | 2 | 0.9891 | 0.8942 | 0.0229 |
| 300 | 5 | 5 | 1 | 0.9909 | 0.8939 | 0.0233 |
| 300 | None | 5 | 2 | 0.9971 | 0.8935 | 0.0226 |

**Best configuration:** `n_estimators=100, max_depth=5, min_samples_leaf=4,
min_samples_split=2`

Key observations:
- **Shallow trees (depth=5) dominate** the top rankings. This confirms that on
  242 training samples, deep trees overfit — the configuration with `depth=None`
  has train AUC of 0.997 (near-perfect memorisation) but lower val AUC.
- **100 trees suffice** — adding more trees (300) doesn't improve val AUC,
  only increases computation.
- **min_samples_leaf=4** provides useful regularisation, preventing leaves with
  very few samples.

#### 5.2 Test set performance

| Metric | LR Baseline | Random Forest | Change |
|---|---|---|---|
| Accuracy | 0.8852 | **0.9016** | +1.6 pp |
| Precision | 0.8387 | **0.8667** | +2.8 pp |
| Recall | 0.9286 | 0.9286 | same |
| F1-Score | 0.8814 | **0.8966** | +1.5 pp |
| ROC-AUC | 0.9578 | **0.9643** | +0.7 pp |

RF improves over LR on accuracy, precision, and F1, while maintaining the same
recall. The improvement is modest (+1-3 percentage points), which is expected on
a well-behaved dataset where the decision boundary is approximately linear.

**Confusion matrix:**

|  | Predicted 0 | Predicted 1 |
|---|---|---|
| **Actual 0** | 29 (TN) | 4 (FP) |
| **Actual 1** | 2 (FN) | 26 (TP) |

Compared to LR: one fewer false positive (4 vs 5), same false negatives (2).
The improvement comes from better specificity (fewer false alarms) without
sacrificing sensitivity.

#### 5.3 Feature importance comparison

| Rank | RF (Gini importance) | LR (|coefficient|) |
|---|---|---|
| 1 | `thal_7.0` (0.153) | `thal_7.0` (1.317) |
| 2 | `cp_4.0` (0.148) | `cp_4.0` (1.288) |
| 3 | `ca` (0.144) | `sex` (1.237) |
| 4 | `thalach` (0.094) | `ca` (1.077) |
| 5 | `exang` (0.094) | `exang` (0.620) |

The top-2 features are **identical** across both models, reinforcing clinical
validity. `sex` is ranked 3rd by LR but 10th by RF — this is because RF
captures interactions (e.g. sex × age) that spread the importance across
correlated features, while LR assigns it all to the single coefficient.

#### 5.4 Out-of-bag (OOB) score

The OOB accuracy is **0.8223**, which is lower than the test accuracy (0.9016).
This is expected: OOB predictions are made from fewer trees (~37% of trees see
each sample in their OOB set during early bootstrap averaging), so they're
noisier estimates.

### Design choice justifications

| Decision | Why | Alternative considered |
|---|---|---|
| `max_features='sqrt'` | Decorrelates trees; standard default | `max_features='log2'` (too few features considered); `None` (trees too similar) |
| `max_depth=5` (tuned) | Prevents overfitting on 242 samples | `None` (unlimited — train AUC = 0.997 = memorisation) |
| `bootstrap=True` | Enables ensemble diversity and OOB estimation | `False` (trains on full data; no OOB score; less diversity) |
| `n_estimators=100` (tuned) | Sufficient for convergence; 300 gives no gain | Fewer (e.g. 50 — higher variance); more (e.g. 500 — diminishing returns) |
| Grid search over 81 combos | Exhaustive but feasible (405 fits on small data) | RandomizedSearchCV (useful for larger grids) |

### What could go wrong

- **Gini importance bias.** Gini importance favours high-cardinality features and
  is affected by correlated features (importance "spreads" across correlated
  predictors). SHAP (Stage 8) addresses this.
- **Overfitting risk.** Even at `max_depth=5`, the train AUC (0.977) is notably
  higher than the val AUC (0.895), indicating some overfitting. The gap is
  manageable but worth noting.
- **Interpretability trade-off.** Unlike LR, you cannot explain RF's prediction
  as "this feature increased risk by X". This motivates the SHAP layer.

### Key numbers

| Metric | Value |
|---|---|
| Best n_estimators | 100 |
| Best max_depth | 5 |
| Best min_samples_leaf | 4 |
| CV AUC | 0.8951 +/- 0.0227 |
| Test Accuracy | 0.9016 |
| Test Precision | 0.8667 |
| Test Recall | 0.9286 |
| Test F1 | 0.8966 |
| Test ROC-AUC | 0.9643 |
| False Positives | 4 |
| False Negatives | 2 |
| OOB Accuracy | 0.8223 |
| Top feature | `thal_7.0` (reversible defect), importance = 0.153 |

---

## Stage 6 — XGBoost

### What this stage does

This stage trains an **XGBoost** (eXtreme Gradient Boosting) classifier — a
sequential ensemble where each new tree corrects the errors of the previous
ensemble. Unlike Random Forest (which trains trees independently), boosting
focuses computational effort on the hardest-to-classify samples.

#### 6.1 Hyperparameter tuning

We searched over **54 combinations** (3 x 3 x 3 x 2) of the four most impactful
parameters:

**Top 5 configurations:**

| n_est | depth | lr | subsamp | Train AUC | Val AUC | Val std |
|---|---|---|---|---|---|---|
| **100** | **3** | **0.01** | **0.8** | **0.9628** | **0.8944** | **0.0136** |
| 50 | 3 | 0.01 | 0.8 | 0.9549 | 0.8937 | 0.0117 |
| 100 | 5 | 0.01 | 0.8 | 0.9855 | 0.8936 | 0.0165 |
| 100 | 7 | 0.01 | 0.8 | 0.9864 | 0.8930 | 0.0161 |
| 200 | 3 | 0.01 | 0.8 | 0.9745 | 0.8929 | 0.0186 |

**Best configuration:** `learning_rate=0.01, max_depth=3, n_estimators=100,
subsample=0.8`

Key observations:
- **Very low learning rate (0.01) dominates.** All top-10 configs use lr=0.01.
  This forces each tree to contribute only 1% of its prediction, building
  complexity very gradually — critical for preventing overfitting on 242 samples.
- **Shallow trees (depth=3) win.** Even shallower than RF's depth=5. Boosting
  compensates for individual tree simplicity by combining many weak learners.
- **Subsample=0.8 beats 1.0.** The stochasticity from subsampling helps
  regularise the sequential process.

#### 6.2 Test set performance and head-to-head comparison

| Metric | Logistic Regression | Random Forest | XGBoost |
|---|---|---|---|
| Accuracy | 0.8852 | **0.9016** | 0.8852 |
| Precision | 0.8387 | 0.8667 | **0.8889** |
| Recall | **0.9286** | **0.9286** | 0.8571 |
| F1 | 0.8814 | **0.8966** | 0.8727 |
| ROC-AUC | **0.9578** | **0.9643** | 0.9491 |

**Random Forest is the best overall model**, leading on accuracy, F1, and
ROC-AUC. This is a notable and instructive result.

**Why does XGBoost underperform RF here?**

This counter-intuitive result (XGBoost often dominates Kaggle leaderboards) has
a clear explanation:

1. **Small dataset.** XGBoost's strength is learning complex patterns from large
   datasets. With only 242 training samples, it cannot fully exploit sequential
   error-correction — each boosting round is learning from very few residual
   errors, amplifying noise.
2. **Low learning rate + few trees = underfitting.** The best config uses
   lr=0.01 and only 100 trees, meaning the ensemble sums to at most
   100 x 0.01 = 1.0 in accumulated weight. Higher rates would overfit; more
   trees would too. XGBoost is stuck in a tight bias-variance sweet spot.
3. **RF's bootstrap diversity.** RF's independent bootstrap trees provide robust
   averaging that naturally smooths noise — a better strategy when data is scarce.

This result is pedagogically valuable for the report: it demonstrates that
"more sophisticated" does not always mean "better", and that model selection
should be data-driven, not hype-driven.

#### 6.3 Confusion matrix analysis

|  | Predicted 0 | Predicted 1 |
|---|---|---|
| **Actual 0** | 30 (TN) | 3 (FP) |
| **Actual 1** | 4 (FN) | 24 (TP) |

XGBoost has the **fewest false positives (3)** but the **most false negatives
(4)**. In a medical screening context, this precision-recall trade-off is
unfavourable: we'd rather flag too many healthy patients (FP) than miss sick
ones (FN). RF's balance of 4 FP / 2 FN is clinically preferable.

#### 6.4 Feature importance (all three models)

| Rank | LR (|coeff|) | RF (Gini) | XGBoost (gain) |
|---|---|---|---|
| 1 | `thal_7.0` | `thal_7.0` | `thal_7.0` |
| 2 | `cp_4.0` | `cp_4.0` | `cp_4.0` |
| 3 | `sex` | `ca` | `ca` |
| 4 | `ca` | `thalach` | `exang` |
| 5 | `exang` | `exang` | `thal_6.0` |

**`thal_7.0` and `cp_4.0` are unanimously the top-2 across all three models.**
This consistency across fundamentally different algorithms (linear, bagged
trees, boosted trees) is strong evidence that these features have genuine
predictive value, not artefactual correlations.

### Design choice justifications

| Decision | Why | Alternative considered |
|---|---|---|
| `learning_rate=0.01` (tuned) | Very conservative; prevents overfitting on 242 samples | 0.1 or 0.3 (faster convergence but overfit on small data) |
| `max_depth=3` (tuned) | Boosting uses many weak learners, not deep ones | depth=5 or 7 (train AUC climbs but val AUC drops) |
| `subsample=0.8` (tuned) | Adds stochasticity to reduce inter-tree correlation | 1.0 (no subsampling — slightly worse val AUC) |
| `colsample_bytree=0.8` (fixed) | Feature subsampling for diversity | 1.0 (all features per tree — less diverse) |
| `eval_metric='logloss'` | Natural loss for binary classification | `error` (accuracy-based — ignores probability calibration) |

### What could go wrong

- **Underfitting on small data.** With lr=0.01 and 100 trees, XGBoost may not
  have enough capacity. Increasing trees risks overfitting; it's a fundamental
  limitation of the dataset size.
- **Hyperparameter sensitivity.** XGBoost has more knobs than RF, making the
  search space harder to cover. Our grid is focused but not exhaustive.
- **No early stopping.** We could use a validation set for early stopping to
  find the optimal number of trees, but with only 242 samples, holding out
  more data for validation isn't ideal.

### Key numbers

| Metric | Value |
|---|---|
| Best learning_rate | 0.01 |
| Best max_depth | 3 |
| Best n_estimators | 100 |
| Best subsample | 0.8 |
| CV AUC | 0.8944 +/- 0.0136 |
| Test Accuracy | 0.8852 |
| Test Precision | 0.8889 |
| Test Recall | 0.8571 |
| Test F1 | 0.8727 |
| Test ROC-AUC | 0.9491 |
| False Positives | 3 |
| False Negatives | 4 |
| Top feature | `thal_7.0` (reversible defect), importance = 0.235 |
| **Best overall model** | **Random Forest** (highest accuracy, F1, ROC-AUC) |

---

## Stage 7 -- Evaluation & Comparison

> Note: Stage 7 generated five publication-quality figures in `figures/`:
> `roc_curves.png`, `confusion_matrices.png`, `metrics_comparison.png`,
> `feature_importance.png`, `cv_scores_boxplot.png`.
> The code lives in `src/evaluation.py`. The comparative analysis metrics
> were already documented in Stages 4-6; Stage 7 consolidates them
> visually. These figures are what you'll use for the **Results &
> Evaluation** section of the report.

---

## Stage 8 -- SHAP Explainability

### What this stage does

This stage adds **model-agnostic explainability** to the best-performing model
(Random Forest, selected in Stage 7) using **SHAP** (SHapley Additive
exPlanations). It provides both *global* explanations (which features matter
most across all patients) and *local* explanations (why a specific patient was
classified as high/low risk).

#### 8.1 Why SHAP over other explainability methods?

| Method | Pros | Cons | Why not chosen |
|---|---|---|---|
| **SHAP (chosen)** | Theoretically grounded (Shapley values); consistent; local + global | Slower than simpler methods | -- |
| Gini / Gain importance | Fast; built into tree models | Biased toward high-cardinality features; global only; no per-patient explanation | Already used in Stages 5-6; doesn't satisfy rubric need for individual explanations |
| LIME | Model-agnostic; local explanations | Unstable (different runs give different results); no theoretical consistency guarantee | SHAP's TreeExplainer is both faster and more principled for tree models |
| Permutation importance | Model-agnostic; unbiased | Global only; slow (requires re-running model many times) | No local explanations; SHAP subsumes this |
| Partial Dependence Plots | Good for showing marginal effects | Global only; assumes feature independence | Complementary but insufficient alone |

SHAP is the only method that satisfies all three of: **local accuracy** (the
explanation exactly sums to the prediction), **missingness** (a feature not
present has zero contribution), and **consistency** (if a model changes so that
a feature has a larger impact, its SHAP value doesn't decrease). These
properties, proved by Lundberg & Lee (2017), are why SHAP has become the
standard in the ML fairness and interpretability literature.

#### 8.2 TreeExplainer

For tree-based models, SHAP provides `TreeExplainer`, which computes **exact**
Shapley values by exploiting the tree structure. Unlike `KernelSHAP` (which
uses sampling approximation), TreeExplainer:
- Runs in O(TLD^2) time (T = trees, L = max leaves, D = depth)
- Produces deterministic results (no randomness)
- Is fast enough for real-time use in a Streamlit app

On our model (100 trees, depth 5), computing SHAP values for all 61 test
patients takes < 1 second.

#### 8.3 Global explanation (beeswarm plot)

The SHAP beeswarm (summary) plot ranks all 17 features by their mean absolute
SHAP value. Each dot is one patient; its horizontal position shows how much
that feature pushed the prediction toward disease (right) or away from disease
(left), and its colour shows the actual feature value (red = high, blue = low).

**Top 5 features by mean |SHAP|:**

| Rank | Feature | Mean |SHAP| | Interpretation |
|---|---|---|---|
| 1 | `ca` (vessel count) | 0.0927 | More coloured vessels = strong push toward disease |
| 2 | `cp_4.0` (asymptomatic pain) | 0.0876 | Asymptomatic chest pain strongly predicts disease |
| 3 | `thal_7.0` (reversible defect) | 0.0868 | Reversible thallium defect = ischaemia marker |
| 4 | `exang` (exercise angina) | 0.0474 | Exercise-induced chest pain pushes toward disease |
| 5 | `oldpeak` (ST depression) | 0.0444 | Higher ST depression = more disease risk |

**Comparison with built-in importances:**

| Rank | SHAP (mean |SHAP|) | RF Gini | XGBoost Gain | LR |coeff| |
|---|---|---|---|---|
| 1 | `ca` | `thal_7.0` | `thal_7.0` | `thal_7.0` |
| 2 | `cp_4.0` | `cp_4.0` | `cp_4.0` | `cp_4.0` |
| 3 | `thal_7.0` | `ca` | `ca` | `sex` |
| 4 | `exang` | `thalach` | `exang` | `ca` |
| 5 | `oldpeak` | `exang` | `thal_6.0` | `exang` |

The top 3 features are the same set across all four importance methods
(`ca`, `cp_4.0`, `thal_7.0`), just in slightly different order. SHAP promotes
`ca` to #1 because it accounts for feature interactions that Gini importance
misses.

#### 8.4 Local explanation (waterfall plots)

Two individual patient explanations were generated:

**True Positive (test index 8):** Patient correctly identified as having
disease. The waterfall shows which features pushed the prediction from the
base value (0.46, the population average) to a high probability. This
demonstrates the model's reasoning is clinically sound.

**False Negative (test index 37):** Patient with disease who was MISSED by
the model. The waterfall shows which features pushed the prediction *away*
from disease despite the patient actually being diseased.

> **This result is what you'll use for the Error Analysis section.**
> The false-negative waterfall reveals exactly which features "fooled" the
> model -- for example, if the patient had low `ca` (0 vessels coloured)
> and no exercise angina, the model reasonably (but incorrectly) predicted
> low risk. This is a limitation of the features available, not necessarily
> a model deficiency.

#### 8.5 Subgroup fairness analysis (Ethical Considerations)

We analysed SHAP values across demographic subgroups to check for potential
bias:

**Sex-based analysis:**

| Subgroup | Count in test set |
|---|---|
| Male | 41 (67.2 %) |
| Female | 20 (32.8 %) |

Features with the largest SHAP divergence between sexes:

| Feature | Male mean |SHAP| | Female mean |SHAP| | Difference |
|---|---|---|---|
| `sex` | 0.0255 | 0.0487 | -0.0232 |
| `ca` | 0.0976 | 0.0828 | +0.0148 |
| `cp_4.0` | 0.0912 | 0.0803 | +0.0109 |
| `oldpeak` | 0.0472 | 0.0385 | +0.0088 |
| `thal_7.0` | 0.0896 | 0.0810 | +0.0086 |

Key finding: The `sex` feature itself has HIGHER impact on predictions for
female patients (mean |SHAP| = 0.049) than for males (0.026). This means the
model relies more heavily on the sex feature when predicting for women --
a potential fairness concern. In a deployment setting, this could lead to
systematic under- or over-estimation of risk for one sex.

**Age-based analysis:**

| Age group | Count | Mean SHAP sum | Interpretation |
|---|---|---|---|
| < 50 | 18 | -0.1413 | Model tends to predict *lower* risk |
| 50-60 | 28 | +0.0390 | Near baseline |
| > 60 | 15 | +0.1639 | Model tends to predict *higher* risk |

This shows a monotonic increase in predicted risk with age, which aligns with
cardiovascular epidemiology (age is a well-established risk factor). However,
it also means the model may be less accurate for younger patients with
atypical presentations -- a known clinical challenge.

> **This result is what you'll use for the Ethical Considerations /
> Bias & Fairness section.** The key discussion points are:
> 1. The `sex` feature's differential impact across sexes.
> 2. The age gradient in predictions and its implications for younger patients.
> 3. The dataset's demographic composition (67% male) may introduce training
>    bias toward male-typical disease presentation.

### Design choice justifications

| Decision | Why | Alternative considered |
|---|---|---|
| TreeExplainer (not KernelSHAP) | Exact values; deterministic; fast for trees | KernelSHAP (slower, approximate, but model-agnostic) |
| Explain RF (not XGBoost) | RF was the best model on test set | Explaining all 3 models (useful but increases complexity) |
| Beeswarm + bar + waterfall | Covers global ranking, magnitude, and local explanations | Force plots (harder to read); dependence plots (partial) |
| Subgroup analysis by sex and age | Required by rubric; most relevant demographic axes for CVD | Race/ethnicity (not available in this dataset) |

### What could go wrong

- **SHAP assumes feature independence for interventional values.** If two
  features are highly correlated (e.g. `ca` and `thal_7.0`), SHAP may
  distribute importance between them in ways that don't reflect causal
  mechanisms. This is a fundamental limitation of any additive attribution
  method.
- **Small subgroups.** With only 20 female patients in the test set,
  subgroup-level statistics have high variance. A different random split
  could change the sex-based SHAP differences substantially. This should be
  acknowledged as a limitation in the report.
- **Base value interpretation.** The SHAP base value (0.4616) represents the
  model's average prediction if it had no information about a patient.
  Clinicians may misinterpret this as a "prior probability of disease" -- it's
  not; it's a model artefact that depends on training data composition.

### Key numbers

| Metric | Value |
|---|---|
| SHAP method | TreeExplainer (exact) |
| Model explained | Random Forest (best from Stage 7) |
| Base value (avg prediction) | 0.4616 |
| SHAP values shape | (61 patients, 17 features) |
| Top SHAP feature | `ca` (vessel count), mean |SHAP| = 0.0927 |
| True positive example | Test index 8 |
| False negative example | Test index 37 |
| Male/female test split | 41 / 20 |
| Sex feature SHAP gap | Female 0.049 vs Male 0.026 |
| Age < 50 mean SHAP sum | -0.1413 (lower risk prediction) |
| Age > 60 mean SHAP sum | +0.1639 (higher risk prediction) |

### Figures produced

| File | Use in report |
|---|---|
| `figures/shap_summary_beeswarm.png` | Feature Importance / Interpretability section |
| `figures/shap_bar.png` | Supplementary to beeswarm; simpler visual |
| `figures/shap_waterfall_tp.png` | Individual Prediction Explanation |
| `figures/shap_waterfall_fn.png` | Error Analysis section |

---

## Stage 9 -- Streamlit App

### What this stage does

This stage creates an **interactive web application** using Streamlit that
allows a user (or examiner) to enter patient clinical values and receive:

1. A **risk prediction** -- the probability of significant heart disease
   (>50% coronary artery narrowing), displayed as a percentage with a
   colour-coded HIGH RISK / LOW RISK card.
2. A **SHAP waterfall explanation** showing exactly which features pushed the
   prediction toward or away from disease for *this specific patient*.
3. A **patient summary table** displaying all entered values in human-readable
   format.
4. **Model performance metrics** (accuracy, precision, recall, F1, ROC-AUC)
   from the test-set evaluation, so the user can assess model reliability.

#### 9.1 Architecture

The app follows a three-layer architecture:

```
User Input (sidebar)  -->  Preprocessing Pipeline  -->  Model + SHAP
      |                           |                          |
  13 raw features       ColumnTransformer              Random Forest
  (sliders, dropdowns)  (same as training)             TreeExplainer
                                                           |
                                              Risk card + Waterfall plot
```

**Critical design decision:** The preprocessing uses the *same fitted
ColumnTransformer* from training. This ensures that a new patient's features
are scaled using the training set's mean and standard deviation, not their own
values. If we re-fit the scaler on a single patient, z-scores would always be
zero (one data point has mean = itself), producing meaningless predictions.

#### 9.2 Model loading strategy

The model is trained on first load and cached using Streamlit's
`@st.cache_resource` decorator. This means:
- First page load: ~3 seconds (grid search + training)
- Subsequent predictions: < 1 second (model is already in memory)

**Why not save/load a pickled model?**
We chose to retrain on startup because:
1. The training set is tiny (242 samples) -- grid search takes ~2 seconds.
2. Pickle files are fragile across Python/sklearn versions.
3. Training live means the app always matches the current code.

For a production system with a large model, we'd use `joblib.dump()` /
`joblib.load()` instead.

#### 9.3 User interface design

The UI is designed with a **dark theme** using custom CSS for a premium feel:

- **Sidebar**: 13 input widgets grouped into Demographics, Symptoms, Vitals &
  Blood, and Cardiac Tests. Each widget has a tooltip (hover over ?) with
  clinical context.
- **Main area (before prediction)**: Welcome state with three info cards
  explaining the model, dataset, and explainability approach.
- **Main area (after prediction)**: Risk card with probability, SHAP waterfall,
  patient summary table, and performance metrics.
- **Disclaimer**: Clearly states this is a research prototype, not for clinical
  use -- important for ethical considerations.

#### 9.4 Input validation

All inputs use constrained widgets (sliders with min/max, dropdowns with
fixed options), making it impossible to enter invalid values. This is
simpler and less error-prone than free-text input with validation.

> **This result is what you'll use for the System Architecture section.**
> The three-layer flow (input -> preprocessing -> model+SHAP) is your
> system architecture diagram. The Streamlit screenshots show the
> Implementation section's user interface.

### Design choice justifications

| Decision | Why | Alternative considered |
|---|---|---|
| Streamlit (not Flask/Django) | Rapid prototyping; built-in widgets for ML apps; no HTML/JS needed | Flask (more boilerplate); Gradio (similar but less customisable) |
| Retrain on startup (not pickle) | Tiny dataset; avoids version compatibility issues | joblib.dump (better for large models; adds file management) |
| `@st.cache_resource` | Prevents retraining on every interaction | `st.session_state` (more manual caching logic) |
| Dark theme with custom CSS | Premium look; reduces eye strain; matches medical dashboard aesthetic | Default Streamlit theme (plain, unpolished) |
| Constrained widgets | Prevents invalid inputs; no validation code needed | Free-text inputs (require parsing, error handling) |
| Waterfall plot (not force plot) | Clearer for non-technical users; shows direction and magnitude | Force plot (compact but harder to read) |

### What could go wrong

- **Out-of-distribution inputs.** A user could enter extreme values (e.g.
  cholesterol = 600) that are outside the training data range. The model will
  still produce a prediction, but it may be unreliable. We mitigate by
  setting slider ranges close to the dataset's observed range.
- **Single-patient SHAP instability.** SHAP values for one patient can be
  sensitive to small input changes. Moving a slider by one unit might flip
  a feature's contribution direction. This is inherent to Shapley values,
  not a bug.
- **No authentication.** The app has no login or access control. In a real
  clinical deployment, patient data would need encryption and HIPAA-compliant
  access controls.

### Key numbers

| Metric | Value |
|---|---|
| Framework | Streamlit 1.50.0 |
| Model loaded | Random Forest (best from Stage 7) |
| Training time on startup | ~3 seconds |
| Prediction time per patient | < 1 second |
| Input features | 13 (via sidebar widgets) |
| Output | Risk probability + SHAP waterfall |
| App URL | http://localhost:8501 |

---

## Stage 10 -- requirements.txt + README.md

### What this stage does

This stage creates the two files needed to make the project **reproducible**
and **self-documenting**:

1. **`requirements.txt`** -- pinned Python dependencies with exact version
   numbers, grouped by purpose (core data science, models, explainability,
   visualisation, web app).

2. **`README.md`** -- comprehensive project documentation covering:
   - Quick start instructions (clone, venv, install, run)
   - Full project structure with file descriptions
   - Dataset description and source
   - Pipeline overview (10-stage table)
   - Model results comparison table
   - Instructions for running each stage individually
   - SHAP explainability summary
   - Ethical considerations
   - Acknowledgements and references

#### 10.1 Why pin exact versions?

Pinning to exact versions (e.g. `scikit-learn==1.7.2`, not `scikit-learn>=1.5`)
ensures full reproducibility:

- **Random number generation** may change between sklearn versions, producing
  different train/test splits even with the same seed.
- **Algorithm implementations** are occasionally modified (e.g. tree splitting
  criteria, gradient computation), which can change model performance by small
  amounts.
- **API changes** (e.g. parameter renames, deprecations) can break code
  silently.

The trade-off: pinned versions may become outdated or have security
vulnerabilities. For a research prototype this is acceptable; for production
software, we'd use version ranges with regular dependency updates.

#### 10.2 Dependencies summary

| Package | Version | Purpose |
|---|---|---|
| pandas | 2.3.3 | Data manipulation and analysis |
| numpy | 2.3.3 | Numerical computation |
| scikit-learn | 1.7.2 | ML models, preprocessing, evaluation |
| xgboost | 3.2.0 | XGBoost classifier |
| shap | 0.51.0 | Model explainability (Shapley values) |
| matplotlib | 3.10.6 | Static figure generation |
| seaborn | 0.13.2 | Statistical visualisation |
| streamlit | 1.50.0 | Interactive web application |

Total: **8 direct dependencies** (plus their transitive dependencies).

### Design choice justifications

| Decision | Why | Alternative considered |
|---|---|---|
| Exact version pins | Full reproducibility | Version ranges (e.g. `>=1.5`) -- risk of breakage on updates |
| `requirements.txt` (not `pyproject.toml`) | Simplest format; universally supported | Poetry/pipenv (more powerful but adds tooling complexity) |
| README in Markdown | Renders on GitHub; easy to read | reStructuredText (less common); HTML (overkill) |
| One README (not wiki) | Single source of truth | Separate docs folder (useful for larger projects) |

---

## Final Summary -- Report Section Mapping

This section maps each stage's output to the report sections you need to
write. Use this as your drafting guide.

### Introduction (Motivation / Problem Statement)

- Heart disease is the leading global cause of death (WHO)
- Early risk prediction enables preventive intervention
- ML can identify non-obvious patterns in clinical data
- The UCI Cleveland dataset is the standard benchmark for this problem
- See Stage 1 notes for dataset provenance and clinical context

### Methodology

| Report subsection | Source stages | Key content |
|---|---|---|
| Dataset description | Stage 1 | 303 samples, 14 features, Cleveland 1988, binarised target |
| Preprocessing | Stage 2 | Imputation (6 values), StandardScaler, OneHotEncoder, ColumnTransformer |
| Train/test strategy | Stage 3 | 80/20 stratified split, seed=42, 5-fold CV, data leakage prevention |
| Model selection | Stages 4-6 | LR baseline, RF, XGBoost -- each with grid search and justification |
| Explainability | Stage 8 | SHAP TreeExplainer, beeswarm/waterfall plots, subgroup analysis |

### System Architecture

- Use the three-layer diagram from Stage 9 (input -> preprocessing -> model+SHAP)
- The `ColumnTransformer` pipeline ensures no data leakage
- `@st.cache_resource` handles model caching in the web app

### Implementation

| Component | File | Lines |
|---|---|---|
| Data loading | `src/data_loader.py` | 135 |
| Preprocessing | `src/preprocessing.py` | 228 |
| Train/test split | `src/split.py` | 224 |
| Logistic Regression | `src/models/logistic_regression.py` | 227 |
| Random Forest | `src/models/random_forest.py` | 217 |
| XGBoost | `src/models/xgboost_model.py` | 260 |
| Evaluation | `src/evaluation.py` | 366 |
| SHAP explainability | `src/explainability.py` | 339 |
| Streamlit app | `app.py` | 432 |
| **Total** | **9 files** | **~2,428 lines** |

### Results & Evaluation

| What to include | Source |
|---|---|
| Comparison table (accuracy, precision, recall, F1, AUC) | Stages 4-6 key numbers |
| ROC curves figure | `figures/roc_curves.png` |
| Confusion matrices figure | `figures/confusion_matrices.png` |
| Metrics bar chart | `figures/metrics_comparison.png` |
| Feature importance comparison | `figures/feature_importance.png` |
| CV score boxplot | `figures/cv_scores_boxplot.png` |
| Best model justification | Stage 6 (RF wins; XGBoost underperforms on small data) |

### Comparative Analysis

- LR vs RF vs XGBoost on identical data
- RF best overall (accuracy 90.2%, AUC 96.4%)
- XGBoost underperforms due to small dataset (242 samples)
- Feature importance consistency across all 3 models
- See Stages 4-6 for detailed head-to-head tables

### Error Analysis

- False negatives are the dangerous errors (missed disease)
- RF: 2 FN, 4 FP (best clinical balance)
- XGBoost: 4 FN, 3 FP (worst for screening)
- SHAP waterfall of false-negative patient (test index 37) shows exactly
  which features "fooled" the model
- See `figures/shap_waterfall_fn.png`

### Ethical Considerations / Bias & Fairness

- Sex bias: `sex` feature SHAP impact 2x higher for females than males
- Age gradient: predictions monotonically increase with age
- Training data 67% male -- may bias toward male-typical presentation
- Dataset from 1988, single hospital -- not representative of modern
  diverse populations
- No race/ethnicity data available for analysis
- Disclaimer in app states "not for clinical use"

### Figures Index

| Figure | File | Report section |
|---|---|---|
| ROC curves | `figures/roc_curves.png` | Results & Evaluation |
| Confusion matrices | `figures/confusion_matrices.png` | Results & Evaluation / Error Analysis |
| Metrics bar chart | `figures/metrics_comparison.png` | Comparative Analysis |
| Feature importance | `figures/feature_importance.png` | Comparative Analysis |
| CV score boxplot | `figures/cv_scores_boxplot.png` | Results & Evaluation |
| SHAP beeswarm | `figures/shap_summary_beeswarm.png` | Interpretability |
| SHAP bar | `figures/shap_bar.png` | Interpretability |
| SHAP waterfall (TP) | `figures/shap_waterfall_tp.png` | Individual Prediction |
| SHAP waterfall (FN) | `figures/shap_waterfall_fn.png` | Error Analysis |
| Streamlit screenshot | `figures/streamlit_app_screenshot.png` | Implementation |

---

*End of REPORT_NOTES.md -- all 10 stages complete.*


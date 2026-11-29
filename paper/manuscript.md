# Abstract

**Background:** Machine learning models for heart disease classification frequently demonstrate promising performance under internal validation, yet their reliability across hospitals may be affected by differences in clinical feature availability, missing-value patterns, and data quality.

**Methods:** This study investigated cross-hospital generalization using the Cleveland, Hungary, Switzerland, and VA Long Beach datasets from the UCI Heart Disease repository, comprising 920 records. Seven machine learning algorithms were evaluated using nested cross-validation on the Cleveland cohort. Additional experiments investigated soft voting, stacking, feature ablation, missingness-augmented training, and the correction of clinically implausible zero-valued measurements. Logistic Regression and Random Forest were evaluated across three external hospital cohorts using both full-feature and reduced-feature configurations. Model performance was assessed using ROC-AUC, sensitivity, specificity, and Brier score, with exploratory bootstrap comparisons and permutation-based feature importance analysis.

**Results:** Logistic Regression achieved the highest mean internal ROC-AUC (0.9193), while the examined voting and stacking ensembles provided no clear improvement. External validation demonstrated considerable variation in predictive performance across hospitals. Reduced-feature configurations generally improved sensitivity but often decreased specificity. Missingness-augmented learning improved Brier scores relative to standard full-feature models in several external evaluations, although it did not consistently outperform feature reduction. Correcting implausible zero-coded measurements further improved probability prediction accuracy in selected cohorts. Permutation importance identified the `ca` feature as influential in both Logistic Regression and Random Forest, despite its extensive missingness in external hospitals.

**Conclusion:** The findings highlight the importance of clinical feature availability, missing-data handling, and data-quality correction when evaluating the portability of heart disease classification models. Simpler reduced-feature approaches remained competitive with more complex ensembles and missingness-augmented models. Further independent validation is necessary before clinical use.

**Keywords:** Heart Disease Classification, Machine Learning, External Validation, Missing Data, Feature Ablation, Explainable AI, Probability Calibration

# 1. Introduction

Machine learning has become an important area of investigation in cardiovascular disease classification, with algorithms capable of identifying complex relationships among clinical measurements and diagnostic outcomes. Models such as Logistic Regression, Random Forest, Support Vector Machines and gradient-boosting classifiers have been widely investigated using structured clinical datasets. However, strong predictive performance within a development dataset does not necessarily imply reliable performance across healthcare institutions.

Clinical prediction models may experience performance degradation when applied to populations that differ from those used during training. Differences in patient characteristics, disease prevalence, diagnostic practices, feature availability and data-recording procedures can affect both classification accuracy and predicted probabilities [1, 2].

Missing clinical measurements represent an additional challenge. A model may learn to rely heavily on features that are consistently available within the development hospital but rarely collected elsewhere. Conventional imputation can enable predictions when values are missing, yet may not fully recover the predictive information lost when important measurements are unavailable.

The UCI Heart Disease dataset provides a useful setting for investigating these issues. Its four commonly studied cohorts originate from Cleveland, Hungary, Switzerland and VA Long Beach, comprising 920 records. Although they share a common clinical feature structure, they exhibit substantial differences in missing-value patterns and disease-class distributions [3].

This study investigates the cross-hospital robustness of machine learning models for binary heart disease classification. Seven individual classifiers are evaluated using nested cross-validation on Cleveland data. Additional experiments compare ensemble approaches, feature reduction, missingness-augmented learning and data-quality correction.

Rather than proposing a new classification algorithm, the study examines how feature availability and preprocessing choices affect model generalization across hospital datasets.

## 1.1 Research Objectives

The primary objective is to investigate the effect of clinical feature missingness on the external predictive performance of machine learning models.

The specific objectives are:

1. Compare seven machine learning classifiers using nested cross-validation.
2. Evaluate soft-voting and stacking ensembles against individual classifiers.
3. Assess predictive discrimination, sensitivity, specificity and probability accuracy across external hospital cohorts.
4. Investigate whether removing poorly available clinical features improves cross-hospital robustness.
5. Evaluate simulated training-time feature missingness as an alternative to feature reduction.
6. Examine the effects of correcting clinically implausible zero-valued measurements.
7. Interpret feature reliance using permutation importance and identify limitations affecting model transferability.

## 1.2 Research Questions

**RQ1:** Do complex machine learning classifiers consistently outperform simpler models under rigorous internal validation?

**RQ2:** How does predictive performance change when Cleveland-trained models are evaluated on other hospitals?

**RQ3:** Does excluding poorly available clinical features improve external sensitivity, discrimination or probability accuracy?

**RQ4:** Can missingness-augmented training improve robustness compared with standard imputation and feature reduction?

**RQ5:** How do data-quality corrections influence model performance across hospitals?

# 2. Related Work

## 2.1 Machine Learning for Clinical Prediction

Clinical prediction models increasingly employ machine learning techniques to capture relationships among patient characteristics and disease outcomes. Nevertheless, comparing algorithms exclusively through accuracy or discrimination can obscure important differences in calibration, clinical applicability and generalizability.

Research on clinical model evaluation emphasizes that internal validation and external validation serve different purposes. Internal validation estimates how a modeling procedure may perform on new observations from a similar population, while external validation examines performance in data originating from different settings or populations [1].

Accordingly, the present study evaluates several modeling approaches while examining their performance beyond the Cleveland development cohort.

## 2.2 Cross-Hospital Generalization and Dataset Shift

Dataset shift occurs when the statistical characteristics of data encountered during model application differ from those observed during training.

Such changes may arise from differences in patient populations, measurement procedures, disease prevalence or clinical workflows. A systematic review of dataset-shift research in healthcare identified challenges involving heterogeneous evaluation methods and limited external validation [4].

Cross-hospital validation is therefore particularly relevant for determining whether a model's predictive behavior transfers beyond its development environment.

In this study, Hungary, Switzerland and VA Long Beach provide separate external evaluation cohorts, enabling the examination of performance variation across hospital settings.

## 2.3 Missing Data and Feature Availability

Missing clinical data complicates both model development and external validation. Imputation, complete-case analysis and other missing-data strategies involve different assumptions and may influence estimated performance [2].

A model relying on variables that are rarely collected in another hospital may perform poorly even when its internal validation results are strong.

This study examines three broad approaches: retaining all clinical features with imputation, excluding features with limited external availability, and introducing simulated missingness during model training.

The feature-reduction and masking experiments are exploratory because candidate configurations were informed by examination of the external datasets.

## 2.4 Model Evaluation and Transparent Reporting

Discrimination alone is insufficient for assessing a clinical prediction model. Calibration and threshold-dependent classification metrics provide complementary information about probability estimates and classification behavior.

The TRIPOD+AI reporting guideline, published in 2024, emphasizes transparent documentation of clinical prediction model development and evaluation, including datasets, preprocessing, validation methodology and limitations [5].

The present study reports ROC-AUC, precision-recall AUC, sensitivity, specificity, F1-score and Brier score, supplemented by exploratory paired bootstrap analyses and permutation importance.

## 2.5 Research Gap

The broader clinical prediction literature demonstrates the importance of external validation and missing-data handling. However, the specific contribution of this study is a unified exploratory comparison of feature reduction, simulated missingness augmentation, and invalid-value correction across the four UCI heart disease cohorts.

The study seeks to characterize the trade-offs among discrimination, sensitivity, specificity and probability accuracy under differing feature-availability conditions.

Because related work already investigates cross-hospital validation and missingness in these datasets, this contribution is framed as comparative empirical evidence rather than a claim of a previously unexplored research problem.

# 3. Materials and Methods

## 3.1 Study Design

This study employed a retrospective, computational benchmarking design to investigate the effects of clinical feature availability, missing-data handling and preprocessing choices on cross-hospital heart disease classification.

The Cleveland dataset was used for model development and internal validation. Three additional datasets, Hungary, Switzerland and VA Long Beach, were used to investigate external generalization.

The experimental framework consisted of model benchmarking, ensemble learning, calibration diagnostics, external validation, feature ablation, missingness-augmented training, invalid-value correction and model interpretability analysis.

The external feature-selection, masking and preprocessing experiments were exploratory because decisions about their configurations were informed by inspection of the external cohorts.

## 3.2 Dataset Description

Four cohorts from the UCI Heart Disease repository were examined, containing a combined total of 920 patient records.

| Hospital | Records | Role |
|---|---:|---|
| Cleveland | 303 | Development and internal validation |
| Hungary | 294 | External evaluation |
| Switzerland | 123 | External evaluation |
| VA Long Beach | 200 | External evaluation |
| **Total** | **920** | |

Each processed dataset contained 13 clinical predictors and one diagnosis variable.

The predictors included age, sex, chest pain type, resting blood pressure, serum cholesterol, fasting blood sugar, resting electrocardiographic results, maximum heart rate, exercise-induced angina, ST depression, ST-segment slope, number of major vessels visualized and thalassemia-related test results.

The diagnosis target was transformed into a binary classification outcome, with zero representing absence of the recorded disease outcome and values greater than zero representing its presence.

The target represents the dataset's recorded coronary disease classification rather than a prospective estimate of future cardiovascular events.

## 3.3 Missing-Data Assessment

Missing values represented by question marks were identified and converted to missing entries.

The Cleveland dataset contained six such values across 303 records, while the three external cohorts demonstrated substantially greater missingness.

| Hospital | Initially missing values |
|---|---:|
| Cleveland | 6 |
| Hungary | 782 |
| Switzerland | 273 |
| VA Long Beach | 698 |

Particularly high missingness was identified in the `ca` and `thal` variables across the external cohorts.

Additional data-quality auditing identified 123 zero-valued cholesterol entries in Switzerland, 49 in VA Long Beach, and one zero-valued resting blood pressure entry in VA Long Beach.

These physiologically implausible measurements were treated as missing in a separate corrected-data sensitivity analysis. Original raw datasets were retained unchanged.

Zero values in `oldpeak` were not automatically recoded because zero is a plausible value for that measurement.

## 3.4 Internal Model Benchmarking

Seven supervised learning algorithms were evaluated:

1. Logistic Regression
2. Support Vector Machine with RBF kernel
3. Random Forest
4. Extra Trees
5. XGBoost
6. CatBoost
7. LightGBM

Nested stratified cross-validation was used, comprising five outer folds and three inner folds.

The inner cross-validation procedure was used for hyperparameter selection, while outer folds were reserved for model evaluation.

Preprocessing steps, including imputation, categorical encoding and scaling where applicable, were fitted exclusively using the training portion of each fold.

Performance estimates were summarized using the mean and standard deviation across outer folds.

### 3.4.1 Standardized Multi-Model Registry and Preprocessing Benchmark (Benchmark v2)

To expand algorithm coverage and isolate preprocessing effects, a reproducible benchmark (`benchmark_v2`) evaluated eight registered classifiers on the Cleveland cohort (`n = 303`) using shared five-fold outer (`StratifiedKFold`, `random_state=42`) and three-fold inner (`random_state=42+fold`) nested cross-validation, with **mean outer-fold ROC-AUC** prespecified as the primary model-selection metric:

1. Dummy Classifier (`strategy='prior'`, baseline reference)
2. Logistic Regression (`L2`, scaled continuous features)
3. Random Forest (unscaled continuous features)
4. Support Vector Machine with RBF kernel (`probability=True`, scaled continuous features)
5. K-Nearest Neighbors (scaled continuous features)
6. Gradient Boosting Classifier (unscaled continuous features)
7. XGBoost (unscaled continuous features)
8. Multi-Layer Perceptron (`MLPClassifier`, scaled continuous features)

Within every training fold, a `ColumnTransformer` applied median imputation to continuous/ordinal predictors (`age`, `trestbps`, `chol`, `thalach`, `oldpeak`, `ca`), most-frequent imputation to binary indicators (`sex`, `fbs`, `exang`), and most-frequent imputation plus one-hot encoding (`handle_unknown='ignore'`) to nominal predictors (`cp`, `restecg`, `slope`, `thal`). `StandardScaler` was applied strictly inside the pipeline and only for scale-sensitive models (Logistic Regression, SVM, KNN, MLP). Inner `RandomizedSearchCV` evaluated up to 12 candidate hyperparameter sets per outer fold without inspecting external cohorts.

## 3.5 Ensemble Learning

Two exploratory ensemble approaches were first investigated using Logistic Regression, Support Vector Machine, Random Forest and CatBoost as component classifiers (`ensemble_experiment`).

Soft voting combined predicted class probabilities from the individual classifiers, while stacking employed a meta-classifier trained on cross-validated predictions generated from the component models. Those earlier ensemble configurations used fixed parameters without an identical hyperparameter-search budget as the nested-tuned individual models.

In `benchmark_v2`, a separately evaluated **Soft Voting (Calibrated)** ensemble combined tuned Logistic Regression, Random Forest, Support Vector Machine, and XGBoost pipelines. Within each outer training fold, every component pipeline underwent inner 3-fold hyperparameter tuning and inner 3-fold sigmoid calibration (`CalibratedClassifierCV`) prior to equal-weight probability averaging on the untouched outer validation fold. After internal nested-CV evaluation concluded, final production-demo pipelines for all models and the calibrated ensemble were refitted on the complete Cleveland cohort (`n = 303`) using 3-fold inner CV (`artifacts/benchmark_v2/`).

## 3.6 External Validation

Models developed using Cleveland records were evaluated separately on Hungary, Switzerland and VA Long Beach.

Model training, imputation parameters and other learned preprocessing transformations were derived exclusively from Cleveland training data.

External hospital data were not included in model fitting.

Two primary feature configurations were evaluated:

- **All13:** All thirteen clinical predictors.
- **Shared9:** Nine predictors, excluding `ca`, `thal`, `slope` and `fbs`.

Performance was measured separately for each hospital to avoid obscuring differences in cohort composition and data availability.

## 3.7 Feature-Ablation Analysis

Six feature configurations were investigated to determine how excluding selected clinical variables influenced external performance.

| Configuration | Excluded features |
|---|---|
| A0 | None |
| A1 | `ca` |
| A2 | `thal` |
| A3 | `ca`, `thal` |
| A4 | `ca`, `thal`, `slope` |
| A5 | `ca`, `thal`, `slope`, `fbs` |

Logistic Regression and Random Forest were evaluated for each configuration across all three external cohorts, producing 36 model-hospital-feature-set evaluations.

These comparisons were considered exploratory because the feature subsets were motivated by missingness observed in the external datasets.

## 3.8 Missingness-Augmented Training

An additional training strategy investigated whether simulated missing clinical measurements could improve cross-hospital robustness.

The training procedure retained the original observations and generated additional training copies with selected features randomly masked.

Initial masking probabilities were 0.80 for `ca`, 0.70 for `thal`, 0.50 for `slope` and 0.20 for `fbs`.

Three training strategies were compared:

- Standard training using all thirteen predictors.
- Standard training using nine shared predictors.
- Training with all thirteen predictors and simulated feature masking.

Augmentation was applied to training records rather than validation or test records.

Masking probabilities were exploratory and were not selected through an independently validated optimization procedure.

## 3.9 Invalid-Zero Correction

A separate sensitivity analysis evaluated the effects of reclassifying zero-valued cholesterol and resting blood pressure measurements as missing.

The original and corrected external records were evaluated using the same Cleveland-trained models.

The analysis compared twelve paired model-hospital-feature-set configurations, corresponding to two algorithms, two feature configurations and three hospitals.

The study examined changes in ROC-AUC, sensitivity, specificity and Brier score.

## 3.10 Evaluation Metrics

Predictive performance was assessed using:

- ROC-AUC and precision-recall AUC, explicitly defined as Average Precision ($\mathrm{AP} = \sum_n (R_n - R_{n-1}) P_n$ via `average_precision_score`, where baseline AP equals the positive-class prevalence, 0.4587 in Cleveland), for discrimination.
- Accuracy, balanced accuracy, F1-score, and Matthews correlation coefficient (MCC) for thresholded classification performance.
- Sensitivity and specificity for disease-positive and disease-negative classification.
- False-positive and false-negative counts for threshold-dependent errors.
- Brier score for overall probabilistic prediction error.
- Calibration curves for exploratory assessment of probability reliability.
- Mean fold fit time (including inner tuning) and per-sample inference latency (`ms/sample`) in `benchmark_v2`.

A decision threshold of 0.5 was used in the reported internal and feature-ablation comparisons.

Threshold sensitivity analyses examined the effects of alternative thresholds without treating thresholds optimized on external data as independently validated.

## 3.11 Statistical Analysis

Because cross-validation training folds overlap substantially (~75% shared samples in 5-fold CV), treating fold metrics as independent observations underestimates variance. For `benchmark_v2` internal CV summaries, 95% confidence intervals for fold-level means were estimated using the **Nadeau and Bengio (2003) corrected resampled $t$-interval** ($\mathrm{SE}_{\mathrm{NB}} = s \sqrt{1/K + n_{\mathrm{test}}/n_{\mathrm{train}}}$, $\mathrm{df} = 4$), supplemented by stratified patient-level bootstrap 95% confidence intervals (2,000 resamples) computed on pooled out-of-fold predictions (`n = 303`).

For external validation comparisons, paired bootstrap resampling with 2,000 iterations was used to estimate 95% confidence intervals for selected external performance differences.

Comparisons were performed using paired observations from the same hospital and model configurations.

These intervals quantify uncertainty associated with resampling the evaluated external patients, conditional on the fitted models.

They do not fully incorporate model-development uncertainty, repeated model selection or the effects of using external datasets to motivate subsequent experimental configurations.

Statistical findings were interpreted cautiously, particularly for Switzerland, which contained only eight disease-negative records.

## 3.12 Model Interpretability

Model interpretability was evaluated in two stages: an initial held-out 80/20 permutation importance analysis (`results/explainability/`) and an expanded leakage-free modular explainability framework (`explainability_v2`) supporting global, local, cross-cohort, and stability diagnostics.

1. **Five-Fold Held-Out Permutation Importance**: Across all seven active `benchmark_v2` classifiers, raw clinical predictors were permuted 30 times on each untouched outer validation fold (`n ≈ 61`) using the fold-fitted `Pipeline` (`ColumnTransformer` + estimator), measuring mean ROC-AUC decrease.
2. **Model-Specific Analytical SHAP Attributions**: Exact analytical SHAP values were computed strictly for mathematically compatible architectures: `shap.LinearExplainer` (standardized additive log-odds scale, reference = Cleveland training fold transformed mean) for Logistic Regression; `shap.TreeExplainer` (probability space for Random Forest; log-odds margin space for XGBoost and Gradient Boosting). Unsupported architectures (`Support Vector Machine`, `K-Nearest Neighbors`, `MLP Classifier`, `Soft Voting (Calibrated)`, `Dummy Classifier`) explicitly return `status="unavailable"` rather than fabricated or approximated attributions.
3. **One-Hot Aggregation & Consistency Verification**: Additive Shapley values across one-hot encoded dummy columns (`cp`, `restecg`, `slope`, `thal`) were summed back to the 13 original clinical variables, preserving exact local accuracy (`base_value + sum(clinical_SHAP) == model_raw_output`, verified across all 303 Cleveland OOF rows with max error `< 1e-6`).
4. **Explanation Stability & Cross-Cohort Comparison**: Five-fold rank stability was quantified via pairwise Spearman $\rho$, Kendall $\tau$, and Top-3 Jaccard overlap across all $\binom{5}{2} = 10$ fold pairs. Cohort-level explanation alignment compared Cleveland OOF mean `|SHAP|` profiles against zero-corrected Hungary (`n = 294`), VA Long Beach (`n = 200`), and heavily imputed Switzerland (`n = 123`).

All attributions quantify statistical model reliance in historical observational data and do not establish causality or imply that modifying an attributed clinical variable would prevent coronary disease.

## 3.13 Reproducibility

The implementation was developed in Python using scikit-learn, XGBoost, CatBoost, LightGBM, pandas, NumPy and Matplotlib.

Experiment configurations, individual predictions, performance summaries and figures were saved in separate output directories.

Source code was version-controlled using Git, with research development conducted on the `research-v2` branch.

Exact software versions were recorded in `requirements-research.txt`.

**Before submission, the final manuscript will additionally document the precise Git commit, hyperparameter search spaces, fitted preprocessing configurations, random seeds and data-access procedures.**

## 3.14 Methodological Limitations

The datasets are relatively small and originate from historical clinical cohorts.

Hospital populations differ in disease prevalence, feature availability and missing-data patterns.

The external cohorts informed several later modeling decisions, including feature ablation and missingness-augmentation settings. Accordingly, those results should not be interpreted as confirmation from untouched independent test data.

The analysis also does not establish clinical utility, prospective validity or causal relationships among predictors and outcomes.

Further evaluation on independent contemporary clinical datasets would be necessary before clinical deployment.


# 4. Results

## 4.1 Internal Model Performance

Seven machine learning classifiers were evaluated on the Cleveland cohort using five-fold outer and three-fold inner nested cross-validation.

Logistic Regression achieved the highest mean ROC-AUC of 0.9193, followed by Random Forest (0.9136), CatBoost (0.9088), SVM RBF (0.9069), Extra Trees (0.9027), XGBoost (0.8944) and LightGBM (0.8919).

| Model | ROC-AUC (mean ± SD) | Sensitivity | F1-score | Brier score |
|---|---|---:|---:|---:|
| Logistic Regression | 0.9193 ± 0.0240 | 0.7981 | 0.8366 | 0.1149 |
| Random Forest | 0.9136 ± 0.0212 | 0.7696 | 0.8129 | 0.1247 |
| CatBoost | 0.9088 ± 0.0208 | 0.7622 | 0.7997 | 0.1243 |
| SVM RBF | 0.9069 ± 0.0392 | 0.8127 | 0.8341 | 0.1183 |
| Extra Trees | 0.9027 ± 0.0258 | 0.7839 | 0.7991 | 0.1291 |
| XGBoost | 0.8944 ± 0.0192 | 0.7693 | 0.8010 | 0.1309 |
| LightGBM | 0.8919 ± 0.0229 | 0.7550 | 0.7771 | 0.1407 |

Logistic Regression also achieved the lowest mean Brier score, indicating the lowest overall probabilistic prediction error among the evaluated algorithms.

SVM RBF demonstrated the highest mean sensitivity of 0.8127, compared with 0.7981 for Logistic Regression.

Although Logistic Regression ranked first in several metrics, the differences between the leading classifiers were relatively small. These descriptive results do not establish statistically significant superiority.

**Figure 1:** Nested cross-validation ROC-AUC comparison.

### 4.1.1 Standardized 8-Model and Calibrated Ensemble Internal Results (Benchmark v2)

In the expanded `benchmark_v2` nested cross-validation on Cleveland (`n = 303`, 5 outer x 3 inner folds), **MLP Classifier** achieved the highest outer-fold mean ROC-AUC (`0.9189 ± 0.0265`, Nadeau–Bengio 95% CI `[0.8695, 0.9683]`), closely followed by **Soft Voting (Calibrated)** (`0.9177 ± 0.0251`, NB 95% CI `[0.8710, 0.9644]`), **Logistic Regression** (`0.9170 ± 0.0255`, NB 95% CI `[0.8695, 0.9646]`), **K-Nearest Neighbors** (`0.9166 ± 0.0225`), and **Support Vector Machine** (`0.9114 ± 0.0279`). All seven active classifiers substantially outperformed the **Dummy Classifier** baseline (`0.5000` ROC-AUC, `0.4587` AP, `0.2483` Brier).

| Model | ROC-AUC (mean ± SD) | NB 95% CI (ROC-AUC) | PR-AUC (AP) | Bal. Acc. | Sensitivity | Specificity | F1-score | MCC | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP Classifier | 0.9189 ± 0.0265 | [0.8695, 0.9683] | 0.9160 | 0.8439 | 0.7910 | 0.8968 | 0.8263 | 0.6962 | 0.1156 |
| Soft Voting (Calibrated) | 0.9177 ± 0.0251 | [0.8710, 0.9644] | 0.9146 | 0.8468 | 0.7910 | 0.9027 | 0.8290 | 0.7016 | **0.1150** |
| Logistic Regression | 0.9170 ± 0.0255 | [0.8695, 0.9646] | 0.9147 | 0.8530 | 0.7910 | **0.9150** | 0.8359 | 0.7161 | 0.1170 |
| K-Nearest Neighbors | 0.9166 ± 0.0225 | [0.8748, 0.9585] | 0.9152 | 0.8481 | 0.8056 | 0.8907 | 0.8324 | 0.7035 | 0.1155 |
| Support Vector Machine | 0.9114 ± 0.0279 | [0.8594, 0.9634] | 0.9120 | **0.8608** | **0.8127** | 0.9089 | **0.8456** | **0.7289** | 0.1155 |
| Random Forest | 0.9089 ± 0.0282 | [0.8564, 0.9615] | 0.9087 | 0.8239 | 0.7693 | 0.8784 | 0.8045 | 0.6553 | 0.1285 |
| XGBoost | 0.9012 ± 0.0222 | [0.8597, 0.9426] | 0.8954 | 0.8244 | 0.7765 | 0.8723 | 0.8059 | 0.6563 | 0.1276 |
| Gradient Boosting | 0.8966 ± 0.0180 | [0.8631, 0.9302] | 0.8934 | 0.8070 | 0.7479 | 0.8661 | 0.7846 | 0.6213 | 0.1343 |
| Dummy Classifier | 0.5000 ± 0.0000 | [0.5000, 0.5000] | 0.4587 | 0.5000 | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 0.2483 |

**Soft Voting (Calibrated)** achieved the lowest outer-fold mean Brier score (`0.1150`) and the highest pooled out-of-fold ROC-AUC (`0.9156`, stratified bootstrap 95% CI `[0.8842, 0.9464]`), while **Support Vector Machine** achieved the highest thresholded balanced accuracy (`0.8608`), sensitivity (`0.8127`), F1-score (`0.8456`), and MCC (`0.7289`). Mean fold tuning/fit wall times ranged from `0.0068 s` (Dummy) and `0.3084 s` (Logistic Regression) to `3.6810 s` (MLP), `4.1740 s` (Random Forest), and `6.0969 s` (Soft Voting Calibrated), with per-sample inference below `0.8 ms/sample` across all candidates. Overlapping Nadeau–Bengio and OOF bootstrap confidence intervals across the top five models indicate comparable internal performance rather than statistically decisive separation on `n = 303`.

## 4.2 Ensemble Learning Results

Soft Voting and Stacking were compared against the leading individual classifiers.

Stacking achieved a mean ROC-AUC of 0.9163, while Soft Voting achieved 0.9161. Both remained slightly below Logistic Regression (0.9193).

| Model | ROC-AUC | Sensitivity | Brier score |
|---|---:|---:|---:|
| Logistic Regression | 0.9193 | 0.7981 | 0.1149 |
| Stacking | 0.9163 | 0.7839 | 0.1152 |
| Soft Voting | 0.9161 | 0.7765 | 0.1156 |

Neither ensemble demonstrated an improvement over Logistic Regression in mean ROC-AUC or Brier score.

However, the ensemble configurations and individual models did not receive identical hyperparameter-search budgets. Consequently, these findings should be interpreted as an exploratory comparison rather than evidence that ensemble learning is inherently inferior.

**Figure 2:** Ensemble and individual-model comparison.

## 4.3 Cross-Hospital External Validation

The Cleveland-trained models exhibited substantial differences in predictive performance across the three external hospital datasets.

For Logistic Regression using all thirteen predictors, ROC-AUC decreased from its internal cross-validation mean of 0.9193 to 0.8735 in Hungary, 0.7217 in Switzerland and 0.6855 in VA Long Beach.

Random Forest achieved external ROC-AUC values of 0.8917, 0.7837 and 0.7381, respectively.

These results indicate that internal performance did not consistently transfer to external cohorts.

### Effect of Feature Reduction

Removing `ca`, `thal`, `slope` and `fbs` improved sensitivity in all three external hospital cohorts for both Logistic Regression and Random Forest.

For Logistic Regression, the reduction in false-negative classifications was particularly pronounced:

| Hospital | False negatives: All13 | False negatives: Shared9 |
|---|---:|---:|
| Hungary | 35 | 23 |
| Switzerland | 67 | 46 |
| VA Long Beach | 71 | 35 |

However, the improvements in sensitivity were accompanied by decreases in specificity.

For example, in VA Long Beach, Shared9 Logistic Regression increased sensitivity from 0.5235 to 0.7651, while specificity decreased from 0.7647 to 0.5294.

Thus, reduced-feature modeling changed the balance between disease-positive detection and false-positive classifications rather than uniformly improving all evaluation metrics.

### 4.3.1 Standardized Frozen-Model Cross-Cohort Generalization (Phase 4 Exploratory Audit)

When the frozen Cleveland-trained `benchmark_v2` pipelines (`n = 303`, zero external tuning or threshold adjustment) were evaluated on zero-corrected external hospital cohorts (`chol=0` and `trestbps=0` reclassified as missing), internal rankings did not preserve external robustness. Although **MLP Classifier** led internal Cleveland nested CV (`0.9189` ROC-AUC), it suffered the sharpest external degradation (Hungary `0.8337`, Switzerland `0.6043`, VA Long Beach `0.6461`; Brier up to `0.4081` in VA Long Beach and `0.6842` on raw uncleaned Switzerland). By contrast, **Soft Voting (Calibrated)** (`0.8956` Hungary, `0.7750` Switzerland, `0.7177` VA Long Beach), **Random Forest** (`0.8979`, `0.7620`, `0.7321`), and **Logistic Regression** (`0.8935`, `0.7478`, `0.7029`) retained markedly stronger discrimination and lower probability error.

| Hospital (Zero-Corrected) | Model | ROC-AUC | Sensitivity | Specificity | Brier | ECE | False Negatives |
|---|---|---:|---:|---:|---:|---:|---:|
| Hungary (`n=294`, pos=106) | Soft Voting (Calibrated) | 0.8956 | 0.5849 | 0.9574 | **0.1323** | 0.1008 | 44 |
| Hungary (`n=294`, pos=106) | Logistic Regression | 0.8935 | 0.5849 | 0.9628 | 0.1326 | **0.0895** | 44 |
| Hungary (`n=294`, pos=106) | Random Forest | **0.8979** | 0.4906 | **0.9681** | 0.1421 | 0.1074 | 54 |
| Hungary (`n=294`, pos=106) | MLP Classifier | 0.8337 | **0.6321** | 0.8883 | 0.1713 | 0.1404 | **39** |
| Switzerland (`n=123`, pos=115) | Soft Voting (Calibrated) | **0.7750** | **0.5304** | **0.8750** | 0.2777 | **0.4251** | **54** |
| Switzerland (`n=123`, pos=115) | Logistic Regression | 0.7478 | 0.5217 | **0.8750** | **0.2724** | 0.4256 | 55 |
| Switzerland (`n=123`, pos=115) | Random Forest | 0.7620 | 0.4696 | 0.7500 | 0.2813 | 0.4478 | 61 |
| Switzerland (`n=123`, pos=115) | MLP Classifier | 0.6043 | 0.5130 | 0.5000 | 0.4032 | 0.4669 | 56 |
| VA Long Beach (`n=200`, pos=149) | Soft Voting (Calibrated) | 0.7177 | 0.4698 | 0.8431 | **0.2849** | 0.3236 | 79 |
| VA Long Beach (`n=200`, pos=149) | Logistic Regression | 0.7029 | **0.4832** | 0.8431 | 0.2881 | **0.3223** | **77** |
| VA Long Beach (`n=200`, pos=149) | Random Forest | **0.7321** | 0.4698 | **0.8824** | 0.2853 | 0.3434 | 79 |
| VA Long Beach (`n=200`, pos=149) | MLP Classifier | 0.6461 | 0.4430 | 0.8039 | 0.4081 | 0.3984 | 83 |

Consistent with the earlier sensitivity analysis, reclassifying implausible `chol=0` and `trestbps=0` measurements as missing reduced false negatives and Brier error in Switzerland and VA Long Beach across the evaluated models (e.g., Soft Voting Calibrated Switzerland false negatives fell from 67 to 54 and Brier from `0.3276` to `0.2777`; Logistic Regression false negatives fell from 70 to 55 and Brier from `0.3589` to `0.2724`).

In the expanded predefined feature-availability ablation (`F0_All13` through `F4_Shared9`, zero-corrected externals), excluding `ca`, `thal`, `slope`, and `fbs` substantially reduced false negatives across all three hospitals for Soft Voting (Calibrated) (VA Long Beach FN: `77 -> 26`, sensitivity `0.4832 -> 0.8255`, Brier `0.2852 -> 0.1780`; Switzerland FN: `54 -> 28`, Brier `0.2785 -> 0.1639`) and Logistic Regression (VA Long Beach FN: `77 -> 22`, sensitivity `0.4832 -> 0.8523`), accompanied by expected specificity reductions (`0.8431 -> 0.4902` in VA Long Beach).

In the separate simulated missingness experiment conducted strictly on Cleveland 5-fold outer validation folds (`auxiliary_mcar` and `clinical_mcar`, 0% to 70% MCAR masking, 10 seeds per fold), train-fold mask augmentation (`All13_mask_augmented`) reduced Brier error relative to `All13_standard` at 70% auxiliary MCAR missingness for both Logistic Regression (`0.1336` vs. `0.1574`) and Random Forest (`0.1462` vs. `0.1737`), whereas MLP Classifier performed worse under mask augmentation (`0.2330` Brier vs. `0.1573`). Under severe global `clinical_mcar` (70% missingness across all 11 non-demographic clinical features), discrimination degraded across all strategies (`0.7768`–`0.7939` ROC-AUC).

## 4.4 Feature-Ablation Analysis

Feature ablation was performed using six configurations, ranging from all thirteen predictors to nine shared predictors.

The experiments indicated that excluding `ca` was associated with improvements in Logistic Regression ROC-AUC across the external cohorts.

For example, removing `ca` alone increased Logistic Regression ROC-AUC from 0.7217 to approximately 0.767 in Switzerland, and from 0.6855 to approximately 0.712 in VA Long Beach.

Excluding both `ca` and `thal` produced additional improvements in some Random Forest evaluations. The eleven-feature configuration achieved ROC-AUC values of approximately 0.897 in Hungary, 0.775 in Switzerland and 0.750 in VA Long Beach.

No configuration consistently maximized discrimination, sensitivity, specificity and probability accuracy across all hospitals.

These findings suggest that a smaller set of consistently available measurements may improve aspects of external performance, although the optimal feature configuration depends on the hospital, algorithm and evaluation metric.

**Figure 3:** Feature-ablation comparison across external hospitals.

## 4.5 Missingness-Augmented Training

Simulated feature masking was evaluated as an alternative to excluding poorly available predictors.

For Random Forest, missingness augmentation reduced the Brier score relative to the standard thirteen-feature model in all three external cohorts.

| Hospital | Standard All13 | Mask-augmented All13 | Standard Shared9 |
|---|---:|---:|---:|
| Hungary | 0.139 | 0.127 | 0.132 |
| Switzerland | 0.280 | 0.198 | 0.195 |
| VA Long Beach | 0.257 | 0.189 | 0.185 |

The augmented model achieved the lowest reported Random Forest Brier score in Hungary, whereas Shared9 remained slightly better in Switzerland and VA Long Beach.

These results suggest that simulated missingness can improve robustness relative to conventional full-feature training. However, the masking strategy did not consistently outperform feature reduction.

The augmentation probabilities were exploratory and informed by external feature-availability patterns, limiting claims of independent generalization.

**Figure 4:** External Brier-score comparison for missingness-robust training.

## 4.6 Effect of Invalid-Zero Correction

Data auditing identified 123 zero-coded cholesterol measurements in Switzerland and 49 in VA Long Beach, together with one zero-coded resting blood pressure measurement in VA Long Beach.

These measurements were treated as missing in a separate sensitivity analysis.

The correction reduced the Brier score for all eight affected hospital/model/feature-set configurations.

The largest reduction was observed for thirteen-feature Logistic Regression in Switzerland, where the Brier score decreased by 0.1402.

For nine-feature Logistic Regression, sensitivity increased by 0.1739 in Switzerland and 0.0872 in VA Long Beach after correction.

However, some corrections reduced specificity, while ROC-AUC changes were generally smaller.

This indicates that correcting invalid measurements can change predicted probabilities and classification outcomes without necessarily producing large improvements in ranking discrimination.

These findings emphasize the importance of distinguishing genuinely observed measurements from invalid or unavailable clinical values.

## 4.7 Model Interpretability

Permutation importance was used to investigate feature reliance in Logistic Regression and Random Forest.

In Logistic Regression, `ca` produced the largest approximate mean decrease in held-out ROC-AUC when permuted, followed by chest pain type (`cp`).

For Random Forest, `cp` ranked first, followed by `ca`.

The importance of `ca` is noteworthy because it was missing for approximately 99% of patients in Hungary, 96% in Switzerland and 99% in VA Long Beach.

This provides a plausible mechanism for the observed differences between full-feature and reduced-feature external evaluations.

Nevertheless, permutation importance is not a causal analysis. The reported results are derived from repeated feature permutations on a fixed Cleveland holdout sample and do not establish population-level feature importance.

**Figure 5:** Permutation importance for Logistic Regression and Random Forest.

### 4.7.1 Modular SHAP, Stability, and Cross-Cohort Explanation Findings (`explainability_v2`)

Across all 303 Cleveland out-of-fold patients, analytical SHAP explanations satisfied exact local additivity (`max_fold_additivity_error < 1e-6` across Logistic Regression, Random Forest, XGBoost, and Gradient Boosting). Global SHAP importance and 5-fold held-out permutation importance converged on the same dominant predictors (`ca`, `thal`, `cp`, `oldpeak`, `thalach`), with `thalach` exhibiting consistent inverse association with predicted risk (Spearman correlation with SHAP value: `-0.9957` in Logistic Regression, `-0.9278` in Random Forest):

| Model | Explanation Scale | Top-1 (`mean \|SHAP\|`) | Top-2 (`mean \|SHAP\|`) | Top-3 (`mean \|SHAP\|`) | Top-4 (`mean \|SHAP\|`) | SHAP 5-Fold Spearman $\rho$ | Perm. 5-Fold Spearman $\rho$ |
|---|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | `log_odds` | `ca` (0.5509) | `thal` (0.4266) | `cp` (0.4139) | `oldpeak` (0.2880) | **0.9489** | 0.6357 |
| Random Forest | `probability` | `thal` (0.1112) | `cp` (0.0878) | `ca` (0.0780) | `oldpeak` (0.0426) | **0.9445** | 0.6176 |
| XGBoost | `log_odds` | `ca` (0.7458) | `cp` (0.7019) | `thal` (0.5812) | `oldpeak` (0.3323) | 0.8824 | 0.6368 |
| Gradient Boosting | `log_odds` | `ca` (0.6448) | `cp` (0.6219) | `thal` (0.5510) | `oldpeak` (0.3210) | 0.8474 | 0.6031 |

Global SHAP rankings demonstrated substantially higher cross-fold stability (Spearman $\rho = 0.8474$–$0.9489$; Top-3 Jaccard `0.80`–`1.00`) than held-out permutation ROC-AUC drops ($\rho = 0.5648$–$0.6505$ for linear/tree/SVM/MLP; `0.4231` for KNN), reflecting the higher variance of single-fold ROC-AUC permutation on ~61-patient test folds.

Cross-cohort explanation comparison revealed why external missingness systematically depressed sensitivity under `All13` models: because `ca` is missing in 98.98% of Hungary and 99.00% of VA Long Beach records, median imputation sets `ca = 0.0`, producing a nearly constant negative log-odds offset (`-0.552` relative to the Cleveland training mean; `18.00%`–`18.56%` of total attribution share in Logistic Regression) even though `ca` was virtually unmeasured. Local patient-level inspections (e.g., Cleveland True Positive Row #1, `LR p = 0.978`, driven by `ca=+1.781`, `thalach=+0.613`, `cp=+0.460`; False Negative Row #16, `LR p = 0.260`, pulled down by `ca=-0.552` and `thalach=-0.307`) illustrated signed positive/negative clinical contributions, while unsupported architectures (`Soft Voting (Calibrated)`, `MLP Classifier`, `SVM`, `KNN`) explicitly returned `status="unavailable"`. Overall feature attributions confirm strong model reliance on `ca` and `thal` without implying causal mechanisms.

## 4.8 Calibration Analysis (Development-Fitted Post-Hoc Calibration)

Post-hoc probability calibration (`sigmoid` and `isotonic`) was fitted strictly via 3-fold internal CV within Cleveland training data (`n = 303`) and evaluated both internally on Cleveland outer OOF predictions and externally on zero-corrected hospital cohorts. Internally on Cleveland OOF, **sigmoid (Platt) scaling** improved Brier score, ECE, and recalibration slope toward `1.0` for Random Forest (Brier `0.1294 -> 0.1193`, ECE `0.0994 -> 0.0544`, slope `1.6644 -> 1.1529`), Logistic Regression (Brier `0.1170 -> 0.1142`, ECE `0.0768 -> 0.0517`, slope `1.4275 -> 1.1949`), Support Vector Machine (`0.1246 -> 0.1188`), and XGBoost (`0.1301 -> 0.1273`), whereas `isotonic` calibration tended to overfit small-sample folds (raising Random Forest log loss from `0.4150` to `0.4961` and depressing slopes to `0.54`–`0.78`). Externally, positive calibration intercepts persisted across hospitals (`+0.70` to `+1.06` in Hungary; `+1.50` to `+1.77` in VA Long Beach; `+2.95` to `+3.68` in Switzerland), demonstrating that development-cohort calibration cannot correct prevalence shift across institutions (`36.1%` Hungary, `45.9%` Cleveland, `74.5%` VA, `93.5%` Switzerland).

## 4.9 Paired Ensemble vs. Individual Baseline Comparisons

Using 2,000-resample paired stratified bootstrap comparisons and McNemar tests (`threshold = 0.50`), **Soft Voting (Calibrated)** achieved statistically consistent improvements over **MLP Classifier** across all three external cohorts in paired ROC-AUC (Hungary `+0.0619`, 95% CI `[0.0290, 0.1011]`; Switzerland `+0.1707`, `[0.0098, 0.3467]`; VA Long Beach `+0.0716`, `[0.0128, 0.1308]`) and Brier score (`-0.0391`, `-0.1255`, `-0.1232`), and improved over **Random Forest** on Cleveland OOF (`+0.0104` ROC-AUC `[0.0023, 0.0194]`, `-0.0135` Brier `[-0.0196, -0.0073]`). Conversely, Soft Voting (Calibrated) remained statistically indistinguishable from **Logistic Regression** on Cleveland OOF (`delta_roc_auc = +0.0013` `[-0.0045, 0.0077]`, McNemar `p = 0.7266`) and Hungary (`+0.0021` `[-0.0040, 0.0085]`, McNemar `p = 1.0000`).

## 4.10 Age and Recorded-Sex Subgroup Audit

Stratified evaluation across recorded sex (`Female`, `Male`) and age bands (`<50`, `50–60`, `>60`) revealed acute cohort-level sample constraints that preclude broad fairness claims. In Switzerland, all 10 female patients were disease-positive (`0` negative), rendering ROC-AUC and specificity undefined (`NaN`). VA Long Beach included only 6 female records (`3` positive, `3` negative), and Hungary contained only 9 patients aged `>60`. Within Cleveland OOF, Soft Voting (Calibrated) achieved ROC-AUC `0.9239` in females (`n = 97`) vs. `0.8986` in males (`n = 206`), whereas in Hungary (`n = 81` females, only `12` positive), external sensitivity for females fell to `0.4167` vs. `0.6064` in males (`n = 213`). These descriptive differences reflect prevalence shift, missingness heterogeneity, and small subgroup counts rather than causal or inherent algorithmic bias.

# 5. Discussion

## 5.1 Main Findings

The central finding of this study is that predictive performance within a development cohort does not guarantee comparable performance across hospital datasets.

Although MLP Classifier achieved the highest mean internal ROC-AUC in `benchmark_v2` (`0.9189`), it experienced the sharpest cross-hospital degradation on external cohorts (`0.6043` in Switzerland, `0.6461` in VA Long Beach), whereas simpler Logistic Regression, Random Forest, and Soft Voting (Calibrated) generalized substantially better. This reinforces that model complexity selected solely on small single-center data (`n = 303`) can amplify vulnerability to domain shift.

Feature availability emerged as an important practical consideration. The strong reliance of the full-feature models on `ca`, combined with its extensive missingness in external hospitals, provides a plausible explanation for some of the observed performance differences.

## 5.2 Feature Reduction Versus Missingness Augmentation

Feature reduction and simulated missingness augmentation offered different advantages.

Separating simulated Cleveland MCAR missingness from natural external-hospital missingness clarified that train-time mask augmentation improves probability accuracy (Brier score) under high missingness of auxiliary tests (`ca`, `thal`, `slope`, `fbs`) for Logistic Regression and Random Forest, while `Shared9` remains immune to missingness in those four tests at the cost of lower peak performance when all 13 predictors are genuinely available (`0.8836` vs. `0.9170` Cleveland Logistic Regression ROC-AUC).

Reduced-feature models frequently improved disease-positive detection externally, but these gains often occurred alongside lower specificity.

Missingness augmentation improved Brier scores compared with full-feature training in several evaluations, but it did not consistently surpass reduced-feature approaches.

Therefore, neither strategy can be considered universally superior based on the present experiments.

The choice between retaining, removing or masking clinical features should consider measurement availability, expected clinical workflow, false-negative and false-positive consequences, and external probability reliability.

## 5.3 Importance of Data Quality

The invalid-zero correction experiment demonstrated that preprocessing decisions can materially affect predicted probabilities.

In particular, treating physiologically implausible zero cholesterol measurements as missing improved Brier scores in several evaluations.

This reinforces the importance of auditing dataset encoding conventions before model development or external validation.

However, correction through imputation cannot recover unavailable measurements, and improvements observed in these historical cohorts may not generalize to contemporary clinical settings.

## 5.4 Clinical Interpretation

Sensitivity and specificity reflect different consequences of classification errors.

Greater sensitivity reduces the proportion of disease-positive patients classified as negative, while greater specificity reduces false-positive classifications.

The reduced-feature models often improved sensitivity at the cost of specificity. Whether this trade-off is desirable depends on the intended clinical application, disease prevalence, subsequent testing pathways and the harms associated with each type of error.

The present study does not establish a clinically appropriate decision threshold or demonstrate clinical utility.

The models should therefore be considered research classifiers rather than diagnostic systems suitable for patient care.

## 5.5 Study Limitations

Several limitations should be acknowledged.

First, the datasets are relatively small, particularly the Switzerland cohort, which contains only eight disease-negative records.

Second, the cohorts are historical and may not reflect modern diagnostic practices or contemporary patient populations.

Third, the external datasets were examined repeatedly while developing feature-reduction, augmentation and cleaning experiments. As a result, these analyses are **exploratory cross-cohort robustness evaluations** rather than independent confirmation from untouched unseen test data, and deployment candidates must never be selected retrospectively from external test outcomes.

Fourth, the bootstrap confidence intervals are conditional on fitted models and do not fully capture training-sample or model-selection uncertainty, while subgroup audits in Switzerland (`n = 10` females, `0` negatives) and VA Long Beach (`n = 6` females) suffer from extreme small-sample limitations.

Fifth, model configurations differed in their earlier exploratory hyperparameter tuning procedures, although `benchmark_v2` standardized nested tuning across all eight candidates and the calibrated soft-voting ensemble.

Finally, although permutation importance provides information about model reliance, it cannot identify causal relationships between clinical features and disease.

## 5.6 Future Research

Future work should evaluate a prespecified feature-selection and missing-data strategy on independent clinical datasets.

Additional investigations could examine calibration under distribution shift, training-time missingness simulation selected exclusively through internal validation, and decision-threshold selection based on clearly defined clinical objectives.

Independent prospective evaluation and collaboration with clinical experts would be necessary before investigating practical clinical deployment.

# 6. Conclusion

This study investigated the robustness of heart disease classification models across four historical clinical datasets, with particular attention to feature availability, missing-data handling and preprocessing choices.

Logistic Regression achieved the highest mean internal ROC-AUC among seven evaluated classifiers, while the tested voting and stacking ensembles provided no clear additional benefit.

External hospital evaluations revealed substantial performance variation. Reduced-feature models generally improved sensitivity but frequently decreased specificity, while missingness-augmented learning improved probability error relative to standard full-feature training in several evaluations.

Correcting invalid zero-coded clinical measurements further demonstrated that data-quality decisions can influence predictive behavior.

Overall, the results highlight the importance of external validation, consistent clinical measurements and careful preprocessing in evaluating machine learning systems for heart disease classification.

The study provides exploratory comparative evidence, but further independently designed validation is required before drawing conclusions about clinical applicability.

# References (Preliminary)

[1] Riley, R. D., et al. (2024). Evaluation of clinical prediction models (part 1): From development to external validation. *BMJ*, 384, e074819. https://doi.org/10.1136/bmj-2023-074819

[2] Riley, R. D., et al. (2024). Evaluation of clinical prediction models (part 2): How to undertake an external validation study. *BMJ*. https://pmc.ncbi.nlm.nih.gov/articles/10788734/

[3] UCI Machine Learning Repository. Heart Disease Dataset. https://archive.ics.uci.edu/dataset/45/heart+disease

[4] Strategies for detecting and mitigating dataset shift in machine learning for health predictions: A systematic review (2025). https://pubmed.ncbi.nlm.nih.gov/40876698/

[5] Collins, G. S., et al. (2024). TRIPOD+AI statement: Updated guidance for reporting clinical prediction models that use regression or machine learning methods. *BMJ*, 385, e078378. https://doi.org/10.1136/bmj-2023-078378



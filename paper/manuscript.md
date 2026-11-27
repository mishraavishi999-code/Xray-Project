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

# References (Preliminary)

[1] Riley, R. D., et al. (2024). Evaluation of clinical prediction models (part 1): From development to external validation. *BMJ*, 384, e074819. https://doi.org/10.1136/bmj-2023-074819

[2] Riley, R. D., et al. (2024). Evaluation of clinical prediction models (part 2): How to undertake an external validation study. *BMJ*. https://pmc.ncbi.nlm.nih.gov/articles/10788734/

[3] UCI Machine Learning Repository. Heart Disease Dataset. https://archive.ics.uci.edu/dataset/45/heart+disease

[4] Strategies for detecting and mitigating dataset shift in machine learning for health predictions: A systematic review (2025). https://pubmed.ncbi.nlm.nih.gov/40876698/

[5] Collins, G. S., et al. (2024). TRIPOD+AI statement: Updated guidance for reporting clinical prediction models that use regression or machine learning methods. *BMJ*, 385, e078378. https://doi.org/10.1136/bmj-2023-078378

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

## 3.5 Ensemble Learning

Two ensemble approaches were investigated using Logistic Regression, Support Vector Machine, Random Forest and CatBoost as component classifiers.

Soft voting combined predicted class probabilities from the individual classifiers.

Stacking employed a meta-classifier trained on cross-validated predictions generated from the component models.

Both approaches were evaluated using the same outer validation folds employed in the individual-model benchmark.

The ensemble configurations were exploratory and were not subjected to an identical hyperparameter-search budget as the nested-tuned individual models.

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

- ROC-AUC and precision-recall AUC for discrimination.
- Accuracy, balanced accuracy and F1-score for classification performance.
- Sensitivity and specificity for disease-positive and disease-negative classification.
- False-positive and false-negative counts for threshold-dependent errors.
- Brier score for overall probabilistic prediction error.
- Calibration curves for exploratory assessment of probability reliability.

A decision threshold of 0.5 was used in the reported feature-ablation comparisons.

Threshold sensitivity analyses examined the effects of alternative thresholds without treating thresholds optimized on external data as independently validated.

## 3.11 Statistical Analysis

Paired bootstrap resampling with 2,000 iterations was used to estimate 95% confidence intervals for selected external performance differences.

Comparisons were performed using paired observations from the same hospital and model configurations.

These intervals quantify uncertainty associated with resampling the evaluated external patients, conditional on the fitted models.

They do not fully incorporate model-development uncertainty, repeated model selection or the effects of using external datasets to motivate subsequent experimental configurations.

Statistical findings were interpreted cautiously, particularly for Switzerland, which contained only eight disease-negative records.

## 3.12 Model Interpretability

Permutation feature importance was evaluated for Logistic Regression and Random Forest using a stratified 80/20 split of the Cleveland dataset.

The models were fitted using the training portion of the split, and importance was assessed using the held-out test records.

Each clinical predictor was permuted 30 times, and the resulting changes in ROC-AUC were summarized.

Permutation importance was interpreted as a measure of model reliance rather than evidence of a causal relationship between clinical variables and disease.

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


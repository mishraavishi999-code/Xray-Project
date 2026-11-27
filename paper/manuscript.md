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

# 5. Discussion

## 5.1 Main Findings

The central finding of this study is that predictive performance within a development cohort does not guarantee comparable performance across hospital datasets.

Although Logistic Regression achieved the highest mean internal ROC-AUC, externally evaluated models experienced substantial variation in discrimination, sensitivity and probability accuracy.

The results also suggest that increasing model complexity does not necessarily improve predictive performance in small tabular clinical datasets.

Feature availability emerged as an important practical consideration. The strong reliance of the full-feature models on `ca`, combined with its extensive missingness in external hospitals, provides a plausible explanation for some of the observed performance differences.

## 5.2 Feature Reduction Versus Missingness Augmentation

Feature reduction and simulated missingness augmentation offered different advantages.

Reduced-feature models frequently improved disease-positive detection, but these gains often occurred alongside lower specificity.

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

Third, the external datasets were examined repeatedly while developing feature-reduction, augmentation and cleaning experiments. As a result, these analyses are exploratory rather than independent confirmation of an optimized methodology.

Fourth, the bootstrap confidence intervals are conditional on fitted models and do not fully capture training-sample or model-selection uncertainty.

Fifth, model configurations differed in their hyperparameter tuning procedures, limiting some direct comparisons.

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



# Heart Disease Risk Prediction

> **INT4203 Individual AI Assignment**
> Avishi Mishra (i26041925)

An end-to-end machine learning pipeline that predicts the risk of heart disease
using the UCI Cleveland Heart Disease dataset. Includes model training,
comparative evaluation, SHAP explainability, and an interactive Streamlit web
application.

---

## Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/mishraavishi999-code/Xray-Project.git
cd Xray-Project

# 2. Create a virtual environment (recommended)
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the Streamlit app
streamlit run app.py
```

The app opens at **http://localhost:8501**. The dataset is downloaded
automatically on first run.

---

## Project Structure

```
AvishiMishra_i26041925_AI/
|
|-- app.py                          # Streamlit web application (Stage 9)
|-- requirements.txt                # Pinned Python dependencies
|-- README.md                       # This file
|-- REPORT_NOTES.md                 # Running methodology notes for the report
|
|-- data/
|   |-- heart_cleveland.csv         # UCI Cleveland dataset (auto-downloaded)
|
|-- src/
|   |-- __init__.py
|   |-- data_loader.py              # Stage 1: Data loading & binarisation
|   |-- preprocessing.py            # Stage 2: Imputation, scaling, encoding
|   |-- split.py                    # Stage 3: Stratified train/test split
|   |-- explainability.py           # Stage 8: SHAP analysis & fairness
|   |-- evaluation.py               # Stage 7: Model comparison & figures
|   |
|   |-- models/
|       |-- __init__.py
|       |-- logistic_regression.py  # Stage 4: Baseline LR with CV tuning
|       |-- random_forest.py        # Stage 5: RF with grid search
|       |-- xgboost_model.py        # Stage 6: XGBoost with grid search
|
|-- figures/                        # Generated plots (for report)
    |-- roc_curves.png
    |-- confusion_matrices.png
    |-- metrics_comparison.png
    |-- feature_importance.png
    |-- cv_scores_boxplot.png
    |-- shap_summary_beeswarm.png
    |-- shap_bar.png
    |-- shap_waterfall_tp.png
    |-- shap_waterfall_fn.png
    |-- streamlit_app_screenshot.png
```

---

## Dataset

**UCI Heart Disease (Cleveland subset)**

- **Source**: [UCI ML Repository](https://archive.ics.uci.edu/ml/datasets/Heart+Disease)
- **Samples**: 303 patients
- **Features**: 13 clinical attributes (age, sex, chest pain type, blood
  pressure, cholesterol, ECG results, etc.)
- **Target**: Binary — 0 (no disease) vs 1 (disease present)
- **Class balance**: 54.1% no disease / 45.9% disease

The dataset is downloaded automatically from the UCI archive on first run and
cached in `data/heart_cleveland.csv`.

---

## Pipeline Overview

| Stage | Module | Description |
|---|---|---|
| 1 | `data_loader.py` | Downloads UCI Cleveland dataset, assigns column names, binarises target |
| 2 | `preprocessing.py` | Imputes 6 missing values, scales continuous features (StandardScaler), one-hot encodes nominals |
| 3 | `split.py` | 80/20 stratified split (seed=42), 5-fold StratifiedKFold CV |
| 4 | `logistic_regression.py` | L2-regularised LR baseline, grid search over C |
| 5 | `random_forest.py` | 100-tree RF, grid search over 81 hyperparameter combos |
| 6 | `xgboost_model.py` | XGBoost with conservative lr=0.01, grid search over 54 combos |
| 7 | `evaluation.py` | Generates 5 comparison figures (ROC, confusion matrices, bar chart, feature importance, CV boxplot) |
| 8 | `explainability.py` | SHAP TreeExplainer on RF: beeswarm, bar, waterfall plots + sex/age fairness analysis |
| 9 | `app.py` | Streamlit app: patient input -> risk prediction + SHAP explanation |

---

## Model Results

All models trained on 242 samples, evaluated on 61 held-out test samples
using the same stratified split.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.8852 | 0.8387 | **0.9286** | 0.8814 | 0.9578 |
| **Random Forest** | **0.9016** | 0.8667 | **0.9286** | **0.8966** | **0.9643** |
| XGBoost | 0.8852 | **0.8889** | 0.8571 | 0.8727 | 0.9491 |

**Best model: Random Forest** — highest accuracy (90.2%), F1 (89.7%), and
ROC-AUC (96.4%). XGBoost underperformed due to the small dataset size (242
training samples limit boosting's sequential error-correction advantage).

---

## Running Individual Stages

Each module can be run standalone to reproduce its results:

```bash
# Stage 1: Data loading
python -m src.data_loader

# Stage 2: Preprocessing
python -m src.preprocessing

# Stage 3: Train/test split
python -m src.split

# Stage 4: Logistic Regression
python -m src.models.logistic_regression

# Stage 5: Random Forest
python -m src.models.random_forest

# Stage 6: XGBoost
python -m src.models.xgboost_model

# Stage 7: Evaluation & figures
python -m src.evaluation

# Stage 8: SHAP explainability
python -m src.explainability
```

---

## Explainability (SHAP)

SHAP (SHapley Additive exPlanations) provides:

- **Global explanations**: Which features matter most across all patients
  (beeswarm + bar plots)
- **Local explanations**: Why a specific patient was classified as high/low
  risk (waterfall plots)
- **Fairness analysis**: SHAP value differences across sex and age subgroups

Top 3 features by SHAP importance:
1. `ca` — number of major vessels coloured by fluoroscopy
2. `cp_4.0` — asymptomatic chest pain type
3. `thal_7.0` — reversible thallium defect

---

## Ethical Considerations

- **Sex bias**: The `sex` feature has ~2x higher SHAP impact on female
  predictions (0.049) vs male (0.026), suggesting the model relies more on
  sex when predicting for women. The training data is 67% male.
- **Age gradient**: Model predictions show a monotonic increase in risk with
  age (mean SHAP sum: -0.14 for <50, +0.16 for >60). Younger patients with
  atypical presentations may be under-detected.
- **Dataset limitations**: The Cleveland dataset was collected in 1988 and
  contains only 303 patients from a single hospital. Modern, diverse patient
  populations may show different risk patterns.
- **Not for clinical use**: This is a research prototype. Clinical deployment
  would require validation on contemporary datasets, regulatory approval,
  and integration with clinical workflows.

---

## Requirements

- Python 3.11+
- See `requirements.txt` for exact package versions

---

## Acknowledgements

This project was developed as part of the INT4203 AI module. The UCI Heart
Disease dataset was contributed by:
- Robert Detrano, M.D., Ph.D. (Cleveland Clinic Foundation)
- Hungarian Institute of Cardiology, Budapest
- V.A. Medical Center, Long Beach
- University Hospital, Zurich

SHAP methodology: Lundberg, S.M. & Lee, S.I. (2017). "A Unified Approach to
Interpreting Model Predictions." NeurIPS.

---

## License

This project is for academic purposes only. The UCI Heart Disease dataset is
publicly available for research use.

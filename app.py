"""
Stage 9 -- Streamlit App: Heart Disease Risk Predictor
=======================================================
Interactive web application where a user enters patient clinical values
and receives:
  1. A risk prediction (probability of heart disease)
  2. A SHAP waterfall explanation showing which features drove the prediction

Architecture:
  - On first load, the app trains the Random Forest model (best from Stage 7)
    on the full training set. Training takes ~2 seconds on the 242-sample
    dataset, so we use @st.cache_resource to train only once per session.
  - User inputs are collected via Streamlit widgets (sliders, selectboxes).
  - Inputs are assembled into a DataFrame, preprocessed through the same
    ColumnTransformer pipeline used during training (preventing data leakage),
    then passed to the model for prediction.
  - SHAP TreeExplainer computes per-feature contributions for the specific
    patient, displayed as an interactive waterfall plot.

Run with:
    streamlit run app.py
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

from src.data_loader import load_raw_dataframe
from src.preprocessing import impute_missing, build_preprocessor, get_feature_names_after_transform
from src.split import create_train_test_split, prepare_transformed_data, get_cv_splitter
from src.models.random_forest import tune_random_forest
from src.models.logistic_regression import evaluate_model
from src.explainability import create_shap_explainer, compute_shap_values


# ── Page config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Heart Disease Risk Predictor",
    page_icon="\u2764\ufe0f",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ── Custom CSS for premium look ─────────────────────────────────────────────

st.markdown("""
<style>
    /* Main background */
    .stApp {
        background: linear-gradient(135deg, #0f0c29 0%, #1a1a2e 50%, #16213e 100%);
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #0f0c29 100%);
        border-right: 1px solid rgba(255, 255, 255, 0.1);
    }

    /* Header styling */
    .main-header {
        text-align: center;
        padding: 1.5rem 0;
        margin-bottom: 1rem;
    }
    .main-header h1 {
        color: #e94560;
        font-size: 2.4rem;
        font-weight: 800;
        letter-spacing: -0.5px;
        margin-bottom: 0.3rem;
    }
    .main-header p {
        color: #a0a0b8;
        font-size: 1.05rem;
    }

    /* Risk result cards */
    .risk-card {
        border-radius: 16px;
        padding: 2rem;
        text-align: center;
        margin: 1rem 0;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.08);
    }
    .risk-high {
        background: linear-gradient(135deg, rgba(233, 69, 96, 0.2), rgba(233, 69, 96, 0.05));
        border-color: rgba(233, 69, 96, 0.3);
    }
    .risk-low {
        background: linear-gradient(135deg, rgba(85, 168, 104, 0.2), rgba(85, 168, 104, 0.05));
        border-color: rgba(85, 168, 104, 0.3);
    }
    .risk-card h2 {
        font-size: 1.5rem;
        margin-bottom: 0.5rem;
    }
    .risk-card .probability {
        font-size: 3.5rem;
        font-weight: 800;
        margin: 0.5rem 0;
    }
    .risk-card .label {
        font-size: 1.1rem;
        font-weight: 600;
        letter-spacing: 1px;
        text-transform: uppercase;
    }

    /* Info cards */
    .info-card {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 1.2rem;
        margin: 0.5rem 0;
    }

    /* Section headers */
    .section-header {
        color: #e94560;
        font-size: 1.3rem;
        font-weight: 700;
        margin: 1.5rem 0 0.8rem 0;
        padding-bottom: 0.4rem;
        border-bottom: 2px solid rgba(233, 69, 96, 0.3);
    }

    /* Metric display */
    .metric-row {
        display: flex;
        justify-content: space-around;
        gap: 1rem;
        margin: 1rem 0;
    }
    .metric-item {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
        flex: 1;
    }
    .metric-item .value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #e94560;
    }
    .metric-item .label {
        color: #a0a0b8;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    /* Sidebar section titles */
    .sidebar-section {
        color: #e94560;
        font-size: 0.9rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin: 1.2rem 0 0.5rem 0;
        padding-bottom: 0.3rem;
        border-bottom: 1px solid rgba(233, 69, 96, 0.3);
    }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    /* Slider label colour */
    .stSlider label, .stSelectbox label, .stNumberInput label {
        color: #c8c8e0 !important;
    }
</style>
""", unsafe_allow_html=True)


# ── Model caching ────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Training model (first load only)...")
def load_model_and_explainer():
    """Train the RF model and create SHAP explainer.

    Cached so this only runs once per Streamlit session.
    On the 242-sample dataset, training takes ~2 seconds.

    Returns
    -------
    dict with keys: model, preprocessor, explainer, feature_names,
                    X_train_transformed, metrics
    """
    df = impute_missing(load_raw_dataframe())
    split = create_train_test_split(df)
    data = prepare_transformed_data(split)

    X_train = data["X_train_transformed"]
    X_test = data["X_test_transformed"]
    y_train = data["y_train"]
    y_test = data["y_test"]
    feature_names = data["feature_names"]

    cv = get_cv_splitter()
    rf_result = tune_random_forest(X_train, y_train, cv)
    best_rf = rf_result["best_model"]

    metrics = evaluate_model(best_rf, X_test, y_test, model_name="Random Forest")
    explainer = create_shap_explainer(best_rf, X_train)

    return {
        "model": best_rf,
        "preprocessor": data["preprocessor"],
        "explainer": explainer,
        "feature_names": feature_names,
        "X_train": X_train,
        "metrics": metrics,
    }


# ── Feature input definitions ───────────────────────────────────────────────
# Each entry: (label, widget_type, kwargs)
# This maps directly to the 13 raw features expected by the preprocessor.

CHEST_PAIN_TYPES = {
    "Typical angina (1)": 1,
    "Atypical angina (2)": 2,
    "Non-anginal pain (3)": 3,
    "Asymptomatic (4)": 4,
}

RESTING_ECG_TYPES = {
    "Normal (0)": 0,
    "ST-T wave abnormality (1)": 1,
    "LV hypertrophy (2)": 2,
}

SLOPE_TYPES = {
    "Upsloping (1)": 1,
    "Flat (2)": 2,
    "Downsloping (3)": 3,
}

THAL_TYPES = {
    "Normal (3)": 3.0,
    "Fixed defect (6)": 6.0,
    "Reversible defect (7)": 7.0,
}


def collect_patient_inputs() -> dict:
    """Render sidebar input widgets and return a dict of raw feature values.

    Each widget has a tooltip explaining the clinical meaning and typical
    range, so a non-medical user can still enter reasonable values.
    """
    st.sidebar.markdown('<div class="sidebar-section">Demographics</div>',
                        unsafe_allow_html=True)

    age = st.sidebar.slider(
        "Age (years)", min_value=20, max_value=90, value=55,
        help="Patient's age in years. Heart disease risk increases with age."
    )

    sex = st.sidebar.selectbox(
        "Sex", options=["Male", "Female"],
        help="Biological sex. Males have statistically higher CVD risk."
    )

    st.sidebar.markdown('<div class="sidebar-section">Symptoms</div>',
                        unsafe_allow_html=True)

    cp = st.sidebar.selectbox(
        "Chest pain type", options=list(CHEST_PAIN_TYPES.keys()),
        help="Type of chest pain experienced. 'Asymptomatic' paradoxically "
             "correlates with higher disease risk (silent ischaemia)."
    )

    exang = st.sidebar.selectbox(
        "Exercise-induced angina", options=["No", "Yes"],
        help="Does the patient experience chest pain during exercise?"
    )

    st.sidebar.markdown('<div class="sidebar-section">Vitals & Blood</div>',
                        unsafe_allow_html=True)

    trestbps = st.sidebar.slider(
        "Resting blood pressure (mm Hg)", min_value=80, max_value=220,
        value=130,
        help="Resting blood pressure on hospital admission. "
             "Normal: <120, High: >140."
    )

    chol = st.sidebar.slider(
        "Serum cholesterol (mg/dl)", min_value=100, max_value=600,
        value=240,
        help="Total serum cholesterol. Desirable: <200, High: >240."
    )

    fbs = st.sidebar.selectbox(
        "Fasting blood sugar > 120 mg/dl", options=["No", "Yes"],
        help="Elevated fasting blood sugar may indicate diabetes, "
             "a CVD risk factor."
    )

    st.sidebar.markdown('<div class="sidebar-section">Cardiac Tests</div>',
                        unsafe_allow_html=True)

    thalach = st.sidebar.slider(
        "Max heart rate achieved", min_value=60, max_value=220, value=150,
        help="Maximum heart rate during stress test. Higher values generally "
             "indicate better cardiac fitness."
    )

    restecg = st.sidebar.selectbox(
        "Resting ECG results", options=list(RESTING_ECG_TYPES.keys()),
        help="Resting electrocardiographic results."
    )

    oldpeak = st.sidebar.slider(
        "ST depression (oldpeak)", min_value=0.0, max_value=7.0,
        value=1.0, step=0.1,
        help="ST depression induced by exercise relative to rest. "
             "Higher values suggest ischaemia."
    )

    slope = st.sidebar.selectbox(
        "Peak exercise ST slope", options=list(SLOPE_TYPES.keys()),
        help="Slope of the peak exercise ST segment."
    )

    ca = st.sidebar.slider(
        "Major vessels coloured by fluoroscopy", min_value=0, max_value=3,
        value=0,
        help="Number of major coronary vessels visible on fluoroscopy. "
             "More vessels = more blockage = higher risk."
    )

    thal = st.sidebar.selectbox(
        "Thalassemia result", options=list(THAL_TYPES.keys()),
        help="Thallium stress test result. 'Reversible defect' is a strong "
             "indicator of ischaemic heart disease."
    )

    return {
        "age": age,
        "sex": 1 if sex == "Male" else 0,
        "cp": CHEST_PAIN_TYPES[cp],
        "trestbps": trestbps,
        "chol": chol,
        "fbs": 1 if fbs == "Yes" else 0,
        "restecg": RESTING_ECG_TYPES[restecg],
        "thalach": thalach,
        "exang": 1 if exang == "Yes" else 0,
        "oldpeak": oldpeak,
        "slope": SLOPE_TYPES[slope],
        "ca": float(ca),
        "thal": THAL_TYPES[thal],
    }


def predict_and_explain(patient_data: dict, resources: dict) -> dict:
    """Preprocess patient data, predict, and compute SHAP explanation.

    Parameters
    ----------
    patient_data : dict
        Raw feature values from the sidebar widgets.
    resources : dict
        Output of load_model_and_explainer().

    Returns
    -------
    dict with keys: probability, prediction, shap_values
    """
    # Assemble into a single-row DataFrame matching the training schema
    input_df = pd.DataFrame([patient_data])

    # Transform through the SAME preprocessor fitted on training data
    X_transformed = resources["preprocessor"].transform(input_df)

    # Predict
    model = resources["model"]
    probability = model.predict_proba(X_transformed)[0, 1]
    prediction = int(probability >= 0.5)

    # SHAP explanation for this specific patient
    shap_values = compute_shap_values(
        resources["explainer"],
        X_transformed,
        resources["feature_names"],
    )

    return {
        "probability": probability,
        "prediction": prediction,
        "shap_values": shap_values,
        "X_transformed": X_transformed,
    }


def render_shap_waterfall(shap_values, max_display=12):
    """Render a SHAP waterfall plot as a matplotlib figure for Streamlit."""
    fig, ax = plt.subplots(figsize=(10, 7))
    shap.plots.waterfall(shap_values[0], show=False, max_display=max_display)
    plt.title("Feature Contributions to This Prediction",
              fontsize=14, fontweight="bold", pad=15)
    plt.tight_layout()
    return fig


def render_shap_force(shap_values):
    """Render a SHAP force plot as HTML for Streamlit."""
    force_html = shap.plots.force(
        shap_values.base_values[0],
        shap_values.values[0],
        feature_names=shap_values.feature_names,
        matplotlib=False,
    )
    return force_html


# ── Main app ─────────────────────────────────────────────────────────────────

def main():
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>Heart Disease Risk Predictor</h1>
        <p>AI-powered cardiovascular risk assessment with explainable predictions</p>
    </div>
    """, unsafe_allow_html=True)

    # Load model (cached)
    resources = load_model_and_explainer()

    # Sidebar inputs
    st.sidebar.markdown("## Patient Information")
    st.sidebar.markdown(
        "Enter clinical values below. Hover over the **?** icon "
        "for guidance on each field."
    )
    patient_data = collect_patient_inputs()

    # Predict button
    st.sidebar.markdown("---")
    predict_clicked = st.sidebar.button(
        "Predict Risk",
        type="primary",
        use_container_width=True,
    )

    # Main content area
    if predict_clicked:
        result = predict_and_explain(patient_data, resources)
        prob = result["probability"]
        pred = result["prediction"]

        # ── Risk result card ─────────────────────────────────────────
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            risk_class = "risk-high" if pred == 1 else "risk-low"
            risk_colour = "#e94560" if pred == 1 else "#55a868"
            risk_label = "HIGH RISK" if pred == 1 else "LOW RISK"
            risk_emoji = "!!" if pred == 1 else ""

            st.markdown(f"""
            <div class="risk-card {risk_class}">
                <h2 style="color: {risk_colour};">Prediction Result {risk_emoji}</h2>
                <div class="probability" style="color: {risk_colour};">
                    {prob:.1%}
                </div>
                <div class="label" style="color: {risk_colour};">
                    {risk_label}
                </div>
                <p style="color: #a0a0b8; margin-top: 1rem; font-size: 0.9rem;">
                    Probability of significant heart disease
                    (>50% coronary artery narrowing)
                </p>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")

        # ── Two-column layout: SHAP + Patient summary ───────────────
        left_col, right_col = st.columns([3, 2])

        with left_col:
            st.markdown(
                '<div class="section-header">Why This Prediction?</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                "Each bar shows how a feature pushed the prediction "
                "**up** (toward disease, red) or **down** (toward healthy, blue) "
                "from the baseline."
            )

            fig = render_shap_waterfall(result["shap_values"])
            st.pyplot(fig, width="stretch")
            plt.close(fig)

        with right_col:
            st.markdown(
                '<div class="section-header">Patient Summary</div>',
                unsafe_allow_html=True,
            )

            # Nicely formatted patient info
            feature_labels = {
                "age": "Age",
                "sex": "Sex",
                "cp": "Chest Pain Type",
                "trestbps": "Resting BP (mm Hg)",
                "chol": "Cholesterol (mg/dl)",
                "fbs": "Fasting BS > 120",
                "restecg": "Resting ECG",
                "thalach": "Max Heart Rate",
                "exang": "Exercise Angina",
                "oldpeak": "ST Depression",
                "slope": "ST Slope",
                "ca": "Vessels (fluoroscopy)",
                "thal": "Thalassemia",
            }

            decode_map = {
                "sex": {0: "Female", 1: "Male"},
                "fbs": {0: "No", 1: "Yes"},
                "exang": {0: "No", 1: "Yes"},
                "cp": {1: "Typical angina", 2: "Atypical angina",
                       3: "Non-anginal", 4: "Asymptomatic"},
                "restecg": {0: "Normal", 1: "ST-T abnormality",
                            2: "LV hypertrophy"},
                "slope": {1: "Upsloping", 2: "Flat", 3: "Downsloping"},
                "thal": {3.0: "Normal", 6.0: "Fixed defect",
                         7.0: "Reversible defect"},
            }

            summary_rows = []
            for key, label in feature_labels.items():
                val = patient_data[key]
                if key in decode_map:
                    display_val = decode_map[key].get(val, str(val))
                else:
                    display_val = str(val)
                summary_rows.append({"Feature": label, "Value": display_val})

            summary_df = pd.DataFrame(summary_rows)
            st.dataframe(
                summary_df,
                width="stretch",
                hide_index=True,
                height=490,
            )

        st.markdown("---")

        # ── Model performance metrics ────────────────────────────────
        st.markdown(
            '<div class="section-header">Model Performance (Test Set)</div>',
            unsafe_allow_html=True,
        )

        m = resources["metrics"]
        metric_cols = st.columns(5)
        metric_names = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
        metric_keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]

        for col, name, key in zip(metric_cols, metric_names, metric_keys):
            col.metric(label=name, value=f"{m[key]:.1%}")

        # ── Disclaimer ───────────────────────────────────────────────
        st.markdown("---")
        st.markdown("""
        <div class="info-card">
            <strong style="color: #e94560;">Important Disclaimer</strong>
            <p style="color: #a0a0b8; margin-top: 0.5rem; font-size: 0.85rem;">
                This tool is a <strong>university research prototype</strong>
                (INT4203 assignment) and is <strong>NOT</strong> intended for
                clinical use. It was trained on the 1988 UCI Cleveland Heart
                Disease dataset (303 patients) and has not been validated on
                modern, diverse patient populations. Always consult a qualified
                healthcare professional for medical decisions.
            </p>
        </div>
        """, unsafe_allow_html=True)

    else:
        # Welcome state before prediction
        st.markdown("""
        <div style="text-align: center; padding: 3rem 1rem;">
            <div style="font-size: 4rem; margin-bottom: 1rem;">
                &#x1F3E5;
            </div>
            <h2 style="color: #c8c8e0; font-weight: 600;">
                Enter Patient Data to Begin
            </h2>
            <p style="color: #a0a0b8; max-width: 600px; margin: 1rem auto;">
                Use the sidebar to enter clinical measurements, then click
                <strong style="color: #e94560;">Predict Risk</strong> to see
                the AI-powered risk assessment with a full explanation of
                which factors contributed to the prediction.
            </p>
        </div>
        """, unsafe_allow_html=True)

        # Model info
        st.markdown("---")
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("""
            <div class="info-card">
                <h4 style="color: #e94560;">Model</h4>
                <p style="color: #c8c8e0;">Random Forest classifier with
                100 trees, selected as best performer across 3 models
                (Logistic Regression, Random Forest, XGBoost).</p>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown("""
            <div class="info-card">
                <h4 style="color: #e94560;">Dataset</h4>
                <p style="color: #c8c8e0;">UCI Heart Disease (Cleveland),
                303 patients, 13 clinical features. Trained on 242 samples,
                tested on 61.</p>
            </div>
            """, unsafe_allow_html=True)

        with col3:
            st.markdown("""
            <div class="info-card">
                <h4 style="color: #e94560;">Explainability</h4>
                <p style="color: #c8c8e0;">SHAP (SHapley Additive exPlanations)
                provides per-patient feature contribution breakdowns using
                game-theoretic Shapley values.</p>
            </div>
            """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()

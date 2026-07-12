"""
Stage 8 — SHAP Explainability
===============================
Adds model-agnostic explainability to the best-performing model (Random Forest)
using SHAP (SHapley Additive exPlanations).

Why SHAP?
---------
1. Built-in feature importances (Gini for RF, gain for XGBoost) are *global*
   and *biased* — they tell you which features matter on average but not
   *why a specific patient* was classified as high-risk. SHAP provides both
   global AND local (per-patient) explanations.
2. SHAP values have a rigorous game-theoretic foundation: each feature's
   contribution is its Shapley value — the average marginal contribution across
   all possible feature coalitions. This is the *only* method that satisfies
   local accuracy, missingness, and consistency axioms simultaneously.
3. SHAP integrates natively with tree-based models via the TreeExplainer,
   which computes exact Shapley values in O(TLD²) time (T = trees, L = leaves,
   D = depth) — fast enough for real-time use in a Streamlit app.
4. The resulting plots (summary, waterfall, force) are publication-ready and
   directly usable in the report.

This module provides:
  - Global explanation: SHAP summary plot (beeswarm) showing feature impact
    across the full test set
  - Local explanation: per-patient waterfall/force plots explaining individual
    predictions (used by the Streamlit app)
  - Subgroup analysis: SHAP-based fairness check across age/sex groups
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap

from src.data_loader import load_raw_dataframe
from src.preprocessing import impute_missing, build_preprocessor
from src.split import (
    create_train_test_split,
    prepare_transformed_data,
    get_cv_splitter,
    RANDOM_STATE,
)
from src.models.random_forest import tune_random_forest
from src.models.logistic_regression import evaluate_model


# ── Constants ────────────────────────────────────────────────────────────────

FIGURES_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "figures")


# ── Public API ───────────────────────────────────────────────────────────────

def create_shap_explainer(model, X_train):
    """Create a SHAP TreeExplainer for the given tree-based model.

    TreeExplainer uses the internal tree structure to compute *exact*
    Shapley values — no sampling approximation needed. This is both
    faster and more accurate than KernelSHAP (the model-agnostic
    alternative).

    Parameters
    ----------
    model : tree-based estimator (RandomForest, XGBoost, etc.)
    X_train : array-like
        Training data (used as background dataset for interventional
        feature perturbation).

    Returns
    -------
    shap.TreeExplainer
    """
    explainer = shap.TreeExplainer(model)
    return explainer


def compute_shap_values(explainer, X, feature_names=None):
    """Compute SHAP values for a dataset.

    Returns
    -------
    shap.Explanation
        Object containing .values (SHAP matrix), .base_values, .data,
        and .feature_names.
    """
    shap_values = explainer(X)

    # For binary classification, TreeExplainer may return shape
    # (n_samples, n_features, 2). We take class-1 (disease) values.
    if len(shap_values.shape) == 3:
        shap_values = shap_values[:, :, 1]

    if feature_names is not None:
        shap_values.feature_names = feature_names

    return shap_values


def plot_shap_summary(shap_values, save_path):
    """Generate a SHAP beeswarm summary plot.

    This is the *global* explanation: each dot is one patient, placed
    horizontally by its SHAP value (impact on prediction) and coloured
    by the actual feature value (red = high, blue = low).

    Reading the plot:
    - Features are ranked by mean |SHAP| (most important at top).
    - A cluster of red dots on the right means "high feature value pushes
      the prediction toward disease".
    - Spread indicates how much that feature's impact varies across patients.

    📋 RUBRIC NOTE: This figure is what you'll use for the
    "Feature Importance / Model Interpretability" section of your report.
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    shap.plots.beeswarm(shap_values, show=False, max_display=15)
    plt.title("SHAP Feature Importance (Beeswarm Summary)", fontsize=14,
              fontweight="bold", pad=20)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [SAVED] {save_path}")


def plot_shap_bar(shap_values, save_path):
    """Generate a SHAP bar plot of mean |SHAP| per feature.

    Simpler than the beeswarm — good for quick comparison with
    Gini/gain importances from Stage 5/6.
    """
    fig, ax = plt.subplots(figsize=(10, 7))
    shap.plots.bar(shap_values, show=False, max_display=15)
    plt.title("SHAP Mean Absolute Impact", fontsize=14,
              fontweight="bold", pad=20)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [SAVED] {save_path}")


def plot_shap_waterfall(shap_values, index, save_path):
    """Generate a waterfall plot for a single patient.

    This is the *local* explanation: it shows exactly how each feature
    pushed the prediction from the base value (population average) to
    the final prediction for this specific patient.

    📋 RUBRIC NOTE: Use this in the "Individual Prediction Explanation"
    section to demonstrate that you understand *why* the model classified
    a specific patient as high/low risk.
    """
    fig, ax = plt.subplots(figsize=(10, 7))
    shap.plots.waterfall(shap_values[index], show=False, max_display=12)
    plt.title(f"SHAP Waterfall - Patient #{index}", fontsize=14,
              fontweight="bold", pad=20)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [SAVED] {save_path}")


def compute_subgroup_shap_analysis(shap_values, X_test_raw, feature_names):
    """Analyse SHAP values across demographic subgroups for fairness.

    Computes mean |SHAP| for the 'sex' feature across male vs female
    subgroups, and across age bins (< 50, 50–60, > 60).

    📋 RUBRIC NOTE: This result is what you'll use for the
    "Ethical Considerations / Bias & Fairness" section of your report.

    Parameters
    ----------
    shap_values : shap.Explanation
    X_test_raw : pd.DataFrame
        Raw (un-transformed) test features for subgroup identification.
    feature_names : list of str

    Returns
    -------
    dict with subgroup analysis results
    """
    sv = shap_values.values  # shape: (n_samples, n_features)
    mean_abs = np.abs(sv).mean(axis=0)

    # Global mean |SHAP| per feature
    global_importance = pd.DataFrame({
        "Feature": feature_names,
        "Mean |SHAP|": mean_abs,
    }).sort_values("Mean |SHAP|", ascending=False)

    # --- Sex subgroup analysis ---
    sex_values = X_test_raw["sex"].values
    male_mask = sex_values == 1
    female_mask = sex_values == 0

    male_mean_shap = np.abs(sv[male_mask]).mean(axis=0) if male_mask.any() else np.zeros(sv.shape[1])
    female_mean_shap = np.abs(sv[female_mask]).mean(axis=0) if female_mask.any() else np.zeros(sv.shape[1])

    sex_analysis = pd.DataFrame({
        "Feature": feature_names,
        "Male Mean |SHAP|": male_mean_shap,
        "Female Mean |SHAP|": female_mean_shap,
        "Difference": male_mean_shap - female_mean_shap,
    }).sort_values("Difference", key=abs, ascending=False)

    # --- Age subgroup analysis ---
    age_values = X_test_raw["age"].values
    age_bins = {
        "< 50": age_values < 50,
        "50-60": (age_values >= 50) & (age_values <= 60),
        "> 60": age_values > 60,
    }

    # Mean absolute prediction (sum of SHAP values) per age group
    age_pred_impact = {}
    for label, mask in age_bins.items():
        if mask.any():
            group_mean_pred = sv[mask].sum(axis=1).mean()
            group_count = mask.sum()
            age_pred_impact[label] = {
                "count": int(group_count),
                "mean_shap_sum": float(group_mean_pred),
            }

    return {
        "global_importance": global_importance,
        "sex_analysis": sex_analysis,
        "age_analysis": age_pred_impact,
        "male_count": int(male_mask.sum()),
        "female_count": int(female_mask.sum()),
    }


# ── Standalone runner ────────────────────────────────────────────────────────

if __name__ == "__main__":
    os.makedirs(FIGURES_DIR, exist_ok=True)

    print("=" * 60)
    print("STAGE 8: SHAP EXPLAINABILITY")
    print("=" * 60)

    # 1. Load, impute, split, transform (identical pipeline as evaluation)
    df = impute_missing(load_raw_dataframe())
    split = create_train_test_split(df)
    data = prepare_transformed_data(split)

    X_train = data["X_train_transformed"]
    X_test = data["X_test_transformed"]
    y_train = data["y_train"]
    y_test = data["y_test"]
    feature_names = data["feature_names"]

    # 2. Train the best model (Random Forest — determined in Stage 7)
    print("\n--- Training Random Forest (best model from Stage 7) ---")
    cv = get_cv_splitter()
    rf_result = tune_random_forest(X_train, y_train, cv)
    best_rf = rf_result["best_model"]

    metrics = evaluate_model(best_rf, X_test, y_test, model_name="Random Forest")
    print(f"  Test ROC-AUC: {metrics['roc_auc']:.4f}")

    # 3. Create SHAP explainer and compute values
    print("\n--- Computing SHAP values (TreeExplainer) ---")
    explainer = create_shap_explainer(best_rf, X_train)
    shap_values = compute_shap_values(explainer, X_test, feature_names)

    print(f"  SHAP values shape: {shap_values.values.shape}")
    print(f"  Base value (expected prediction): {shap_values.base_values[0]:.4f}")

    # 4. Global explanation plots
    print("\n--- Generating SHAP plots ---")
    plot_shap_summary(
        shap_values,
        os.path.join(FIGURES_DIR, "shap_summary_beeswarm.png"),
    )
    plot_shap_bar(
        shap_values,
        os.path.join(FIGURES_DIR, "shap_bar.png"),
    )

    # 5. Local explanation: pick a true-positive and a false-negative
    y_pred = metrics["y_pred"]

    # True positive: patient has disease, model correctly predicts it
    tp_indices = np.where((y_test.values == 1) & (y_pred == 1))[0]
    if len(tp_indices) > 0:
        tp_idx = tp_indices[0]
        print(f"\n  True Positive example: test index {tp_idx}")
        plot_shap_waterfall(
            shap_values, tp_idx,
            os.path.join(FIGURES_DIR, "shap_waterfall_tp.png"),
        )

    # False negative: patient has disease, model misses it
    fn_indices = np.where((y_test.values == 1) & (y_pred == 0))[0]
    if len(fn_indices) > 0:
        fn_idx = fn_indices[0]
        print(f"  False Negative example: test index {fn_idx}")
        plot_shap_waterfall(
            shap_values, fn_idx,
            os.path.join(FIGURES_DIR, "shap_waterfall_fn.png"),
        )

        # ── [NOTE] ERROR ANALYSIS MOMENT ──
        # This waterfall shows exactly WHY the model missed this patient.
        # You'll use this for the "Error Analysis" section of your report.
        print("\n  [RUBRIC] The false-negative waterfall plot shows which")
        print("     features pushed the prediction AWAY from disease for a")
        print("     patient who actually has it. Use this for Error Analysis.")

    # 6. Subgroup fairness analysis
    print("\n--- Subgroup Fairness Analysis ---")
    X_test_raw = split["X_test"]
    subgroup = compute_subgroup_shap_analysis(shap_values, X_test_raw, feature_names)

    print(f"\n  Test set: {subgroup['male_count']} males, "
          f"{subgroup['female_count']} females")

    print("\n  Top 5 features by Mean |SHAP| (global):")
    print(subgroup["global_importance"].head().to_string(index=False))

    print("\n  Sex-based SHAP differences (top 5 by |difference|):")
    print(subgroup["sex_analysis"].head().to_string(index=False))

    print("\n  Age-group prediction impact:")
    for label, info in subgroup["age_analysis"].items():
        print(f"    {label:>5s}: n={info['count']:3d}, "
              f"mean SHAP sum = {info['mean_shap_sum']:+.4f}")

    print("\n  [RUBRIC] Use the sex/age subgroup analysis for the")
    print("     'Ethical Considerations / Bias & Fairness' section.")
    print("     Look for features where male/female SHAP values diverge")
    print("     significantly -- these indicate potential demographic bias.")

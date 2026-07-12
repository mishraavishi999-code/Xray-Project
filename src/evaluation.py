"""
Stage 7 — Evaluation & Comparison
===================================
Generates publication-quality figures and a comprehensive comparison of all
three models on identical train/test splits.

Outputs saved to figures/:
  1. roc_curves.png         — Overlaid ROC curves for all 3 models
  2. confusion_matrices.png — Side-by-side confusion matrix heatmaps
  3. metrics_comparison.png — Grouped bar chart of all metrics
  4. feature_importance.png — Side-by-side feature importance rankings
  5. cv_scores_boxplot.png  — Cross-validation score distributions

These figures are designed for direct inclusion in the INT4203 report.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving figures
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc
from sklearn.model_selection import cross_val_score

from src.data_loader import load_raw_dataframe
from src.preprocessing import impute_missing, build_preprocessor
from src.split import (
    create_train_test_split,
    prepare_transformed_data,
    get_cv_splitter,
    RANDOM_STATE,
)
from src.models.logistic_regression import (
    tune_logistic_regression, evaluate_model,
)
from src.models.random_forest import tune_random_forest, get_feature_importance
from src.models.xgboost_model import tune_xgboost, get_xgb_feature_importance


# ── Constants ────────────────────────────────────────────────────────────────

FIGURES_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "figures")

# Consistent colour scheme across all plots
MODEL_COLOURS = {
    "Logistic Regression": "#4C72B0",  # Steel blue
    "Random Forest": "#55A868",        # Sage green
    "XGBoost": "#C44E52",              # Muted red
}


# ── Figure generators ────────────────────────────────────────────────────────

def plot_roc_curves(all_metrics: dict, y_test, save_path: str) -> None:
    """Plot overlaid ROC curves for all models on one axis.

    Each curve shows the trade-off between true positive rate (sensitivity)
    and false positive rate (1 - specificity) across all classification
    thresholds.
    """
    fig, ax = plt.subplots(figsize=(8, 7))

    for name, metrics in all_metrics.items():
        fpr, tpr, _ = roc_curve(y_test, metrics["y_proba"])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=MODEL_COLOURS[name], lw=2.5,
                label=f"{name} (AUC = {roc_auc:.3f})")

    # Reference diagonal (random classifier)
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="Random (AUC = 0.500)")

    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=12)
    ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=12)
    ax.set_title("ROC Curves - Model Comparison", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=11)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [SAVED] {save_path}")


def plot_confusion_matrices(all_metrics: dict, save_path: str) -> None:
    """Plot side-by-side confusion matrix heatmaps."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    for ax, (name, metrics) in zip(axes, all_metrics.items()):
        cm = metrics["confusion_matrix"]
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                    xticklabels=["No Disease", "Disease"],
                    yticklabels=["No Disease", "Disease"],
                    annot_kws={"size": 16}, ax=ax)
        ax.set_xlabel("Predicted", fontsize=11)
        ax.set_ylabel("Actual", fontsize=11)
        ax.set_title(name, fontsize=12, fontweight="bold",
                     color=MODEL_COLOURS[name])

    fig.suptitle("Confusion Matrices - Model Comparison",
                 fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [SAVED] {save_path}")


def plot_metrics_comparison(all_metrics: dict, save_path: str) -> None:
    """Plot grouped bar chart comparing all metrics across models."""
    metric_names = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    metric_keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]

    data = []
    for name, metrics in all_metrics.items():
        for mname, mkey in zip(metric_names, metric_keys):
            data.append({"Model": name, "Metric": mname, "Value": metrics[mkey]})

    df = pd.DataFrame(data)

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(metric_names))
    width = 0.25
    models = list(all_metrics.keys())

    for i, model in enumerate(models):
        model_data = df[df["Model"] == model]
        values = [model_data[model_data["Metric"] == m]["Value"].values[0]
                  for m in metric_names]
        bars = ax.bar(x + i * width, values, width,
                      label=model, color=MODEL_COLOURS[model], alpha=0.85)
        # Add value labels on bars
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x + width)
    ax.set_xticklabels(metric_names, fontsize=11)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Model Performance Comparison", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.set_ylim([0.8, 1.0])
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [SAVED] {save_path}")


def plot_feature_importance_comparison(
    lr_coef_df: pd.DataFrame,
    rf_imp_df: pd.DataFrame,
    xgb_imp_df: pd.DataFrame,
    save_path: str,
) -> None:
    """Plot side-by-side horizontal bar charts of feature importances."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 7))

    # LR: absolute coefficients (normalised to sum to 1 for comparability)
    lr_plot = lr_coef_df.head(10).copy()
    lr_plot["Normalised"] = lr_plot["Abs Coefficient"] / lr_plot["Abs Coefficient"].sum()
    axes[0].barh(lr_plot["Feature"], lr_plot["Normalised"],
                 color=MODEL_COLOURS["Logistic Regression"], alpha=0.85)
    axes[0].set_title("Logistic Regression\n(|Coefficient|, normalised)",
                      fontsize=11, fontweight="bold",
                      color=MODEL_COLOURS["Logistic Regression"])
    axes[0].invert_yaxis()

    # RF: Gini importance (already sums to 1)
    rf_plot = rf_imp_df.head(10)
    axes[1].barh(rf_plot["Feature"], rf_plot["Importance"],
                 color=MODEL_COLOURS["Random Forest"], alpha=0.85)
    axes[1].set_title("Random Forest\n(Gini Importance)",
                      fontsize=11, fontweight="bold",
                      color=MODEL_COLOURS["Random Forest"])
    axes[1].invert_yaxis()

    # XGBoost: gain-based importance (already sums to 1)
    xgb_plot = xgb_imp_df.head(10)
    axes[2].barh(xgb_plot["Feature"], xgb_plot["Importance"],
                 color=MODEL_COLOURS["XGBoost"], alpha=0.85)
    axes[2].set_title("XGBoost\n(Gain-based Importance)",
                      fontsize=11, fontweight="bold",
                      color=MODEL_COLOURS["XGBoost"])
    axes[2].invert_yaxis()

    for ax in axes:
        ax.set_xlabel("Importance", fontsize=10)
        ax.grid(axis="x", alpha=0.3)

    fig.suptitle("Feature Importance Comparison (Top 10)",
                 fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [SAVED] {save_path}")


def plot_cv_boxplot(cv_scores: dict, save_path: str) -> None:
    """Plot box plots of cross-validation AUC scores for each model."""
    fig, ax = plt.subplots(figsize=(8, 6))

    data = []
    for name, scores in cv_scores.items():
        for s in scores:
            data.append({"Model": name, "AUC": s})
    df = pd.DataFrame(data)

    bp = ax.boxplot(
        [cv_scores[m] for m in cv_scores],
        labels=list(cv_scores.keys()),
        patch_artist=True,
        widths=0.5,
    )

    for patch, model in zip(bp["boxes"], cv_scores.keys()):
        patch.set_facecolor(MODEL_COLOURS[model])
        patch.set_alpha(0.7)

    # Overlay individual fold scores as dots
    for i, (model, scores) in enumerate(cv_scores.items()):
        x = np.full(len(scores), i + 1) + np.random.normal(0, 0.04, len(scores))
        ax.scatter(x, scores, color=MODEL_COLOURS[model], edgecolor="black",
                   s=50, zorder=5, alpha=0.8)

    ax.set_ylabel("ROC-AUC Score", fontsize=12)
    ax.set_title("Cross-Validation Score Distribution (5-Fold)",
                 fontsize=14, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [SAVED] {save_path}")


def generate_comparison_table(all_metrics: dict) -> pd.DataFrame:
    """Create a formatted comparison DataFrame for the report."""
    rows = []
    for name, m in all_metrics.items():
        rows.append({
            "Model": name,
            "Accuracy": f"{m['accuracy']:.4f}",
            "Precision": f"{m['precision']:.4f}",
            "Recall": f"{m['recall']:.4f}",
            "F1-Score": f"{m['f1']:.4f}",
            "ROC-AUC": f"{m['roc_auc']:.4f}",
            "FP": m["confusion_matrix"][0, 1],
            "FN": m["confusion_matrix"][1, 0],
        })
    return pd.DataFrame(rows)


# ── Main orchestration ───────────────────────────────────────────────────────

if __name__ == "__main__":
    os.makedirs(FIGURES_DIR, exist_ok=True)

    print("=" * 60)
    print("STAGE 7: EVALUATION & COMPARISON")
    print("=" * 60)

    # 1. Load, impute, split, transform
    df = impute_missing(load_raw_dataframe())
    split = create_train_test_split(df)
    data = prepare_transformed_data(split)

    X_train = data["X_train_transformed"]
    X_test = data["X_test_transformed"]
    y_train = data["y_train"]
    y_test = data["y_test"]
    feature_names = data["feature_names"]
    cv = get_cv_splitter()

    # 2. Train all three models
    print("\n--- Training all models (identical data) ---")

    print("  Training Logistic Regression ...")
    lr_result = tune_logistic_regression(X_train, y_train, cv)
    lr_model = lr_result["best_model"]
    lr_metrics = evaluate_model(lr_model, X_test, y_test,
                                model_name="Logistic Regression")

    print("  Training Random Forest ...")
    rf_result = tune_random_forest(X_train, y_train, cv)
    rf_model = rf_result["best_model"]
    rf_metrics = evaluate_model(rf_model, X_test, y_test,
                                model_name="Random Forest")

    print("  Training XGBoost ...")
    xgb_result = tune_xgboost(X_train, y_train, cv)
    xgb_model = xgb_result["best_model"]
    xgb_metrics = evaluate_model(xgb_model, X_test, y_test,
                                 model_name="XGBoost")

    all_metrics = {
        "Logistic Regression": lr_metrics,
        "Random Forest": rf_metrics,
        "XGBoost": xgb_metrics,
    }

    # 3. Cross-validation scores for box plot
    print("\n--- Computing 5-fold CV scores ---")
    preprocessor = build_preprocessor()
    preprocessor.fit(split["X_train"])

    cv_scores = {}
    for name, model in [("Logistic Regression", lr_model),
                        ("Random Forest", rf_model),
                        ("XGBoost", xgb_model)]:
        scores = cross_val_score(model, X_train, y_train, cv=cv,
                                 scoring="roc_auc")
        cv_scores[name] = scores
        print(f"  {name:25s}: {scores.mean():.4f} +/- {scores.std():.4f}  "
              f"[{', '.join(f'{s:.3f}' for s in scores)}]")

    # 4. Feature importances
    lr_coef = pd.DataFrame({
        "Feature": feature_names,
        "Coefficient": lr_model.coef_[0],
        "Abs Coefficient": np.abs(lr_model.coef_[0]),
    }).sort_values("Abs Coefficient", ascending=False)

    rf_imp = get_feature_importance(rf_model, feature_names)
    xgb_imp = get_xgb_feature_importance(xgb_model, feature_names)

    # 5. Generate all figures
    print("\n--- Generating figures ---")

    plot_roc_curves(
        all_metrics, y_test,
        os.path.join(FIGURES_DIR, "roc_curves.png")
    )
    plot_confusion_matrices(
        all_metrics,
        os.path.join(FIGURES_DIR, "confusion_matrices.png")
    )
    plot_metrics_comparison(
        all_metrics,
        os.path.join(FIGURES_DIR, "metrics_comparison.png")
    )
    plot_feature_importance_comparison(
        lr_coef, rf_imp, xgb_imp,
        os.path.join(FIGURES_DIR, "feature_importance.png")
    )
    plot_cv_boxplot(
        cv_scores,
        os.path.join(FIGURES_DIR, "cv_scores_boxplot.png")
    )

    # 6. Print formal comparison table
    print("\n--- Formal Comparison Table ---")
    comp_table = generate_comparison_table(all_metrics)
    print(comp_table.to_string(index=False))

    # 7. Summary
    print("\n--- Summary ---")
    best_model_name = max(all_metrics,
                          key=lambda k: all_metrics[k]["roc_auc"])
    print(f"  Best model by ROC-AUC: {best_model_name} "
          f"({all_metrics[best_model_name]['roc_auc']:.4f})")
    print(f"\n  All figures saved to: {FIGURES_DIR}")

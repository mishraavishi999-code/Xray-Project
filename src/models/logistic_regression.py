"""
Stage 4 — Logistic Regression Baseline
=======================================
Trains a regularised Logistic Regression as the interpretable baseline model.
All subsequent models must beat this to justify their added complexity.

Design decisions documented inline and in REPORT_NOTES.md.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

from src.data_loader import load_raw_dataframe
from src.preprocessing import impute_missing, build_preprocessor
from src.split import (
    create_train_test_split,
    prepare_transformed_data,
    get_cv_splitter,
    RANDOM_STATE,
)


# ── Model configuration ─────────────────────────────────────────────────────

# Candidate regularisation strengths for grid search.
# C is the *inverse* of regularisation strength: smaller C = stronger
# regularisation.  We search a log-scale from 0.001 (very strong) to 100
# (very weak) to let the data decide.
C_CANDIDATES = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]


# ── Public API ───────────────────────────────────────────────────────────────

def build_logistic_regression(C: float = 1.0) -> LogisticRegression:
    """Create a Logistic Regression estimator with sensible defaults.

    Parameters
    ----------
    C : float
        Inverse regularisation strength.

    Returns
    -------
    LogisticRegression

    Hyperparameter justifications
    -----------------------------
    - penalty='l2': L2 (Ridge) regularisation shrinks coefficients toward zero
      without forcing any to exactly zero. This is appropriate because we have
      only 17 features and want to keep all of them (no feature selection).
      L1 (Lasso) would zero-out some coefficients — useful for very high-
      dimensional data, but unnecessary here and would lose information.
    - solver='lbfgs': The default solver in modern sklearn. It supports L2
      penalty, handles small-to-medium datasets efficiently, and converges
      reliably. Alternatives like 'liblinear' are legacy; 'saga' is for
      very large datasets.
    - max_iter=1000: Default of 100 sometimes fails to converge on scaled
      medical data. 1000 is generous but adds no computational cost on a
      303-row dataset.
    - class_weight=None: Our classes are nearly balanced (54/46 %), so no
      reweighting is needed. If the split were 90/10, we'd use
      class_weight='balanced'.
    """
    return LogisticRegression(
        C=C,
        penalty="l2",
        solver="lbfgs",
        max_iter=1000,
        random_state=RANDOM_STATE,
        class_weight=None,
    )


def tune_logistic_regression(X_train, y_train, cv) -> dict:
    """Find the best C via cross-validated grid search.

    Scoring metric: ROC-AUC (preferred over accuracy for medical data because
    it evaluates discrimination ability across all classification thresholds,
    not just the default 0.5 cutoff).

    Parameters
    ----------
    X_train : array-like
        Transformed training features.
    y_train : array-like
        Training labels.
    cv : cross-validation splitter

    Returns
    -------
    dict with keys: 'best_C', 'best_score', 'cv_results', 'best_model'
    """
    grid = GridSearchCV(
        estimator=build_logistic_regression(),
        param_grid={"C": C_CANDIDATES},
        scoring="roc_auc",
        cv=cv,
        refit=True,            # refit best model on full training set
        return_train_score=True,
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)

    # Extract per-C results for reporting
    results_df = pd.DataFrame(grid.cv_results_)[
        ["param_C", "mean_train_score", "mean_test_score", "std_test_score"]
    ].rename(columns={
        "param_C": "C",
        "mean_train_score": "Train AUC (mean)",
        "mean_test_score": "Val AUC (mean)",
        "std_test_score": "Val AUC (std)",
    })

    return {
        "best_C": grid.best_params_["C"],
        "best_score": grid.best_score_,
        "cv_results": results_df,
        "best_model": grid.best_estimator_,
    }


def evaluate_model(model, X_test, y_test, model_name: str = "Model") -> dict:
    """Compute all evaluation metrics on the test set.

    This function is generic — it will be reused for Random Forest and
    XGBoost in later stages.

    Returns
    -------
    dict with keys: accuracy, precision, recall, f1, roc_auc,
                    confusion_matrix, classification_report, y_pred, y_proba
    """
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "model_name": model_name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "classification_report": classification_report(y_test, y_pred),
        "y_pred": y_pred,
        "y_proba": y_proba,
    }

    return metrics


def print_evaluation(metrics: dict) -> None:
    """Pretty-print evaluation metrics."""
    print(f"\n{'=' * 60}")
    print(f"  {metrics['model_name']} — Test Set Evaluation")
    print(f"{'=' * 60}")
    print(f"  Accuracy  : {metrics['accuracy']:.4f}")
    print(f"  Precision : {metrics['precision']:.4f}")
    print(f"  Recall    : {metrics['recall']:.4f}")
    print(f"  F1-Score  : {metrics['f1']:.4f}")
    print(f"  ROC-AUC   : {metrics['roc_auc']:.4f}")
    print(f"\n  Confusion Matrix:")
    cm = metrics["confusion_matrix"]
    print(f"                 Predicted 0    Predicted 1")
    print(f"    Actual 0       {cm[0,0]:5d}          {cm[0,1]:5d}")
    print(f"    Actual 1       {cm[1,0]:5d}          {cm[1,1]:5d}")
    print(f"\n  Classification Report:")
    print(metrics["classification_report"])


# ── Sanity check ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("STAGE 4: LOGISTIC REGRESSION BASELINE")
    print("=" * 60)

    # 1. Load, impute, split, transform
    df = impute_missing(load_raw_dataframe())
    split = create_train_test_split(df)
    data = prepare_transformed_data(split)

    X_train = data["X_train_transformed"]
    X_test = data["X_test_transformed"]
    y_train = data["y_train"]
    y_test = data["y_test"]

    # 2. Tune C via cross-validation
    cv = get_cv_splitter()
    print("\n--- Grid Search over C (scoring=roc_auc, 5-fold CV) ---")
    tune_result = tune_logistic_regression(X_train, y_train, cv)

    print(f"\nCV results by C value:")
    print(tune_result["cv_results"].to_string(index=False))
    print(f"\nBest C      : {tune_result['best_C']}")
    print(f"Best CV AUC : {tune_result['best_score']:.4f}")

    # 3. Evaluate best model on held-out test set
    best_lr = tune_result["best_model"]
    metrics = evaluate_model(best_lr, X_test, y_test,
                             model_name="Logistic Regression")
    print_evaluation(metrics)

    # 4. Show learned coefficients (interpretability advantage of LR)
    feature_names = data["feature_names"]
    coefficients = best_lr.coef_[0]
    coef_df = pd.DataFrame({
        "Feature": feature_names,
        "Coefficient": coefficients,
        "Abs Coefficient": np.abs(coefficients),
    }).sort_values("Abs Coefficient", ascending=False)

    print("\n--- Logistic Regression Coefficients (sorted by magnitude) ---")
    print(coef_df.to_string(index=False))
    print(f"\nIntercept: {best_lr.intercept_[0]:.4f}")

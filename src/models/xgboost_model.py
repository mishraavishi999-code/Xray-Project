"""
Stage 6 — XGBoost
==================
Trains an XGBoost (eXtreme Gradient Boosting) classifier and tunes its
hyperparameters via cross-validated grid search.

XGBoost is a sequential ensemble method: unlike Random Forest (which trains
trees independently in parallel), XGBoost trains each new tree to correct the
mistakes of the previous ensemble. This "boosting" strategy often achieves
higher accuracy than bagging (RF) because each tree focuses on the hardest
cases.

Why XGBoost after Random Forest?
- Boosting often outperforms bagging on tabular data (the setting here).
- XGBoost adds L1/L2 regularisation on tree weights, reducing overfitting
  beyond what RF's depth/leaf constraints achieve.
- It handles missing values natively (though we've already imputed ours).
- XGBoost is the dominant algorithm in Kaggle competitions for tabular data,
  making it a strong "best-effort" model for our comparison.

The trade-off: XGBoost has more hyperparameters than RF, making it harder to
tune and explain. It is also more prone to overfitting if hyperparameters are
not carefully constrained — particularly on small datasets like ours (242
training samples).
"""

import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV

from src.data_loader import load_raw_dataframe
from src.preprocessing import impute_missing
from src.split import (
    create_train_test_split,
    prepare_transformed_data,
    get_cv_splitter,
    RANDOM_STATE,
)
from src.models.logistic_regression import evaluate_model, print_evaluation


# ── Model configuration ─────────────────────────────────────────────────────

# Focused hyperparameter grid.
# On 242 samples, we must be conservative to avoid overfitting.
# We tune the 4 most impactful parameters:
#
#   n_estimators  — number of boosting rounds
#   max_depth     — depth per tree (controls complexity)
#   learning_rate — shrinkage factor (smaller = more conservative)
#   subsample     — fraction of samples per tree (adds randomness)
#
# Total combos: 3 x 3 x 3 x 2 = 54, with 5-fold CV = 270 fits.
XGB_PARAM_GRID = {
    "n_estimators": [50, 100, 200],
    "max_depth": [3, 5, 7],
    "learning_rate": [0.01, 0.1, 0.3],
    "subsample": [0.8, 1.0],
}


# ── Public API ───────────────────────────────────────────────────────────────

def build_xgboost(**kwargs) -> XGBClassifier:
    """Create an XGBoost estimator with justified defaults.

    Hyperparameter justifications
    -----------------------------
    - n_estimators=100: Number of boosting rounds. Each round adds one tree.
      100 is a reasonable starting point; more rounds with a low learning
      rate can be better but risk overfitting on small data.
    - max_depth=3: Much shallower than RF (depth=5). Boosting builds
      complexity by *adding* many shallow trees, not by growing deep ones.
      Depth 3 means each tree makes at most 8 leaf predictions — simple
      rules that combine into a complex overall model.
    - learning_rate=0.1: Controls how much each tree contributes. Lower
      values (0.01) require more trees but generalise better; higher values
      (0.3) learn faster but risk overshooting. 0.1 is the standard default.
    - subsample=0.8: Each tree sees 80% of training data (sampled without
      replacement). This adds stochasticity similar to RF's bootstrap,
      reducing correlation between successive trees.
    - colsample_bytree=0.8: Each tree considers 80% of features. Like RF's
      max_features, this decorrelates trees.
    - reg_alpha=0 (L1) and reg_lambda=1 (L2): Default regularisation. L2
      shrinks leaf weights; L1 can zero them out. We keep defaults and let
      depth/learning_rate do the main regularisation.
    - eval_metric='logloss': Binary cross-entropy — the natural loss for
      binary classification.
    - use_label_encoder=False: Suppresses a deprecation warning in recent
      XGBoost versions.
    """
    defaults = dict(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0,
        reg_lambda=1,
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=0,
    )
    defaults.update(kwargs)
    return XGBClassifier(**defaults)


def tune_xgboost(X_train, y_train, cv) -> dict:
    """Find the best hyperparameters via cross-validated grid search.

    54 combinations x 5 folds = 270 model fits.

    Parameters
    ----------
    X_train : array-like
        Transformed training features.
    y_train : array-like
        Training labels.
    cv : cross-validation splitter

    Returns
    -------
    dict with keys: 'best_params', 'best_score', 'cv_results', 'best_model'
    """
    grid = GridSearchCV(
        estimator=build_xgboost(),
        param_grid=XGB_PARAM_GRID,
        scoring="roc_auc",
        cv=cv,
        refit=True,
        return_train_score=True,
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)

    # Top 10 results for reporting
    results_df = (
        pd.DataFrame(grid.cv_results_)
        .sort_values("rank_test_score")
        .head(10)[
            ["param_n_estimators", "param_max_depth",
             "param_learning_rate", "param_subsample",
             "mean_train_score", "mean_test_score", "std_test_score"]
        ]
        .rename(columns={
            "param_n_estimators": "n_est",
            "param_max_depth": "depth",
            "param_learning_rate": "lr",
            "param_subsample": "subsamp",
            "mean_train_score": "Train AUC",
            "mean_test_score": "Val AUC",
            "std_test_score": "Val std",
        })
    )

    return {
        "best_params": grid.best_params_,
        "best_score": grid.best_score_,
        "cv_results": results_df,
        "best_model": grid.best_estimator_,
    }


def get_xgb_feature_importance(model, feature_names) -> pd.DataFrame:
    """Extract XGBoost's built-in feature importances.

    XGBoost provides 'gain'-based importance by default: the average
    improvement in the loss function contributed by splits on each feature
    across all trees.

    Same caveat as RF Gini importance: biased toward features used in many
    splits; doesn't handle correlations well. SHAP is the proper fix.
    """
    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": model.feature_importances_,
    }).sort_values("Importance", ascending=False)

    return importance_df


# ── Sanity check ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("STAGE 6: XGBOOST")
    print("=" * 60)

    # 1. Load, impute, split, transform
    df = impute_missing(load_raw_dataframe())
    split = create_train_test_split(df)
    data = prepare_transformed_data(split)

    X_train = data["X_train_transformed"]
    X_test = data["X_test_transformed"]
    y_train = data["y_train"]
    y_test = data["y_test"]

    # 2. Tune hyperparameters via grid search
    cv = get_cv_splitter()
    print("\n--- Grid Search (scoring=roc_auc, 5-fold CV, 54 combos) ---")
    print("    This may take a few seconds ...")
    tune_result = tune_xgboost(X_train, y_train, cv)

    print(f"\nTop 10 configurations by Val AUC:")
    print(tune_result["cv_results"].to_string(index=False))
    print(f"\nBest params : {tune_result['best_params']}")
    print(f"Best CV AUC : {tune_result['best_score']:.4f}")

    # 3. Evaluate best model on held-out test set
    best_xgb = tune_result["best_model"]
    metrics = evaluate_model(best_xgb, X_test, y_test, model_name="XGBoost")
    print_evaluation(metrics)

    # 4. Feature importances
    feature_names = data["feature_names"]
    imp_df = get_xgb_feature_importance(best_xgb, feature_names)
    print("\n--- Feature Importances (XGBoost gain-based) ---")
    print(imp_df.to_string(index=False))

    # 5. Quick head-to-head comparison table
    print("\n" + "=" * 60)
    print("  HEAD-TO-HEAD COMPARISON (all on same test set)")
    print("=" * 60)

    # Re-train LR and RF for comparison (using same data)
    from src.models.logistic_regression import (
        tune_logistic_regression, build_logistic_regression,
    )
    from src.models.random_forest import tune_random_forest

    lr_result = tune_logistic_regression(X_train, y_train, cv)
    lr_metrics = evaluate_model(lr_result["best_model"], X_test, y_test,
                                model_name="Logistic Regression")

    rf_result = tune_random_forest(X_train, y_train, cv)
    rf_metrics = evaluate_model(rf_result["best_model"], X_test, y_test,
                                model_name="Random Forest")

    xgb_metrics = metrics

    comparison = pd.DataFrame({
        "Metric": ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"],
        "Logistic Regression": [
            lr_metrics["accuracy"], lr_metrics["precision"],
            lr_metrics["recall"], lr_metrics["f1"], lr_metrics["roc_auc"],
        ],
        "Random Forest": [
            rf_metrics["accuracy"], rf_metrics["precision"],
            rf_metrics["recall"], rf_metrics["f1"], rf_metrics["roc_auc"],
        ],
        "XGBoost": [
            xgb_metrics["accuracy"], xgb_metrics["precision"],
            xgb_metrics["recall"], xgb_metrics["f1"], xgb_metrics["roc_auc"],
        ],
    })
    print(comparison.to_string(index=False))

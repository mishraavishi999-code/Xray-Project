"""
Stage 5 — Random Forest
========================
Trains a Random Forest classifier and tunes its key hyperparameters via
cross-validated grid search.

Random Forest is an ensemble of decorrelated decision trees. Each tree is
trained on a bootstrap sample of the data with a random subset of features
considered at each split. The ensemble's prediction is the majority vote
across all trees.

Why Random Forest after Logistic Regression?
- Captures non-linear decision boundaries (e.g. cholesterol may have a
  U-shaped relationship with risk that LR's linear boundary cannot model).
- Naturally models feature interactions (e.g. age × sex) without explicit
  interaction terms.
- Robust to outliers and does not require feature scaling (though scaling
  doesn't hurt).
- Provides a built-in feature importance ranking via mean decrease in impurity.

The trade-off: less interpretable than LR — you can't point to a single
coefficient per feature. This is why we keep LR as the baseline and later
add SHAP for explainability.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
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

# Hyperparameter search space — kept intentionally small because:
# 1. Dataset has only 242 training samples; deep trees will overfit.
# 2. GridSearchCV with 5 folds x many combos would be slow for no gain.
#
# We tune the parameters that matter most for bias-variance trade-off:
RF_PARAM_GRID = {
    "n_estimators": [100, 200, 300],
    "max_depth": [5, 10, None],       # None = fully grown trees
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
}


# ── Public API ───────────────────────────────────────────────────────────────

def build_random_forest(**kwargs) -> RandomForestClassifier:
    """Create a Random Forest estimator with justified defaults.

    Hyperparameter justifications
    -----------------------------
    - n_estimators=200: More trees = lower variance (law of large numbers
      for ensemble averaging). 200 is a good sweet spot; beyond ~300 trees
      the marginal improvement plateaus on small datasets.
    - max_depth=10: Limits tree depth to reduce overfitting. On 242 samples,
      unrestricted trees (depth ~15-20) would memorise training data.
    - min_samples_split=5: A node must have at least 5 samples to consider
      splitting. Prevents splits on tiny groups that are likely noise.
    - min_samples_leaf=2: Each leaf must contain at least 2 samples. Prevents
      leaves with a single sample (pure memorisation).
    - max_features='sqrt': At each split, consider sqrt(17) ~ 4 features.
      This is the standard setting that decorrelates trees — if all trees
      saw all features, they'd all split on the same top feature and the
      ensemble would lack diversity.
    - class_weight=None: Classes are nearly balanced (54/46 %).
    - bootstrap=True: Each tree trains on a bootstrap sample (~63 % of data).
      The out-of-bag samples provide a free validation estimate.
    - oob_score=True: Enables out-of-bag accuracy estimation — a useful
      diagnostic that doesn't require a separate validation set.
    """
    defaults = dict(
        n_estimators=200,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight=None,
        bootstrap=True,
        oob_score=True,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    defaults.update(kwargs)
    return RandomForestClassifier(**defaults)


def tune_random_forest(X_train, y_train, cv) -> dict:
    """Find the best hyperparameters via cross-validated grid search.

    We search over a focused grid of 81 combinations (3 x 3 x 3 x 3).
    With 5-fold CV, that's 405 model fits — fast on a 242-sample dataset.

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
        estimator=build_random_forest(),
        param_grid=RF_PARAM_GRID,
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
             "param_min_samples_split", "param_min_samples_leaf",
             "mean_train_score", "mean_test_score", "std_test_score"]
        ]
        .rename(columns={
            "param_n_estimators": "n_est",
            "param_max_depth": "depth",
            "param_min_samples_split": "min_split",
            "param_min_samples_leaf": "min_leaf",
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


def get_feature_importance(model, feature_names) -> pd.DataFrame:
    """Extract Gini-based feature importances from the fitted RF.

    Gini importance (mean decrease in impurity) measures how much each
    feature reduces classification uncertainty across all trees.

    Caveat: Gini importance is biased toward high-cardinality features
    and doesn't account for feature correlations. SHAP (Stage 8) provides
    a more rigorous alternative.
    """
    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": model.feature_importances_,
    }).sort_values("Importance", ascending=False)

    return importance_df


# ── Sanity check ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("STAGE 5: RANDOM FOREST")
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
    print("\n--- Grid Search (scoring=roc_auc, 5-fold CV, 81 combos) ---")
    print("    This may take a few seconds ...")
    tune_result = tune_random_forest(X_train, y_train, cv)

    print(f"\nTop 10 configurations by Val AUC:")
    print(tune_result["cv_results"].to_string(index=False))
    print(f"\nBest params : {tune_result['best_params']}")
    print(f"Best CV AUC : {tune_result['best_score']:.4f}")

    # 3. Evaluate best model on held-out test set
    best_rf = tune_result["best_model"]
    metrics = evaluate_model(best_rf, X_test, y_test,
                             model_name="Random Forest")
    print_evaluation(metrics)

    # 4. Feature importances (Gini)
    feature_names = data["feature_names"]
    imp_df = get_feature_importance(best_rf, feature_names)
    print("\n--- Feature Importances (Gini / Mean Decrease in Impurity) ---")
    print(imp_df.to_string(index=False))

    # 5. Out-of-bag score (free validation estimate)
    if best_rf.oob_score_:
        print(f"\nOOB Accuracy: {best_rf.oob_score_:.4f}")

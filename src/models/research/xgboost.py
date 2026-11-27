"""Research configuration for Xgboost; matches the archived nested-CV benchmark."""

from xgboost import XGBClassifier


def make_spec(seed: int = 42):
    """Return (unfitted estimator, RandomizedSearchCV search space)."""
    return (XGBClassifier(random_state=seed, eval_metric='logloss', n_jobs=1), {'model__n_estimators': [100, 250], 'model__max_depth': [2, 3], 'model__learning_rate': [0.03, 0.1]})

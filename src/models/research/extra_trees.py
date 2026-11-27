"""Research configuration for Extra Trees; matches the archived nested-CV benchmark."""

from sklearn.ensemble import ExtraTreesClassifier


def make_spec(seed: int = 42):
    """Return (unfitted estimator, RandomizedSearchCV search space)."""
    return (ExtraTreesClassifier(random_state=seed, n_jobs=1), {'model__n_estimators': [100, 300], 'model__max_depth': [None, 3, 5], 'model__min_samples_leaf': [1, 3, 5]})

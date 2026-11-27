"""Research configuration for Lightgbm; matches the archived nested-CV benchmark."""

from lightgbm import LGBMClassifier


def make_spec(seed: int = 42):
    """Return (unfitted estimator, RandomizedSearchCV search space)."""
    return (LGBMClassifier(random_state=seed, n_jobs=1, verbosity=-1), {'model__n_estimators': [100, 200], 'model__num_leaves': [7, 15], 'model__learning_rate': [0.03, 0.1], 'model__min_child_samples': [10, 20]})

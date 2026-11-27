"""Research configuration for Catboost; matches the archived nested-CV benchmark."""

from catboost import CatBoostClassifier


def make_spec(seed: int = 42):
    """Return (unfitted estimator, RandomizedSearchCV search space)."""
    return (CatBoostClassifier(random_seed=seed, verbose=False, thread_count=1, allow_writing_files=False), {'model__iterations': [150, 300], 'model__depth': [3, 5], 'model__learning_rate': [0.03, 0.1]})

"""Research configuration for Svm; matches the archived nested-CV benchmark."""

from sklearn.svm import SVC


def make_spec(seed: int = 42):
    """Return (unfitted estimator, RandomizedSearchCV search space)."""
    return (SVC(kernel='rbf', probability=True, random_state=seed), {'model__C': [0.1, 1, 10], 'model__gamma': ['scale', 0.01, 0.1]})

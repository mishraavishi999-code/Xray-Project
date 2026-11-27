"""Research configuration for Logistic Regression; matches the archived nested-CV benchmark."""

from sklearn.linear_model import LogisticRegression


def make_spec(seed: int = 42):
    """Return (unfitted estimator, RandomizedSearchCV search space)."""
    return (LogisticRegression(max_iter=3000, random_state=seed), {'model__C': [0.01, 0.1, 1, 10]})

"""Model registry for the seven-model Cleveland nested cross-validation benchmark.

Names, order, estimator arguments and grids reproduce the archived benchmark.
"""

from .logistic_regression import make_spec as logistic_regression_spec
from .svm import make_spec as svm_spec
from .random_forest import make_spec as random_forest_spec
from .extra_trees import make_spec as extra_trees_spec


def get_models(seed: int = 42) -> dict:
    """Return ordered model specs; skip optional libraries if unavailable."""
    models = {
        'Logistic Regression': logistic_regression_spec(seed),
        'SVM RBF': svm_spec(seed),
        'Random Forest': random_forest_spec(seed),
        'Extra Trees': extra_trees_spec(seed),
    }

    optional = [
        ('XGBoost', 'xgboost'),
        ('CatBoost', 'catboost'),
        ('LightGBM', 'lightgbm'),
    ]
    for name, module in optional:
        try:
            # Import lazily: running baseline models does not require all packages.
            from importlib import import_module
            spec = import_module(f'{__package__}.{module}').make_spec(seed)
            models[name] = spec
        except ImportError:
            print(f'{name} not installed; skipping.')
    return models

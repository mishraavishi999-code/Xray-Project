"""Shared model registry and model-appropriate preprocessing for CardioLens AI.

This additive registry preserves `src/models/research/` untouched while
providing the expanded 8-model benchmark suite (including Dummy baseline,
KNN, Gradient Boosting, and MLP) plus model-appropriate ColumnTransformer
pipelines and clinical feature metadata.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

CONTINUOUS_FEATURES: list[str] = [
    "age",
    "trestbps",
    "chol",
    "thalach",
    "oldpeak",
    "ca",
]
BINARY_FEATURES: list[str] = ["sex", "fbs", "exang"]
NOMINAL_FEATURES: list[str] = ["cp", "restecg", "slope", "thal"]
ALL_CLINICAL_FEATURES: list[str] = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]

FEATURE_SCHEMA: dict[str, dict[str, Any]] = {
    "age": {"role": "continuous", "unit": "years", "min": 18, "max": 120},
    "sex": {"role": "binary", "codes": {0: "Female", 1: "Male"}},
    "cp": {
        "role": "nominal",
        "codes": {
            1: "Typical angina",
            2: "Atypical angina",
            3: "Non-anginal pain",
            4: "Asymptomatic",
        },
    },
    "trestbps": {"role": "continuous", "unit": "mm Hg", "min": 60, "max": 260},
    "chol": {"role": "continuous", "unit": "mg/dl", "min": 50, "max": 700},
    "fbs": {"role": "binary", "codes": {0: "<= 120 mg/dl", 1: "> 120 mg/dl"}},
    "restecg": {
        "role": "nominal",
        "codes": {
            0: "Normal",
            1: "ST-T wave abnormality",
            2: "Left ventricular hypertrophy",
        },
    },
    "thalach": {"role": "continuous", "unit": "bpm", "min": 40, "max": 240},
    "exang": {"role": "binary", "codes": {0: "No", 1: "Yes"}},
    "oldpeak": {"role": "continuous", "unit": "mm / ST depression", "min": -5.0, "max": 10.0},
    "slope": {
        "role": "nominal",
        "codes": {1: "Upsloping", 2: "Flat", 3: "Downsloping"},
    },
    "ca": {"role": "continuous", "unit": "vessels (0-3)", "min": 0, "max": 3},
    "thal": {
        "role": "nominal",
        "codes": {3: "Normal", 6: "Fixed defect", 7: "Reversible defect"},
    },
}


@dataclass(frozen=True)
class BenchmarkModelSpec:
    """Configuration for a registered classifier and its preprocessing needs."""

    name: str
    slug: str
    estimator: Any
    param_grid: dict[str, list[Any]]
    needs_scaling: bool
    family: str
    description: str


def build_benchmark_preprocessor(needs_scaling: bool) -> ColumnTransformer:
    """Build a leakage-ready ColumnTransformer for all 13 clinical features.

    Scale-sensitive models (Logistic Regression, SVM, KNN, MLP) receive
    StandardScaler on continuous predictors; tree-based and dummy models skip
    scaling while retaining median/mode imputation and one-hot encoding inside
    each CV fold.
    """
    num_steps: list[tuple[str, Any]] = [("impute", SimpleImputer(strategy="median"))]
    if needs_scaling:
        num_steps.append(("scale", StandardScaler()))

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), CONTINUOUS_FEATURES),
            ("bin", SimpleImputer(strategy="most_frequent"), BINARY_FEATURES),
            (
                "nom",
                Pipeline([
                    ("impute", SimpleImputer(strategy="most_frequent")),
                    (
                        "onehot",
                        OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    ),
                ]),
                NOMINAL_FEATURES,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def build_model_pipeline(spec: BenchmarkModelSpec) -> Pipeline:
    """Wrap an unfitted model spec with its model-appropriate preprocessor."""
    return Pipeline([
        ("preprocess", build_benchmark_preprocessor(spec.needs_scaling)),
        ("model", spec.estimator),
    ])


def get_benchmark_registry(seed: int = 42) -> list[BenchmarkModelSpec]:
    """Return the ordered list of 8 benchmark models (7 ML + Dummy baseline)."""
    return [
        BenchmarkModelSpec(
            name="Dummy Classifier",
            slug="dummy_classifier",
            estimator=DummyClassifier(strategy="prior", random_state=seed),
            param_grid={},
            needs_scaling=False,
            family="baseline",
            description="Stratified/prior class-frequency baseline (zero clinical discrimination).",
        ),
        BenchmarkModelSpec(
            name="Logistic Regression",
            slug="logistic_regression",
            estimator=LogisticRegression(max_iter=3000, random_state=seed),
            param_grid={"model__C": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0]},
            needs_scaling=True,
            family="linear",
            description="L2-regularized logistic regression with standardized numeric features.",
        ),
        BenchmarkModelSpec(
            name="Random Forest",
            slug="random_forest",
            estimator=RandomForestClassifier(random_state=seed, n_jobs=1),
            param_grid={
                "model__n_estimators": [100, 200, 300],
                "model__max_depth": [None, 3, 5, 7],
                "model__min_samples_leaf": [1, 2, 4],
            },
            needs_scaling=False,
            family="bagging_tree",
            description="Bootstrap-aggregated decision tree ensemble (unscaled features).",
        ),
        BenchmarkModelSpec(
            name="Support Vector Machine",
            slug="support_vector_machine",
            estimator=SVC(kernel="rbf", probability=True, random_state=seed),
            param_grid={
                "model__C": [0.1, 0.5, 1.0, 5.0, 10.0],
                "model__gamma": ["scale", 0.01, 0.05, 0.1],
            },
            needs_scaling=True,
            family="kernel",
            description="RBF-kernel SVM with internal Platt probability scaling and z-scored inputs.",
        ),
        BenchmarkModelSpec(
            name="K-Nearest Neighbors",
            slug="k_nearest_neighbors",
            estimator=KNeighborsClassifier(),
            param_grid={
                "model__n_neighbors": [3, 5, 7, 11, 15, 21],
                "model__weights": ["uniform", "distance"],
                "model__metric": ["euclidean", "manhattan"],
            },
            needs_scaling=True,
            family="distance",
            description="Distance-weighted/uniform k-NN classifier on standardized clinical space.",
        ),
        BenchmarkModelSpec(
            name="Gradient Boosting",
            slug="gradient_boosting",
            estimator=GradientBoostingClassifier(random_state=seed),
            param_grid={
                "model__n_estimators": [50, 100, 150],
                "model__learning_rate": [0.03, 0.05, 0.1],
                "model__max_depth": [2, 3],
                "model__subsample": [0.8, 1.0],
            },
            needs_scaling=False,
            family="boosting_tree",
            description="Scikit-learn shallow-tree gradient boosting classifier.",
        ),
        BenchmarkModelSpec(
            name="XGBoost",
            slug="xgboost",
            estimator=XGBClassifier(
                random_state=seed,
                eval_metric="logloss",
                n_jobs=1,
            ),
            param_grid={
                "model__n_estimators": [100, 200, 250],
                "model__max_depth": [2, 3],
                "model__learning_rate": [0.03, 0.05, 0.1],
                "model__subsample": [0.8, 1.0],
            },
            needs_scaling=False,
            family="boosting_tree",
            description="Regularized XGBoost gradient-boosted trees.",
        ),
        BenchmarkModelSpec(
            name="MLP Classifier",
            slug="mlp_classifier",
            estimator=MLPClassifier(max_iter=2500, tol=1e-4, random_state=seed),
            param_grid={
                "model__hidden_layer_sizes": [(32,), (64,), (64, 32)],
                "model__alpha": [0.01, 0.1, 1.0, 3.0],
                "model__learning_rate_init": [0.001, 0.005],
            },
            needs_scaling=True,
            family="neural",
            description="L2-regularized shallow multi-layer perceptron on standardized features.",
        ),
    ]

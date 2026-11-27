
"""
Stage 3 — Train / Test Split Strategy
======================================

Defines a reproducible stratified train/test split.

Important:
- Raw data is split BEFORE imputation or scaling.
- The preprocessor is fitted on training data only.
- Test data is transformed using the fitted preprocessor.
- Cross-validation folds are reproducible.

For hyperparameter tuning, preprocessing must also be fitted
inside each cross-validation training fold.
"""

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, StratifiedKFold

from src.data_loader import load_raw_dataframe
from src.preprocessing import (
    build_preprocessor,
    get_feature_names_after_transform,
    BINARY_FEATURES,
    NOMINAL_FEATURES,
    CONTINUOUS_FEATURES,
)


# ============================================================
# CONSTANTS
# ============================================================

RANDOM_STATE = 42
TEST_SIZE = 0.20
N_CV_FOLDS = 5


# ============================================================
# 1. CREATE TRAIN / TEST SPLIT
# ============================================================

def create_train_test_split(
    df: pd.DataFrame | None = None,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> dict:
    """
    Create a reproducible stratified train/test split.

    The input dataset may contain missing values.

    No imputation, encoding or scaling is performed before
    splitting. This prevents test-set information from
    influencing preprocessing statistics.

    Parameters
    ----------
    df : pd.DataFrame or None
        Raw DataFrame containing clinical features and
        the target column.

        If None, load the Cleveland dataset automatically.

    test_size : float
        Fraction of patients reserved for testing.

    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    dict
        X_train, X_test
        y_train, y_test
        train_idx, test_idx
        split_info
    """

    # Load raw dataset without imputation
    if df is None:
        df = load_raw_dataframe()

    # Validate dataset
    if "target" not in df.columns:
        raise ValueError("Dataset must contain a 'target' column.")

    if df["target"].isna().any():
        raise ValueError("Target column contains missing values.")

    # Separate predictors and target
    X = df.drop(columns=["target"])
    y = df["target"]

    # Create stratified split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    # Store split information
    split_info = {
        "total_samples": len(df),
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "test_fraction": test_size,
        "random_state": random_state,
        "train_class_dist": y_train.value_counts().to_dict(),
        "test_class_dist": y_test.value_counts().to_dict(),
        "train_class_pct": (
            y_train.value_counts(normalize=True) * 100
        ).round(1).to_dict(),
        "test_class_pct": (
            y_test.value_counts(normalize=True) * 100
        ).round(1).to_dict(),
    }

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "train_idx": X_train.index.tolist(),
        "test_idx": X_test.index.tolist(),
        "split_info": split_info,
    }


# ============================================================
# 2. CROSS-VALIDATION SPLITTER
# ============================================================

def get_cv_splitter(
    n_splits: int = N_CV_FOLDS,
    random_state: int = RANDOM_STATE,
) -> StratifiedKFold:
    """
    Return a reproducible stratified cross-validation splitter.

    Important:
    The splitter only provides train/validation indices.

    When performing hyperparameter tuning, the complete
    preprocessing pipeline must be fitted separately within
    each training fold.
    """

    return StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )


# ============================================================
# 3. TRAINING-ONLY PREPROCESSING
# ============================================================

def prepare_transformed_data(split: dict) -> dict:
    """
    Fit preprocessing on training patients only.

    Missing-value imputation, encoding and scaling must
    be implemented inside build_preprocessor().

    The same fitted preprocessor is then used to
    transform the held-out test data.

    Parameters
    ----------
    split : dict
        Output of create_train_test_split().

    Returns
    -------
    dict
        Transformed features, targets, feature names,
        and the fitted preprocessor.
    """

    preprocessor = build_preprocessor()

    # Fit ONLY on training patients
    X_train_t = preprocessor.fit_transform(
        split["X_train"]
    )

    # Transform held-out patients without fitting again
    X_test_t = preprocessor.transform(
        split["X_test"]
    )

    feature_names = get_feature_names_after_transform(
        preprocessor
    )

    return {
        "X_train_transformed": X_train_t,
        "X_test_transformed": X_test_t,
        "y_train": split["y_train"],
        "y_test": split["y_test"],
        "feature_names": feature_names,
        "preprocessor": preprocessor,
    }


# ============================================================
# 4. SANITY CHECK / REPORT
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("TRAIN / TEST SPLIT REPORT")
    print("=" * 60)

    # Load raw data without imputation
    df = load_raw_dataframe()

    print("\n--- Raw dataset ---")
    print(f"Total patients: {len(df)}")
    print(f"Original features: {df.shape[1] - 1}")

    missing_features = int(
        df.drop(columns=["target"]).isna().sum().sum()
    )

    print(f"Missing feature values: {missing_features}")

    # Create stratified train/test split
    split = create_train_test_split(df)
    info = split["split_info"]

    print("\n--- Train/Test Split ---")
    print(f"Total samples : {info['total_samples']}")
    print(f"Train samples : {info['train_samples']}")
    print(f"Test samples  : {info['test_samples']}")
    print(f"Test fraction : {info['test_fraction']}")
    print(f"Random state  : {info['random_state']}")

    print("\nTrain class distribution:")

    for label, count in sorted(
        info["train_class_dist"].items()
    ):
        pct = info["train_class_pct"][label]
        print(f"  Class {label}: {count} ({pct}%)")

    print("\nTest class distribution:")

    for label, count in sorted(
        info["test_class_dist"].items()
    ):
        pct = info["test_class_pct"][label]
        print(f"  Class {label}: {count} ({pct}%)")

    # Check missing values before preprocessing
    print("\n--- Missing values before preprocessing ---")

    train_missing = int(
        split["X_train"].isna().sum().sum()
    )

    test_missing = int(
        split["X_test"].isna().sum().sum()
    )

    print(f"Training missing values: {train_missing}")
    print(f"Testing missing values : {test_missing}")

    # Fit preprocessing on training data only
    data = prepare_transformed_data(split)

    X_train_t = data["X_train_transformed"]
    X_test_t = data["X_test_transformed"]

    print("\n--- Transformed Features ---")

    print(f"Training shape : {X_train_t.shape}")
    print(f"Testing shape  : {X_test_t.shape}")

    print(f"Feature count  : {len(data['feature_names'])}")

    # Confirm preprocessing handled missing values
    print("\n--- Missing-value verification ---")

    print(
        "Training NaN remaining:",
        int(np.isnan(X_train_t).sum())
    )

    print(
        "Testing NaN remaining:",
        int(np.isnan(X_test_t).sum())
    )

    # Display test-set transformed feature means
    print("\n--- Test-set feature means ---")

    feature_names = data["feature_names"]

    continuous_count = len(CONTINUOUS_FEATURES)

    test_means = X_test_t[:, :continuous_count].mean(
        axis=0
    )

    for i, name in enumerate(
        feature_names[:continuous_count]
    ):
        print(
            f"  {name:30s} "
            f"mean={test_means[i]:+.4f}"
        )

    # Cross-validation information
    cv = get_cv_splitter()

    print("\n--- Cross-validation ---")

    print(
        f"CV splitter: {cv.n_splits}-fold StratifiedKFold "
        f"(shuffle=True, random_state={RANDOM_STATE})"
    )

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(
            split["X_train"],
            split["y_train"]
        ),
        start=1,
    ):

        val_class_1 = int(
            split["y_train"].iloc[val_idx].sum()
        )

        val_total = len(val_idx)

        print(
            f"Fold {fold}: "
            f"train={len(train_idx)}, "
            f"val={val_total}, "
            f"class-1={val_class_1}/{val_total} "
            f"({val_class_1 / val_total * 100:.1f}%)"
        )

    print("\n" + "=" * 60)
    print("SPLIT AND PREPROCESSING CHECK COMPLETED")
    print("=" * 60)

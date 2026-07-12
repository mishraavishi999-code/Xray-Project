"""
Stage 3 — Train / Test Split Strategy
======================================
Defines a single, reproducible, stratified split used by every model so that
comparisons are fair (identical train and test sets).

Design decisions documented inline and in REPORT_NOTES.md.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold

from src.data_loader import load_raw_dataframe
from src.preprocessing import (
    impute_missing,
    build_preprocessor,
    get_feature_names_after_transform,
    BINARY_FEATURES,
    NOMINAL_FEATURES,
    CONTINUOUS_FEATURES,
)


# ── Constants ────────────────────────────────────────────────────────────────

RANDOM_STATE = 42       # Fixed seed — every run produces identical splits
TEST_SIZE = 0.20        # 80/20 split
N_CV_FOLDS = 5          # For cross-validation during model selection


# ── Public API ───────────────────────────────────────────────────────────────

def create_train_test_split(
    df: pd.DataFrame | None = None,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> dict:
    """Create a single stratified train/test split.

    Stratification ensures the class ratio (~54 % / 46 %) is preserved in
    both the training set and the test set. Without stratification, random
    chance on a 303-row dataset could produce a test set that is 60 % class-0
    or 40 % class-0, which would bias evaluation metrics.

    Parameters
    ----------
    df : pd.DataFrame or None
        Imputed DataFrame (output of `impute_missing()`). If None, loads and
        imputes automatically.
    test_size : float
        Fraction of data reserved for testing (default 0.20).
    random_state : int
        Seed for reproducibility.

    Returns
    -------
    dict with keys:
        'X_train', 'X_test'       — raw feature DataFrames (before scaling)
        'y_train', 'y_test'       — target Series
        'train_idx', 'test_idx'   — original DataFrame indices
        'split_info'              — metadata dict for reporting
    """
    if df is None:
        df = impute_missing(load_raw_dataframe())

    X = df.drop(columns=["target"])
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,                  # <-- key: preserves class ratio
    )

    split_info = {
        "total_samples": len(df),
        "train_samples": len(X_train),
        "test_samples": len(X_test),
        "test_fraction": test_size,
        "random_state": random_state,
        "train_class_dist": y_train.value_counts().to_dict(),
        "test_class_dist": y_test.value_counts().to_dict(),
        "train_class_pct": (y_train.value_counts(normalize=True) * 100)
                           .round(1).to_dict(),
        "test_class_pct": (y_test.value_counts(normalize=True) * 100)
                          .round(1).to_dict(),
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


def get_cv_splitter(
    n_splits: int = N_CV_FOLDS,
    random_state: int = RANDOM_STATE,
) -> StratifiedKFold:
    """Return a StratifiedKFold splitter for cross-validation.

    Used during model selection to get more robust performance estimates
    than a single train/test split provides on 303 samples.

    Parameters
    ----------
    n_splits : int
        Number of folds (default 5).
    random_state : int
        Seed for fold assignment reproducibility.

    Returns
    -------
    StratifiedKFold
    """
    return StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )


def prepare_transformed_data(split: dict) -> dict:
    """Fit the preprocessor on training data and transform both sets.

    This is the correct way to preprocess: fit scaler/encoder statistics
    on X_train ONLY, then apply to X_test. This prevents data leakage.

    Parameters
    ----------
    split : dict
        Output of `create_train_test_split()`.

    Returns
    -------
    dict with keys:
        'X_train_transformed', 'X_test_transformed' — numpy arrays
        'y_train', 'y_test'                         — pandas Series
        'feature_names'                              — list of str
        'preprocessor'                               — fitted ColumnTransformer
    """
    preprocessor = build_preprocessor()

    # Fit on training data ONLY — this is where data leakage is prevented
    X_train_t = preprocessor.fit_transform(split["X_train"])
    X_test_t = preprocessor.transform(split["X_test"])

    feature_names = get_feature_names_after_transform(preprocessor)

    return {
        "X_train_transformed": X_train_t,
        "X_test_transformed": X_test_t,
        "y_train": split["y_train"],
        "y_test": split["y_test"],
        "feature_names": feature_names,
        "preprocessor": preprocessor,
    }


# ── Sanity check ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("TRAIN / TEST SPLIT REPORT")
    print("=" * 60)

    # 1. Load and impute
    df = impute_missing(load_raw_dataframe())

    # 2. Create stratified split
    split = create_train_test_split(df)
    info = split["split_info"]

    print(f"\nTotal samples : {info['total_samples']}")
    print(f"Train samples : {info['train_samples']}")
    print(f"Test samples  : {info['test_samples']}")
    print(f"Test fraction : {info['test_fraction']}")
    print(f"Random state  : {info['random_state']}")

    print(f"\nTrain class distribution:")
    print(f"  Class 0: {info['train_class_dist'][0]}  "
          f"({info['train_class_pct'][0]}%)")
    print(f"  Class 1: {info['train_class_dist'][1]}  "
          f"({info['train_class_pct'][1]}%)")

    print(f"\nTest class distribution:")
    print(f"  Class 0: {info['test_class_dist'][0]}  "
          f"({info['test_class_pct'][0]}%)")
    print(f"  Class 1: {info['test_class_dist'][1]}  "
          f"({info['test_class_pct'][1]}%)")

    # 3. Transform and verify shapes
    data = prepare_transformed_data(split)
    print(f"\nTransformed train shape: {data['X_train_transformed'].shape}")
    print(f"Transformed test shape : {data['X_test_transformed'].shape}")
    print(f"Feature count          : {len(data['feature_names'])}")

    # 4. Verify no data leakage: test-set mean should NOT be exactly 0
    test_means = data["X_test_transformed"][:, :7].mean(axis=0)
    print(f"\nTest-set continuous feature means (should NOT all be 0.0):")
    for i, name in enumerate(data["feature_names"][:7]):
        print(f"  {name:30s}  mean={test_means[i]:+.4f}")

    # 5. Cross-validation splitter info
    cv = get_cv_splitter()
    print(f"\nCV splitter: {cv.n_splits}-fold StratifiedKFold "
          f"(shuffle=True, random_state={RANDOM_STATE})")

    # Show fold sizes
    for fold, (train_idx, val_idx) in enumerate(
            cv.split(split["X_train"], split["y_train"])):
        val_class_1 = split["y_train"].iloc[val_idx].sum()
        val_total = len(val_idx)
        print(f"  Fold {fold+1}: train={len(train_idx)}, "
              f"val={val_total} "
              f"(class-1: {val_class_1}/{val_total} = "
              f"{val_class_1/val_total*100:.1f}%)")

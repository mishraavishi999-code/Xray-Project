"""
Stage 2 — Preprocessing
========================
Handles missing-value imputation, feature-type separation, categorical
encoding, and continuous-feature scaling.

Design decisions documented inline and in REPORT_NOTES.md.
"""

import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


# ── Feature-type definitions ────────────────────────────────────────────────
#
# We partition the 13 input features into three groups based on their
# statistical nature.  This matters because each group needs different
# treatment before it can be fed to a model.

# Binary features: already 0/1, no encoding or scaling needed.
BINARY_FEATURES = ["sex", "fbs", "exang"]

# Nominal categorical features: integer-coded but with NO natural ordering.
# These MUST be one-hot encoded — treating them as ordinal numbers would
# imply, e.g., that chest-pain type 4 is "greater than" type 1, which is
# clinically meaningless.
NOMINAL_FEATURES = ["cp", "restecg", "thal"]

# Ordinal / continuous features: either truly continuous or ordinal with a
# meaningful numeric ordering (e.g. 'ca' = count of vessels, 'slope' has
# a graded clinical interpretation 1 → 2 → 3).
CONTINUOUS_FEATURES = ["age", "trestbps", "chol", "thalach", "oldpeak",
                       "slope", "ca"]

# Verify we haven't forgotten any feature (13 inputs, excluding 'target')
_ALL_FEATURES = BINARY_FEATURES + NOMINAL_FEATURES + CONTINUOUS_FEATURES
assert len(_ALL_FEATURES) == 13, f"Expected 13 features, got {len(_ALL_FEATURES)}"


# ── Public API ───────────────────────────────────────────────────────────────

def impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Impute missing values using column-type-appropriate strategies.

    - Continuous/ordinal columns → **median** (robust to outliers, e.g. a
      cholesterol value of 564 mg/dl exists in the data).
    - Categorical/binary columns → **mode** (most frequent value preserves
      the empirical distribution better than an arbitrary constant).

    We impute *before* encoding so that the encoder never sees NaN.

    Parameters
    ----------
    df : pd.DataFrame
        Raw DataFrame (may contain NaN in 'ca' and 'thal').

    Returns
    -------
    pd.DataFrame
        DataFrame with no missing values.  A copy; the input is not modified.
    """
    df = df.copy()

    # Median imputation for continuous/ordinal features
    median_imputer = SimpleImputer(strategy="median")
    cols_to_median = [c for c in CONTINUOUS_FEATURES if df[c].isnull().any()]
    if cols_to_median:
        df[cols_to_median] = median_imputer.fit_transform(df[cols_to_median])

    # Mode imputation for nominal/binary features
    mode_imputer = SimpleImputer(strategy="most_frequent")
    cols_to_mode = [c for c in (NOMINAL_FEATURES + BINARY_FEATURES)
                    if df[c].isnull().any()]
    if cols_to_mode:
        df[cols_to_mode] = mode_imputer.fit_transform(df[cols_to_mode])

    assert df.isnull().sum().sum() == 0, "Imputation left residual NaNs!"
    return df


def build_preprocessor() -> ColumnTransformer:
    """Build a sklearn ColumnTransformer that applies the right transformation
    to each feature group.

    Pipeline structure:
      continuous → median-impute → StandardScaler (z-score normalisation)
      nominal   → mode-impute   → OneHotEncoder  (sparse=False, drop='first')
      binary    → passed through unchanged

    Why StandardScaler over MinMaxScaler?
      StandardScaler (z-score) is preferred because:
      - Logistic Regression's L2 penalty assumes features are centred and
        comparably scaled; z-scoring achieves this.
      - It handles outliers better than MinMax (an extreme value shifts the
        mean/std slightly, whereas it compresses the entire MinMax range).
      - Tree-based models (RF, XGBoost) are scale-invariant, so scaling
        doesn't hurt them but doesn't help either — using one scaler for
        all models keeps the pipeline simple.

    Why OneHotEncoder with drop='first'?
      Dropping the first category avoids the "dummy variable trap" (perfect
      multicollinearity) which can destabilise Logistic Regression coefficients.
      For k categories we create k-1 binary columns.

    Returns
    -------
    ColumnTransformer
        Fitted-ready transformer.  Fit it on training data only.
    """
    continuous_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    nominal_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(drop="first", sparse_output=False,
                                  handle_unknown="infrequent_if_exist")),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("cont", continuous_pipeline, CONTINUOUS_FEATURES),
            ("nom",  nominal_pipeline,    NOMINAL_FEATURES),
            ("bin",  "passthrough",        BINARY_FEATURES),
        ],
        remainder="drop",          # drops 'target' if accidentally included
        verbose_feature_names_out=True,
    )

    return preprocessor


def get_feature_names_after_transform(preprocessor: ColumnTransformer) -> list[str]:
    """Extract human-readable feature names after the ColumnTransformer.

    Must be called after the preprocessor has been fit.
    """
    return list(preprocessor.get_feature_names_out())


def preprocess_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Convenience: impute the raw DataFrame and return it with clean dtypes.

    This function is for EDA / inspection *before* the train-test split.
    For modelling, use `build_preprocessor()` inside a sklearn Pipeline so
    that scaling is fit on training data only (no data leakage).

    Returns
    -------
    df_clean : pd.DataFrame
        Imputed DataFrame (original columns, not encoded/scaled).
    report : list[str]
        Human-readable log of what was done.
    """
    report = []

    # Count missing before imputation
    missing_before = df.isnull().sum()
    cols_with_missing = missing_before[missing_before > 0]
    for col, count in cols_with_missing.items():
        strategy = "median" if col in CONTINUOUS_FEATURES else "mode"
        report.append(f"  {col}: {count} missing -> imputed with {strategy}")

    df_clean = impute_missing(df)

    report.append(f"  Total values imputed: {int(missing_before.sum())}")
    report.append(f"  Remaining NaN: {df_clean.isnull().sum().sum()}")

    return df_clean, report


# ── Sanity check ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from src.data_loader import load_raw_dataframe

    df_raw = load_raw_dataframe()

    print("=" * 60)
    print("PREPROCESSING REPORT")
    print("=" * 60)

    # 1. Show missing values before imputation
    print("\n--- Missing values (before) ---")
    missing = df_raw.isnull().sum()
    print(missing[missing > 0])

    # 2. Impute and verify
    df_clean, log = preprocess_dataframe(df_raw)
    print("\n--- Imputation log ---")
    for line in log:
        print(line)

    # 3. Show feature groups
    print(f"\n--- Feature groups ---")
    print(f"Binary     ({len(BINARY_FEATURES)}): {BINARY_FEATURES}")
    print(f"Nominal    ({len(NOMINAL_FEATURES)}): {NOMINAL_FEATURES}")
    print(f"Continuous ({len(CONTINUOUS_FEATURES)}): {CONTINUOUS_FEATURES}")

    # 4. Build and fit the full preprocessor to show output shape
    X = df_clean.drop(columns=["target"])
    y = df_clean["target"]

    preprocessor = build_preprocessor()
    X_transformed = preprocessor.fit_transform(X)
    feature_names = get_feature_names_after_transform(preprocessor)

    print(f"\n--- After full transformation ---")
    print(f"Input shape:  {X.shape}")
    print(f"Output shape: {X_transformed.shape}")
    print(f"Feature names ({len(feature_names)}):")
    for i, name in enumerate(feature_names):
        print(f"  [{i:2d}] {name}")

    # 5. Quick stats on scaled continuous features
    print(f"\n--- Scaled continuous features (mean ~ 0, std ~ 1) ---")
    cont_cols = [i for i, n in enumerate(feature_names)
                 if n.startswith("cont__")]
    for idx in cont_cols:
        col_data = X_transformed[:, idx]
        print(f"  {feature_names[idx]:30s}  "
              f"mean={col_data.mean():+.4f}  std={col_data.std():.4f}")

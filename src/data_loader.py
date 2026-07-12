"""
Stage 1 — Data Loading
======================
Downloads the UCI Heart Disease (Cleveland) dataset from the UCI ML Repository
and returns it as a pandas DataFrame with human-readable column names.

Design decisions:
- We fetch the raw .data file directly from the UCI archive so the project is
  fully self-contained — anyone can clone the repo and run the pipeline without
  manually downloading files.
- Column names come from the UCI documentation; we assign them explicitly to
  avoid reliance on header rows (the raw file has none).
- The target column 'num' has values 0-4 (severity). We binarise it to 0/1
  (no disease / disease) because the clinical question is *presence* of heart
  disease, not severity grading — and because the class counts for levels 2-4
  are very small (≤35 each), which would hurt classifier performance.
"""

import os
import urllib.request
import pandas as pd

# ── Constants ────────────────────────────────────────────────────────────────

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")

DATASET_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "heart-disease/processed.cleveland.data"
)

RAW_FILENAME = "heart_cleveland.csv"

# The 14 attributes used in published studies (out of 76 in the full set).
# Names follow the UCI documentation verbatim so they match the literature.
COLUMN_NAMES = [
    "age",        # Age in years
    "sex",        # 1 = male, 0 = female
    "cp",         # Chest-pain type (1-4)
    "trestbps",   # Resting blood pressure (mm Hg on admission)
    "chol",       # Serum cholesterol (mg/dl)
    "fbs",        # Fasting blood sugar > 120 mg/dl (1 = true, 0 = false)
    "restecg",    # Resting ECG results (0, 1, 2)
    "thalach",    # Maximum heart rate achieved
    "exang",      # Exercise-induced angina (1 = yes, 0 = no)
    "oldpeak",    # ST depression induced by exercise relative to rest
    "slope",      # Slope of the peak exercise ST segment (1-3)
    "ca",         # Number of major vessels coloured by fluoroscopy (0-3)
    "thal",       # Thalassemia (3 = normal, 6 = fixed defect, 7 = reversible defect)
    "target",     # Diagnosis of heart disease (0 = < 50% narrowing, 1-4 = > 50%)
]


# ── Public API ───────────────────────────────────────────────────────────────

def download_dataset(dest_dir: str = DATA_DIR, force: bool = False) -> str:
    """Download the Cleveland dataset if it isn't already present.

    Parameters
    ----------
    dest_dir : str
        Directory to save the file in. Created if it doesn't exist.
    force : bool
        Re-download even if the file already exists.

    Returns
    -------
    str
        Absolute path to the downloaded CSV file.
    """
    os.makedirs(dest_dir, exist_ok=True)
    filepath = os.path.join(dest_dir, RAW_FILENAME)

    if os.path.exists(filepath) and not force:
        print(f"[INFO] Dataset already exists at {filepath}")
        return filepath

    print(f"[INFO] Downloading Cleveland dataset from UCI …")
    urllib.request.urlretrieve(DATASET_URL, filepath)
    print(f"[INFO] Saved to {filepath}")
    return filepath


def load_raw_dataframe(filepath: str | None = None) -> pd.DataFrame:
    """Load the raw CSV into a DataFrame with named columns.

    Parameters
    ----------
    filepath : str or None
        Path to the CSV. If None, attempts to download first.

    Returns
    -------
    pd.DataFrame
        Raw data — missing values left as '?' strings at this stage.
    """
    if filepath is None:
        filepath = download_dataset()

    df = pd.read_csv(filepath, names=COLUMN_NAMES, na_values="?")

    # Binarise the target: 0 → 0 (no disease), 1-4 → 1 (disease present)
    df["target"] = (df["target"] > 0).astype(int)

    return df


def quick_summary(df: pd.DataFrame) -> dict:
    """Return a dict of basic dataset statistics for verification / reporting.

    Useful numbers: shape, missing-value counts, class balance, dtypes.
    """
    summary = {
        "shape": df.shape,
        "missing_per_column": df.isnull().sum().to_dict(),
        "total_missing": int(df.isnull().sum().sum()),
        "class_distribution": df["target"].value_counts().to_dict(),
        "dtypes": df.dtypes.astype(str).to_dict(),
    }
    return summary


# ── Quick sanity check when run directly ─────────────────────────────────────

if __name__ == "__main__":
    path = download_dataset()
    df = load_raw_dataframe(path)

    info = quick_summary(df)
    print(f"\nDataset shape : {info['shape']}")
    print(f"Total missing : {info['total_missing']}")
    print(f"Missing/col   : {info['missing_per_column']}")
    print(f"Class balance : {info['class_distribution']}")
    print(f"\nFirst 5 rows:\n{df.head()}")

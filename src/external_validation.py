"""External hospital evaluation of Cleveland-trained heart disease classifiers.

Run from repository root: python -m src.external_validation
Requires data/external/processed.{hungarian,switzerland,va}.data
Uses the repository's column names and data loader; no SHAP dependency.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, brier_score_loss, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
    average_precision_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_loader import COLUMN_NAMES, load_raw_dataframe

ROOT = Path(__file__).resolve().parents[1]
EXTERNAL = ROOT / "data" / "external"
OUT = ROOT / "results" / "external_validation"
SITES = {
    "Hungary": "processed.hungarian.data",
    "Switzerland": "processed.switzerland.data",
    "VA Long Beach": "processed.va.data",
}
FULL_FEATURES = [c for c in COLUMN_NAMES if c != "target"]
SHARED_FEATURES = ["age", "sex", "cp", "trestbps", "chol", "restecg", "thalach", "exang", "oldpeak"]
CATEGORICAL = {"cp", "restecg", "thal"}
BINARY = {"sex", "fbs", "exang"}
RANDOM_STATE = 42


def load_external(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Missing dataset: {path}")
    df = pd.read_csv(path, header=None, names=COLUMN_NAMES, na_values="?")
    if df.shape[1] != len(COLUMN_NAMES):
        raise ValueError(f"Unexpected column count for {path}: {df.shape[1]}")
    for col in COLUMN_NAMES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if df["target"].isna().any():
        raise ValueError(f"Unlabelled target records in {path}")
    df["target"] = (df["target"] > 0).astype(int)
    return df


def build_pipeline(features: list[str], model_name: str) -> Pipeline:
    continuous = [x for x in features if x not in CATEGORICAL and x not in BINARY]
    categorical = [x for x in features if x in CATEGORICAL]
    binary = [x for x in features if x in BINARY]
    # Importantly: even binary columns need imputation on external hospital data.
    preprocessor = ColumnTransformer(
        transformers=[
            ("continuous", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]), continuous),
            ("categorical", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]), categorical),
            ("binary", SimpleImputer(strategy="most_frequent"), binary),
        ],
        remainder="drop",
    )
    if model_name == "Logistic Regression":
        estimator = LogisticRegression(C=1.0, max_iter=3000, random_state=RANDOM_STATE)
    elif model_name == "Random Forest":
        estimator = RandomForestClassifier(
            n_estimators=100, max_depth=5, min_samples_leaf=4,
            min_samples_split=2, random_state=RANDOM_STATE, n_jobs=-1,
        )
    else:
        raise ValueError(model_name)
    return Pipeline([("preprocess", preprocessor), ("model", estimator)])


def metric_row(site: str, featureset: str, model: str, y_true, prob) -> dict:
    pred = (prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "hospital": site, "feature_set": featureset, "model": model,
        "n": len(y_true), "positive_n": int(np.sum(y_true)),
        "accuracy": accuracy_score(y_true, pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "sensitivity": recall_score(y_true, pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else np.nan,
        "precision": precision_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, prob) if len(np.unique(y_true)) == 2 else np.nan,
        "pr_auc": average_precision_score(y_true, prob) if len(np.unique(y_true)) == 2 else np.nan,
        "brier": brier_score_loss(y_true, prob),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cleveland = load_raw_dataframe()
    datasets = {site: load_external(EXTERNAL / filename) for site, filename in SITES.items()}
    audit = []
    for site, df in {"Cleveland": cleveland, **datasets}.items():
        for col in FULL_FEATURES:
            audit.append({"hospital": site, "feature": col,
                          "missing_n": int(df[col].isna().sum()),
                          "missing_pct": round(float(100 * df[col].isna().mean()), 2)})
    pd.DataFrame(audit).to_csv(OUT / "feature_missingness.csv", index=False)

    metrics, predictions = [], []
    for label, features in [("All 13", FULL_FEATURES), ("Shared 9", SHARED_FEATURES)]:
        for model in ("Logistic Regression", "Random Forest"):
            pipe = build_pipeline(features, model)
            pipe.fit(cleveland[features], cleveland["target"])
            for site, df in datasets.items():
                prob = pipe.predict_proba(df[features])[:, 1]
                y = df["target"].to_numpy(dtype=int)
                row = metric_row(site, label, model, y, prob)
                metrics.append(row)
                print(f"{site:14s} | {label:8s} | {model:19s} | "
                      f"ROC-AUC {row['roc_auc']:.3f} | Sens {row['sensitivity']:.3f} | "
                      f"Brier {row['brier']:.3f} | FN {row['fn']}")
                for idx, (truth, p) in enumerate(zip(y, prob)):
                    predictions.append({"hospital": site, "feature_set": label,
                                        "model": model, "record_index": idx,
                                        "actual": int(truth), "predicted_probability": float(p),
                                        "predicted": int(p >= 0.5)})
    pd.DataFrame(metrics).to_csv(OUT / "external_metrics.csv", index=False)
    pd.DataFrame(predictions).to_csv(OUT / "external_predictions.csv", index=False)
    (OUT / "experiment_info.json").write_text(json.dumps({
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "training_site": "Cleveland", "test_sites": list(SITES),
        "all_features": FULL_FEATURES, "shared_features": SHARED_FEATURES,
        "random_state": RANDOM_STATE,
        "threshold": 0.5,
        "notes": [
            "Models trained on all Cleveland records only. External sites are test-only.",
            "All preprocessing statistics fitted exclusively on Cleveland.",
            "Training size differs from prior nested-CV fold training sizes; no direct paired inference.",
            "Zero values were retained as recorded; their missingness semantics require a separate audit.",
            "Fixed selected hyperparameters are exploratory and not independently tuned for shared-9.",
            "Research-only classification; not clinically validated.",
        ],
    }, indent=2), encoding="utf-8")
    print(f"\nSaved metrics, predictions and audit to {OUT}")


if __name__ == "__main__":
    main()

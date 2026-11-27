"""Exploratory paired evaluation of zero-coded measurements at external sites.

From Xray-Project root: python -m src.zero_correction

Requires existing src.external_validation and the three processed UCI hospital files.
No retraining on external data. Never writes to original datasets.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import load_raw_dataframe
from src.external_validation import (
    ROOT, EXTERNAL, SITES, FULL_FEATURES, SHARED_FEATURES,
    build_pipeline, load_external, metric_row,
)

OUT = ROOT / "results" / "zero_correction"
MODELS = ("Logistic Regression", "Random Forest")
FEATURE_SETS = (("All 13", FULL_FEATURES), ("Shared 9", SHARED_FEATURES))
SCENARIOS = ("Original", "Corrected")
ZERO_AS_MISSING = ("chol", "trestbps")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cleveland = load_raw_dataframe()
    external_raw = {
        site: load_external(EXTERNAL / filename) for site, filename in SITES.items()
    }
    cleaned = {}
    audit = []
    for site, original in external_raw.items():
        corrected = original.copy(deep=True)
        for field in ZERO_AS_MISSING:
            zero_count = int((original[field] == 0).sum())
            corrected[field] = corrected[field].replace(0, np.nan)
            audit.append({
                "hospital": site,
                "feature": field,
                "zero_coded_n": zero_count,
                "missing_before": int(original[field].isna().sum()),
                "missing_after": int(corrected[field].isna().sum()),
            })
        cleaned[site] = corrected

    metrics = []
    predictions = []
    for feature_name, features in FEATURE_SETS:
        for model_name in MODELS:
            # Fit ONCE per model / feature set, ONLY using Cleveland training data.
            # Thus each pair differs solely in how external zero values are handled.
            model = build_pipeline(features, model_name)
            model.fit(cleveland[features], cleveland["target"])
            for hospital in SITES:
                for scenario, data_by_hospital in (
                    ("Original", external_raw), ("Corrected", cleaned)
                ):
                    df = data_by_hospital[hospital]
                    y = df["target"].to_numpy(dtype=int)
                    prob = model.predict_proba(df[features])[:, 1]
                    row = metric_row(hospital, feature_name, model_name, y, prob)
                    row["scenario"] = scenario
                    metrics.append(row)
                    for idx, (actual, p) in enumerate(zip(y, prob)):
                        predictions.append({
                            "hospital": hospital, "feature_set": feature_name,
                            "model": model_name, "scenario": scenario,
                            "record_index": idx, "actual": int(actual),
                            "predicted_probability": float(p),
                            "predicted": int(p >= 0.5),
                        })
                    print(f"{hospital:14} | {feature_name:8} | "
                          f"{model_name:19} | {scenario:9} | "
                          f"AUC {row['roc_auc']:.3f} | "
                          f"Sens {row['sensitivity']:.3f} | "
                          f"Spec {row['specificity']:.3f} | "
                          f"Brier {row['brier']:.3f}")

    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(OUT / "comparison_metrics.csv", index=False)
    pd.DataFrame(predictions).to_csv(OUT / "paired_predictions.csv", index=False)
    pd.DataFrame(audit).to_csv(OUT / "zero_correction_audit.csv", index=False)

    paired = []
    for (hospital, feature_set, model), group in metrics_df.groupby(
        ["hospital", "feature_set", "model"], sort=False
    ):
        original = group.set_index("scenario").loc["Original"]
        corrected = group.set_index("scenario").loc["Corrected"]
        row = {"hospital": hospital, "feature_set": feature_set, "model": model}
        for metric in ("roc_auc", "sensitivity", "specificity", "brier", "fn", "fp"):
            row[f"{metric}_original"] = float(original[metric])
            row[f"{metric}_corrected"] = float(corrected[metric])
            row[f"{metric}_delta"] = float(corrected[metric] - original[metric])
        paired.append(row)
    delta_df = pd.DataFrame(paired)
    delta_df.to_csv(OUT / "paired_differences.csv", index=False)

    metadata = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "training_data": "Cleveland (all 303 records)",
        "external_sites": list(SITES),
        "zero_coded_fields_reinterpreted_as_missing": list(ZERO_AS_MISSING),
        "external_records_are_never_used_to_fit_models_or_preprocessing": True,
        "model_threshold": 0.5,
        "feature_sets": {name: list(features) for name, features in FEATURE_SETS},
        "limitations": [
            "Exploratory protocol: site characteristics previously informed analysis choices.",
            "Rows are paired across scenarios; reported deltas have no confidence intervals.",
            "Only zero codes in cholesterol and resting blood pressure are corrected.",
            "For Switzerland, every cholesterol observation is unavailable after correction.",
            "Models and imputers are fitted on Cleveland only; no claim of clinical validation.",
        ],
    }
    (OUT / "experiment_info.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    assert len(metrics_df) == 24, f"Expected 24 evaluations, found {len(metrics_df)}"
    assert len(delta_df) == 12, f"Expected 12 paired comparisons, found {len(delta_df)}"
    print(f"\nSaved 24 evaluations and 12 paired comparisons to: {OUT}")
    print("\nBrier score change (corrected minus original; negative is better):")
    print(delta_df[["hospital", "feature_set", "model", "brier_delta"]]
          .round(4).to_string(index=False))


if __name__ == "__main__":
    main()

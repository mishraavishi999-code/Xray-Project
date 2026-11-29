"""Clinical input validation, implausible-zero detection, and missing-feature auditing."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from src.models.benchmark_registry import ALL_CLINICAL_FEATURES, FEATURE_SCHEMA

VALID_CODES: dict[str, set[int]] = {
    "sex": {0, 1},
    "cp": {1, 2, 3, 4},
    "fbs": {0, 1},
    "restecg": {0, 1, 2},
    "exang": {0, 1},
    "slope": {1, 2, 3},
    "ca": {0, 1, 2, 3},
    "thal": {3, 6, 7},
}

NUMERIC_BOUNDS: dict[str, tuple[float, float]] = {
    "age": (18.0, 120.0),
    "trestbps": (0.0, 260.0),
    "chol": (0.0, 700.0),
    "thalach": (40.0, 240.0),
    "oldpeak": (-5.0, 10.0),
}

ZERO_IMPLAUSIBLE_FIELDS = ("chol", "trestbps")


class ClinicalInputError(ValueError):
    """Raised when clinical payload contains invalid categories or out-of-range values."""


def validate_and_prepare_clinical_record(
    raw_input: dict[str, Any],
    model_features: list[str],
    treat_implausible_zeros_as_missing: bool = True,
) -> dict[str, Any]:
    """Validate raw clinical inputs without silently replacing missing values with zero."""
    unknown_keys = set(raw_input.keys()) - set(ALL_CLINICAL_FEATURES)
    if unknown_keys:
        raise ClinicalInputError(f"Unsupported clinical fields: {sorted(unknown_keys)}")

    normalized: dict[str, float] = {}
    warnings: list[str] = []
    missing_fields: list[str] = []
    zero_corrected_fields: list[str] = []

    for feat in ALL_CLINICAL_FEATURES:
        val = raw_input.get(feat)
        if val is None:
            normalized[feat] = np.nan
            missing_fields.append(feat)
            continue

        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ClinicalInputError(f"Field '{feat}' must be numeric or null, got {type(val).__name__}.")
        fval = float(val)
        if not math.isfinite(fval):
            raise ClinicalInputError(f"Field '{feat}' must be finite.")

        if feat in VALID_CODES:
            if not fval.is_integer() or int(fval) not in VALID_CODES[feat]:
                raise ClinicalInputError(
                    f"Field '{feat}' has invalid category {val}; allowed codes: {sorted(VALID_CODES[feat])}."
                )
        elif feat in NUMERIC_BOUNDS:
            lo, hi = NUMERIC_BOUNDS[feat]
            if fval < lo or fval > hi:
                raise ClinicalInputError(
                    f"Field '{feat}' value {fval} outside clinical range [{lo}, {hi}]."
                )

        if feat in ZERO_IMPLAUSIBLE_FIELDS and fval == 0.0:
            if treat_implausible_zeros_as_missing:
                warnings.append(
                    f"Physiologically implausible {feat}=0.0 was reclassified as missing (NaN) "
                    "for pipeline imputation rather than treated as a literal zero."
                )
                normalized[feat] = np.nan
                missing_fields.append(feat)
                zero_corrected_fields.append(feat)
                continue
            else:
                warnings.append(
                    f"Warning: physiologically implausible {feat}=0.0 was retained as literal zero per request."
                )

        if feat == "oldpeak" and fval < 0.0:
            warnings.append(
                f"Note: negative ST depression (oldpeak={fval}) recorded; observed in historical external cohorts but atypical."
            )

        normalized[feat] = fval

    # Deduplicate while preserving schema order
    missing_unique = [f for f in ALL_CLINICAL_FEATURES if f in set(missing_fields)]
    used_missing = [f for f in model_features if f in set(missing_unique)]
    ignored_fields = [f for f in ALL_CLINICAL_FEATURES if f not in set(model_features)]

    if used_missing:
        warnings.append(
            f"Missing clinical features ({', '.join(used_missing)}) were imputed inside the "
            "Cleveland-fitted pipeline (never silently replaced with zero)."
        )

    frame = pd.DataFrame([{f: normalized[f] for f in model_features}])[model_features]
    return {
        "dataframe": frame,
        "normalized_all13": normalized,
        "warnings": warnings,
        "missing_info": {
            "missing_input_fields": missing_unique,
            "imputed_by_pipeline": used_missing,
            "ignored_by_reduced_feature_model": ignored_fields,
            "zero_corrected_to_missing": zero_corrected_fields,
            "silent_zero_replacement": False,
        },
        "schema_reference": FEATURE_SCHEMA,
    }

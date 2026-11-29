"""Inference and local explanation services backed by startup-loaded artifacts."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap

from backend.app.config import Settings
from backend.app.services.artifact_store import LoadedArtifact, TrustedArtifactStore
from backend.app.services.clinical_validation import validate_and_prepare_clinical_record
from src.explainability_v2 import (
    NON_CAUSAL_CAVEAT,
    SHAP_SUPPORTED_SLUGS,
    aggregate_shap_to_clinical,
)


class InferenceService:
    """Executes zero-training inference and exact SHAP attribution on loaded artifacts."""

    def __init__(self, store: TrustedArtifactStore, settings: Settings) -> None:
        self.store = store
        self.settings = settings

    def _compute_shap_for_artifact(
        self,
        artifact: LoadedArtifact,
        df: pd.DataFrame,
    ) -> dict[str, Any]:
        meta = artifact.metadata
        base_slug = meta.get("base_slug", artifact.model_id)
        model_features: list[str] = meta["feature_names"]
        explainer_supported = bool(meta.get("explainer_supported", False)) and (
            base_slug in SHAP_SUPPORTED_SLUGS
        )

        if not explainer_supported:
            return {
                "available": False,
                "status": "unavailable",
                "method": None,
                "scale": None,
                "reference_distribution": None,
                "reason": (
                    f"Exact analytical SHAP explainer is unavailable for '{artifact.model_id}' "
                    f"({meta.get('calibration_status', 'unsupported')}). No fabricated attributions returned."
                ),
                "base_value": None,
                "raw_model_output": None,
                "additivity_check_abs_diff": None,
                "contributions": [],
                "caveat": NON_CAUSAL_CAVEAT,
            }

        pipe = artifact.pipeline
        prep = pipe.named_steps["preprocess"]
        estimator = pipe.named_steps["model"]
        t_names = list(prep.get_feature_names_out())
        X_t = prep.transform(df[model_features])

        if base_slug == "logistic_regression":
            if self.store.linear_reference is None:
                return {
                    "available": False,
                    "status": "unavailable",
                    "method": None,
                    "scale": None,
                    "reference_distribution": None,
                    "reason": "Missing Cleveland linear reference background in artifact store.",
                    "base_value": None,
                    "raw_model_output": None,
                    "additivity_check_abs_diff": None,
                    "contributions": [],
                    "caveat": NON_CAUSAL_CAVEAT,
                }
            X_bg_t = prep.transform(self.store.linear_reference[model_features])
            explainer = shap.LinearExplainer(estimator, X_bg_t)
            sv = explainer(X_t)
            vals_t = np.asarray(sv.values, dtype=float)
            base_vals = np.asarray(sv.base_values, dtype=float)
            base_val = float(base_vals[0]) if base_vals.ndim >= 1 else float(base_vals)
            raw_out = float(estimator.decision_function(X_t)[0])
            method = "exact_linear_shap"
            scale = "log_odds"
            ref_desc = f"Cleveland training reference mean (n={len(self.store.linear_reference)}, {meta['feature_set']})"
        else:
            explainer = shap.TreeExplainer(estimator)
            sv = explainer(X_t)
            raw_vals = np.asarray(sv.values, dtype=float)
            raw_base = np.asarray(sv.base_values, dtype=float)
            if raw_vals.ndim == 3:
                vals_t = raw_vals[:, :, 1]
                base_val = float(raw_base[0, 1]) if raw_base.ndim == 2 else float(raw_base[1])
            else:
                vals_t = raw_vals
                base_val = float(raw_base[0]) if raw_base.ndim >= 1 else float(raw_base)

            if base_slug == "random_forest":
                raw_out = float(estimator.predict_proba(X_t)[0, 1])
                method = "tree_shap_path_dependent"
                scale = "probability"
            elif base_slug == "xgboost":
                raw_out = float(estimator.predict(X_t, output_margin=True)[0])
                method = "tree_shap"
                scale = "log_odds"
            else:
                raw_out = float(estimator.decision_function(X_t)[0])
                method = "tree_shap"
                scale = "log_odds"
            ref_desc = f"Tree path-dependent Cleveland training expectation ({meta['feature_set']})"

        clinical_vals = aggregate_shap_to_clinical(vals_t, t_names, model_features)[0]
        abs_diff = float(abs((base_val + float(clinical_vals.sum())) - raw_out))

        contributions = []
        for feat, phi in zip(model_features, clinical_vals):
            raw_v = df.iloc[0][feat]
            phi_f = float(phi)
            direction = "increases_risk" if phi_f > 1e-9 else "decreases_risk" if phi_f < -1e-9 else "neutral"
            contributions.append({
                "feature": feat,
                "raw_value": None if pd.isna(raw_v) else float(raw_v),
                "is_missing": bool(pd.isna(raw_v)),
                "contribution": phi_f,
                "abs_contribution": abs(phi_f),
                "direction": direction,
            })
        contributions.sort(key=lambda d: d["abs_contribution"], reverse=True)

        return {
            "available": True,
            "status": "available",
            "method": method,
            "scale": scale,
            "reference_distribution": ref_desc,
            "reason": None,
            "base_value": base_val,
            "raw_model_output": raw_out,
            "additivity_check_abs_diff": abs_diff,
            "contributions": contributions,
            "caveat": NON_CAUSAL_CAVEAT,
        }

    def predict(
        self,
        clinical_input: dict[str, Any],
        model_id: str | None = None,
        threshold: float | None = None,
        treat_implausible_zeros_as_missing: bool = True,
        include_explanation: bool = False,
    ) -> dict[str, Any]:
        target_id = model_id or self.settings.default_model_id
        artifact = self.store.get_model(target_id)
        cutoff = self.settings.default_threshold if threshold is None else float(threshold)
        if not (0.0 < cutoff < 1.0):
            raise ValueError(f"classification_threshold must be strictly in (0, 1), got {cutoff}")

        meta = artifact.metadata
        model_features: list[str] = meta["feature_names"]
        prepared = validate_and_prepare_clinical_record(
            clinical_input,
            model_features=model_features,
            treat_implausible_zeros_as_missing=treat_implausible_zeros_as_missing,
        )
        df = prepared["dataframe"]
        proba = float(artifact.pipeline.predict_proba(df)[0, 1])
        pred_class = int(proba >= cutoff)

        warnings = list(prepared["warnings"])
        if cutoff != self.settings.default_threshold:
            warnings.append(
                f"Custom classification threshold {cutoff:.2f} requested; prespecified study threshold is 0.50."
            )

        expl_avail = {
            "available": bool(meta.get("explainer_supported", False)),
            "status": "available" if meta.get("explainer_supported", False) else "unavailable",
            "method": (
                "exact_linear_shap"
                if meta.get("base_slug") == "logistic_regression" and meta.get("explainer_supported")
                else "tree_shap"
                if meta.get("explainer_supported")
                else None
            ),
            "scale": (
                "probability"
                if meta.get("base_slug") == "random_forest" and meta.get("explainer_supported")
                else "log_odds"
                if meta.get("explainer_supported")
                else None
            ),
            "reason": None
            if meta.get("explainer_supported", False)
            else f"No exact analytical SHAP explainer available for '{target_id}'.",
        }

        response: dict[str, Any] = {
            "model_id": target_id,
            "model_name": meta["name"],
            "model_version": meta["version"],
            "feature_configuration": meta["feature_set"],
            "features_used": model_features,
            "predicted_class": pred_class,
            "predicted_label": "Disease Present (>50% narrowing)" if pred_class == 1 else "No Disease (<50% narrowing)",
            "estimated_probability": proba,
            "calibration_status": meta["calibration_status"],
            "classification_threshold": cutoff,
            "input_validation_warnings": warnings,
            "missing_features_info": prepared["missing_info"],
            "explanation_availability": expl_avail,
            "disclaimer": self.settings.disclaimer,
        }
        if include_explanation:
            response["explanation"] = self._compute_shap_for_artifact(artifact, df)
        return response

    def compare_predictions(
        self,
        clinical_input: dict[str, Any],
        model_ids: list[str] | None = None,
        threshold: float | None = None,
        treat_implausible_zeros_as_missing: bool = True,
    ) -> dict[str, Any]:
        targets = model_ids or [
            "soft_voting_calibrated",
            "logistic_regression",
            "random_forest",
            "logistic_regression_shared9",
            "random_forest_shared9",
        ]
        results = [
            self.predict(
                clinical_input,
                model_id=mid,
                threshold=threshold,
                treat_implausible_zeros_as_missing=treat_implausible_zeros_as_missing,
                include_explanation=False,
            )
            for mid in targets
        ]
        probs = [r["estimated_probability"] for r in results]
        classes = [r["predicted_class"] for r in results]
        return {
            "comparisons": results,
            "summary": {
                "n_models": len(results),
                "probability_min": float(min(probs)),
                "probability_max": float(max(probs)),
                "probability_spread": float(max(probs) - min(probs)),
                "unanimous_class": len(set(classes)) == 1,
            },
            "disclaimer": self.settings.disclaimer,
        }

    def explain(
        self,
        clinical_input: dict[str, Any],
        model_id: str | None = None,
        threshold: float | None = None,
        treat_implausible_zeros_as_missing: bool = True,
    ) -> dict[str, Any]:
        target_id = model_id or "logistic_regression"
        pred = self.predict(
            clinical_input,
            model_id=target_id,
            threshold=threshold,
            treat_implausible_zeros_as_missing=treat_implausible_zeros_as_missing,
            include_explanation=True,
        )
        return pred

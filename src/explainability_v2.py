"""Phase 5 Modular Explainability Engine & Interpretation Studies (v2).

Run from repository root:
    python -m src.explainability_v2

Provides:
1. Reusable `ModelExplainabilityEngine` mapping transformed / one-hot columns
   back to the 13 original clinical variables, verifying exact local additivity
   (`base_value + sum(attributions) == model_output`), and returning an explicit
   `status="unavailable"` for unsupported architectures without fabricating values.
2. Held-out 5-fold CV permutation importance & cross-fold rank stability.
3. Leakage-free out-of-fold SHAP global importance & fold stability.
4. Cross-cohort explanation comparison (Cleveland OOF vs. zero-corrected Hungary,
   VA Long Beach, and heavily-imputed Switzerland).
5. Publication-quality PNG + SVG figures and structured JSON for the frontend.
"""
from __future__ import annotations

import itertools
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy import stats
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold

from src.benchmark_v2 import (
    ARTIFACTS_DIR,
    RESULTS_DIR as BENCHMARK_RESULTS_DIR,
    SEED,
    N_INNER_FOLDS,
    N_OUTER_FOLDS,
    save_figure,
    tune_and_fit_spec,
)
from src.cross_cohort_v2 import load_zero_corrected_externals
from src.data_loader import load_raw_dataframe
from src.models.benchmark_registry import (
    ALL_CLINICAL_FEATURES,
    get_benchmark_registry,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "explainability_v2"
FIG_DIR = OUT_DIR / "figures"

SHAP_SUPPORTED_SLUGS = (
    "logistic_regression",
    "random_forest",
    "xgboost",
    "gradient_boosting",
)

NON_CAUSAL_CAVEAT = (
    "Feature attributions measure statistical model reliance on historical cohort "
    "variables and do NOT prove causation or imply that modifying a feature will prevent disease."
)


def map_transformed_column_to_clinical(transformed_name: str) -> str:
    """Map a ColumnTransformer output column back to its original clinical feature."""
    # Formats from verbose_feature_names_out=True:
    #   num__age -> age
    #   bin__sex -> sex
    #   nom__cp_4.0 -> cp
    raw = transformed_name.split("__", 1)[-1]
    for feat in ALL_CLINICAL_FEATURES:
        if raw == feat or raw.startswith(f"{feat}_"):
            return feat
    raise ValueError(f"Unable to map transformed feature '{transformed_name}' to clinical schema.")


def aggregate_shap_to_clinical(
    shap_matrix: np.ndarray,
    transformed_names: list[str],
    clinical_features: list[str] = ALL_CLINICAL_FEATURES,
) -> np.ndarray:
    """Sum additive Shapley values across one-hot columns back to clinical predictors."""
    col_indices: dict[str, list[int]] = {f: [] for f in clinical_features}
    for idx, tname in enumerate(transformed_names):
        clinical = map_transformed_column_to_clinical(tname)
        col_indices[clinical].append(idx)

    out = np.zeros((shap_matrix.shape[0], len(clinical_features)), dtype=float)
    for j, feat in enumerate(clinical_features):
        idxs = col_indices[feat]
        if idxs:
            out[:, j] = shap_matrix[:, idxs].sum(axis=1)
    return out


def compute_pipeline_shap(
    fitted_pipe: Any,
    slug: str,
    X_eval: pd.DataFrame,
    X_background: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Compute exact model-specific SHAP attributions for a fitted pipeline.

    Returns an explicit status='unavailable' dict if the model architecture is
    not supported by an exact linear or tree SHAP explainer.
    """
    if slug not in SHAP_SUPPORTED_SLUGS:
        return {
            "status": "unavailable",
            "slug": slug,
            "reason": (
                f"Exact analytical SHAP explainer is unavailable for '{slug}'. "
                "CardioLens AI refuses to fabricate local feature attributions for "
                "unsupported black-box/ensemble architectures."
            ),
            "explanation_method": None,
            "explanation_scale": None,
            "reference_distribution": None,
            "caveat": NON_CAUSAL_CAVEAT,
        }

    prep = fitted_pipe.named_steps["preprocess"]
    model = fitted_pipe.named_steps["model"]
    t_names = list(prep.get_feature_names_out())
    X_eval_t = prep.transform(X_eval[ALL_CLINICAL_FEATURES])

    if slug == "logistic_regression":
        if X_background is None:
            raise ValueError("X_background is required for Logistic Regression LinearExplainer.")
        X_bg_t = prep.transform(X_background[ALL_CLINICAL_FEATURES])
        explainer = shap.LinearExplainer(model, X_bg_t)
        sv = explainer(X_eval_t)
        vals_t = np.asarray(sv.values, dtype=float)
        base_vals = np.asarray(sv.base_values, dtype=float)
        if base_vals.ndim == 0:
            base_vals = np.full(len(X_eval), float(base_vals))
        raw_output = np.asarray(model.decision_function(X_eval_t), dtype=float)
        method = "exact_linear_shap"
        scale = "log_odds"
        ref_desc = f"Cleveland training reference mean (n={len(X_background)})"
    else:
        explainer = shap.TreeExplainer(model)
        sv = explainer(X_eval_t)
        raw_vals = np.asarray(sv.values, dtype=float)
        raw_base = np.asarray(sv.base_values, dtype=float)
        if raw_vals.ndim == 3:
            vals_t = raw_vals[:, :, 1]
            base_vals = raw_base[:, 1] if raw_base.ndim == 2 else np.full(len(X_eval), float(raw_base[1]))
        else:
            vals_t = raw_vals
            base_vals = raw_base if raw_base.ndim == 1 else np.full(len(X_eval), float(raw_base))

        if slug == "random_forest":
            raw_output = np.asarray(model.predict_proba(X_eval_t)[:, 1], dtype=float)
            method = "tree_shap_path_dependent"
            scale = "probability"
        elif slug == "xgboost":
            raw_output = np.asarray(model.predict(X_eval_t, output_margin=True), dtype=float)
            method = "tree_shap"
            scale = "log_odds"
        else:  # gradient_boosting
            raw_output = np.asarray(model.decision_function(X_eval_t), dtype=float)
            method = "tree_shap"
            scale = "log_odds"
        ref_desc = "Tree path-dependent training node expectation (Cleveland training cohort)"

    clinical_vals = aggregate_shap_to_clinical(vals_t, t_names, ALL_CLINICAL_FEATURES)
    probs = np.asarray(fitted_pipe.predict_proba(X_eval[ALL_CLINICAL_FEATURES])[:, 1], dtype=float)
    reconstructed = base_vals + clinical_vals.sum(axis=1)
    max_abs_diff = float(np.max(np.abs(reconstructed - raw_output)))

    return {
        "status": "available",
        "slug": slug,
        "explanation_method": method,
        "explanation_scale": scale,
        "reference_distribution": ref_desc,
        "clinical_features": ALL_CLINICAL_FEATURES,
        "transformed_feature_names": t_names,
        "clinical_shap_values": clinical_vals,
        "transformed_shap_values": vals_t,
        "base_values": base_vals,
        "raw_model_output": raw_output,
        "predicted_probabilities": probs,
        "max_additivity_error": max_abs_diff,
        "caveat": NON_CAUSAL_CAVEAT,
    }


class ModelExplainabilityEngine:
    """Runtime-ready explainability service backed by frozen benchmark_v2 artifacts."""

    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR) -> None:
        self.artifacts_dir = artifacts_dir
        self.manifest = json.loads((artifacts_dir / "manifest.json").read_text(encoding="utf-8"))
        self.models: dict[str, Any] = {}
        self.metadata: dict[str, dict[str, Any]] = {}
        for entry in self.manifest["models"]:
            slug = entry["slug"]
            self.models[slug] = joblib.load(ROOT / entry["artifact_path"])
            self.metadata[slug] = entry

        bg_path = artifacts_dir / "cleveland_linear_reference.joblib"
        if bg_path.is_file():
            self.linear_reference = joblib.load(bg_path)
        else:
            self.linear_reference = load_raw_dataframe()[ALL_CLINICAL_FEATURES].copy()

    def explain_patient(self, slug: str, patient_record: dict[str, Any]) -> dict[str, Any]:
        """Generate a verified single-patient local explanation or explicit unavailable status."""
        if slug not in self.models:
            raise KeyError(f"Unknown model slug: {slug}")

        row_df = pd.DataFrame([{f: patient_record.get(f, np.nan) for f in ALL_CLINICAL_FEATURES}])[ALL_CLINICAL_FEATURES]
        pipe = self.models[slug]
        pred_prob = float(pipe.predict_proba(row_df)[0, 1])

        res = compute_pipeline_shap(pipe, slug, row_df, X_background=self.linear_reference)
        if res["status"] != "available":
            return {
                **res,
                "model_name": self.metadata[slug]["name"],
                "predicted_probability": pred_prob,
                "contributions": [],
            }

        vals = res["clinical_shap_values"][0]
        base_val = float(res["base_values"][0])
        raw_out = float(res["raw_model_output"][0])
        contributions = []
        for feat, phi in zip(ALL_CLINICAL_FEATURES, vals):
            raw_v = row_df.iloc[0][feat]
            val_clean = None if pd.isna(raw_v) else float(raw_v)
            phi_f = float(phi)
            direction = "increases_risk" if phi_f > 1e-9 else "decreases_risk" if phi_f < -1e-9 else "neutral"
            contributions.append({
                "feature": feat,
                "raw_value": val_clean,
                "is_missing": bool(pd.isna(raw_v)),
                "contribution": phi_f,
                "abs_contribution": abs(phi_f),
                "direction": direction,
            })
        contributions.sort(key=lambda d: d["abs_contribution"], reverse=True)

        return {
            "status": "available",
            "model_name": self.metadata[slug]["name"],
            "slug": slug,
            "explanation_method": res["explanation_method"],
            "explanation_scale": res["explanation_scale"],
            "reference_distribution": res["reference_distribution"],
            "base_value": base_val,
            "raw_model_output": raw_out,
            "predicted_probability": pred_prob,
            "additivity_check_abs_diff": res["max_additivity_error"],
            "contributions": contributions,
            "caveat": NON_CAUSAL_CAVEAT,
        }


def _rank_stability(rank_matrix: np.ndarray, top_k: int = 3) -> dict[str, float]:
    """Compute pairwise Spearman rho, Kendall tau, and top-k Jaccard across CV folds."""
    # rank_matrix: shape (n_folds, n_features) of importance scores (higher = more important)
    n_folds = rank_matrix.shape[0]
    rhos, taus, jaccards = [], [], []
    for i, j in itertools.combinations(range(n_folds), 2):
        rho, _ = stats.spearmanr(rank_matrix[i], rank_matrix[j])
        tau, _ = stats.kendalltau(rank_matrix[i], rank_matrix[j])
        top_i = set(np.argsort(-rank_matrix[i])[:top_k])
        top_j = set(np.argsort(-rank_matrix[j])[:top_k])
        jac = len(top_i & top_j) / len(top_i | top_j)
        rhos.append(float(rho))
        taus.append(float(tau))
        jaccards.append(float(jac))
    return {
        "spearman_mean": float(np.mean(rhos)),
        "spearman_min": float(np.min(rhos)),
        "kendall_mean": float(np.mean(taus)),
        "top3_jaccard_mean": float(np.mean(jaccards)),
    }


def run_explainability_studies() -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    cleveland = load_raw_dataframe().reset_index(drop=True)
    X = cleveland[ALL_CLINICAL_FEATURES].copy()
    y = cleveland["target"].astype(int).copy()
    _, corr_ext = load_zero_corrected_externals()

    # Persist lightweight Cleveland linear reference in artifacts/benchmark_v2/
    joblib.dump(X, ARTIFACTS_DIR / "cleveland_linear_reference.joblib")

    registry = get_benchmark_registry(seed=SEED)
    active_specs = [s for s in registry if s.slug != "dummy_classifier"]
    outer = StratifiedKFold(n_splits=N_OUTER_FOLDS, shuffle=True, random_state=SEED)
    outer_splits = list(outer.split(X, y))

    # 1. Held-out 5-fold CV Permutation Importance + OOF SHAP for supported models
    print("[Phase 5] Running 5-fold held-out permutation importance & OOF SHAP ...", flush=True)
    perm_rows: list[dict[str, Any]] = []
    shap_fold_rows: list[dict[str, Any]] = []
    oof_shap_store: dict[str, np.ndarray] = {
        slug: np.zeros((len(X), len(ALL_CLINICAL_FEATURES)), dtype=float)
        for slug in SHAP_SUPPORTED_SLUGS
    }
    oof_additivity_errors: dict[str, list[float]] = {slug: [] for slug in SHAP_SUPPORTED_SLUGS}

    for spec in active_specs:
        print(f"  -> {spec.name} ...", flush=True)
        for fold, (tr_idx, te_idx) in enumerate(outer_splits, start=1):
            inner_cv = StratifiedKFold(n_splits=N_INNER_FOLDS, shuffle=True, random_state=SEED + fold)
            X_tr, y_tr = X.iloc[tr_idx], y.iloc[tr_idx]
            X_te, y_te = X.iloc[te_idx], y.iloc[te_idx]
            pipe, _, _ = tune_and_fit_spec(spec, X_tr, y_tr, inner_cv, SEED + fold)

            perm = permutation_importance(
                pipe,
                X_te,
                y_te,
                scoring="roc_auc",
                n_repeats=30,
                random_state=SEED + fold,
                n_jobs=1,
            )
            for j, feat in enumerate(ALL_CLINICAL_FEATURES):
                perm_rows.append({
                    "model": spec.name,
                    "slug": spec.slug,
                    "fold": fold,
                    "feature": feat,
                    "importance_mean": float(perm.importances_mean[j]),
                    "importance_std": float(perm.importances_std[j]),
                })

            if spec.slug in SHAP_SUPPORTED_SLUGS:
                sres = compute_pipeline_shap(pipe, spec.slug, X_te, X_background=X_tr)
                assert sres["status"] == "available"
                assert sres["max_additivity_error"] < 1e-4, f"SHAP additivity failed for {spec.slug}: {sres['max_additivity_error']}"
                oof_additivity_errors[spec.slug].append(sres["max_additivity_error"])
                c_vals = sres["clinical_shap_values"]
                oof_shap_store[spec.slug][te_idx] = c_vals
                mean_abs = np.mean(np.abs(c_vals), axis=0)
                mean_signed = np.mean(c_vals, axis=0)
                for j, feat in enumerate(ALL_CLINICAL_FEATURES):
                    shap_fold_rows.append({
                        "model": spec.name,
                        "slug": spec.slug,
                        "fold": fold,
                        "feature": feat,
                        "mean_abs_shap": float(mean_abs[j]),
                        "mean_signed_shap": float(mean_signed[j]),
                        "scale": sres["explanation_scale"],
                        "method": sres["explanation_method"],
                    })

    perm_df = pd.DataFrame(perm_rows)
    perm_summary = (
        perm_df.groupby(["model", "slug", "feature"], as_index=False)
        .agg(
            perm_auc_drop_mean=("importance_mean", "mean"),
            perm_auc_drop_fold_sd=("importance_mean", "std"),
        )
    )
    perm_summary = perm_summary.sort_values(["model", "perm_auc_drop_mean"], ascending=[True, False]).reset_index(drop=True)
    perm_df.to_csv(OUT_DIR / "permutation_importance_folds.csv", index=False)
    perm_summary.to_csv(OUT_DIR / "permutation_importance_summary.csv", index=False)

    shap_fold_df = pd.DataFrame(shap_fold_rows)
    shap_fold_df.to_csv(OUT_DIR / "shap_folds.csv", index=False)

    # Global OOF SHAP summary + directionality correlation with clinical feature values
    global_shap_rows: list[dict[str, Any]] = []
    for slug in SHAP_SUPPORTED_SLUGS:
        spec = next(s for s in active_specs if s.slug == slug)
        mat = oof_shap_store[slug]
        scale = "probability" if slug == "random_forest" else "log_odds"
        for j, feat in enumerate(ALL_CLINICAL_FEATURES):
            phi = mat[:, j]
            raw_col = X[feat].to_numpy(dtype=float)
            valid = ~np.isnan(raw_col)
            corr = float(stats.spearmanr(raw_col[valid], phi[valid]).statistic) if np.std(phi[valid]) > 1e-12 else 0.0
            global_shap_rows.append({
                "model": spec.name,
                "slug": slug,
                "feature": feat,
                "scale": scale,
                "oof_mean_abs_shap": float(np.mean(np.abs(phi))),
                "oof_std_abs_shap": float(np.std(np.abs(phi))),
                "oof_mean_signed_shap": float(np.mean(phi)),
                "value_shap_spearman": corr,
                "max_fold_additivity_error": float(max(oof_additivity_errors[slug])),
            })
    global_shap_df = pd.DataFrame(global_shap_rows).sort_values(["model", "oof_mean_abs_shap"], ascending=[True, False])
    global_shap_df.to_csv(OUT_DIR / "global_shap_importance.csv", index=False)

    # 2. Explanation stability analysis across 5 outer folds
    stability_rows: list[dict[str, Any]] = []
    for spec in active_specs:
        sub_p = perm_df[perm_df["slug"] == spec.slug].pivot(index="fold", columns="feature", values="importance_mean")[ALL_CLINICAL_FEATURES]
        st_p = _rank_stability(sub_p.to_numpy(dtype=float), top_k=3)
        stability_rows.append({"model": spec.name, "slug": spec.slug, "method": "permutation_roc_auc", **st_p})
        if spec.slug in SHAP_SUPPORTED_SLUGS:
            sub_s = shap_fold_df[shap_fold_df["slug"] == spec.slug].pivot(index="fold", columns="feature", values="mean_abs_shap")[ALL_CLINICAL_FEATURES]
            st_s = _rank_stability(sub_s.to_numpy(dtype=float), top_k=3)
            stability_rows.append({"model": spec.name, "slug": spec.slug, "method": "shap_mean_abs", **st_s})
    stability_df = pd.DataFrame(stability_rows)
    stability_df.to_csv(OUT_DIR / "explanation_stability.csv", index=False)

    # 3. Cohort-level explanation comparison (frozen Cleveland artifacts on Cleveland OOF vs External Hospitals)
    print("[Phase 5] Running cross-cohort SHAP comparison ...", flush=True)
    cohort_rows: list[dict[str, Any]] = []
    cohort_corr_rows: list[dict[str, Any]] = []
    engine = ModelExplainabilityEngine(ARTIFACTS_DIR)

    for slug in ("logistic_regression", "random_forest", "xgboost"):
        spec = next(s for s in active_specs if s.slug == slug)
        cl_mean_abs = np.mean(np.abs(oof_shap_store[slug]), axis=0)
        for j, feat in enumerate(ALL_CLINICAL_FEATURES):
            cohort_rows.append({
                "cohort": "Cleveland OOF",
                "n": len(X),
                "model": spec.name,
                "slug": slug,
                "feature": feat,
                "mean_abs_shap": float(cl_mean_abs[j]),
                "share_pct": float(100.0 * cl_mean_abs[j] / max(1e-12, float(cl_mean_abs.sum()))),
                "scale": "probability" if slug == "random_forest" else "log_odds",
                "heavily_imputed_cohort": False,
            })

        pipe_frozen = engine.models[slug]
        for site, df_site in corr_ext.items():
            s_ext = compute_pipeline_shap(pipe_frozen, slug, df_site[ALL_CLINICAL_FEATURES], X_background=X)
            ext_mean_abs = np.mean(np.abs(s_ext["clinical_shap_values"]), axis=0)
            rho, p_rho = stats.spearmanr(cl_mean_abs, ext_mean_abs)
            tau, p_tau = stats.kendalltau(cl_mean_abs, ext_mean_abs)
            cohort_corr_rows.append({
                "model": spec.name,
                "slug": slug,
                "reference_cohort": "Cleveland OOF",
                "comparison_cohort": site,
                "n": len(df_site),
                "spearman_rho": float(rho),
                "spearman_p": float(p_rho),
                "kendall_tau": float(tau),
                "kendall_p": float(p_tau),
                "heavily_imputed_note": site == "Switzerland",
            })
            for j, feat in enumerate(ALL_CLINICAL_FEATURES):
                cohort_rows.append({
                    "cohort": site,
                    "n": len(df_site),
                    "model": spec.name,
                    "slug": slug,
                    "feature": feat,
                    "mean_abs_shap": float(ext_mean_abs[j]),
                    "share_pct": float(100.0 * ext_mean_abs[j] / max(1e-12, float(ext_mean_abs.sum()))),
                    "scale": s_ext["explanation_scale"],
                    "heavily_imputed_cohort": site == "Switzerland",
                })

    cohort_df = pd.DataFrame(cohort_rows)
    cohort_corr_df = pd.DataFrame(cohort_corr_rows)
    cohort_df.to_csv(OUT_DIR / "cohort_shap_comparison.csv", index=False)
    cohort_corr_df.to_csv(OUT_DIR / "cohort_rank_correlations.csv", index=False)

    # 4. Logistic Regression exact standardized log-odds coefficients (final Cleveland model)
    lr_pipe = engine.models["logistic_regression"]
    lr_t_names = list(lr_pipe.named_steps["preprocess"].get_feature_names_out())
    lr_coefs = lr_pipe.named_steps["model"].coef_[0]
    lr_coef_df = pd.DataFrame({
        "transformed_feature": lr_t_names,
        "clinical_feature": [map_transformed_column_to_clinical(t) for t in lr_t_names],
        "log_odds_coef": lr_coefs,
        "odds_ratio": np.exp(lr_coefs),
        "abs_coef": np.abs(lr_coefs),
    }).sort_values("abs_coef", ascending=False)
    lr_coef_df.to_csv(OUT_DIR / "logistic_regression_coefficients.csv", index=False)

    # 5. Local case examples (TP, TN, FN, FP from Cleveland OOF) + explicit unavailable status checks
    bench_oof = pd.read_csv(BENCHMARK_RESULTS_DIR / "out_of_fold_predictions.csv")
    lr_oof = bench_oof[bench_oof["model"] == "Logistic Regression"].sort_values("original_row")
    tp_idx = int(lr_oof[(lr_oof.y_true == 1) & (lr_oof.predicted == 1)]["original_row"].iloc[0])
    tn_idx = int(lr_oof[(lr_oof.y_true == 0) & (lr_oof.predicted == 0)]["original_row"].iloc[0])
    fn_idx = int(lr_oof[(lr_oof.y_true == 1) & (lr_oof.predicted == 0)]["original_row"].iloc[0])
    fp_idx = int(lr_oof[(lr_oof.y_true == 0) & (lr_oof.predicted == 1)]["original_row"].iloc[0])

    local_cases: list[dict[str, Any]] = []
    for case_label, ridx in [("True Positive", tp_idx), ("True Negative", tn_idx), ("False Negative", fn_idx), ("False Positive", fp_idx)]:
        rec = {f: (None if pd.isna(X.iloc[ridx][f]) else float(X.iloc[ridx][f])) for f in ALL_CLINICAL_FEATURES}
        case_obj: dict[str, Any] = {
            "case_type": case_label,
            "cleveland_row_index": ridx,
            "actual_target": int(y.iloc[ridx]),
            "clinical_inputs": rec,
            "explanations": {},
        }
        for slug in ("logistic_regression", "random_forest", "xgboost", "soft_voting_calibrated", "mlp_classifier"):
            case_obj["explanations"][slug] = engine.explain_patient(slug, rec)
        local_cases.append(case_obj)

    local_bundle = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "caveat": NON_CAUSAL_CAVEAT,
        "cases": local_cases,
    }
    (OUT_DIR / "local_examples.json").write_text(json.dumps(local_bundle, indent=2), encoding="utf-8")

    # 6. Structured frontend JSON summary
    frontend_summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "supported_shap_models": list(SHAP_SUPPORTED_SLUGS),
        "unsupported_shap_models": [s.slug for s in registry if s.slug not in SHAP_SUPPORTED_SLUGS],
        "caveat": NON_CAUSAL_CAVEAT,
        "global_shap": global_shap_df.to_dict(orient="records"),
        "permutation_importance": perm_summary.to_dict(orient="records"),
        "explanation_stability": stability_df.to_dict(orient="records"),
        "cohort_shap_comparison": cohort_df.to_dict(orient="records"),
        "cohort_rank_correlations": cohort_corr_df.to_dict(orient="records"),
        "logistic_regression_coefficients": lr_coef_df.to_dict(orient="records"),
    }
    (OUT_DIR / "explainability_summary.json").write_text(json.dumps(frontend_summary, indent=2), encoding="utf-8")

    # 7. Generate publication figures (PNG + SVG)
    _generate_phase5_figures(global_shap_df, perm_summary, stability_df, cohort_df, lr_coef_df, local_cases)

    print("\n=== Phase 5 Global SHAP Top-5 (Cleveland OOF) ===")
    for model_name in ("Logistic Regression", "Random Forest", "XGBoost"):
        top5 = global_shap_df[global_shap_df["model"] == model_name].head(5)
        print(f"  {model_name} ({top5['scale'].iloc[0]}): " + ", ".join(f"{r.feature}={r.oof_mean_abs_shap:.4f}" for r in top5.itertuples()))
    print(f"Saved all Phase 5 explainability outputs to: {OUT_DIR}")
    return frontend_summary


def _generate_phase5_figures(
    global_shap_df: pd.DataFrame,
    perm_summary: pd.DataFrame,
    stability_df: pd.DataFrame,
    cohort_df: pd.DataFrame,
    lr_coef_df: pd.DataFrame,
    local_cases: list[dict[str, Any]],
) -> None:
    # Figure 1: Global SHAP vs Held-Out Permutation Importance (LR, RF, XGBoost)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for col, model_name in enumerate(("Logistic Regression", "Random Forest", "XGBoost")):
        s_sub = global_shap_df[global_shap_df["model"] == model_name].sort_values("oof_mean_abs_shap")
        colors_s = ["#dc2626" if v >= 0 else "#2563eb" for v in s_sub["value_shap_spearman"]]
        axes[0, col].barh(s_sub["feature"], s_sub["oof_mean_abs_shap"], color=colors_s, alpha=0.85)
        axes[0, col].set_title(f"{model_name}\nOOF Mean |SHAP| ({s_sub['scale'].iloc[0]})", fontweight="bold")
        axes[0, col].grid(axis="x", alpha=0.2)

        p_sub = perm_summary[perm_summary["model"] == model_name].sort_values("perm_auc_drop_mean")
        axes[1, col].barh(p_sub["feature"], p_sub["perm_auc_drop_mean"], xerr=p_sub["perm_auc_drop_fold_sd"], capsize=2, color="#0f766e", alpha=0.85)
        axes[1, col].axvline(0, color="black", linestyle="--", lw=0.8)
        axes[1, col].set_title(f"{model_name}\nHeld-Out Permutation ROC-AUC Drop", fontweight="bold")
        axes[1, col].grid(axis="x", alpha=0.2)
    fig.suptitle("Global Clinical Feature Reliance: Aggregated SHAP vs. 5-Fold Held-Out Permutation (Non-Causal)", fontweight="bold")
    fig.tight_layout()
    save_figure(fig, "global_shap_and_permutation", FIG_DIR)

    # Figure 2: Explanation Stability Across 5 Outer CV Folds
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    for ax, method, title in [
        (axes[0], "permutation_roc_auc", "Permutation Importance Stability (5 Outer Folds)"),
        (axes[1], "shap_mean_abs", "Global SHAP Stability (5 Outer Folds)"),
    ]:
        sub = stability_df[stability_df["method"] == method].sort_values("spearman_mean", ascending=True)
        y_pos = np.arange(len(sub))
        ax.barh(y_pos - 0.18, sub["spearman_mean"], height=0.35, label="Pairwise Spearman rho", color="#2563eb", alpha=0.88)
        ax.barh(y_pos + 0.18, sub["top3_jaccard_mean"], height=0.35, label="Top-3 Feature Jaccard", color="#d97706", alpha=0.88)
        ax.set_yticks(y_pos, labels=sub["model"])
        ax.set_xlim(0.0, 1.08)
        ax.set_xlabel("Mean Cross-Fold Consistency")
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="x", alpha=0.2)
        ax.legend(loc="lower right", fontsize=8.5)
    fig.suptitle("Cross-Fold Explanation Rank Stability (UCI Cleveland 5-Fold CV)", fontweight="bold")
    fig.tight_layout()
    save_figure(fig, "shap_stability_folds", FIG_DIR)

    # Figure 3: Cross-Cohort Explanation Attribution Share Shift (LR & RF)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
    cohorts = ["Cleveland OOF", "Hungary", "VA Long Beach", "Switzerland"]
    top_feats = ["ca", "cp", "thal", "thalach", "oldpeak", "exang", "slope", "sex", "age"]
    for ax, model_name in zip(axes, ("Logistic Regression", "Random Forest")):
        sub = cohort_df[(cohort_df["model"] == model_name) & (cohort_df["feature"].isin(top_feats))]
        piv = sub.pivot(index="feature", columns="cohort", values="share_pct").reindex(index=top_feats, columns=cohorts)
        im = ax.imshow(piv.to_numpy(), cmap="YlGnBu", aspect="auto", vmin=0, vmax=35)
        ax.set_xticks(range(len(cohorts)), labels=["Cleveland\n(OOF)", "Hungary\n(99% ca miss)", "VA\n(99% ca miss)", "Switzerland*\n(100% chol imp.)"], fontsize=8.5)
        ax.set_yticks(range(len(top_feats)), labels=top_feats)
        ax.set_title(f"{model_name}: Attribution Share (%)", fontweight="bold")
        for i in range(len(top_feats)):
            for j in range(len(cohorts)):
                v = piv.iloc[i, j]
                ax.text(j, i, f"{v:.1f}%", ha="center", va="center", color="white" if v > 18 else "black", fontsize=8.5)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Cross-Cohort Attribution Shift Under Real Missingness (*Switzerland Heavily Imputed)", fontweight="bold")
    fig.tight_layout()
    save_figure(fig, "cohort_explanation_shift", FIG_DIR)

    # Figure 4: Local Patient-Level Explanations (TP & FN for Logistic Regression)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
    for ax, case_idx in zip(axes, (0, 2)):  # 0=TP, 2=FN
        case = local_cases[case_idx]
        exp = case["explanations"]["logistic_regression"]
        contribs = exp["contributions"][:10][::-1]
        labels = [f"{c['feature']}={c['raw_value']}" for c in contribs]
        vals = [c["contribution"] for c in contribs]
        clrs = ["#dc2626" if v > 0 else "#2563eb" for v in vals]
        ax.barh(labels, vals, color=clrs, alpha=0.88)
        ax.axvline(0, color="black", lw=0.9)
        ax.set_xlabel("Log-Odds Contribution (SHAP)")
        ax.set_title(
            f"{case['case_type']} (Row #{case['cleveland_row_index']}, Actual={case['actual_target']})\n"
            f"Pred Prob={exp['predicted_probability']:.3f} | Base Logit={exp['base_value']:.2f} -> {exp['raw_model_output']:.2f}",
            fontsize=10,
            fontweight="bold",
        )
        ax.grid(axis="x", alpha=0.2)
    fig.suptitle("Local Patient-Level Clinical Contributions (Logistic Regression; Non-Causal Model Reliance)", fontweight="bold")
    fig.tight_layout()
    save_figure(fig, "local_waterfall_cases", FIG_DIR)

    # Figure 5: Logistic Regression Standardized Log-Odds Coefficients
    fig, ax = plt.subplots(figsize=(9.5, 6.8))
    top_lr = lr_coef_df.head(15).iloc[::-1]
    clrs = ["#dc2626" if v > 0 else "#2563eb" for v in top_lr["log_odds_coef"]]
    ax.barh(top_lr["transformed_feature"], top_lr["log_odds_coef"], color=clrs, alpha=0.88)
    ax.axvline(0, color="black", lw=0.9)
    ax.set_xlabel("Log-Odds Coefficient (Cleveland Final Model)")
    ax.set_title("Logistic Regression Log-Odds Weights (Positive = Higher Predicted Risk)")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    save_figure(fig, "lr_log_odds_coefficients", FIG_DIR)


if __name__ == "__main__":
    run_explainability_studies()

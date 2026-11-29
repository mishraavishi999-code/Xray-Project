"""Phase 4 Cross-Cohort Generalization, Feature Robustness & Calibration Suite.

Run from repository root:
    python -m src.cross_cohort_v2

Experiments:
  A. External evaluation of frozen Cleveland pipelines (artifacts/benchmark_v2/)
     on Hungary, Switzerland, and VA Long Beach (raw & zero-corrected external).
  B. Predefined feature availability ablation (F0_All13 .. F4_Shared9).
  C. Simulated MCAR missingness robustness on Cleveland 5-fold CV (cleanly
     separated from naturally occurring cross-hospital missingness).
  D. Leakage-free calibration evaluation (uncalibrated, sigmoid, isotonic) fitted
     exclusively within Cleveland folds / cohort.
  E. Paired statistical comparison of Soft Voting (Calibrated) vs. strongest
     individual development-selected baselines.
  F. Age and recorded-sex subgroup audit with small-sample safeguards.

Preserves all earlier results (`results/external_validation/`, etc.) untouched
and writes new versioned outputs to `results/cross_cohort_v2/`.
"""
from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

from src.benchmark_v2 import (
    ARTIFACTS_DIR as BENCHMARK_ARTIFACTS_DIR,
    RESULTS_DIR as BENCHMARK_RESULTS_DIR,
    SEED,
    THRESHOLD,
    save_figure,
)
from src.cross_cohort_metrics import (
    build_subset_preprocessor,
    evaluate_predictions,
    fast_bootstrap_metrics,
    paired_bootstrap_comparison,
    reliability_curve_bins,
)
from src.data_loader import load_raw_dataframe
from src.external_validation import EXTERNAL, SITES, load_external
from src.models.benchmark_registry import (
    ALL_CLINICAL_FEATURES,
    BenchmarkModelSpec,
    get_benchmark_registry,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "cross_cohort_v2"
FIG_DIR = OUT_DIR / "figures"

ZERO_AS_MISSING = ("chol", "trestbps")
BOOTSTRAP_REPS = 2000

ABLATION_CONFIGS: dict[str, dict[str, Any]] = {
    "F0_All13": {
        "excluded": [],
        "justification": "Complete 13-feature Cleveland reference schema.",
    },
    "F1_No_ca": {
        "excluded": ["ca"],
        "justification": "Excludes fluoroscopy vessel count (ca), missing in 98.98% Hungary, 95.93% Switzerland, and 99.00% VA.",
    },
    "F2_No_ca_thal": {
        "excluded": ["ca", "thal"],
        "justification": "Excludes ca and thallium stress defect (thal), missing in 90.48% Hungary, 42.28% Switzerland, and 83.00% VA.",
    },
    "F3_No_ca_thal_slope": {
        "excluded": ["ca", "thal", "slope"],
        "justification": "Excludes ca, thal, and exercise ST slope (slope), missing in 64.63% Hungary, 13.82% Switzerland, and 51.00% VA.",
    },
    "F4_Shared9": {
        "excluded": ["ca", "thal", "slope", "fbs"],
        "justification": "Retains the 9 consistently collected clinical predictors (excluding fbs, missing in 60.98% Switzerland).",
    },
}

SHARED9_FEATURES = [f for f in ALL_CLINICAL_FEATURES if f not in ABLATION_CONFIGS["F4_Shared9"]["excluded"]]
MASK_PROBS = {"ca": 0.80, "thal": 0.70, "slope": 0.50, "fbs": 0.20}
MCAR_LEVELS = (0.0, 0.1, 0.2, 0.3, 0.5, 0.7)
MCAR_SEEDS = 10


def load_zero_corrected_externals() -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Return raw and physiologically zero-corrected external hospital DataFrames."""
    raw = {site: load_external(EXTERNAL / fname).reset_index(drop=True) for site, fname in SITES.items()}
    corrected: dict[str, pd.DataFrame] = {}
    for site, df in raw.items():
        clean = df.copy(deep=True)
        for col in ZERO_AS_MISSING:
            clean[col] = clean[col].replace(0, np.nan)
        corrected[site] = clean
    return raw, corrected


def run_experiment_a_external_validation(
    raw_ext: dict[str, pd.DataFrame],
    corr_ext: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Exp A: Evaluate frozen Cleveland pipelines on external hospital cohorts."""
    print("[Exp A] Evaluating frozen Cleveland artifacts on external cohorts ...", flush=True)
    manifest = json.loads((BENCHMARK_ARTIFACTS_DIR / "manifest.json").read_text(encoding="utf-8"))
    metric_rows: list[dict[str, Any]] = []
    pred_rows: list[dict[str, Any]] = []

    for entry in manifest["models"]:
        pipe = joblib.load(ROOT / entry["artifact_path"])
        model_name = entry["name"]
        slug = entry["slug"]
        for data_mode, cohort_dict in [("raw_external", raw_ext), ("zero_corrected_external", corr_ext)]:
            for site, df in cohort_dict.items():
                y = df["target"].to_numpy(dtype=int)
                prob = pipe.predict_proba(df[ALL_CLINICAL_FEATURES])[:, 1]
                m = evaluate_predictions(y, prob, threshold=THRESHOLD)
                ci = fast_bootstrap_metrics(y, prob, reps=BOOTSTRAP_REPS, seed=SEED, threshold=THRESHOLD)
                row = {
                    "experiment": "A_external_frozen",
                    "data_mode": data_mode,
                    "hospital": site,
                    "model": model_name,
                    "slug": slug,
                    **m,
                }
                for key, (lo, hi) in ci.items():
                    row[f"{key}_ci95_lower"] = lo
                    row[f"{key}_ci95_upper"] = hi
                metric_rows.append(row)
                for idx, (yt, p) in enumerate(zip(y, prob)):
                    pred_rows.append({
                        "data_mode": data_mode,
                        "hospital": site,
                        "model": model_name,
                        "slug": slug,
                        "record_index": idx,
                        "y_true": int(yt),
                        "probability": float(p),
                        "predicted": int(p >= THRESHOLD),
                    })
    metrics_df = pd.DataFrame(metric_rows)
    preds_df = pd.DataFrame(pred_rows)
    metrics_df.to_csv(OUT_DIR / "external_validation.csv", index=False)
    preds_df.to_csv(OUT_DIR / "external_predictions.csv", index=False)
    return metrics_df, preds_df


def _fit_subset_pipeline(
    spec: BenchmarkModelSpec,
    features: list[str],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    seed: int,
) -> Any:
    """Tune and fit a model spec on a feature subset strictly on Cleveland training data."""
    from sklearn.pipeline import Pipeline

    pipe = Pipeline([
        ("preprocess", build_subset_preprocessor(features, spec.needs_scaling)),
        ("model", clone(spec.estimator)),
    ])
    if not spec.param_grid:
        pipe.fit(X_train[features], y_train)
        return pipe

    total = 1
    for v in spec.param_grid.values():
        total *= len(v)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    search = RandomizedSearchCV(
        estimator=pipe,
        param_distributions=spec.param_grid,
        n_iter=min(6, total),
        scoring="roc_auc",
        cv=cv,
        random_state=seed,
        n_jobs=1,
        refit=True,
    )
    search.fit(X_train[features], y_train)
    return search.best_estimator_


def _fit_subset_soft_voting(
    base_specs: list[BenchmarkModelSpec],
    features: list[str],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    seed: int,
) -> VotingClassifier:
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    cal_estimators = []
    for idx, spec in enumerate(base_specs):
        tuned = _fit_subset_pipeline(spec, features, X_train, y_train, seed + idx)
        cal_estimators.append(
            (spec.slug, CalibratedClassifierCV(estimator=clone(tuned), method="sigmoid", cv=cv))
        )
    ens = VotingClassifier(estimators=cal_estimators, voting="soft", n_jobs=1)
    ens.fit(X_train[features], y_train)
    return ens


def run_experiment_b_feature_ablation(
    cleveland: pd.DataFrame,
    corr_ext: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Exp B: Predefined feature availability ablation (F0_All13 .. F4_Shared9)."""
    print("[Exp B] Running predefined feature-availability ablation (F0..F4) ...", flush=True)
    registry = {s.name: s for s in get_benchmark_registry(seed=SEED)}
    ablation_models = ["MLP Classifier", "Soft Voting (Calibrated)", "Logistic Regression", "Random Forest"]
    ens_bases = [registry[n] for n in ("Logistic Regression", "Random Forest", "Support Vector Machine", "XGBoost")]

    X_cl = cleveland[ALL_CLINICAL_FEATURES]
    y_cl = cleveland["target"].astype(int)

    rows: list[dict[str, Any]] = []
    pred_store: dict[tuple[str, str, str], np.ndarray] = {}

    for cfg_name, meta in ABLATION_CONFIGS.items():
        features = [f for f in ALL_CLINICAL_FEATURES if f not in meta["excluded"]]
        for model_name in ablation_models:
            if model_name == "Soft Voting (Calibrated)":
                fitted = _fit_subset_soft_voting(ens_bases, features, X_cl, y_cl, SEED)
            else:
                fitted = _fit_subset_pipeline(registry[model_name], features, X_cl, y_cl, SEED)

            for site, df in corr_ext.items():
                y = df["target"].to_numpy(dtype=int)
                prob = fitted.predict_proba(df[features])[:, 1]
                pred_store[(site, model_name, cfg_name)] = prob
                m = evaluate_predictions(y, prob, threshold=THRESHOLD)
                rows.append({
                    "feature_set": cfg_name,
                    "n_features": len(features),
                    "excluded_features": ",".join(meta["excluded"]) if meta["excluded"] else "none",
                    "hospital": site,
                    "model": model_name,
                    "data_mode": "zero_corrected_external",
                    **m,
                })

    ablation_df = pd.DataFrame(rows)
    ablation_df.to_csv(OUT_DIR / "feature_ablation.csv", index=False)

    # Paired bootstrap deltas vs F0_All13
    delta_rows: list[dict[str, Any]] = []
    for site, df in corr_ext.items():
        y = df["target"].to_numpy(dtype=int)
        for model_name in ablation_models:
            p_base = pred_store[(site, model_name, "F0_All13")]
            for cfg_name in ABLATION_CONFIGS:
                if cfg_name == "F0_All13":
                    continue
                p_cfg = pred_store[(site, model_name, cfg_name)]
                cmp = paired_bootstrap_comparison(y, p_cfg, p_base, reps=BOOTSTRAP_REPS, seed=SEED)
                delta_rows.append({
                    "hospital": site,
                    "model": model_name,
                    "feature_set": cfg_name,
                    "baseline_set": "F0_All13",
                    **{k: v for k, v in cmp.items() if k.startswith("delta_") or k.startswith("mcnemar_")},
                })
    delta_df = pd.DataFrame(delta_rows)
    delta_df.to_csv(OUT_DIR / "paired_ablation_vs_all13.csv", index=False)
    return ablation_df, delta_df


def _augment_training_mask(X_tr: pd.DataFrame, y_tr: pd.Series, seed: int) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    base_x = X_tr.astype(float).reset_index(drop=True)
    xs = [base_x.copy()]
    ys = [y_tr.reset_index(drop=True)]
    for _ in range(3):
        copy = base_x.copy()
        for feat, rate in MASK_PROBS.items():
            if feat in copy.columns:
                copy.loc[rng.random(len(copy)) < rate, feat] = np.nan
        xs.append(copy)
        ys.append(y_tr.reset_index(drop=True))
    return pd.concat(xs, ignore_index=True), pd.concat(ys, ignore_index=True)


def run_experiment_c_simulated_missingness(cleveland: pd.DataFrame) -> pd.DataFrame:
    """Exp C: Controlled MCAR missingness in held-out Cleveland outer CV folds."""
    print("[Exp C] Running simulated MCAR missingness on Cleveland outer CV folds ...", flush=True)
    registry = {s.name: s for s in get_benchmark_registry(seed=SEED)}
    models = ("Logistic Regression", "Random Forest", "MLP Classifier")
    X = cleveland[ALL_CLINICAL_FEATURES].reset_index(drop=True)
    y = cleveland["target"].astype(int).reset_index(drop=True)

    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    aux_cols = ["ca", "thal", "slope", "fbs"]
    clinical_cols = [c for c in ALL_CLINICAL_FEATURES if c not in ("age", "sex")]

    rows: list[dict[str, Any]] = []
    for fold, (tr_idx, te_idx) in enumerate(outer.split(X, y), start=1):
        X_tr, y_tr = X.iloc[tr_idx], y.iloc[tr_idx]
        X_te, y_te = X.iloc[te_idx], y.iloc[te_idx]
        y_te_arr = y_te.to_numpy(dtype=int)

        for model_name in models:
            spec = registry[model_name]
            pipe_all = _fit_subset_pipeline(spec, ALL_CLINICAL_FEATURES, X_tr, y_tr, SEED + fold)
            pipe_shared = _fit_subset_pipeline(spec, SHARED9_FEATURES, X_tr, y_tr, SEED + fold)
            X_aug, y_aug = _augment_training_mask(X_tr, y_tr, SEED + 100 * fold)
            pipe_masked = _fit_subset_pipeline(spec, ALL_CLINICAL_FEATURES, X_aug, y_aug, SEED + fold)

            strategies = [
                ("All13_standard", ALL_CLINICAL_FEATURES, pipe_all),
                ("Shared9_standard", SHARED9_FEATURES, pipe_shared),
                ("All13_mask_augmented", ALL_CLINICAL_FEATURES, pipe_masked),
            ]

            for scenario, target_cols in [("auxiliary_mcar", aux_cols), ("clinical_mcar", clinical_cols)]:
                for p_miss in MCAR_LEVELS:
                    for rep in range(MCAR_SEEDS if p_miss > 0 else 1):
                        X_corrupt = X_te.astype(float).copy()
                        if p_miss > 0:
                            rng = np.random.default_rng(SEED * 1000 + fold * 100 + int(p_miss * 100) + rep)
                            for col in target_cols:
                                mask = rng.random(len(X_corrupt)) < p_miss
                                X_corrupt.loc[mask, col] = np.nan

                        for strat_name, feats, pipe in strategies:
                            prob = pipe.predict_proba(X_corrupt[feats])[:, 1]
                            m = evaluate_predictions(y_te_arr, prob, threshold=THRESHOLD)
                            rows.append({
                                "scenario": scenario,
                                "missing_rate": p_miss,
                                "fold": fold,
                                "mcar_rep": rep,
                                "model": model_name,
                                "strategy": strat_name,
                                "roc_auc": m["roc_auc"],
                                "brier": m["brier"],
                                "sensitivity": m["sensitivity"],
                                "specificity": m["specificity"],
                                "f1": m["f1"],
                            })

    raw_df = pd.DataFrame(rows)
    summary_df = (
        raw_df.groupby(["scenario", "missing_rate", "model", "strategy"], as_index=False)[
            ["roc_auc", "brier", "sensitivity", "specificity", "f1"]
        ]
        .agg(["mean", "std"])
    )
    summary_df.columns = [
        f"{col}_{stat}" if stat else col for col, stat in summary_df.columns.to_flat_index()
    ]
    raw_df.to_csv(OUT_DIR / "simulated_missingness_raw.csv", index=False)
    summary_df.to_csv(OUT_DIR / "simulated_missingness_cv.csv", index=False)
    return summary_df


def run_experiment_d_calibration(
    cleveland: pd.DataFrame,
    raw_ext: dict[str, pd.DataFrame],
    corr_ext: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Exp D: Internal CV & external calibration diagnostics (fitted on Cleveland only)."""
    print("[Exp D] Running leakage-free calibration evaluation (uncalibrated / sigmoid / isotonic) ...", flush=True)
    registry = {s.name: s for s in get_benchmark_registry(seed=SEED)}
    cal_models = ("Logistic Regression", "Random Forest", "MLP Classifier", "Support Vector Machine", "XGBoost")
    X_cl = cleveland[ALL_CLINICAL_FEATURES].reset_index(drop=True)
    y_cl = cleveland["target"].astype(int).reset_index(drop=True)

    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_preds: dict[tuple[str, str], np.ndarray] = {
        (m, cal): np.zeros(len(X_cl), dtype=float)
        for m in cal_models
        for cal in ("uncalibrated", "sigmoid", "isotonic")
    }

    for fold, (tr_idx, te_idx) in enumerate(outer.split(X_cl, y_cl), start=1):
        X_tr, y_tr = X_cl.iloc[tr_idx], y_cl.iloc[tr_idx]
        X_te = X_cl.iloc[te_idx]
        inner_cal_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED + fold)

        for model_name in cal_models:
            tuned = _fit_subset_pipeline(registry[model_name], ALL_CLINICAL_FEATURES, X_tr, y_tr, SEED + fold)
            oof_preds[(model_name, "uncalibrated")][te_idx] = tuned.predict_proba(X_te)[:, 1]
            for method in ("sigmoid", "isotonic"):
                cal_est = CalibratedClassifierCV(estimator=clone(tuned), method=method, cv=inner_cal_cv)
                cal_est.fit(X_tr, y_tr)
                oof_preds[(model_name, method)][te_idx] = cal_est.predict_proba(X_te)[:, 1]

    cal_rows: list[dict[str, Any]] = []
    bin_rows: list[dict[str, Any]] = []
    y_cl_arr = y_cl.to_numpy(dtype=int)

    for model_name in cal_models:
        for method in ("uncalibrated", "sigmoid", "isotonic"):
            p_oof = oof_preds[(model_name, method)]
            m = evaluate_predictions(y_cl_arr, p_oof, threshold=THRESHOLD)
            cal_rows.append({"cohort": "Cleveland OOF", "data_mode": "internal_oof", "model": model_name, "calibration": method, **m})
            for b in reliability_curve_bins(y_cl_arr, p_oof, n_bins=8):
                bin_rows.append({"cohort": "Cleveland OOF", "data_mode": "internal_oof", "model": model_name, "calibration": method, **b})

    # Fit calibrators on full Cleveland (n=303) strictly via internal 3-fold CV for external assessment
    final_cal_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    for model_name in cal_models:
        tuned_full = _fit_subset_pipeline(registry[model_name], ALL_CLINICAL_FEATURES, X_cl, y_cl, SEED)
        cal_objects = {"uncalibrated": tuned_full}
        for method in ("sigmoid", "isotonic"):
            cal_obj = CalibratedClassifierCV(estimator=clone(tuned_full), method=method, cv=final_cal_cv)
            cal_obj.fit(X_cl, y_cl)
            cal_objects[method] = cal_obj

        for data_mode, cohort_dict in [("zero_corrected_external", corr_ext), ("raw_external", raw_ext)]:
            for site, df in cohort_dict.items():
                y_site = df["target"].to_numpy(dtype=int)
                for method, est in cal_objects.items():
                    p_site = est.predict_proba(df[ALL_CLINICAL_FEATURES])[:, 1]
                    m = evaluate_predictions(y_site, p_site, threshold=THRESHOLD)
                    cal_rows.append({"cohort": site, "data_mode": data_mode, "model": model_name, "calibration": method, **m})
                    if data_mode == "zero_corrected_external":
                        for b in reliability_curve_bins(y_site, p_site, n_bins=8):
                            bin_rows.append({"cohort": site, "data_mode": data_mode, "model": model_name, "calibration": method, **b})

    cal_df = pd.DataFrame(cal_rows)
    bins_df = pd.DataFrame(bin_rows)
    cal_df.to_csv(OUT_DIR / "calibration_metrics.csv", index=False)
    bins_df.to_csv(OUT_DIR / "calibration_reliability_bins.csv", index=False)
    return cal_df, bins_df


def run_experiment_e_paired_ensemble(ext_preds_df: pd.DataFrame) -> pd.DataFrame:
    """Exp E: Paired statistical comparisons of Soft Voting (Calibrated) vs. baselines."""
    print("[Exp E] Running paired ensemble vs. baseline comparisons ...", flush=True)
    bench_oof = pd.read_csv(BENCHMARK_RESULTS_DIR / "out_of_fold_predictions.csv")
    ens_name = "Soft Voting (Calibrated)"
    baselines = ("MLP Classifier", "Logistic Regression", "Support Vector Machine", "Random Forest")

    rows: list[dict[str, Any]] = []

    # Internal Cleveland OOF paired comparisons
    ens_cl = bench_oof[bench_oof["model"] == ens_name].sort_values("original_row")
    y_cl = ens_cl["y_true"].to_numpy(dtype=int)
    p_ens_cl = ens_cl["probability"].to_numpy(dtype=float)
    for base in baselines:
        b_sub = bench_oof[bench_oof["model"] == base].sort_values("original_row")
        assert np.array_equal(ens_cl["original_row"].to_numpy(), b_sub["original_row"].to_numpy())
        cmp = paired_bootstrap_comparison(y_cl, p_ens_cl, b_sub["probability"].to_numpy(dtype=float), reps=BOOTSTRAP_REPS, seed=SEED)
        rows.append({"cohort": "Cleveland OOF", "data_mode": "internal_oof", "ensemble": ens_name, "baseline": base, **cmp})

    # External cohorts (zero-corrected)
    corr_sub = ext_preds_df[ext_preds_df["data_mode"] == "zero_corrected_external"]
    for site in SITES:
        site_df = corr_sub[corr_sub["hospital"] == site]
        ens_s = site_df[site_df["model"] == ens_name].sort_values("record_index")
        y_s = ens_s["y_true"].to_numpy(dtype=int)
        p_ens_s = ens_s["probability"].to_numpy(dtype=float)
        for base in baselines:
            b_s = site_df[site_df["model"] == base].sort_values("record_index")
            cmp = paired_bootstrap_comparison(y_s, p_ens_s, b_s["probability"].to_numpy(dtype=float), reps=BOOTSTRAP_REPS, seed=SEED)
            rows.append({"cohort": site, "data_mode": "zero_corrected_external", "ensemble": ens_name, "baseline": base, **cmp})

    paired_df = pd.DataFrame(rows)
    paired_df.to_csv(OUT_DIR / "paired_ensemble_vs_baselines.csv", index=False)
    return paired_df


def run_experiment_f_subgroups(
    cleveland: pd.DataFrame,
    corr_ext: dict[str, pd.DataFrame],
    ext_preds_df: pd.DataFrame,
) -> pd.DataFrame:
    """Exp F: Descriptive age and recorded-sex subgroup audit with small-sample safeguards."""
    print("[Exp F] Running age and recorded-sex subgroup audit ...", flush=True)
    bench_oof = pd.read_csv(BENCHMARK_RESULTS_DIR / "out_of_fold_predictions.csv")
    target_models = ("MLP Classifier", "Soft Voting (Calibrated)", "Logistic Regression", "Random Forest")

    rows: list[dict[str, Any]] = []

    def audit_cohort(cohort_name: str, data_mode: str, df_raw: pd.DataFrame, preds_lookup: dict[str, np.ndarray]) -> None:
        subgroups = [
            ("sex", "Female", df_raw["sex"].to_numpy() == 0),
            ("sex", "Male", df_raw["sex"].to_numpy() == 1),
            ("age_band", "<50", df_raw["age"].to_numpy() < 50),
            ("age_band", "50-60", (df_raw["age"].to_numpy() >= 50) & (df_raw["age"].to_numpy() <= 60)),
            ("age_band", ">60", df_raw["age"].to_numpy() > 60),
        ]
        y_all = df_raw["target"].to_numpy(dtype=int)
        for model_name in target_models:
            p_all = preds_lookup[model_name]
            for axis, label, mask in subgroups:
                idx = np.flatnonzero(mask)
                y_sub = y_all[idx]
                p_sub = p_all[idx]
                pos_n = int(np.sum(y_sub == 1))
                neg_n = int(np.sum(y_sub == 0))
                small_flag = (len(idx) < 20) or (min(pos_n, neg_n) < 5)
                m = evaluate_predictions(y_sub, p_sub, threshold=THRESHOLD)
                if min(pos_n, neg_n) >= 5:
                    ci = fast_bootstrap_metrics(y_sub, p_sub, reps=1000, seed=SEED)
                    auc_lo, auc_hi = ci["roc_auc"]
                    brier_lo, brier_hi = ci["brier"]
                else:
                    auc_lo, auc_hi = float("nan"), float("nan")
                    brier_lo, brier_hi = float("nan"), float("nan")
                rows.append({
                    "cohort": cohort_name,
                    "data_mode": data_mode,
                    "model": model_name,
                    "subgroup_axis": axis,
                    "subgroup": label,
                    "small_sample_flag": small_flag,
                    **m,
                    "roc_auc_ci95_lower": auc_lo,
                    "roc_auc_ci95_upper": auc_hi,
                    "brier_ci95_lower": brier_lo,
                    "brier_ci95_upper": brier_hi,
                })

    cl_lookup = {
        m: bench_oof[bench_oof["model"] == m].sort_values("original_row")["probability"].to_numpy(dtype=float)
        for m in target_models
    }
    audit_cohort("Cleveland OOF", "internal_oof", cleveland.reset_index(drop=True), cl_lookup)

    corr_preds = ext_preds_df[ext_preds_df["data_mode"] == "zero_corrected_external"]
    for site, df_site in corr_ext.items():
        site_lookup = {
            m: corr_preds[(corr_preds["hospital"] == site) & (corr_preds["model"] == m)]
            .sort_values("record_index")["probability"]
            .to_numpy(dtype=float)
            for m in target_models
        }
        audit_cohort(site, "zero_corrected_external", df_site, site_lookup)

    sub_df = pd.DataFrame(rows)
    sub_df.to_csv(OUT_DIR / "subgroup_audit.csv", index=False)
    return sub_df


def generate_phase4_figures(
    ext_df: pd.DataFrame,
    ablation_df: pd.DataFrame,
    sim_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    bins_df: pd.DataFrame,
) -> None:
    """Generate all 6 required Phase 4 visual suites (PNG 300 DPI + SVG)."""
    bench_summary = pd.read_csv(BENCHMARK_RESULTS_DIR / "model_comparison.csv")
    models_no_dummy = [m for m in bench_summary["model"].tolist() if m != "Dummy Classifier"]
    hospitals = ["Cleveland OOF", "Hungary", "Switzerland", "VA Long Beach"]

    # 1. Hospital-wise metric heatmaps (ROC-AUC and Brier across cohorts & models)
    corr_ext = ext_df[ext_df["data_mode"] == "zero_corrected_external"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2), sharey=True)
    for ax, metric_cl, metric_ext, cmap, title in [
        (axes[0], "roc_auc_oof", "roc_auc", "YlGnBu", "ROC-AUC (higher better)"),
        (axes[1], "brier_oof", "brier", "YlOrRd", "Brier Score (lower better)"),
    ]:
        mat = np.zeros((len(models_no_dummy), len(hospitals)))
        for i, m in enumerate(models_no_dummy):
            mat[i, 0] = float(bench_summary.loc[bench_summary["model"] == m, metric_cl].iloc[0])
            for j, h in enumerate(hospitals[1:], start=1):
                mat[i, j] = float(corr_ext.loc[(corr_ext["model"] == m) & (corr_ext["hospital"] == h), metric_ext].iloc[0])
        im = ax.imshow(mat, cmap=cmap, aspect="auto", vmin=0.5 if metric_ext == "roc_auc" else 0.08, vmax=0.95 if metric_ext == "roc_auc" else 0.35)
        ax.set_xticks(range(len(hospitals)), labels=hospitals, rotation=15)
        ax.set_yticks(range(len(models_no_dummy)), labels=models_no_dummy)
        ax.set_title(title, fontweight="bold")
        for i in range(len(models_no_dummy)):
            for j in range(len(hospitals)):
                val = mat[i, j]
                is_dark = (metric_ext == "roc_auc" and val > 0.80) or (metric_ext == "brier" and val > 0.24)
                ax.text(j, i, f"{val:.3f}", ha="center", va="center", color="white" if is_dark else "black", fontsize=9, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Cross-Hospital Performance Heatmaps (Frozen Cleveland Models; External Zero-Corrected)", fontweight="bold")
    fig.tight_layout()
    save_figure(fig, "hospital_metric_heatmaps", FIG_DIR)

    # 2. Generalization performance plots (Raw vs Zero-Corrected External + CIs for 4 key models)
    key_models = ["MLP Classifier", "Soft Voting (Calibrated)", "Logistic Regression", "Random Forest"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    x = np.arange(len(key_models))
    width = 0.25
    colors = {"Hungary": "#2563eb", "Switzerland": "#d97706", "VA Long Beach": "#dc2626"}
    for ax, metric, ylabel, title in [
        (axes[0], "roc_auc", "ROC-AUC (95% Bootstrap CI)", "External Discrimination (Zero-Corrected)"),
        (axes[1], "brier", "Brier Score (95% Bootstrap CI)", "External Probability Error (Zero-Corrected)"),
    ]:
        for k, site in enumerate(["Hungary", "Switzerland", "VA Long Beach"]):
            sub = corr_ext[corr_ext["hospital"] == site].set_index("model").reindex(key_models)
            est = sub[metric].to_numpy()
            yerr_lo = np.maximum(0.0, est - sub[f"{metric}_ci95_lower"].to_numpy())
            yerr_hi = np.maximum(0.0, sub[f"{metric}_ci95_upper"].to_numpy() - est)
            ax.bar(x + (k - 1) * width, est, width, yerr=[yerr_lo, yerr_hi], capsize=3, label=site, color=colors[site], alpha=0.88)
        ax.set_xticks(x, labels=key_models, rotation=15)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", alpha=0.2)
        ax.legend(fontsize=9)
    axes[0].set_ylim(0.45, 1.02)
    fig.suptitle("Cross-Cohort Generalization of Frozen Cleveland Models (Exploratory)", fontweight="bold")
    fig.tight_layout()
    save_figure(fig, "generalization_performance", FIG_DIR)

    # 3. Feature ablation plots (F0..F4 across 3 hospitals for Sensitivity & ROC-AUC)
    cfg_order = list(ABLATION_CONFIGS.keys())
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5), sharex=True)
    for col, site in enumerate(["Hungary", "Switzerland", "VA Long Beach"]):
        sub_site = ablation_df[ablation_df["hospital"] == site]
        for model_name, marker in [("MLP Classifier", "o"), ("Soft Voting (Calibrated)", "D"), ("Logistic Regression", "^"), ("Random Forest", "s")]:
            s = sub_site[sub_site["model"] == model_name].set_index("feature_set").reindex(cfg_order)
            axes[0, col].plot(range(len(cfg_order)), s["roc_auc"], marker=marker, label=model_name)
            axes[1, col].plot(range(len(cfg_order)), s["sensitivity"], marker=marker, label=model_name)
        axes[0, col].set_title(site, fontweight="bold")
        axes[0, col].set_ylim(0.55, 0.96)
        axes[1, col].set_ylim(0.30, 0.95)
        axes[1, col].set_xticks(range(len(cfg_order)), labels=[c.split("_")[0] for c in cfg_order])
        axes[1, col].set_xlabel("Feature Configuration")
        for r in (0, 1):
            axes[r, col].grid(alpha=0.2)
    axes[0, 0].set_ylabel("ROC-AUC")
    axes[1, 0].set_ylabel("Sensitivity (Threshold = 0.50)")
    axes[0, 0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Exploratory Feature-Availability Ablation Across External Hospitals (F0_All13 to F4_Shared9)", fontweight="bold")
    fig.tight_layout()
    save_figure(fig, "feature_ablation_curves", FIG_DIR)

    # 4. Simulated Missingness Robustness Curves (Cleveland CV MCAR only)
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5), sharex=True)
    strat_styles = [("All13_standard", "-", "#dc2626"), ("Shared9_standard", "--", "#2563eb"), ("All13_mask_augmented", "-.", "#059669")]
    for col, model_name in enumerate(["Logistic Regression", "Random Forest", "MLP Classifier"]):
        for row, scenario in enumerate(["auxiliary_mcar", "clinical_mcar"]):
            sub = sim_df[(sim_df["model"] == model_name) & (sim_df["scenario"] == scenario)]
            for strat, ls, clr in strat_styles:
                s = sub[sub["strategy"] == strat].sort_values("missing_rate")
                axes[row, col].plot(s["missing_rate"] * 100, s["brier_mean"], linestyle=ls, marker="o", color=clr, label=strat)
            axes[row, col].set_title(f"{model_name} | {scenario.replace('_', ' ').title()}", fontsize=10, fontweight="bold")
            axes[row, col].grid(alpha=0.2)
            if col == 0:
                axes[row, col].set_ylabel("Brier Score (lower is better)")
            if row == 1:
                axes[row, col].set_xlabel("Simulated MCAR Missingness (%)")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Simulated Held-Out MCAR Missingness Robustness on Cleveland 5-Fold CV (Separated from External Hospitals)", fontweight="bold")
    fig.tight_layout()
    save_figure(fig, "missingness_robustness_curves", FIG_DIR)

    # 5. Calibration Reliability Diagrams (Cleveland OOF + 3 External Sites for LR & MLP)
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 10.5))
    panels = [
        ("Cleveland OOF", "MLP Classifier"),
        ("Cleveland OOF", "Random Forest"),
        ("Hungary", "MLP Classifier"),
        ("VA Long Beach", "Random Forest"),
    ]
    for ax, (cohort, model_name) in zip(axes.ravel(), panels):
        ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
        for method, clr in [("uncalibrated", "#6b7280"), ("sigmoid", "#2563eb"), ("isotonic", "#059669")]:
            b = bins_df[(bins_df["cohort"] == cohort) & (bins_df["model"] == model_name) & (bins_df["calibration"] == method)]
            row_m = cal_df[(cal_df["cohort"] == cohort) & (cal_df["model"] == model_name) & (cal_df["calibration"] == method) & (cal_df["data_mode"].isin(["internal_oof", "zero_corrected_external"]))].iloc[0]
            ax.plot(b["mean_predicted"], b["observed_fraction"], marker="o", lw=1.8, color=clr,
                    label=f"{method} (Brier={row_m['brier']:.3f}, ECE={row_m['ece']:.3f})")
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean Predicted Probability", ylabel="Observed Disease Fraction", title=f"{cohort} | {model_name}")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8, loc="upper left")
    fig.suptitle("Development-Fitted Calibration Reliability Diagrams (Sigmoid & Isotonic Fitted on Cleveland Only)", fontweight="bold")
    fig.tight_layout()
    save_figure(fig, "calibration_reliability_diagrams", FIG_DIR)

    # 6. False-Negative & False-Positive Error Analysis (All13 raw vs All13 zero-corrected vs Shared9 zero-corrected)
    raw_ext = ext_df[ext_df["data_mode"] == "raw_external"]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), sharey=False)
    err_models = ["MLP Classifier", "Soft Voting (Calibrated)", "Logistic Regression", "Random Forest"]
    x_e = np.arange(len(err_models))
    w_e = 0.26
    for ax, site in zip(axes, ["Hungary", "Switzerland", "VA Long Beach"]):
        fn_raw = raw_ext[raw_ext["hospital"] == site].set_index("model").reindex(err_models)["fn"].to_numpy()
        fn_corr = corr_ext[corr_ext["hospital"] == site].set_index("model").reindex(err_models)["fn"].to_numpy()
        fn_sh9 = ablation_df[(ablation_df["hospital"] == site) & (ablation_df["feature_set"] == "F4_Shared9")].set_index("model").reindex(err_models)["fn"].to_numpy()
        ax.bar(x_e - w_e, fn_raw, w_e, label="All13 (Raw External)", color="#ef4444", alpha=0.85)
        ax.bar(x_e, fn_corr, w_e, label="All13 (Zero-Corrected)", color="#f59e0b", alpha=0.85)
        ax.bar(x_e + w_e, fn_sh9, w_e, label="Shared9 (Zero-Corrected)", color="#10b981", alpha=0.85)
        ax.set_xticks(x_e, labels=[m.replace(" (Calibrated)", "\n(Cal.)").replace(" ", "\n") for m in err_models], fontsize=8.5)
        ax.set_title(f"{site} (Positives = {int(corr_ext[corr_ext['hospital'] == site]['positive_n'].iloc[0])})", fontweight="bold")
        ax.set_ylabel("False Negatives (Missed Cases)")
        ax.grid(axis="y", alpha=0.2)
    axes[0].legend(fontsize=8)
    fig.suptitle("False-Negative Count Analysis Across Feature Availability & Zero-Correction Regimes", fontweight="bold")
    fig.tight_layout()
    save_figure(fig, "false_negative_analysis", FIG_DIR)


def run_phase4() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    cleveland = load_raw_dataframe().reset_index(drop=True)
    raw_ext, corr_ext = load_zero_corrected_externals()

    ext_df, ext_preds_df = run_experiment_a_external_validation(raw_ext, corr_ext)
    ablation_df, delta_ablation_df = run_experiment_b_feature_ablation(cleveland, corr_ext)
    sim_df = run_experiment_c_simulated_missingness(cleveland)
    cal_df, bins_df = run_experiment_d_calibration(cleveland, raw_ext, corr_ext)
    paired_ens_df = run_experiment_e_paired_ensemble(ext_preds_df)
    subgroup_df = run_experiment_f_subgroups(cleveland, corr_ext, ext_preds_df)

    generate_phase4_figures(ext_df, ablation_df, sim_df, cal_df, bins_df)

    info = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "decision_threshold": THRESHOLD,
        "bootstrap_replicates": BOOTSTRAP_REPS,
        "development_cohort": "UCI Cleveland (n = 303)",
        "external_cohorts": {site: len(df) for site, df in raw_ext.items()},
        "zero_coded_fields_reclassified_as_missing": list(ZERO_AS_MISSING),
        "ablation_configurations": ABLATION_CONFIGS,
        "simulated_missingness_assumption": "Controlled MCAR masking applied exclusively to Cleveland held-out outer CV folds; separated from natural hospital missingness.",
        "exploratory_disclosure": (
            "Hungary, Switzerland, and VA Long Beach cohorts were previously inspected when formulating "
            "Shared9, ablation subsets, masking probabilities, and zero-correction rules. Accordingly, "
            "all Phase 4 external results are exploratory cross-cohort robustness evaluations and must "
            "not be used retrospectively to select deployment models or optimize thresholds."
        ),
        "software_versions": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
    }
    (OUT_DIR / "experiment_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    print("\n=== Phase 4 Exp A Summary (Zero-Corrected External, Selected Key Models) ===")
    key = ext_df[
        (ext_df["data_mode"] == "zero_corrected_external")
        & (ext_df["model"].isin(["MLP Classifier", "Soft Voting (Calibrated)", "Logistic Regression", "Random Forest"]))
    ]
    print(key[["hospital", "model", "roc_auc", "sensitivity", "specificity", "brier", "ece", "fn"]].round(4).to_string(index=False))
    print(f"\nSaved all Phase 4 outputs to: {OUT_DIR}")


if __name__ == "__main__":
    run_phase4()

"""Phase 3 Reproducible Multi-Model Nested-CV Benchmark on UCI Cleveland.

Run from repository root:
    python -m src.benchmark_v2

Preserves all earlier results in `results/research_benchmark/` untouched and
writes versioned outputs to `results/benchmark_v2/` and serialized final
pipelines to `artifacts/benchmark_v2/`.

Scientific guardrails:
- Uses ONLY the Cleveland development cohort (n = 303); never reads external data.
- All imputation, scaling, one-hot encoding, hyperparameter tuning, and
  soft-voting calibration are fitted strictly inside each training fold.
- Reports Nadeau & Bengio (2003) corrected resampled 95% CIs for correlated CV
  folds AND conditional pooled OOF stratified bootstrap 95% CIs (2,000 reps).
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import time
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
from scipy import stats
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

from src.data_loader import load_raw_dataframe
from src.models.benchmark_registry import (
    ALL_CLINICAL_FEATURES,
    FEATURE_SCHEMA,
    BenchmarkModelSpec,
    build_model_pipeline,
    get_benchmark_registry,
)

SEED = 42
N_OUTER_FOLDS = 5
N_INNER_FOLDS = 3
MAX_SEARCH_CANDIDATES = 12
THRESHOLD = 0.5
BOOTSTRAP_REPS = 2000
PRIMARY_METRIC = "roc_auc"

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results" / "benchmark_v2"
FIGURES_DIR = RESULTS_DIR / "figures"
ARTIFACTS_DIR = ROOT / "artifacts" / "benchmark_v2"

ENSEMBLE_BASE_SLUGS = (
    "logistic_regression",
    "random_forest",
    "support_vector_machine",
    "xgboost",
)

METRIC_NAMES = (
    "roc_auc",
    "pr_auc",
    "accuracy",
    "balanced_accuracy",
    "sensitivity",
    "specificity",
    "precision",
    "f1",
    "mcc",
    "brier",
)


def compute_binary_metrics(y_true: np.ndarray, y_proba: np.ndarray, threshold: float = THRESHOLD) -> dict[str, Any]:
    """Compute complete binary classification and probability metrics."""
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan")
    return {
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "sensitivity": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": specificity,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "brier": float(brier_score_loss(y_true, y_proba)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def nadeau_bengio_ci(
    values: np.ndarray,
    n_train: float,
    n_test: float,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Compute Nadeau & Bengio (2003) corrected resampled t-interval for k-fold CV.

    Corrects variance underestimation caused by overlapping training sets:
        var_corr = s^2 * (1/K + n_test / n_train)
    """
    k = len(values)
    mean_val = float(np.mean(values))
    if k < 2:
        return mean_val, mean_val
    sd = float(np.std(values, ddof=1))
    if sd == 0.0:
        return mean_val, mean_val
    se_corr = sd * math.sqrt((1.0 / k) + (n_test / n_train))
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=k - 1))
    return mean_val - t_crit * se_corr, mean_val + t_crit * se_corr


def stratified_oof_bootstrap_cis(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    metric_keys: tuple[str, ...],
    reps: int = BOOTSTRAP_REPS,
    seed: int = SEED,
) -> dict[str, tuple[float, float]]:
    """Stratified bootstrap 95% CIs on pooled out-of-fold predictions (single pass)."""
    rng = np.random.default_rng(seed)
    neg_idx = np.flatnonzero(y_true == 0)
    pos_idx = np.flatnonzero(y_true == 1)
    scores: dict[str, list[float]] = {k: [] for k in metric_keys}
    for _ in range(reps):
        idx = np.concatenate([
            rng.choice(neg_idx, size=len(neg_idx), replace=True),
            rng.choice(pos_idx, size=len(pos_idx), replace=True),
        ])
        m = compute_binary_metrics(y_true[idx], y_proba[idx])
        for k in metric_keys:
            scores[k].append(m[k])
    return {
        k: (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))
        for k, vals in scores.items()
    }


def _total_grid_size(param_grid: dict[str, list[Any]]) -> int:
    if not param_grid:
        return 1
    size = 1
    for vals in param_grid.values():
        size *= len(vals)
    return size


def tune_and_fit_spec(
    spec: BenchmarkModelSpec,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    inner_cv: StratifiedKFold,
    seed: int,
) -> tuple[Any, dict[str, Any], float]:
    """Tune hyperparameters on inner CV (if grid non-empty) and return fitted pipeline."""
    pipe = build_model_pipeline(spec)
    t0 = time.perf_counter()
    if not spec.param_grid:
        pipe.fit(X_train, y_train)
        return pipe, {}, float(time.perf_counter() - t0)

    n_iter = min(MAX_SEARCH_CANDIDATES, _total_grid_size(spec.param_grid))
    search = RandomizedSearchCV(
        estimator=pipe,
        param_distributions=spec.param_grid,
        n_iter=n_iter,
        scoring=PRIMARY_METRIC,
        cv=inner_cv,
        random_state=seed,
        n_jobs=1,
        refit=True,
        error_score="raise",
    )
    search.fit(X_train, y_train)
    elapsed = float(time.perf_counter() - t0)
    best_params = {
        k: (int(v) if isinstance(v, np.integer) else float(v) if isinstance(v, np.floating) else v)
        for k, v in search.best_params_.items()
    }
    return search.best_estimator_, best_params, elapsed


def build_calibrated_soft_voting(
    base_specs: list[BenchmarkModelSpec],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    inner_cv: StratifiedKFold,
    seed: int,
) -> tuple[VotingClassifier, dict[str, Any], float]:
    """Build and fit a calibrated soft-voting ensemble strictly inside training data.

    Each base pipeline is first tuned via inner CV on X_train, then wrapped in
    CalibratedClassifierCV(method='sigmoid', cv=inner_cv) so base probabilities
    are calibrated on a comparable scale before soft voting.
    """
    t0 = time.perf_counter()
    calibrated_estimators = []
    base_params: dict[str, Any] = {}
    for idx, spec in enumerate(base_specs):
        tuned_pipe, params, _ = tune_and_fit_spec(spec, X_train, y_train, inner_cv, seed + idx)
        base_params[spec.slug] = params
        unfitted_tuned = clone(tuned_pipe)
        cal_est = CalibratedClassifierCV(
            estimator=unfitted_tuned,
            method="sigmoid",
            cv=inner_cv,
        )
        calibrated_estimators.append((spec.slug, cal_est))

    ensemble = VotingClassifier(
        estimators=calibrated_estimators,
        voting="soft",
        n_jobs=1,
    )
    ensemble.fit(X_train, y_train)
    elapsed = float(time.perf_counter() - t0)
    return ensemble, base_params, elapsed


def save_figure(fig: plt.Figure, stem: str, out_dir: Path = FIGURES_DIR) -> None:
    """Save figure as both 300 DPI PNG and vector SVG."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def generate_benchmark_figures(
    folds_df: pd.DataFrame,
    oof_df: pd.DataFrame,
    summary_df: pd.DataFrame,
) -> None:
    """Generate ROC, PR, confusion matrix, metric comparison, and fold distribution plots."""
    ordered_models = summary_df["model"].tolist()
    palette = plt.cm.tab10(np.linspace(0, 0.9, len(ordered_models)))
    color_map = dict(zip(ordered_models, palette))

    # 1. Pooled OOF ROC curves
    fig, ax = plt.subplots(figsize=(8.5, 7))
    for model_name in ordered_models:
        sub = oof_df[oof_df["model"] == model_name]
        y_t = sub["y_true"].to_numpy(dtype=int)
        y_p = sub["probability"].to_numpy(dtype=float)
        fpr, tpr, _ = roc_curve(y_t, y_p)
        auc_val = roc_auc_score(y_t, y_p)
        style = "--" if model_name in ("Dummy Classifier", "Soft Voting (Calibrated)") else "-"
        lw = 2.6 if model_name == ordered_models[0] else 1.8
        ax.plot(fpr, tpr, linestyle=style, linewidth=lw, color=color_map[model_name],
                label=f"{model_name} (OOF AUC = {auc_val:.3f})")
    ax.plot([0, 1], [0, 1], "k:", lw=1, alpha=0.6)
    ax.set(
        xlabel="False Positive Rate (1 - Specificity)",
        ylabel="True Positive Rate (Sensitivity)",
        title="Pooled Out-of-Fold ROC Curves — UCI Cleveland Nested CV (n = 303)",
        xlim=(-0.02, 1.02),
        ylim=(-0.02, 1.02),
    )
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8.5, loc="lower right")
    fig.tight_layout()
    save_figure(fig, "roc_curves")

    # 2. Pooled OOF Precision-Recall curves
    fig, ax = plt.subplots(figsize=(8.5, 7))
    prevalence = float(oof_df[oof_df["model"] == ordered_models[0]]["y_true"].mean())
    for model_name in ordered_models:
        sub = oof_df[oof_df["model"] == model_name]
        y_t = sub["y_true"].to_numpy(dtype=int)
        y_p = sub["probability"].to_numpy(dtype=float)
        prec, rec, _ = precision_recall_curve(y_t, y_p)
        ap_val = average_precision_score(y_t, y_p)
        style = "--" if model_name in ("Dummy Classifier", "Soft Voting (Calibrated)") else "-"
        lw = 2.6 if model_name == ordered_models[0] else 1.8
        ax.plot(rec, prec, linestyle=style, linewidth=lw, color=color_map[model_name],
                label=f"{model_name} (AP = {ap_val:.3f})")
    ax.axhline(prevalence, color="black", linestyle=":", lw=1.2,
               label=f"Baseline prevalence ({prevalence:.3f})")
    ax.set(
        xlabel="Recall (Sensitivity)",
        ylabel="Precision (Positive Predictive Value)",
        title="Pooled Out-of-Fold Precision-Recall Curves — UCI Cleveland (n = 303)",
        xlim=(-0.02, 1.02),
        ylim=(0.0, 1.03),
    )
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8.5, loc="lower left")
    fig.tight_layout()
    save_figure(fig, "pr_curves")

    # 3. Pooled OOF Confusion Matrices (3x3 grid for 9 candidates)
    n_models = len(ordered_models)
    ncols = 3
    nrows = math.ceil(n_models / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 4.1 * nrows))
    axes_flat = np.asarray(axes).ravel()
    for ax, model_name in zip(axes_flat, ordered_models):
        sub = oof_df[oof_df["model"] == model_name]
        cm = confusion_matrix(sub["y_true"], sub["predicted"], labels=[0, 1])
        ax.imshow(cm, cmap="Blues", aspect="auto")
        for r in range(2):
            for c in range(2):
                ax.text(c, r, str(cm[r, c]), ha="center", va="center",
                        fontsize=13, fontweight="bold",
                        color="white" if cm[r, c] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], labels=["Pred 0", "Pred 1"])
        ax.set_yticks([0, 1], labels=["True 0", "True 1"])
        row = summary_df[summary_df["model"] == model_name].iloc[0]
        ax.set_title(f"{model_name}\nSens {row['sensitivity_mean']:.3f} | Spec {row['specificity_mean']:.3f}",
                     fontsize=10, fontweight="bold")
    for ax in axes_flat[n_models:]:
        ax.axis("off")
    fig.suptitle("Pooled Out-of-Fold Confusion Matrices (Threshold = 0.50)",
                 fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    save_figure(fig, "confusion_matrices")

    # 4. Multi-metric comparison (ROC-AUC, PR-AUC, F1, MCC, 1 - Brier)
    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    y_pos = np.arange(len(ordered_models))
    ax.barh(y_pos - 0.18, summary_df["roc_auc_mean"], height=0.35, label="ROC-AUC (mean)", color="#2563eb", alpha=0.9)
    ax.barh(y_pos + 0.18, summary_df["pr_auc_mean"], height=0.35, label="PR-AUC / AP (mean)", color="#0d9488", alpha=0.85)
    for idx, (_, row) in enumerate(summary_df.iterrows()):
        ax.text(row["roc_auc_mean"] + 0.01, idx - 0.18, f"{row['roc_auc_mean']:.3f}", va="center", fontsize=8.5)
        ax.text(row["pr_auc_mean"] + 0.01, idx + 0.18, f"{row['pr_auc_mean']:.3f}", va="center", fontsize=8.5)
    ax.set_yticks(y_pos, labels=ordered_models)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 1.08)
    ax.set_xlabel("Outer-Fold Mean Score")
    ax.set_title("Internal Nested-CV Discrimination Comparison (5 Outer x 3 Inner Folds)")
    ax.grid(axis="x", alpha=0.2)
    ax.legend(loc="lower right")
    fig.tight_layout()
    save_figure(fig, "metric_comparison")

    # 5. Fold-level distributions (ROC-AUC and Brier across the 5 outer folds)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8), sharey=True)
    for ax, col, xlabel, title in [
        (axes[0], "roc_auc", "Outer-Fold ROC-AUC", "ROC-AUC Across 5 Outer Folds"),
        (axes[1], "brier", "Outer-Fold Brier Score (lower is better)", "Brier Score Across 5 Outer Folds"),
    ]:
        data = [folds_df.loc[folds_df["model"] == m, col].to_numpy() for m in ordered_models]
        bp = ax.boxplot(data, vert=False, patch_artist=True, widths=0.55)
        for patch, m in zip(bp["boxes"], ordered_models):
            patch.set_facecolor(color_map[m])
            patch.set_alpha(0.55)
        for i, vals in enumerate(data, start=1):
            y_jitter = np.full(len(vals), i) + np.linspace(-0.12, 0.12, len(vals))
            ax.scatter(vals, y_jitter, color="black", s=18, zorder=5, alpha=0.75)
        ax.set_yticks(range(1, len(ordered_models) + 1), labels=ordered_models)
        ax.invert_yaxis()
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.2)
    fig.suptitle("Fold-Level Performance Distributions — Correlated 5-Fold Outer CV", fontsize=13, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, "fold_distributions")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_benchmark() -> dict[str, Any]:
    """Execute nested CV benchmark and final development-cohort model export."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_raw_dataframe().reset_index(drop=True)
    X = df[ALL_CLINICAL_FEATURES].copy()
    y = df["target"].astype(int).copy()
    assert len(df) == 303 and set(y.unique()) == {0, 1}, "Unexpected Cleveland dataset shape or target values."

    registry = get_benchmark_registry(seed=SEED)
    spec_by_slug = {s.slug: s for s in registry}
    ensemble_base_specs = [spec_by_slug[slug] for slug in ENSEMBLE_BASE_SLUGS]

    outer_cv = StratifiedKFold(n_splits=N_OUTER_FOLDS, shuffle=True, random_state=SEED)
    fold_rows: list[dict[str, Any]] = []
    oof_rows: list[dict[str, Any]] = []
    fold_hyperparams: dict[str, list[dict[str, Any]]] = {s.name: [] for s in registry}
    fold_hyperparams["Soft Voting (Calibrated)"] = []

    # Outer CV loop shared across all 8 models + Soft Voting (Calibrated)
    outer_splits = list(outer_cv.split(X, y))

    for spec in registry:
        print(f"[Phase 3] Nested CV -> {spec.name} ...", flush=True)
        for fold, (tr_idx, te_idx) in enumerate(outer_splits, start=1):
            inner_cv = StratifiedKFold(n_splits=N_INNER_FOLDS, shuffle=True, random_state=SEED + fold)
            X_tr, y_tr = X.iloc[tr_idx], y.iloc[tr_idx]
            X_te, y_te = X.iloc[te_idx], y.iloc[te_idx]

            fitted_pipe, best_params, fit_time = tune_and_fit_spec(
                spec, X_tr, y_tr, inner_cv, SEED + fold
            )
            t_pred0 = time.perf_counter()
            proba = fitted_pipe.predict_proba(X_te)[:, 1]
            pred_time = float(time.perf_counter() - t_pred0)

            m = compute_binary_metrics(y_te.to_numpy(), proba, threshold=THRESHOLD)
            fold_rows.append({
                "model": spec.name,
                "slug": spec.slug,
                "family": spec.family,
                "needs_scaling": spec.needs_scaling,
                "fold": fold,
                "n_train": len(tr_idx),
                "n_test": len(te_idx),
                "fit_time_sec": fit_time,
                "predict_time_sec": pred_time,
                "predict_time_ms_per_sample": (pred_time * 1000.0) / len(te_idx),
                **m,
            })
            fold_hyperparams[spec.name].append({"fold": fold, "best_params": best_params})
            for orig_idx, actual, p in zip(te_idx, y_te.to_numpy(), proba):
                oof_rows.append({
                    "model": spec.name,
                    "slug": spec.slug,
                    "fold": fold,
                    "original_row": int(orig_idx),
                    "y_true": int(actual),
                    "probability": float(p),
                    "predicted": int(p >= THRESHOLD),
                })
        mean_auc = float(np.mean([r["roc_auc"] for r in fold_rows if r["model"] == spec.name]))
        print(f"  mean outer ROC-AUC = {mean_auc:.4f}", flush=True)

    # Separately evaluated candidate: Soft Voting (Calibrated)
    ens_name = "Soft Voting (Calibrated)"
    ens_slug = "soft_voting_calibrated"
    print(f"[Phase 3] Nested CV -> {ens_name} ...", flush=True)
    for fold, (tr_idx, te_idx) in enumerate(outer_splits, start=1):
        inner_cv = StratifiedKFold(n_splits=N_INNER_FOLDS, shuffle=True, random_state=SEED + fold)
        X_tr, y_tr = X.iloc[tr_idx], y.iloc[tr_idx]
        X_te, y_te = X.iloc[te_idx], y.iloc[te_idx]

        ensemble, base_params, fit_time = build_calibrated_soft_voting(
            ensemble_base_specs, X_tr, y_tr, inner_cv, SEED + fold
        )
        t_pred0 = time.perf_counter()
        proba = ensemble.predict_proba(X_te)[:, 1]
        pred_time = float(time.perf_counter() - t_pred0)

        m = compute_binary_metrics(y_te.to_numpy(), proba, threshold=THRESHOLD)
        fold_rows.append({
            "model": ens_name,
            "slug": ens_slug,
            "family": "calibrated_ensemble",
            "needs_scaling": True,
            "fold": fold,
            "n_train": len(tr_idx),
            "n_test": len(te_idx),
            "fit_time_sec": fit_time,
            "predict_time_sec": pred_time,
            "predict_time_ms_per_sample": (pred_time * 1000.0) / len(te_idx),
            **m,
        })
        fold_hyperparams[ens_name].append({"fold": fold, "base_params": base_params})
        for orig_idx, actual, p in zip(te_idx, y_te.to_numpy(), proba):
            oof_rows.append({
                "model": ens_name,
                "slug": ens_slug,
                "fold": fold,
                "original_row": int(orig_idx),
                "y_true": int(actual),
                "probability": float(p),
                "predicted": int(p >= THRESHOLD),
            })
    ens_mean_auc = float(np.mean([r["roc_auc"] for r in fold_rows if r["model"] == ens_name]))
    print(f"  mean outer ROC-AUC = {ens_mean_auc:.4f}", flush=True)

    folds_df = pd.DataFrame(fold_rows)
    oof_df = pd.DataFrame(oof_rows)
    folds_df.to_csv(RESULTS_DIR / "fold_metrics.csv", index=False)
    oof_df.to_csv(RESULTS_DIR / "out_of_fold_predictions.csv", index=False)

    # Aggregate summary with Nadeau-Bengio corrected CIs + pooled OOF bootstrap CIs
    mean_n_train = float(folds_df["n_train"].mean())
    mean_n_test = float(folds_df["n_test"].mean())
    summary_rows: list[dict[str, Any]] = []

    for model_name, grp in folds_df.groupby("model", sort=False):
        oof_sub = oof_df[oof_df["model"] == model_name].sort_values("original_row")
        y_oof = oof_sub["y_true"].to_numpy(dtype=int)
        p_oof = oof_sub["probability"].to_numpy(dtype=float)
        oof_metrics = compute_binary_metrics(y_oof, p_oof, threshold=THRESHOLD)

        row: dict[str, Any] = {
            "model": model_name,
            "slug": grp["slug"].iloc[0],
            "family": grp["family"].iloc[0],
            "needs_scaling": bool(grp["needs_scaling"].iloc[0]),
            "n_folds": int(len(grp)),
            "fit_time_sec_mean": float(grp["fit_time_sec"].mean()),
            "fit_time_sec_std": float(grp["fit_time_sec"].std(ddof=1)),
            "predict_time_ms_per_sample_mean": float(grp["predict_time_ms_per_sample"].mean()),
        }
        for key in METRIC_NAMES:
            vals = grp[key].to_numpy(dtype=float)
            nb_lo, nb_hi = nadeau_bengio_ci(vals, mean_n_train, mean_n_test)
            row[f"{key}_mean"] = float(np.mean(vals))
            row[f"{key}_std"] = float(np.std(vals, ddof=1))
            row[f"{key}_min"] = float(np.min(vals))
            row[f"{key}_max"] = float(np.max(vals))
            row[f"{key}_ci95_nb_lower"] = nb_lo
            row[f"{key}_ci95_nb_upper"] = nb_hi
            row[f"{key}_oof"] = oof_metrics[key]

        boot_cis = stratified_oof_bootstrap_cis(
            y_oof,
            p_oof,
            ("roc_auc", "pr_auc", "brier", "sensitivity", "specificity", "f1", "mcc"),
        )
        for key, (boot_lo, boot_hi) in boot_cis.items():
            row[f"{key}_oof_ci95_boot_lower"] = boot_lo
            row[f"{key}_oof_ci95_boot_upper"] = boot_hi

        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows).sort_values("roc_auc_mean", ascending=False).reset_index(drop=True)
    summary_df.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)

    # Generate visual figures (PNG + SVG)
    generate_benchmark_figures(folds_df, oof_df, summary_df)

    # Train final pipelines on complete Cleveland development cohort (n = 303)
    print("\n[Phase 3] Refitting final pipelines on full Cleveland (n = 303) ...", flush=True)
    final_cv = StratifiedKFold(n_splits=N_INNER_FOLDS, shuffle=True, random_state=SEED)
    manifest_models: list[dict[str, Any]] = []
    final_hyperparams: dict[str, Any] = {}

    for spec in registry:
        final_pipe, best_params, refit_time = tune_and_fit_spec(
            spec, X, y, final_cv, SEED
        )
        t_inf = time.perf_counter()
        _ = final_pipe.predict_proba(X.iloc[:1])[:, 1]
        single_inf_ms = float((time.perf_counter() - t_inf) * 1000.0)

        model_dir = ARTIFACTS_DIR / spec.slug
        model_dir.mkdir(parents=True, exist_ok=True)
        artifact_path = model_dir / "pipeline.joblib"
        joblib.dump(final_pipe, artifact_path)
        checksum = sha256_file(artifact_path)

        cv_row = summary_df[summary_df["slug"] == spec.slug].iloc[0].to_dict()
        meta = {
            "name": spec.name,
            "slug": spec.slug,
            "family": spec.family,
            "needs_scaling": spec.needs_scaling,
            "description": spec.description,
            "training_cohort": "UCI Cleveland",
            "training_samples": len(X),
            "feature_names": ALL_CLINICAL_FEATURES,
            "selected_hyperparameters": best_params,
            "refit_time_sec": refit_time,
            "single_sample_inference_ms": single_inf_ms,
            "internal_cv_roc_auc_mean": float(cv_row["roc_auc_mean"]),
            "internal_cv_brier_mean": float(cv_row["brier_mean"]),
            "artifact_path": str(artifact_path.relative_to(ROOT)).replace("\\", "/"),
            "sha256": checksum,
            "disclaimer": "Educational research prototype only; not clinically validated.",
        }
        (model_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        manifest_models.append(meta)
        final_hyperparams[spec.name] = best_params

    # Refit final calibrated soft-voting ensemble on complete Cleveland
    final_ens, final_ens_params, ens_refit_time = build_calibrated_soft_voting(
        ensemble_base_specs, X, y, final_cv, SEED
    )
    t_inf = time.perf_counter()
    _ = final_ens.predict_proba(X.iloc[:1])[:, 1]
    ens_single_inf_ms = float((time.perf_counter() - t_inf) * 1000.0)

    ens_dir = ARTIFACTS_DIR / ens_slug
    ens_dir.mkdir(parents=True, exist_ok=True)
    ens_path = ens_dir / "pipeline.joblib"
    joblib.dump(final_ens, ens_path)
    ens_checksum = sha256_file(ens_path)
    ens_cv_row = summary_df[summary_df["slug"] == ens_slug].iloc[0].to_dict()
    ens_meta = {
        "name": ens_name,
        "slug": ens_slug,
        "family": "calibrated_ensemble",
        "needs_scaling": True,
        "description": "Calibrated soft-voting ensemble (LR, RF, SVM, XGBoost with inner sigmoid calibration).",
        "training_cohort": "UCI Cleveland",
        "training_samples": len(X),
        "feature_names": ALL_CLINICAL_FEATURES,
        "selected_hyperparameters": final_ens_params,
        "refit_time_sec": ens_refit_time,
        "single_sample_inference_ms": ens_single_inf_ms,
        "internal_cv_roc_auc_mean": float(ens_cv_row["roc_auc_mean"]),
        "internal_cv_brier_mean": float(ens_cv_row["brier_mean"]),
        "artifact_path": str(ens_path.relative_to(ROOT)).replace("\\", "/"),
        "sha256": ens_checksum,
        "disclaimer": "Educational research prototype only; not clinically validated.",
    }
    (ens_dir / "metadata.json").write_text(json.dumps(ens_meta, indent=2), encoding="utf-8")
    manifest_models.append(ens_meta)
    final_hyperparams[ens_name] = final_ens_params

    (RESULTS_DIR / "best_hyperparameters.json").write_text(
        json.dumps({"nested_cv_folds": fold_hyperparams, "final_cleveland_refit": final_hyperparams}, indent=2),
        encoding="utf-8",
    )

    exp_info = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "development_cohort": "UCI Cleveland (data/heart_cleveland.csv)",
        "samples": len(X),
        "positive_cases": int(y.sum()),
        "positive_prevalence": float(y.mean()),
        "outer_cv": f"{N_OUTER_FOLDS}-fold StratifiedKFold(shuffle=True, random_state={SEED})",
        "inner_cv": f"{N_INNER_FOLDS}-fold StratifiedKFold(shuffle=True, random_state={SEED}+fold)",
        "primary_selection_metric": PRIMARY_METRIC,
        "pr_auc_definition": "average_precision_score (weighted mean precision across recall thresholds)",
        "decision_threshold": THRESHOLD,
        "uncertainty_methods": {
            "fold_ci": "Nadeau & Bengio (2003) corrected resampled t-interval (df = K - 1 = 4)",
            "oof_ci": f"Stratified patient-level bootstrap on pooled OOF predictions ({BOOTSTRAP_REPS} resamples, conditional on OOF predictions)",
        },
        "external_data_used_for_selection": False,
        "software_versions": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "disclaimer": "Internal model development only; not external clinical validation or diagnostic deployment.",
    }
    (RESULTS_DIR / "experiment_info.json").write_text(json.dumps(exp_info, indent=2), encoding="utf-8")

    manifest = {
        "schema_version": "benchmark_v2.0",
        "generated_utc": exp_info["timestamp_utc"],
        "seed": SEED,
        "training_cohort": "UCI Cleveland",
        "training_samples": len(X),
        "feature_names": ALL_CLINICAL_FEATURES,
        "feature_schema": FEATURE_SCHEMA,
        "primary_metric": PRIMARY_METRIC,
        "models": manifest_models,
        "disclaimer": exp_info["disclaimer"],
    }
    (ARTIFACTS_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\n=== Phase 3 Internal Nested-CV Summary (Cleveland, n = 303) ===")
    cols = ["model", "roc_auc_mean", "roc_auc_std", "pr_auc_mean", "f1_mean", "mcc_mean", "brier_mean"]
    print(summary_df[cols].round(4).to_string(index=False))
    print(f"\nSaved benchmark results to: {RESULTS_DIR}")
    print(f"Saved serialized artifacts to: {ARTIFACTS_DIR}")
    return {"summary": summary_df, "experiment_info": exp_info}


if __name__ == "__main__":
    run_benchmark()

"""Shared statistical, calibration, and feature-subset helpers for Phase 4."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.models.benchmark_registry import (
    BINARY_FEATURES,
    CONTINUOUS_FEATURES,
    NOMINAL_FEATURES,
)


def build_subset_preprocessor(features: list[str], needs_scaling: bool) -> ColumnTransformer:
    """Build a fold-internal ColumnTransformer restricted to a feature subset."""
    cont = [f for f in CONTINUOUS_FEATURES if f in features]
    bin_cols = [f for f in BINARY_FEATURES if f in features]
    nom = [f for f in NOMINAL_FEATURES if f in features]

    transformers: list[tuple[str, Any, list[str]]] = []
    if cont:
        num_steps: list[tuple[str, Any]] = [("impute", SimpleImputer(strategy="median"))]
        if needs_scaling:
            num_steps.append(("scale", StandardScaler()))
        transformers.append(("num", Pipeline(num_steps), cont))
    if bin_cols:
        transformers.append(("bin", SimpleImputer(strategy="most_frequent"), bin_cols))
    if nom:
        transformers.append(
            (
                "nom",
                Pipeline([
                    ("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]),
                nom,
            )
        )
    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=True,
    )


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute uniform-width Expected Calibration Error (ECE)."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        if mask.any():
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(y_prob[mask]))
            ece += (float(np.sum(mask)) / n) * abs(acc - conf)
    return float(ece)


def calibration_intercept_slope(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    min_per_class: int = 5,
) -> tuple[float, float, str]:
    """Estimate logistic recalibration intercept and slope where estimable."""
    pos_n = int(np.sum(y_true == 1))
    neg_n = int(np.sum(y_true == 0))
    if pos_n < min_per_class or neg_n < min_per_class:
        return float("nan"), float("nan"), f"non_estimable_small_class(pos={pos_n},neg={neg_n})"

    clipped = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    logits = np.log(clipped / (1.0 - clipped))
    if float(np.std(logits)) < 1e-8:
        return float("nan"), float("nan"), "non_estimable_constant_probabilities"

    lr = LogisticRegression(C=1e9, solver="lbfgs", max_iter=2000)
    lr.fit(logits.reshape(-1, 1), y_true)
    slope = float(lr.coef_[0, 0])
    intercept = float(lr.intercept_[0])
    note = "ok"
    if abs(slope) > 10.0 or abs(intercept) > 10.0:
        note = "quasi_separation_warning"
    return intercept, slope, note


def reliability_curve_bins(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 8,
) -> list[dict[str, Any]]:
    """Compute quantile-binned reliability curve points (deterministic)."""
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(y_prob, quantiles)
    edges[0] = 0.0
    edges[-1] = 1.0
    rows: list[dict[str, Any]] = []
    # Deduplicate edges if probabilities are tied
    unique_edges = np.unique(edges)
    if len(unique_edges) < 2:
        return [{"bin_index": 0, "n": int(len(y_true)), "mean_predicted": float(np.mean(y_prob)), "observed_fraction": float(np.mean(y_true))}]

    for i in range(len(unique_edges) - 1):
        lo, hi = unique_edges[i], unique_edges[i + 1]
        if i == len(unique_edges) - 2:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        if mask.any():
            rows.append({
                "bin_index": int(i),
                "n": int(np.sum(mask)),
                "mean_predicted": float(np.mean(y_prob[mask])),
                "observed_fraction": float(np.mean(y_true[mask])),
            })
    return rows


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute complete discrimination, classification, and calibration metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    has_both = len(np.unique(y_true)) == 2
    cal_int, cal_slp, cal_note = calibration_intercept_slope(y_true, y_prob)
    return {
        "n": int(len(y_true)),
        "positive_n": int(np.sum(y_true == 1)),
        "negative_n": int(np.sum(y_true == 0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if has_both else float("nan"),
        "pr_auc": float(average_precision_score(y_true, y_prob)) if has_both else float("nan"),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)) if has_both else float("nan"),
        "sensitivity": float(recall_score(y_true, y_pred, zero_division=0)) if int(np.sum(y_true == 1)) > 0 else float("nan"),
        "specificity": float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan"),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)) if has_both else float("nan"),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, np.clip(y_prob, 1e-7, 1.0 - 1e-7), labels=[0, 1])),
        "ece": expected_calibration_error(y_true, y_prob, n_bins=10),
        "cal_intercept": cal_int,
        "cal_slope": cal_slp,
        "cal_note": cal_note,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def _fast_roc_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Exact rank-based ROC-AUC matching sklearn.metrics.roc_auc_score (tie-aware)."""
    n_pos = int(np.sum(y_true == 1))
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = stats.rankdata(y_prob, method="average")
    sum_pos_ranks = float(np.sum(ranks[y_true == 1]))
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _fast_ap(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Exact Average Precision matching sklearn.metrics.average_precision_score."""
    n_pos = int(np.sum(y_true == 1))
    if n_pos == 0:
        return 0.0
    order = np.argsort(-y_prob, kind="mergesort")
    y_sorted = y_true[order]
    p_sorted = y_prob[order]
    # Group tied scores cleanly matching sklearn precision_recall_curve
    distinct_idx = np.where(np.diff(p_sorted))[0]
    threshold_idx = np.r_[distinct_idx, len(y_sorted) - 1]
    tps = np.cumsum(y_sorted)[threshold_idx]
    fps = (1 + threshold_idx) - tps
    precisions = tps / (tps + fps)
    recalls = tps / n_pos
    prev_recalls = np.r_[0.0, recalls[:-1]]
    return float(np.sum((recalls - prev_recalls) * precisions))


def fast_bootstrap_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    reps: int = 2000,
    seed: int = 42,
    threshold: float = 0.5,
) -> dict[str, tuple[float, float]]:
    """Fast stratified patient bootstrap 95% CIs for key metrics."""
    pos_idx = np.flatnonzero(y_true == 1)
    neg_idx = np.flatnonzero(y_true == 0)
    if len(pos_idx) < 2 or len(neg_idx) < 2:
        nan_pair = (float("nan"), float("nan"))
        return {k: nan_pair for k in ("roc_auc", "pr_auc", "sensitivity", "specificity", "f1", "brier")}

    rng = np.random.default_rng(seed)
    aucs, aps, senss, specs, f1s, briers = [], [], [], [], [], []
    y_pred_all = (y_prob >= threshold).astype(int)

    for _ in range(reps):
        idx = np.concatenate([
            rng.choice(neg_idx, size=len(neg_idx), replace=True),
            rng.choice(pos_idx, size=len(pos_idx), replace=True),
        ])
        yt = y_true[idx]
        yp = y_prob[idx]
        yhat = y_pred_all[idx]

        aucs.append(_fast_roc_auc(yt, yp))
        aps.append(_fast_ap(yt, yp))
        briers.append(float(np.mean((yt - yp) ** 2)))

        tp = int(np.sum((yt == 1) & (yhat == 1)))
        fn = int(np.sum((yt == 1) & (yhat == 0)))
        tn = int(np.sum((yt == 0) & (yhat == 0)))
        fp = int(np.sum((yt == 0) & (yhat == 1)))
        senss.append(tp / (tp + fn) if (tp + fn) else float("nan"))
        specs.append(tn / (tn + fp) if (tn + fp) else float("nan"))
        denom = 2 * tp + fp + fn
        f1s.append((2 * tp / denom) if denom else 0.0)

    def pct(arr: list[float]) -> tuple[float, float]:
        clean = [v for v in arr if not math.isnan(v)]
        if not clean:
            return float("nan"), float("nan")
        return float(np.percentile(clean, 2.5)), float(np.percentile(clean, 97.5))

    return {
        "roc_auc": pct(aucs),
        "pr_auc": pct(aps),
        "sensitivity": pct(senss),
        "specificity": pct(specs),
        "f1": pct(f1s),
        "brier": pct(briers),
    }


def paired_bootstrap_comparison(
    y_true: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    reps: int = 2000,
    seed: int = 42,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compare model A minus model B using paired stratified bootstrap + McNemar test."""
    pos_idx = np.flatnonzero(y_true == 1)
    neg_idx = np.flatnonzero(y_true == 0)
    rng = np.random.default_rng(seed)

    ma = evaluate_predictions(y_true, prob_a, threshold=threshold)
    mb = evaluate_predictions(y_true, prob_b, threshold=threshold)

    pred_a = (prob_a >= threshold).astype(int)
    pred_b = (prob_b >= threshold).astype(int)
    correct_a = pred_a == y_true
    correct_b = pred_b == y_true
    # McNemar discordant counts: b = A right & B wrong, c = A wrong & B right
    n10 = int(np.sum(correct_a & (~correct_b)))
    n01 = int(np.sum((~correct_a) & correct_b))
    if n10 + n01 == 0:
        mcnemar_p = 1.0
    elif n10 + n01 < 25:
        mcnemar_p = float(stats.binomtest(min(n10, n01), n=n10 + n01, p=0.5).pvalue)
    else:
        chi2 = ((abs(n10 - n01) - 1.0) ** 2) / (n10 + n01)
        mcnemar_p = float(stats.chi2.sf(chi2, df=1))

    deltas: dict[str, list[float]] = {k: [] for k in ("roc_auc", "brier", "sensitivity", "specificity", "f1")}
    for _ in range(reps):
        idx = np.concatenate([
            rng.choice(neg_idx, size=len(neg_idx), replace=True),
            rng.choice(pos_idx, size=len(pos_idx), replace=True),
        ])
        yt = y_true[idx]
        pa, pb = prob_a[idx], prob_b[idx]
        ha, hb = pred_a[idx], pred_b[idx]

        deltas["roc_auc"].append(_fast_roc_auc(yt, pa) - _fast_roc_auc(yt, pb))
        deltas["brier"].append(float(np.mean((yt - pa) ** 2) - np.mean((yt - pb) ** 2)))

        for key, fn_calc in [
            ("sensitivity", lambda y, h: float(np.sum((y == 1) & (h == 1))) / max(1, int(np.sum(y == 1)))),
            ("specificity", lambda y, h: float(np.sum((y == 0) & (h == 0))) / max(1, int(np.sum(y == 0)))),
            ("f1", lambda y, h: (2 * float(np.sum((y == 1) & (h == 1)))) / max(1.0, float(2 * np.sum((y == 1) & (h == 1)) + np.sum((y == 0) & (h == 1)) + np.sum((y == 1) & (h == 0))))),
        ]:
            deltas[key].append(fn_calc(yt, ha) - fn_calc(yt, hb))

    out: dict[str, Any] = {
        "mcnemar_a_only_correct": n10,
        "mcnemar_b_only_correct": n01,
        "mcnemar_p_value": mcnemar_p,
    }
    for key in ("roc_auc", "brier", "sensitivity", "specificity", "f1"):
        diff = float(ma[key] - mb[key])
        lo, hi = float(np.percentile(deltas[key], 2.5)), float(np.percentile(deltas[key], 97.5))
        # Two-sided bootstrap p-value approximation against 0
        arr = np.asarray(deltas[key])
        p_two = float(2.0 * min(np.mean(arr <= 0.0), np.mean(arr >= 0.0)))
        out[f"{key}_a"] = float(ma[key])
        out[f"{key}_b"] = float(mb[key])
        out[f"delta_{key}"] = diff
        out[f"delta_{key}_ci95_lower"] = lo
        out[f"delta_{key}_ci95_upper"] = hi
        out[f"delta_{key}_boot_p"] = min(1.0, p_two)
    return out

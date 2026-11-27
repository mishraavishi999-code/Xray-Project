"""External-validation uncertainty and exploratory threshold diagnostics.

Run from Xray-Project root: python -m src.external_statistics
Reads previously saved predictions; does not train/tune on external cohorts.
Bootstrap: patient-level, stratified by observed class within each hospital,
paired by record_index when contrasting feature sets. CIs are descriptive;
they are conditional on the already-fitted Cleveland models and don't
incorporate model-training uncertainty or hospital sampling/design effects.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
INFILE = ROOT / "results" / "external_validation" / "external_predictions.csv"
OUT = ROOT / "results" / "external_statistics"
SEED = 42
BOOTSTRAPS = 2000
THRESHOLDS = np.round(np.arange(0.10, 0.901, 0.05), 2)
SITES = ["Hungary", "Switzerland", "VA Long Beach"]
FEATURE_SETS = ["All 13", "Shared 9"]
MODELS = ["Logistic Regression", "Random Forest"]


def metric(y: np.ndarray, p: np.ndarray, cutoff: float = 0.5) -> dict:
    pred = (p >= cutoff).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan"),
        "sensitivity": float(tp / (tp + fn)) if tp + fn else float("nan"),
        "specificity": float(tn / (tn + fp)) if tn + fp else float("nan"),
        "brier": float(brier_score_loss(y, p)),
        "fn": int(fn), "fp": int(fp), "tp": int(tp), "tn": int(tn),
    }


def bootstrap_indices(y: np.ndarray, reps: int, seed: int):
    # Stratified bootstrap avoids undefined AUC in highly imbalanced Switzerland.
    rng = np.random.default_rng(seed)
    negatives = np.flatnonzero(y == 0)
    positives = np.flatnonzero(y == 1)
    if not len(negatives) or not len(positives):
        raise ValueError("Both outcome classes are necessary for these intervals")
    for _ in range(reps):
        a = rng.choice(negatives, len(negatives), replace=True)
        b = rng.choice(positives, len(positives), replace=True)
        yield np.concatenate([a, b])


def ci(vals):
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def get_aligned(df, site, model):
    subset = df[(df.hospital == site) & (df.model == model)]
    series = {}
    for fs in FEATURE_SETS:
        sub = subset[subset.feature_set == fs].sort_values("record_index")
        if sub.empty:
            raise ValueError(f"Missing predictions for {site}, {model}, {fs}")
        if sub.record_index.duplicated().any():
            raise ValueError(f"Duplicate record indexes for {site}/{model}/{fs}")
        series[fs] = sub.set_index("record_index")
    a, b = series[FEATURE_SETS[0]], series[FEATURE_SETS[1]]
    if not a.index.equals(b.index) or not np.array_equal(a.actual.to_numpy(), b.actual.to_numpy()):
        raise ValueError(f"Patient indexing/labels differ between feature sets for {site}/{model}")
    return a.actual.to_numpy(dtype=int), {fs: series[fs].predicted_probability.to_numpy(dtype=float) for fs in FEATURE_SETS}


def main():
    if not INFILE.exists():
        raise FileNotFoundError(f"First run 'python -m src.external_validation'. Missing {INFILE}")
    df = pd.read_csv(INFILE)
    required = {"hospital", "feature_set", "model", "record_index", "actual", "predicted_probability"}
    if missing := required - set(df.columns):
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if df["predicted_probability"].isna().any() or not df["predicted_probability"].between(0, 1).all():
        raise ValueError("Invalid probability values")
    OUT.mkdir(parents=True, exist_ok=True)
    interval_rows = []
    delta_rows = []
    threshold_rows = []
    metrics = ["roc_auc", "sensitivity", "specificity", "brier"]
    for site in SITES:
        for model in MODELS:
            y, probs = get_aligned(df, site, model)
            base = {fs: metric(y, probs[fs]) for fs in FEATURE_SETS}
            reps = {fs: {m: [] for m in metrics} for fs in FEATURE_SETS}
            changes = {m: [] for m in metrics}
            for idx in bootstrap_indices(y, BOOTSTRAPS, SEED):
                vals = {fs: metric(y[idx], probs[fs][idx]) for fs in FEATURE_SETS}
                for fs in FEATURE_SETS:
                    for m in metrics:
                        reps[fs][m].append(vals[fs][m])
                for m in metrics:
                    changes[m].append(vals["Shared 9"][m] - vals["All 13"][m])
            for fs in FEATURE_SETS:
                for m in metrics:
                    low, high = ci(reps[fs][m])
                    interval_rows.append({"hospital": site, "model": model, "feature_set": fs,
                                          "metric": m, "estimate": base[fs][m], "ci_lower": low, "ci_upper": high,
                                          "n": len(y), "positive_n": int(y.sum()), "negative_n": int((y == 0).sum())})
                for cutoff in THRESHOLDS:
                    r = metric(y, probs[fs], float(cutoff))
                    threshold_rows.append({"hospital": site, "model": model, "feature_set": fs,
                                           "threshold": float(cutoff), "sensitivity": r["sensitivity"],
                                           "specificity": r["specificity"], "false_negatives": r["fn"],
                                           "false_positives": r["fp"], "true_positives": r["tp"],
                                           "true_negatives": r["tn"]})
            for m in metrics:
                low, high = ci(changes[m])
                delta_rows.append({"hospital": site, "model": model, "metric": m,
                                   "shared9_minus_all13": base["Shared 9"][m] - base["All 13"][m],
                                   "ci_lower": low, "ci_upper": high})
            print(f"{site:16} | {model:20} | n={len(y)}; disease-positive={int(y.sum())}")
    pd.DataFrame(interval_rows).to_csv(OUT / "bootstrap_intervals.csv", index=False)
    pd.DataFrame(delta_rows).to_csv(OUT / "paired_feature_differences.csv", index=False)
    threshold_df = pd.DataFrame(threshold_rows)
    threshold_df.to_csv(OUT / "threshold_sweep.csv", index=False)
    # Plot threshold sensitivity/specificity, grouped per hospital and model.
    fig, axes = plt.subplots(3, 2, figsize=(11, 12), sharex=True, sharey=True)
    for i, site in enumerate(SITES):
        for j, model in enumerate(MODELS):
            ax = axes[i, j]
            for fs, line in [("All 13", "-"), ("Shared 9", "--")]:
                s = threshold_df[(threshold_df.hospital == site) & (threshold_df.model == model) & (threshold_df.feature_set == fs)]
                ax.plot(s.threshold, s.sensitivity, linestyle=line, label=f"{fs}: sensitivity")
                ax.plot(s.threshold, s.specificity, linestyle=line, alpha=0.6, label=f"{fs}: specificity")
            ax.axvline(0.5, linestyle=":", color="gray", alpha=0.6)
            ax.set_title(f"{site} | {model}")
            ax.grid(alpha=0.2)
            if j == 0: ax.set_ylabel("Rate")
            if i == 2: ax.set_xlabel("Decision threshold (descriptive only)")
            ax.legend(fontsize=7)
    fig.suptitle("External sensitivity/specificity vs threshold (not tuned on test data)")
    fig.tight_layout()
    fig.savefig(OUT / "threshold_curves.png", dpi=170)
    plt.close(fig)
    (OUT / "experiment_info.json").write_text(json.dumps({
        "seed": SEED, "bootstrap_replicates": BOOTSTRAPS,
        "method": "Within-site stratified patient bootstrap; matched/paired resamples for 9-vs-13 contrast",
        "thresholds": THRESHOLDS.tolist(), "threshold_use": "Exploratory visualization only; DO NOT select a threshold using these external results",
        "limitations": "CIs conditional on fitted Cleveland models; small negative cohort in Switzerland; no model-fitting or site-level uncertainty; not prospective clinical validation"
    }, indent=2), encoding="utf-8")
    print("\nSaved results to", OUT)
    print("\nPaired ROC-AUC differences (Shared 9 minus All 13):")
    print(pd.DataFrame(delta_rows).query("metric == 'roc_auc'").round(4).to_string(index=False))


if __name__ == "__main__":
    main()

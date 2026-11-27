"""Exploratory missingness-robust training for the UCI Heart Disease project.

Save as src/missingness_robustness.py and run from repository root:
    python -m src.missingness_robustness

Compares: All13 standard, Shared9 standard, All13 train-time masking.
Only Cleveland is used for fitting; external hospitals are evaluation-only.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.data_loader import load_raw_dataframe
from src.external_validation import (
    ROOT, EXTERNAL, SITES, FULL_FEATURES, SHARED_FEATURES,
    build_pipeline, load_external, metric_row,
)

OUT = ROOT / 'results' / 'missingness_robustness'
SEED = 42
# Pre-specified exploratory scenarios; not tuned from external outcomes.
MASK_PROB = {'ca': 0.80, 'thal': 0.70, 'slope': 0.50, 'fbs': 0.20}
COPIES = 4  # One intact copy + 3 independently masked copies.
STRATEGIES = {
    'All13_standard': (FULL_FEATURES, False),
    'Shared9_standard': (SHARED_FEATURES, False),
    'All13_mask_augmented': (FULL_FEATURES, True),
}
MODELS = ('Logistic Regression', 'Random Forest')


def augment_training(x: pd.DataFrame, y: pd.Series, seed: int):
    """Only synthesize masked copies of rows from the CURRENT training subset."""
    rng = np.random.default_rng(seed)
    xs = [x.copy().reset_index(drop=True)]
    ys = [y.reset_index(drop=True)]
    for _ in range(COPIES - 1):
        copy = x.copy().reset_index(drop=True)
        for feature, rate in MASK_PROB.items():
            if feature in copy:
                copy.loc[rng.random(len(copy)) < rate, feature] = np.nan
        xs.append(copy)
        ys.append(y.reset_index(drop=True))
    return pd.concat(xs, ignore_index=True), pd.concat(ys, ignore_index=True)


def zero_audit(datasets):
    columns = ['trestbps', 'chol', 'thalach', 'oldpeak']
    rows = []
    for hospital, frame in datasets.items():
        for column in columns:
            values = pd.to_numeric(frame[column], errors='coerce')
            rows.append({
                'hospital': hospital, 'feature': column,
                'zero_count': int((values == 0).sum()),
                'missing_count': int(values.isna().sum()),
                'n': len(frame),
            })
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train = load_raw_dataframe().reset_index(drop=True)
    external = {name: load_external(EXTERNAL / file).reset_index(drop=True)
                for name, file in SITES.items()}
    zero_audit({'Cleveland': train, **external}).to_csv(OUT / 'zero_value_audit.csv', index=False)

    all_metrics, all_preds = [], []
    # Internal scores are exploratory; each patient appears in only one validation fold.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for model in MODELS:
        for strategy, (features, augment) in STRATEGIES.items():
            for fold, (tr_idx, val_idx) in enumerate(cv.split(train, train['target']), start=1):
                xtr = train.iloc[tr_idx][features].copy()
                ytr = train.iloc[tr_idx]['target'].copy()
                if augment:
                    xtr, ytr = augment_training(xtr, ytr, SEED + 100 * fold)
                pipe = build_pipeline(features, model)
                pipe.fit(xtr, ytr)
                val = train.iloc[val_idx]
                p = pipe.predict_proba(val[features])[:, 1]
                result = metric_row('Cleveland CV', strategy, model, val['target'].to_numpy(), p)
                result.update({'split': 'internal_cv', 'fold': fold})
                all_metrics.append(result)
                for index, actual, probability in zip(val_idx, val['target'], p):
                    all_preds.append({
                        'split': 'internal_cv', 'hospital': 'Cleveland CV', 'fold': fold,
                        'strategy': strategy, 'model': model, 'record_index': int(index),
                        'actual': int(actual), 'predicted_probability': float(probability),
                        'predicted': int(probability >= .5),
                    })
            xtr = train[features].copy()
            ytr = train['target'].copy()
            if augment:
                xtr, ytr = augment_training(xtr, ytr, SEED + 999)
            pipe = build_pipeline(features, model)
            pipe.fit(xtr, ytr)
            for site, df in external.items():
                probabilities = pipe.predict_proba(df[features])[:, 1]
                y = df['target'].to_numpy(dtype=int)
                result = metric_row(site, strategy, model, y, probabilities)
                result.update({'split': 'external', 'fold': np.nan})
                all_metrics.append(result)
                print(f'{model:19s} | {strategy:21s} | {site:14s} | '
                      f'AUC {result["roc_auc"]:.3f} | Sens {result["sensitivity"]:.3f} | '
                      f'Spec {result["specificity"]:.3f} | Brier {result["brier"]:.3f}', flush=True)
                for index, actual, probability in zip(range(len(df)), y, probabilities):
                    all_preds.append({
                        'split': 'external', 'hospital': site, 'fold': np.nan,
                        'strategy': strategy, 'model': model, 'record_index': int(index),
                        'actual': int(actual), 'predicted_probability': float(probability),
                        'predicted': int(probability >= .5),
                    })

    metrics = pd.DataFrame(all_metrics)
    metrics.to_csv(OUT / 'all_metrics.csv', index=False)
    pd.DataFrame(all_preds).to_csv(OUT / 'all_predictions.csv', index=False)
    ext = metrics.loc[metrics['split'] == 'external'].copy()
    ext.to_csv(OUT / 'external_comparison.csv', index=False)
    internal = metrics.loc[metrics['split'] == 'internal_cv']
    internal.groupby(['model', 'feature_set'])[['roc_auc', 'sensitivity', 'specificity', 'brier']].agg(['mean', 'std']).to_csv(OUT / 'internal_cv_summary.csv')

    # Diagnostic figure: external Brier score; no threshold selection.
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, model in zip(axes, MODELS):
        subset = ext.loc[ext['model'] == model]
        sites = list(SITES)
        idx = np.arange(len(sites))
        width = .25
        for k, strategy in enumerate(STRATEGIES):
            scores = subset.loc[subset['feature_set'] == strategy].set_index('hospital').reindex(sites)
            ax.bar(idx + (k - 1) * width, scores['brier'], width, label=strategy)
        ax.set_xticks(idx)
        ax.set_xticklabels(sites, rotation=12)
        ax.set_title(model)
        ax.set_ylabel('Brier score (lower is better)')
        ax.legend(fontsize=8)
    fig.suptitle('Exploratory train-time feature masking: external evaluation')
    fig.tight_layout()
    fig.savefig(OUT / 'external_brier_comparison.png', dpi=160)
    plt.close(fig)
    (OUT / 'experiment_info.json').write_text(json.dumps({
        'timestamp_utc': datetime.now(timezone.utc).isoformat(),
        'seed': SEED, 'mask_probabilities': MASK_PROB, 'training_copies': COPIES,
        'training_site': 'Cleveland', 'evaluation_sites': list(SITES),
        'models': MODELS, 'strategies': list(STRATEGIES), 'threshold': 0.5,
        'caveats': [
            'Masking rates are exploratory hypotheses, not optimized using external labels.',
            'No real missing entries are replaced by zero; recorded zeros remain untouched.',
            'Augmented copies of each patient stay entirely in the training fold.',
            'Internal CV estimates are not nested hyperparameter tuning.',
            'External datasets have informed earlier feature ablations; not independent model-selection evidence.',
            'Cleveland-trained imputation may fail under severe external missingness.',
            'Research-only, not a clinical decision tool.',
        ],
    }, indent=2), encoding='utf-8')
    print(f'\nSaved analysis to {OUT}', flush=True)


if __name__ == '__main__':
    main()

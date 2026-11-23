"""Exploratory feature-ablation study for Xray-Project.

Run from repository root: python -m src.feature_ablation
Uses exactly the same data loading, preprocessing and fixed model settings
as src.external_validation. Never fits on external hospital records.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

from src.data_loader import load_raw_dataframe
from src.external_validation import (
    ROOT, EXTERNAL, SITES, FULL_FEATURES, load_external,
    build_pipeline, metric_row,
)

OUT = ROOT / 'results' / 'feature_ablation'

# Preserve source column ordering and original features across configurations.
REMOVALS = {
    'A0_All13': (),
    'A1_No_ca': ('ca',),
    'A2_No_thal': ('thal',),
    'A3_No_ca_thal': ('ca', 'thal'),
    'A4_No_ca_thal_slope': ('ca', 'thal', 'slope'),
    'A5_Shared9': ('ca', 'thal', 'slope', 'fbs'),
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    train = load_raw_dataframe()
    sites = {name: load_external(EXTERNAL / filename) for name, filename in SITES.items()}
    rows = []
    predictions = []

    for label, removed in REMOVALS.items():
        features = [feature for feature in FULL_FEATURES if feature not in removed]
        print(f'\n{label}: {len(features)} features; excluded {list(removed)}', flush=True)
        for model_name in ('Logistic Regression', 'Random Forest'):
            model = build_pipeline(features, model_name)
            model.fit(train[features], train['target'])
            for hospital, data in sites.items():
                y = data['target'].to_numpy(dtype=int)
                proba = model.predict_proba(data[features])[:, 1]
                metrics = metric_row(hospital, label, model_name, y, proba)
                rows.append(metrics)
                for idx, (actual, prob) in enumerate(zip(y, proba)):
                    predictions.append({
                        'hospital': hospital, 'feature_set': label,
                        'model': model_name, 'record_index': idx,
                        'actual': int(actual), 'predicted_probability': float(prob),
                        'predicted': int(prob >= 0.5),
                    })
                print(f'  {model_name:20} | {hospital:14} | '
                      f'AUC {metrics["roc_auc"]:.3f} | Sens {metrics["sensitivity"]:.3f} | '
                      f'Spec {metrics["specificity"]:.3f} | Brier {metrics["brier"]:.3f}', flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'ablation_metrics.csv', index=False)
    pd.DataFrame(predictions).to_csv(OUT / 'ablation_predictions.csv', index=False)

    # Baseline-relative performance for easy comparisons within each hospital/model.
    baseline = df.loc[df['feature_set'] == 'A0_All13'].set_index(['hospital', 'model'])
    diffs = []
    for _, r in df.iterrows():
        base = baseline.loc[(r['hospital'], r['model'])]
        diffs.append({
            'hospital': r['hospital'], 'model': r['model'], 'feature_set': r['feature_set'],
            'delta_roc_auc': r['roc_auc'] - base['roc_auc'],
            'delta_sensitivity': r['sensitivity'] - base['sensitivity'],
            'delta_specificity': r['specificity'] - base['specificity'],
            'delta_brier': r['brier'] - base['brier'],
        })
    pd.DataFrame(diffs).to_csv(OUT / 'ablation_vs_all13.csv', index=False)

    fig, axes = plt.subplots(2, 3, figsize=(17, 9), sharex=True)
    feature_sets = list(REMOVALS)
    for col, hospital in enumerate(SITES):
        subset = df.loc[df['hospital'] == hospital]
        for model_name, marker in [('Logistic Regression', 'o'), ('Random Forest', 's')]:
            series = subset.loc[subset['model'] == model_name].set_index('feature_set').reindex(feature_sets)
            for row, metric in [(0, 'sensitivity'), (1, 'brier')]:
                axes[row, col].plot(range(len(feature_sets)), series[metric], marker=marker, label=model_name)
        axes[0, col].set_title(hospital)
        axes[0, col].set_ylabel('Sensitivity' if col == 0 else '')
        axes[1, col].set_ylabel('Brier score (lower better)' if col == 0 else '')
        axes[1, col].set_xticks(range(len(feature_sets)))
        axes[1, col].set_xticklabels([s.split('_')[0] for s in feature_sets])
        axes[1, col].set_xlabel('Feature configuration')
        axes[0, col].set_ylim(0, 1)
        axes[1, col].set_ylim(bottom=0)
        for row in [0, 1]:
            axes[row, col].grid(alpha=0.2)
    axes[0, 0].legend(loc='lower right', fontsize=9)
    fig.suptitle('Exploratory external-hospital feature ablation (threshold = 0.5)')
    fig.tight_layout()
    fig.savefig(OUT / 'ablation_comparison.png', dpi=180, bbox_inches='tight')
    plt.close(fig)

    (OUT / 'experiment_info.json').write_text(json.dumps({
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'train_site': 'Cleveland', 'external_sites': list(SITES),
        'feature_sets': {name: [f for f in FULL_FEATURES if f not in removals]
                         for name, removals in REMOVALS.items()},
        'models': ['Logistic Regression', 'Random Forest'],
        'decision_threshold': 0.5,
        'limitations': [
            'Exploratory comparison: external-site availability informed selected feature sets.',
            'No hyperparameter retuning; uses original external_validation fixed settings.',
            'Preprocessing is fitted only on Cleveland.',
            'Clinically implausible zero values have not been recoded.',
            'External test results must not be used to choose a final model and then claimed as independent validation.',
            'These are not estimates of prospective clinical risk.',
        ],
    }, indent=2), encoding='utf-8')
    print(f'\nSaved {len(df)} model/hospital/feature-set evaluations to {OUT}')


if __name__ == '__main__':
    main()

"""Exploratory calibration diagnostics from held-out outer-fold predictions.
Run: python -m src.calibration_diagnostics
No model is fitted and no calibration is learned from evaluation data.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

ROOT = Path('results') / 'research_benchmark'
FILE = ROOT / 'out_of_fold_predictions.csv'
if not FILE.exists():
    raise SystemExit(f'Missing {FILE}. First run: python -m src.research_benchmark')
df = pd.read_csv(FILE)
needed = {'model', 'fold', 'original_row', 'y_true', 'probability'}
if not needed.issubset(df.columns):
    raise SystemExit(f'Missing columns: {needed - set(df.columns)}')
if df.duplicated(['model', 'original_row']).any():
    raise SystemExit('Duplicate patient predictions detected. Check CV output.')
if not df['probability'].between(0, 1).all():
    raise SystemExit('Invalid probability values found.')

rows = []
fig, ax = plt.subplots(figsize=(8, 7))
ax.plot([0,1],[0,1], color='black', linestyle='--', label='Perfect calibration')
for name, sub in df.groupby('model', sort=False):
    y = sub['y_true'].to_numpy(dtype=int)
    p = sub['probability'].to_numpy(dtype=float)
    if len(sub) != df['original_row'].nunique():
        raise SystemExit(f'{name} has {len(sub)} predictions; expected one per row')
    observed, predicted = calibration_curve(y, p, n_bins=8, strategy='quantile')
    ax.plot(predicted, observed, marker='o', markersize=4, linewidth=1.25, label=name)
    rows.append({'model':name, 'n':len(y), 'pooled_oof_roc_auc':roc_auc_score(y,p),
                 'pooled_oof_brier':brier_score_loss(y,p),
                 'pooled_oof_log_loss':log_loss(y,np.clip(p,1e-7,1-1e-7))})
ax.set(xlabel='Mean predicted disease-class probability in bin',
       ylabel='Observed disease-class fraction',
       title='Exploratory calibration: outer-fold predictions',
       xlim=(0,1), ylim=(0,1))
ax.legend(fontsize=8, loc='best')
ax.grid(alpha=0.15)
fig.tight_layout()
chart = ROOT / 'calibration_curves.png'
fig.savefig(chart, dpi=220)
plt.close(fig)
result = pd.DataFrame(rows).sort_values('pooled_oof_brier')
path = ROOT / 'calibration_diagnostics.csv'
result.to_csv(path, index=False)
print(result.round(4).to_string(index=False))
print(f'\nSaved: {chart}\nSaved: {path}')
print('NOTE: This is an exploratory diagnostic, NOT a fitted calibration correction.')
print('Do not fit sigmoid/isotonic calibration on these same held-out predictions and score on them.')

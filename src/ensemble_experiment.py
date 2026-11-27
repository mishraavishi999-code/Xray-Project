"""Exploratory soft-voting and stacking evaluation on UCI Cleveland.

Run at repository root: python -m src.ensemble_experiment
Uses exactly the five outer folds of research_benchmark.py and compares
against its saved held-out predictions. NOT external clinical validation.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score, average_precision_score, accuracy_score,
    balanced_accuracy_score, precision_score, recall_score,
    f1_score, brier_score_loss, confusion_matrix,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from catboost import CatBoostClassifier
from src.data_loader import load_raw_dataframe

SEED = 42
OUT = Path('results') / 'ensemble_experiment'
BENCH = Path('results') / 'research_benchmark'
OUT.mkdir(parents=True, exist_ok=True)

CATEGORICAL = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'thal']
CONTINUOUS = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak', 'ca']

def base_pipeline(model):
    prep = ColumnTransformer([
        ('num', Pipeline([('impute', SimpleImputer(strategy='median')),
                          ('scale', StandardScaler())]), CONTINUOUS),
        ('cat', Pipeline([('impute', SimpleImputer(strategy='most_frequent')),
                          ('onehot', OneHotEncoder(handle_unknown='ignore'))]), CATEGORICAL),
    ])
    return Pipeline([('preprocess', prep), ('model', model)])

def get_estimators():
    # Fixed, prespecified settings for this exploratory ensemble study.
    # These are NOT tuned by inspecting the held-out outer folds.
    return [
        ('lr', base_pipeline(LogisticRegression(C=1, max_iter=3000, random_state=SEED))),
        ('svm', base_pipeline(SVC(kernel='rbf', C=1, gamma='scale',
                                  probability=True, random_state=SEED))),
        ('rf', base_pipeline(RandomForestClassifier(n_estimators=200,
                 max_depth=5, min_samples_leaf=3, random_state=SEED, n_jobs=1))),
        ('cat', base_pipeline(CatBoostClassifier(iterations=200, depth=3,
                 learning_rate=0.03, random_seed=SEED, verbose=False,
                 thread_count=1, allow_writing_files=False))),
    ]

def measurements(y_true, p):
    labels = (p >= 0.5).astype(int)  # exploratory, prespecified threshold
    tn, fp, fn, tp = confusion_matrix(y_true, labels, labels=[0, 1]).ravel()
    return dict(roc_auc=roc_auc_score(y_true, p),
                pr_auc=average_precision_score(y_true, p),
                accuracy=accuracy_score(y_true, labels),
                balanced_accuracy=balanced_accuracy_score(y_true, labels),
                precision=precision_score(y_true, labels, zero_division=0),
                sensitivity=recall_score(y_true, labels),
                specificity=tn / (tn + fp),
                f1=f1_score(y_true, labels),
                brier=brier_score_loss(y_true, p),
                false_negatives=int(fn), false_positives=int(fp))

def main():
    frame = load_raw_dataframe()
    X, y = frame.drop(columns='target'), frame['target'].astype(int)
    assert len(frame) == 303 and set(y.unique()) == {0, 1}
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    model_factories = {
        'Soft Voting (4 models)': lambda: VotingClassifier(
            estimators=get_estimators(), voting='soft', n_jobs=1),
        'Stacking (4 models)': lambda: StackingClassifier(
            estimators=get_estimators(),
            final_estimator=LogisticRegression(C=1, max_iter=3000, random_state=SEED),
            cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED),
            stack_method='predict_proba', passthrough=False, n_jobs=1),
    }
    fold_rows, prediction_rows = [], []
    for name, make_estimator in model_factories.items():
        print(f'\nEvaluating {name} ...', flush=True)
        for fold, (tr, te) in enumerate(outer.split(X, y), start=1):
            estimator = make_estimator()
            # Stacking's internal CV is run only over X.iloc[tr].
            estimator.fit(X.iloc[tr], y.iloc[tr])
            p = estimator.predict_proba(X.iloc[te])[:, 1]
            truth = y.iloc[te].to_numpy()
            fold_rows.append(dict(model=name, fold=fold, **measurements(truth, p)))
            prediction_rows.extend(dict(model=name, fold=fold, original_row=int(idx),
                                        y_true=int(t), probability=float(prob))
                                   for idx, t, prob in zip(X.index[te], truth, p))
            print(f'  fold {fold}/5: AUC={fold_rows[-1]["roc_auc"]:.4f}, '
                  f'sensitivity={fold_rows[-1]["sensitivity"]:.4f}', flush=True)

    folds = pd.DataFrame(fold_rows)
    predictions = pd.DataFrame(prediction_rows)
    folds.to_csv(OUT / 'ensemble_fold_metrics.csv', index=False)
    predictions.to_csv(OUT / 'ensemble_out_of_fold_predictions.csv', index=False)

    baseline_file = BENCH / 'out_of_fold_predictions.csv'
    if not baseline_file.exists():
        raise FileNotFoundError(f'Missing {baseline_file}. Run the original benchmark first.')
    baseline = pd.read_csv(baseline_file)
    required = {'model', 'fold', 'original_row', 'y_true', 'probability'}
    assert required.issubset(baseline.columns), 'Unexpected original benchmark CSV columns'
    # Compare only identical held-out cases and fold numbers.
    reference = predictions.loc[predictions['model'] == 'Soft Voting (4 models)',
                                ['fold', 'original_row', 'y_true']].sort_values(['fold', 'original_row'])
    for name in ['Logistic Regression', 'SVM RBF', 'Random Forest', 'CatBoost']:
        subset = baseline.loc[baseline['model'] == name].copy()
        check = subset[['fold', 'original_row', 'y_true']].sort_values(['fold', 'original_row'])
        assert check.reset_index(drop=True).equals(reference.reset_index(drop=True)), (
            f'Outer folds do not match for {name}. Do not combine results.')
        for fold, group in subset.groupby('fold'):
            fold_rows.append(dict(model=name + ' (nested tuned baseline)', fold=int(fold),
                                  **measurements(group['y_true'].to_numpy(),
                                                 group['probability'].to_numpy())))

    combined = pd.DataFrame(fold_rows)
    means = combined.groupby('model')[[
        'roc_auc', 'pr_auc', 'accuracy', 'balanced_accuracy',
        'precision', 'sensitivity', 'specificity', 'f1', 'brier',
        'false_negatives', 'false_positives']].agg(['mean', 'std'])
    means.columns = [f'{metric}_{stat}' for metric, stat in means.columns]
    means = means.sort_values('roc_auc_mean', ascending=False)
    means.to_csv(OUT / 'ensemble_vs_baselines.csv')
    print('\nComparison (same outer held-out folds):')
    print(means[['roc_auc_mean', 'sensitivity_mean', 'f1_mean', 'brier_mean']].round(4).to_string())
    plot_data = means.sort_values('roc_auc_mean')
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(plot_data.index, plot_data['roc_auc_mean'],
            xerr=plot_data['roc_auc_std'], capsize=3)
    ax.set(xlabel='Mean outer-fold ROC-AUC (error bars: fold SD)',
           title='Exploratory ensembles versus tuned baselines', xlim=(0, 1))
    fig.tight_layout()
    fig.savefig(OUT / 'ensemble_comparison.png', dpi=200)
    plt.close(fig)
    (OUT / 'experiment_info.json').write_text(json.dumps({
        'dataset': 'UCI Cleveland (303 records)',
        'outer_cv': '5-fold StratifiedKFold(shuffle=True, random_state=42)',
        'stacking_internal_cv': '3-fold StratifiedKFold on outer training fold only',
        'ensemble_model_parameters': 'fixed/prespecified in script, not tuned',
        'baseline_parameters': 'nested tuning from prior benchmark',
        'caveat': 'Exploratory, not external validation; prior model selection was informed by same dataset. Fold SD is not CI. No clinical use.'
    }, indent=2), encoding='utf-8')
    print('\nSaved files to:', OUT.resolve())

if __name__ == '__main__':
    main()

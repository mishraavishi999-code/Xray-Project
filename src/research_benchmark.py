"""Reproducible exploratory nested-CV benchmark for UCI Cleveland.
Run from the Xray-Project root with: python -m src.research_benchmark
This is model development, not external clinical validation.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score,
                             balanced_accuracy_score, precision_score, recall_score,
                             f1_score, brier_score_loss, confusion_matrix)
from src.data_loader import load_raw_dataframe

SEED = 42
OUTPUT = Path('results') / 'research_benchmark'
OUTPUT.mkdir(parents=True, exist_ok=True)

# Nominal categories must never be treated as naturally ordered.
CATEGORICAL = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'thal']
CONTINUOUS = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak', 'ca']

preprocess = ColumnTransformer([
    ('num', Pipeline([('impute', SimpleImputer(strategy='median')),
                      ('scale', StandardScaler())]), CONTINUOUS),
    ('cat', Pipeline([('impute', SimpleImputer(strategy='most_frequent')),
                      ('onehot', OneHotEncoder(handle_unknown='ignore'))]), CATEGORICAL),
])

models = {
    'Logistic Regression': (LogisticRegression(max_iter=3000, random_state=SEED),
                            {'model__C': [0.01, 0.1, 1, 10]}),
    'SVM RBF': (SVC(kernel='rbf', probability=True, random_state=SEED),
                {'model__C': [0.1, 1, 10], 'model__gamma': ['scale', 0.01, 0.1]}),
    'Random Forest': (RandomForestClassifier(random_state=SEED, n_jobs=1),
                       {'model__n_estimators': [100, 300], 'model__max_depth': [None, 3, 5],
                        'model__min_samples_leaf': [1, 3, 5]}),
    'Extra Trees': (ExtraTreesClassifier(random_state=SEED, n_jobs=1),
                     {'model__n_estimators': [100, 300], 'model__max_depth': [None, 3, 5],
                      'model__min_samples_leaf': [1, 3, 5]}),
}
try:
    from xgboost import XGBClassifier
    models['XGBoost'] = (XGBClassifier(random_state=SEED, eval_metric='logloss', n_jobs=1),
                         {'model__n_estimators': [100, 250], 'model__max_depth': [2, 3],
                          'model__learning_rate': [0.03, 0.1]})
except ImportError:
    print('XGBoost not installed; skipping.')
try:
    from catboost import CatBoostClassifier
    models['CatBoost'] = (CatBoostClassifier(random_seed=SEED, verbose=False, thread_count=1,
                                             allow_writing_files=False),
                           {'model__iterations': [150, 300], 'model__depth': [3, 5],
                            'model__learning_rate': [0.03, 0.1]})
except ImportError:
    print('CatBoost not installed; skipping.')
try:
    from lightgbm import LGBMClassifier
    models['LightGBM'] = (LGBMClassifier(random_state=SEED, n_jobs=1, verbosity=-1),
                          {'model__n_estimators': [100, 200], 'model__num_leaves': [7, 15],
                           'model__learning_rate': [0.03, 0.1], 'model__min_child_samples': [10, 20]})
except ImportError:
    print('LightGBM not installed; skipping.')

frame = load_raw_dataframe()
X = frame.drop(columns='target')
y = frame['target'].astype(int)
assert len(frame) == 303 and set(y.unique()) == {0, 1}, 'Check source dataset and target labels.'
print('Records:', len(frame), '| Positive cases:', int(y.sum()))

outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
rows = []
predictions = []
for name, (estimator, grid) in models.items():
    print(f'\nEvaluating {name} ...', flush=True)
    for fold, (tr, te) in enumerate(outer.split(X, y), start=1):
        inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED + fold)
        pipeline = Pipeline([('preprocess', preprocess), ('model', estimator)])
        search = RandomizedSearchCV(pipeline, grid, n_iter=8, scoring='roc_auc', cv=inner,
                                    random_state=SEED + fold, n_jobs=1, refit=True,
                                    error_score='raise')
        search.fit(X.iloc[tr], y.iloc[tr])
        proba = search.predict_proba(X.iloc[te])[:, 1]
        pred = (proba >= 0.5).astype(int)  # Prespecified exploratory threshold
        truth = y.iloc[te].to_numpy()
        tn, fp, fn, tp = confusion_matrix(truth, pred, labels=[0, 1]).ravel()
        rows.append(dict(model=name, fold=fold, roc_auc=roc_auc_score(truth, proba),
                         pr_auc=average_precision_score(truth, proba),
                         accuracy=accuracy_score(truth, pred),
                         balanced_accuracy=balanced_accuracy_score(truth, pred),
                         precision=precision_score(truth, pred, zero_division=0),
                         sensitivity=recall_score(truth, pred),
                         specificity=tn/(tn+fp) if (tn+fp)>0 else np.nan,
                         f1=f1_score(truth, pred), brier=brier_score_loss(truth, proba),
                         false_negatives=int(fn), false_positives=int(fp)))
        predictions.extend(dict(model=name, fold=fold, original_row=int(i),
                                y_true=int(t), probability=float(p))
                           for i, t, p in zip(X.index[te], truth, proba))
        print(f'  fold {fold}/5 AUC={rows[-1]["roc_auc"]:.3f}', flush=True)

folds = pd.DataFrame(rows)
folds.to_csv(OUTPUT / 'fold_metrics.csv', index=False)
pd.DataFrame(predictions).to_csv(OUTPUT / 'out_of_fold_predictions.csv', index=False)
metrics = ['roc_auc', 'pr_auc', 'accuracy', 'balanced_accuracy', 'precision',
           'sensitivity', 'specificity', 'f1', 'brier']
summary = folds.groupby('model')[metrics].agg(['mean', 'std'])
summary.columns = [f'{m}_{stat}' for m, stat in summary.columns]
summary = summary.sort_values('roc_auc_mean', ascending=False)
summary.to_csv(OUTPUT / 'model_comparison.csv')
print('\nModel comparison (outer-fold means, exploratory):')
print(summary[['roc_auc_mean', 'sensitivity_mean', 'f1_mean', 'brier_mean']].round(3))
plotdata = summary.sort_values('roc_auc_mean')
fig, ax = plt.subplots(figsize=(9, 5))
ax.barh(plotdata.index, plotdata['roc_auc_mean'], xerr=plotdata['roc_auc_std'], capsize=3)
ax.set(xlabel='Mean outer-fold ROC-AUC (error bars: fold SD)', title='Nested CV Model Comparison', xlim=(0, 1))
fig.tight_layout()
fig.savefig(OUTPUT / 'roc_auc_comparison.png', dpi=200)
plt.close(fig)
(OUTPUT / 'experiment_info.json').write_text(json.dumps({
    'dataset': 'UCI Cleveland', 'samples': len(X), 'seed': SEED,
    'outer_cv': '5-fold stratified', 'inner_cv': '3-fold stratified',
    'hyperparameter_search': 'randomized 8 candidates per model per outer fold',
    'threshold': 0.5, 'note': 'Not external validation; no clinical deployment.'}, indent=2))
print('\nSaved results in:', OUTPUT.resolve())

# Research model organization patch

This is an **additive, research-only refactor**, not a new experiment or a trained model.
It was generated from the uploaded audit ZIP and tested against the archived
`src/research_benchmark.py` model declarations. All seven estimator parameters,
parameter grids, and ordering matched exactly in a local configuration test.

## Install in your Xray-Project root (Windows PowerShell)

1. Commit or back up current changes first (`git status`, then commit as desired).
2. Extract `research_model_organization_patch.zip` into the project root, preserving folders.
   It adds `src/models/research/` and **replaces only** `src/research_benchmark.py`.
   It does not overwrite `src/models/logistic_regression.py`, `random_forest.py`, or `xgboost_model.py`.
3. Run `python -m compileall -q src/models/research src/research_benchmark.py`.
4. From your virtual environment, run:

   `python -c "from src.models.research.registry import get_models; print(list(get_models()))"`

   Expected: all seven model names in the prior benchmark order.

5. Review `git diff -- src/research_benchmark.py` and `git status`.
6. Commit the code organization change. **Do not overwrite your archived results just to check this refactor.**

## Why research/ is a subfolder

The three existing `src/models/*.py` scripts are legacy stand-alone training/
reporting programs, some still requiring fixes to fit preprocessing *inside*
CV. The seven files under `src/models/research/` are clean **configurations**
for the already validated nested-CV benchmark. Keeping those separate avoids
accidentally changing app behavior or silently mixing evaluation protocols.

The benchmark still uses its original `preprocess` and `RandomizedSearchCV`
code, so this patch does not change how evaluation is performed.

This is a code-structure check only. Full numerical reproduction requires
the same input data, environment and versions; no performance results were
recomputed during patch generation.

# AGENTS.md — CardioLens AI Workspace Rules

These rules are persistent and mandatory for all agents, scripts, and contributors operating in this repository (`Xray-Project` / CardioLens AI).

## 1. Scientific Integrity & Leakage Prevention

1. **Zero Data Leakage**: Fit all imputation, scaling, encoding, feature selection, calibration, threshold analysis, and hyperparameter tuning strictly on permitted training folds/data. Never fit any transformer on pooled data, validation folds, or external hospital cohorts.
2. **External Cohort Independence**: `data/external/processed.hungarian.data`, `processed.switzerland.data`, and `processed.va.data` are strictly evaluation-only. Never use external hospital records to fit models, imputers, scalers, or calibrators. Any feature-subset or masking analysis informed by prior inspection of external missingness must be explicitly labeled **exploratory** (not independent confirmatory validation).
3. **Immutable Raw Data & Prior Valid Results**: Never overwrite `data/heart_cleveland.csv`, `data/external/*`, or existing validated outputs under `results/` (`research_benchmark`, `ensemble_experiment`, `external_validation`, `feature_ablation`, `missingness_robustness`, `zero_correction`, `external_statistics`, `explainability`) or `paper/tables/`, `paper/figures/`, `paper/manuscript.md`. New experiments must write to new versioned directories or additive files unless explicitly instructed otherwise.
4. **No Fabricated Claims**: Never fabricate model metrics, p-values, confidence intervals, citations, DOIs, or clinical claims. All numbers displayed in the website, API, or manuscript must trace directly to serialized experiment artifacts or verified source files.
5. **Exploratory vs. Confirmatory Discipline**: Maintain transparent reporting aligned with TRIPOD+AI. Clearly note small-sample limitations (e.g., Switzerland has only 8 disease-negative records out of 123), historical cohort bias (1988 Cleveland data, ~67% male), and non-causal interpretability limits.

## 2. Clinical & Ethical Safety Guardrails

1. **Educational Research Prototype Only**: Every prediction UI, API response, README, and manuscript section must prominently disclose that CardioLens AI is an educational research prototype and **not** a clinically validated diagnostic system.
2. **No Synthetic Data Masquerading as Real**: Never present synthetic demo inputs or simulated cases as real patient records or real validation metrics. Label any preset/synthetic patient vignette clearly as a synthetic/educational example (or clearly attribute curated UCI anonymized vignette cases if used).
3. **No External Data Transmission**: Never transmit patient clinical inputs, model artifacts, or secrets to external APIs or third-party telemetry services. Inference and SHAP computation must run locally.

## 3. Software Engineering & Reproducibility Standards

1. **Reuse Existing Validated Code**: Reuse `src/data_loader.py`, `src/models/research/`, `src/external_validation.py`, and existing result schemas wherever scientifically valid. Do not rewrite working research modules unnecessarily.
2. **No Runtime Training on Inference**: The FastAPI inference backend and Next.js website must **never** train models on request or at server startup. All models, preprocessors, calibrators, and SHAP explainers must be loaded from pre-trained, versioned, checksum-verified artifacts generated offline.
3. **No Hardcoded Metrics in Frontend**: Frontend visualizations, benchmark tables, calibration curves, and subgroup audits must fetch structured JSON/CSV-derived responses from the backend API (or verified generated build artifacts directly backed by `results/`), never hardcoded mock numbers.
4. **Deterministic Seeds & Configs**: Pin random seeds (`SEED = 42` by default) and store full experiment configuration metadata (`experiment_info.json` / `manifest.json`) alongside outputs.
5. **Security & OS Integrity**: Never disable OS security features, bypass sandboxes, or install unnecessary paid/bloated dependencies.
6. **UI/UX Accessibility**: Support responsive layouts, keyboard navigation, semantic ARIA attributes, readable contrast, and `prefers-reduced-motion` across all GSAP ScrollTrigger and Motion animations.

## 4. Phase Gate Protocol

After completing each major phase:
1. Summarize all files created or changed.
2. Execute relevant automated tests (`pytest`, API contract checks, frontend build/typecheck, Playwright E2E where applicable).
3. Report exact observed test results and any errors honestly.
4. Update `RESEARCH_LOG.md` and `TASKS.md` (and other docs if scope/architecture changed).
5. Identify unresolved issues or environment blockers.
6. **Stop** and wait for user review before starting the next major phase.

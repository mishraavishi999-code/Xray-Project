"""Export complete versioned serving artifacts (`All13`, `Shared9`, `sigmoid`-calibrated).

Run from repository root:
    python -m src.export_api_artifacts

Trains strictly on UCI Cleveland (n = 303). Reuses `artifacts/benchmark_v2/`
for the 9 `All13` pipelines and fits `Shared9` + `sigmoid` calibrated models
strictly within Cleveland, saving SHA-256 verified bundles to `artifacts/api_v1/`.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold

from src.benchmark_v2 import (
    ARTIFACTS_DIR as BENCHMARK_ARTIFACTS_DIR,
    SEED,
    sha256_file,
    tune_and_fit_spec,
)
from src.cross_cohort_v2 import (
    SHARED9_FEATURES,
    _fit_subset_pipeline,
    _fit_subset_soft_voting,
)
from src.data_loader import load_raw_dataframe
from src.explainability_v2 import SHAP_SUPPORTED_SLUGS
from src.models.benchmark_registry import (
    ALL_CLINICAL_FEATURES,
    FEATURE_SCHEMA,
    get_benchmark_registry,
)

ROOT = Path(__file__).resolve().parents[1]
API_ARTIFACTS_DIR = ROOT / "artifacts" / "api_v1"
MODEL_VERSION = "v2.0.0"

CALIBRATION_STATUS_ALL13 = {
    "dummy_classifier": "prior_baseline",
    "logistic_regression": "uncalibrated_native_logit",
    "random_forest": "uncalibrated",
    "support_vector_machine": "built_in_platt_svc",
    "k_nearest_neighbors": "uncalibrated",
    "gradient_boosting": "uncalibrated",
    "xgboost": "uncalibrated",
    "mlp_classifier": "uncalibrated",
    "soft_voting_calibrated": "sigmoid_calibrated_ensemble",
}


def export_api_artifacts() -> dict[str, Any]:
    API_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    cleveland = load_raw_dataframe().reset_index(drop=True)
    X = cleveland[ALL_CLINICAL_FEATURES].copy()
    y = cleveland["target"].astype(int).copy()

    # Copy Cleveland linear reference for LinearExplainer
    ref_src = BENCHMARK_ARTIFACTS_DIR / "cleveland_linear_reference.joblib"
    ref_dst = API_ARTIFACTS_DIR / "cleveland_linear_reference.joblib"
    if ref_src.is_file():
        shutil.copy2(ref_src, ref_dst)
    else:
        joblib.dump(X, ref_dst)

    bench_manifest = json.loads((BENCHMARK_ARTIFACTS_DIR / "manifest.json").read_text(encoding="utf-8"))
    registry = {s.slug: s for s in get_benchmark_registry(seed=SEED)}
    ens_bases = [registry[s] for s in ("logistic_regression", "random_forest", "support_vector_machine", "xgboost")]

    models_out: list[dict[str, Any]] = []

    # 1. Include all 9 All13 pipelines from benchmark_v2
    for entry in bench_manifest["models"]:
        slug = entry["slug"]
        dst_dir = API_ARTIFACTS_DIR / slug
        dst_dir.mkdir(parents=True, exist_ok=True)
        src_pipe = ROOT / entry["artifact_path"]
        dst_pipe = dst_dir / "pipeline.joblib"
        shutil.copy2(src_pipe, dst_pipe)

        meta = {
            "model_id": slug,
            "base_slug": slug,
            "name": entry["name"],
            "version": MODEL_VERSION,
            "family": entry["family"],
            "feature_set": "All13",
            "feature_names": ALL_CLINICAL_FEATURES,
            "calibration_status": CALIBRATION_STATUS_ALL13.get(slug, "uncalibrated"),
            "calibration_method": "sigmoid" if slug == "soft_voting_calibrated" else None,
            "explainer_supported": slug in SHAP_SUPPORTED_SLUGS,
            "description": entry["description"],
            "training_cohort": "UCI Cleveland",
            "training_samples": len(X),
            "internal_cv_roc_auc_mean": entry["internal_cv_roc_auc_mean"],
            "internal_cv_brier_mean": entry["internal_cv_brier_mean"],
            "artifact_path": str(dst_pipe.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(dst_pipe),
            "disclaimer": "Educational research prototype only; not clinically validated.",
        }
        (dst_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        models_out.append(meta)

    # 2. Export Shared9 reduced-feature pipelines (Cleveland-only fit)
    shared9_targets = [
        ("logistic_regression", "Logistic Regression (Shared9)"),
        ("random_forest", "Random Forest (Shared9)"),
        ("xgboost", "XGBoost (Shared9)"),
        ("soft_voting_calibrated", "Soft Voting Calibrated (Shared9)"),
    ]
    for base_slug, display_name in shared9_targets:
        model_id = f"{base_slug}_shared9"
        print(f"[API Artifacts] Fitting {model_id} on Cleveland (Shared9) ...", flush=True)
        if base_slug == "soft_voting_calibrated":
            pipe = _fit_subset_soft_voting(ens_bases, SHARED9_FEATURES, X, y, SEED)
            family = "calibrated_ensemble"
            cal_status = "sigmoid_calibrated_ensemble"
        else:
            spec = registry[base_slug]
            pipe = _fit_subset_pipeline(spec, SHARED9_FEATURES, X, y, SEED)
            family = spec.family
            cal_status = CALIBRATION_STATUS_ALL13.get(base_slug, "uncalibrated")

        dst_dir = API_ARTIFACTS_DIR / model_id
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst_pipe = dst_dir / "pipeline.joblib"
        joblib.dump(pipe, dst_pipe)

        meta = {
            "model_id": model_id,
            "base_slug": base_slug,
            "name": display_name,
            "version": MODEL_VERSION,
            "family": family,
            "feature_set": "Shared9",
            "feature_names": SHARED9_FEATURES,
            "calibration_status": cal_status,
            "calibration_method": "sigmoid" if base_slug == "soft_voting_calibrated" else None,
            "explainer_supported": base_slug in SHAP_SUPPORTED_SLUGS,
            "description": f"Reduced 9-feature variant excluding ca, thal, slope, and fbs ({display_name}).",
            "training_cohort": "UCI Cleveland",
            "training_samples": len(X),
            "internal_cv_roc_auc_mean": None,
            "internal_cv_brier_mean": None,
            "artifact_path": str(dst_pipe.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(dst_pipe),
            "disclaimer": "Educational research prototype only; not clinically validated.",
        }
        (dst_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        models_out.append(meta)

    # 3. Export Sigmoid-calibrated All13 variants (3-fold CV inside Cleveland)
    cal_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    for base_slug in ("logistic_regression", "random_forest", "xgboost"):
        model_id = f"{base_slug}_sigmoid"
        print(f"[API Artifacts] Fitting {model_id} (inner 3-fold sigmoid calibration) ...", flush=True)
        base_pipe = joblib.load(API_ARTIFACTS_DIR / base_slug / "pipeline.joblib")
        cal_pipe = CalibratedClassifierCV(estimator=clone(base_pipe), method="sigmoid", cv=cal_cv)
        cal_pipe.fit(X, y)

        dst_dir = API_ARTIFACTS_DIR / model_id
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst_pipe = dst_dir / "pipeline.joblib"
        joblib.dump(cal_pipe, dst_pipe)

        spec = registry[base_slug]
        meta = {
            "model_id": model_id,
            "base_slug": base_slug,
            "name": f"{spec.name} (Sigmoid Calibrated)",
            "version": MODEL_VERSION,
            "family": spec.family,
            "feature_set": "All13",
            "feature_names": ALL_CLINICAL_FEATURES,
            "calibration_status": "sigmoid_cv3_cleveland",
            "calibration_method": "sigmoid",
            "explainer_supported": False,  # CalibratedClassifierCV ensemble wrapper uses explicit unavailable status
            "description": f"3-fold inner-CV Platt/sigmoid calibrated {spec.name} fitted strictly on Cleveland.",
            "training_cohort": "UCI Cleveland",
            "training_samples": len(X),
            "internal_cv_roc_auc_mean": None,
            "internal_cv_brier_mean": None,
            "artifact_path": str(dst_pipe.relative_to(ROOT)).replace("\\", "/"),
            "sha256": sha256_file(dst_pipe),
            "disclaimer": "Educational research prototype only; not clinically validated.",
        }
        (dst_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        models_out.append(meta)

    manifest = {
        "schema_version": "api_v1.0",
        "model_version": MODEL_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "training_cohort": "UCI Cleveland",
        "training_samples": len(X),
        "default_threshold": 0.5,
        "feature_sets": {
            "All13": ALL_CLINICAL_FEATURES,
            "Shared9": SHARED9_FEATURES,
        },
        "feature_schema": FEATURE_SCHEMA,
        "models": models_out,
        "disclaimer": "Educational research prototype only; not clinically validated.",
    }
    (API_ARTIFACTS_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Exported {len(models_out)} trusted serving artifacts to: {API_ARTIFACTS_DIR}")
    return manifest


if __name__ == "__main__":
    export_api_artifacts()

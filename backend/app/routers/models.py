"""Model registry and clinical schema endpoints."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from src.models.benchmark_registry import ALL_CLINICAL_FEATURES, FEATURE_SCHEMA

router = APIRouter(prefix="/api", tags=["Models & Schema"])


@router.get("/models")
def list_models(request: Request) -> dict:
    store = request.app.state.artifact_store
    settings = request.app.state.settings
    models = store.list_models()
    return {
        "count": len(models),
        "default_model_id": settings.default_model_id,
        "models": models,
        "disclaimer": settings.disclaimer,
    }


@router.get("/models/{model_id}")
def get_model_detail(model_id: str, request: Request) -> dict:
    store = request.app.state.artifact_store
    settings = request.app.state.settings
    try:
        artifact = store.get_model(model_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found.") from exc
    return {
        "model": artifact.metadata,
        "disclaimer": settings.disclaimer,
    }


@router.get("/schema")
def get_clinical_schema(request: Request) -> dict:
    settings = request.app.state.settings
    store = request.app.state.artifact_store
    return {
        "all_features": ALL_CLINICAL_FEATURES,
        "feature_sets": store.manifest.get("feature_sets", {}),
        "features": FEATURE_SCHEMA,
        "silent_zero_replacement": False,
        "disclaimer": settings.disclaimer,
    }

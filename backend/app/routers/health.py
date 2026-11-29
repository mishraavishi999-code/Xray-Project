"""Health check router."""
from __future__ import annotations

from fastapi import APIRouter, Request

router = APIRouter(prefix="/api", tags=["System"])


@router.get("/health")
def health_check(request: Request) -> dict:
    store = request.app.state.artifact_store
    settings = request.app.state.settings
    return {
        "status": "ok" if store.loaded else "degraded",
        "app_name": settings.app_name,
        "version": settings.app_version,
        "loaded_models_count": len(store.artifacts),
        "runtime_training_enabled": False,
        "disclaimer": settings.disclaimer,
    }

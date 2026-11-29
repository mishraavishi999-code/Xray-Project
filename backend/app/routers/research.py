"""Read-only research results, manifest, manuscript, and aggregate download endpoints."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse

router = APIRouter(prefix="/api", tags=["Research Evidence & Demo Cases"])


@router.get("/research/manifest")
def research_manifest(request: Request) -> dict:
    return request.app.state.research_service.get_manifest()


@router.get("/research/manuscript")
def research_manuscript(request: Request) -> dict:
    return request.app.state.research_service.get_manuscript()


@router.get("/research/summary")
def research_summary(request: Request) -> dict:
    return request.app.state.research_service.get_summary()


@router.get("/research/metrics")
def research_metrics(request: Request) -> dict:
    return request.app.state.research_service.get_metrics()


@router.get("/research/external-validation")
def research_external_validation(request: Request) -> dict:
    return request.app.state.research_service.get_external_validation()


@router.get("/research/ablation")
def research_ablation(request: Request) -> dict:
    return request.app.state.research_service.get_ablation()


@router.get("/research/calibration")
def research_calibration(request: Request) -> dict:
    return request.app.state.research_service.get_calibration()


@router.get("/research/figures")
def research_figures(request: Request) -> dict:
    return request.app.state.research_service.list_figures()


@router.get("/research/figures/{group}/{filename}")
def get_research_figure(group: str, filename: str, request: Request) -> FileResponse:
    try:
        path = request.app.state.research_service.resolve_figure_path(group, filename)
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    media_type = "image/svg+xml" if path.suffix.lower() == ".svg" else "image/png"
    return FileResponse(path, media_type=media_type)


@router.get("/research/download/{artifact_id}")
def download_aggregate_artifact(artifact_id: str, request: Request) -> FileResponse:
    try:
        path, filename, media_type = request.app.state.research_service.resolve_download_artifact(artifact_id)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return FileResponse(path, media_type=media_type, filename=filename)


@router.get("/demo-cases")
def demo_cases(request: Request) -> dict:
    return request.app.state.research_service.get_demo_cases()

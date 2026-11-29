"""Prediction and local explainability endpoints."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from backend.app.schemas import (
    CompareRequest,
    CompareResponse,
    ExplainResponse,
    PredictRequest,
    PredictResponse,
)
from backend.app.services.clinical_validation import ClinicalInputError

router = APIRouter(prefix="/api", tags=["Inference & Explainability"])


@router.post("/predict", response_model=PredictResponse)
def predict_risk(payload: PredictRequest, request: Request) -> dict:
    service = request.app.state.inference_service
    try:
        return service.predict(
            clinical_input=payload.features.model_dump(),
            model_id=payload.model_id,
            threshold=payload.classification_threshold,
            treat_implausible_zeros_as_missing=payload.treat_implausible_zeros_as_missing,
            include_explanation=False,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Unavailable model_id: {payload.model_id}") from exc
    except (ClinicalInputError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/predict/compare", response_model=CompareResponse)
def compare_models(payload: CompareRequest, request: Request) -> dict:
    service = request.app.state.inference_service
    try:
        return service.compare_predictions(
            clinical_input=payload.features.model_dump(),
            model_ids=payload.model_ids,
            threshold=payload.classification_threshold,
            treat_implausible_zeros_as_missing=payload.treat_implausible_zeros_as_missing,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Unavailable model_id in comparison list: {exc}") from exc
    except (ClinicalInputError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/explain", response_model=ExplainResponse)
def explain_prediction(payload: PredictRequest, request: Request) -> dict:
    service = request.app.state.inference_service
    try:
        return service.explain(
            clinical_input=payload.features.model_dump(),
            model_id=payload.model_id,
            threshold=payload.classification_threshold,
            treat_implausible_zeros_as_missing=payload.treat_implausible_zeros_as_missing,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Unavailable model_id: {payload.model_id}") from exc
    except (ClinicalInputError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

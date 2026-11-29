"""Strict Pydantic v2 schemas for CardioLens AI clinical inference and research endpoints."""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class ClinicalFeaturesInput(BaseModel):
    """Clinical inputs adhering strictly to UCI Heart Disease schema (missing values remain null)."""

    model_config = ConfigDict(extra="forbid")

    age: Optional[float] = Field(default=None, ge=18.0, le=120.0, description="Age in years [18, 120]")
    sex: Optional[Literal[0, 1]] = Field(default=None, description="Recorded sex (0=Female, 1=Male)")
    cp: Optional[Literal[1, 2, 3, 4]] = Field(
        default=None,
        description="Chest pain type (1=Typical, 2=Atypical, 3=Non-anginal, 4=Asymptomatic)",
    )
    trestbps: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=260.0,
        description="Resting blood pressure (mm Hg); 0 triggers implausible-zero warning/reclassification",
    )
    chol: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=700.0,
        description="Serum cholesterol (mg/dl); 0 triggers implausible-zero warning/reclassification",
    )
    fbs: Optional[Literal[0, 1]] = Field(default=None, description="Fasting blood sugar > 120 mg/dl (0=No, 1=Yes)")
    restecg: Optional[Literal[0, 1, 2]] = Field(
        default=None,
        description="Resting ECG (0=Normal, 1=ST-T abnormality, 2=LV hypertrophy)",
    )
    thalach: Optional[float] = Field(default=None, ge=40.0, le=240.0, description="Max heart rate achieved (bpm)")
    exang: Optional[Literal[0, 1]] = Field(default=None, description="Exercise-induced angina (0=No, 1=Yes)")
    oldpeak: Optional[float] = Field(default=None, ge=-5.0, le=10.0, description="ST depression induced by exercise")
    slope: Optional[Literal[1, 2, 3]] = Field(
        default=None,
        description="Peak exercise ST slope (1=Upsloping, 2=Flat, 3=Downsloping)",
    )
    ca: Optional[Literal[0, 1, 2, 3]] = Field(
        default=None,
        description="Major vessels colored by fluoroscopy (0-3)",
    )
    thal: Optional[Literal[3, 6, 7]] = Field(
        default=None,
        description="Thalassemia stress test (3=Normal, 6=Fixed defect, 7=Reversible defect)",
    )


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    features: ClinicalFeaturesInput
    model_id: Optional[str] = Field(default=None, description="Serving artifact identifier from /api/models")
    classification_threshold: float = Field(
        default=0.5,
        gt=0.0,
        lt=1.0,
        description="Decision threshold (prespecified reference = 0.50)",
    )
    treat_implausible_zeros_as_missing: bool = Field(
        default=True,
        description="Reclassify physiologically implausible chol=0 and trestbps=0 as missing (NaN)",
    )


class CompareRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    features: ClinicalFeaturesInput
    model_ids: Optional[list[str]] = Field(default=None, min_length=1, max_length=16)
    classification_threshold: float = Field(default=0.5, gt=0.0, lt=1.0)
    treat_implausible_zeros_as_missing: bool = Field(default=True)


class MissingFeaturesInfo(BaseModel):
    missing_input_fields: list[str]
    imputed_by_pipeline: list[str]
    ignored_by_reduced_feature_model: list[str]
    zero_corrected_to_missing: list[str]
    silent_zero_replacement: bool


class ExplanationAvailability(BaseModel):
    available: bool
    status: Literal["available", "unavailable"]
    method: Optional[str] = None
    scale: Optional[str] = None
    reason: Optional[str] = None


class FeatureContribution(BaseModel):
    feature: str
    raw_value: Optional[float]
    is_missing: bool
    contribution: float
    abs_contribution: float
    direction: Literal["increases_risk", "decreases_risk", "neutral"]


class ExplanationDetail(BaseModel):
    available: bool
    status: Literal["available", "unavailable"]
    method: Optional[str] = None
    scale: Optional[str] = None
    reference_distribution: Optional[str] = None
    reason: Optional[str] = None
    base_value: Optional[float] = None
    raw_model_output: Optional[float] = None
    additivity_check_abs_diff: Optional[float] = None
    contributions: list[FeatureContribution]
    caveat: str


class PredictResponse(BaseModel):
    model_id: str
    model_name: str
    model_version: str
    feature_configuration: str
    features_used: list[str]
    predicted_class: Literal[0, 1]
    predicted_label: str
    estimated_probability: float
    calibration_status: str
    classification_threshold: float
    input_validation_warnings: list[str]
    missing_features_info: MissingFeaturesInfo
    explanation_availability: ExplanationAvailability
    disclaimer: str


class ExplainResponse(PredictResponse):
    explanation: ExplanationDetail


class CompareResponse(BaseModel):
    comparisons: list[PredictResponse]
    summary: dict[str, Any]
    disclaimer: str

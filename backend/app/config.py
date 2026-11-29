"""Environment-based configuration for the CardioLens AI backend."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    app_name: str = "CardioLens AI Research API"
    app_version: str = "2.0.0"
    artifacts_dir: Path = field(
        default_factory=lambda: Path(os.getenv("CARDIOLENS_ARTIFACTS_DIR", str(ROOT_DIR / "artifacts" / "api_v1"))).resolve()
    )
    results_dir: Path = field(
        default_factory=lambda: Path(os.getenv("CARDIOLENS_RESULTS_DIR", str(ROOT_DIR / "results"))).resolve()
    )
    cors_origins: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            o.strip()
            for o in os.getenv("CARDIOLENS_CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",")
            if o.strip()
        )
    )
    default_threshold: float = float(os.getenv("CARDIOLENS_DEFAULT_THRESHOLD", "0.5"))
    default_model_id: str = os.getenv("CARDIOLENS_DEFAULT_MODEL_ID", "soft_voting_calibrated")
    max_request_bytes: int = int(os.getenv("CARDIOLENS_MAX_REQUEST_BYTES", "65536"))
    log_level: str = os.getenv("CARDIOLENS_LOG_LEVEL", "INFO")
    disclaimer: str = (
        "CardioLens AI is an educational research prototype trained on historical "
        "1988 UCI Cleveland data (n=303). It is NOT clinically validated and must "
        "never be used for medical diagnosis or patient care."
    )


def get_settings() -> Settings:
    return Settings()

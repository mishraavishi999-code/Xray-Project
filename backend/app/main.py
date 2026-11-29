"""CardioLens AI FastAPI application entrypoint."""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.config import Settings, get_settings
from backend.app.routers import health, models, predict, research
from backend.app.services.artifact_store import TrustedArtifactStore
from backend.app.services.inference_service import InferenceService
from backend.app.services.research_service import ResearchDataService

logger = logging.getLogger("cardiolens.api")


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()
    logging.basicConfig(level=getattr(logging, cfg.log_level.upper(), logging.INFO))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        store = TrustedArtifactStore(cfg.artifacts_dir)
        store.load_all()
        app.state.settings = cfg
        app.state.artifact_store = store
        app.state.inference_service = InferenceService(store, cfg)
        app.state.research_service = ResearchDataService(cfg)
        logger.info("Loaded %d verified artifacts from %s", len(store.artifacts), cfg.artifacts_dir)
        yield

    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description=(
            "Research-backed, explainable cardiovascular classification demonstration API. "
            "Serves pre-trained, checksum-verified UCI Cleveland artifacts and serialized "
            "cross-hospital research results. Educational research prototype only."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Accept"],
    )

    @app.middleware("http")
    async def non_pii_access_log(request: Request, call_next):
        content_length = request.headers.get("content-length")
        if content_length is not None:
            try:
                if int(content_length) > cfg.max_request_bytes:
                    return JSONResponse(
                        status_code=413,
                        content={
                            "error": "payload_too_large",
                            "message": f"Request body exceeds maximum allowed size of {cfg.max_request_bytes} bytes.",
                            "disclaimer": cfg.disclaimer,
                        },
                    )
            except ValueError:
                pass
        t0 = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        if request.url.path.startswith("/api/predict") or request.url.path == "/api/explain":
            response.headers.setdefault("Cache-Control", "no-store")
        # Never log request bodies or patient clinical values
        logger.info("%s %s -> %d (%.2f ms)", request.method, request.url.path, response.status_code, elapsed_ms)
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        return JSONResponse(
            status_code=422,
            content={
                "error": "validation_error",
                "message": "Clinical input or request schema validation failed.",
                "details": exc.errors(),
                "disclaimer": cfg.disclaimer,
            },
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        logger.error("Unhandled error on %s %s: %s", request.method, request.url.path, type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={
                "error": "internal_server_error",
                "message": "An unexpected internal error occurred.",
                "disclaimer": cfg.disclaimer,
            },
        )

    app.include_router(health.router)
    app.include_router(models.router)
    app.include_router(predict.router)
    app.include_router(research.router)
    return app


app = create_app()

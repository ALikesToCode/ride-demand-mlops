"""FastAPI service for online predictions.

The service loads the bundle that ``RIDE_MODEL_DIR`` points at (by default the
``models/production`` symlink the promotion gate maintains). When the gate moves that
symlink, the next request loads the new version, so a promotion needs no restart.
"""

from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request, Response, status
from fastapi.responses import JSONResponse

from ride_demand import __version__
from ride_demand.config import Settings
from ride_demand.explain import Explainer, per_row
from ride_demand.model_store import BundleError, ModelBundle, load_bundle
from ride_demand.schemas import (
    Contribution,
    ExplainResponse,
    Explanation,
    HealthResponse,
    ModelInfo,
    Prediction,
    PredictRequest,
    PredictResponse,
    ReadyResponse,
)

logger = logging.getLogger("ride_demand.service")

# SHAP is far slower than a prediction; keep explanation requests small.
MAX_EXPLAIN_INSTANCES = 100

_WARMUP = pd.DataFrame(
    [
        {
            "timestamp": pd.Timestamp("2012-01-02 08:00"),
            "holiday": False,
            "weathersit": 1,
            "temp": 0.3,
            "atemp": 0.3,
            "hum": 0.5,
            "windspeed": 0.1,
            "cnt_lag_24h": 100,
            "cnt_lag_168h": 100,
        }
    ]
)


class ModelHolder:
    """Holds the loaded bundle and reloads it when the model directory changes target."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        self._lock = threading.Lock()
        self._bundle: ModelBundle | None = None
        self._loaded_from: str | None = None
        self._explainer: Explainer | None = None
        self.error: str | None = None

    @property
    def version(self) -> str | None:
        return self._bundle.version if self._bundle else None

    def explainer(self, bundle: ModelBundle) -> Explainer:
        explainer = self._explainer
        if explainer is not None and explainer.version == bundle.version:
            return explainer
        with self._lock:
            if self._explainer is None or self._explainer.version != bundle.version:
                self._explainer = Explainer(bundle)
            return self._explainer

    def get(self) -> ModelBundle | None:
        target = os.path.realpath(self.model_dir)
        if self._bundle is not None and target == self._loaded_from:
            return self._bundle
        with self._lock:
            if self._bundle is not None and target == self._loaded_from:
                return self._bundle
            try:
                bundle = load_bundle(Path(target))
                # The first predict call pays one-off setup costs; pay them before reporting
                # ready rather than on a live request.
                bundle.predict(_WARMUP)
            except (BundleError, OSError, ValueError) as exc:
                self.error = f"model not loaded from {self.model_dir}: {exc}"
                if self._bundle is None:
                    logger.warning("model unavailable", extra={"error": self.error})
                    return None
                # Keep serving the last good model if the new target is broken.
                logger.error("model reload failed", extra={"error": self.error})
                return self._bundle
            previous = self.version
            self._bundle, self._loaded_from, self.error = bundle, target, None
            logger.info(
                "model loaded",
                extra={"model_version": bundle.version, "previous_version": previous},
            )
            return bundle


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    holder = ModelHolder(settings.model_dir)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        holder.get()
        yield

    app = FastAPI(
        title="Ride demand forecaster",
        version=__version__,
        description="Hourly bike-share demand predictions. Every response names the model version.",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def observe(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            logger.exception(
                "unhandled error",
                extra={"request_id": request_id, "path": request.url.path},
            )
            response = JSONResponse(
                {"detail": "internal error", "request_id": request_id},
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Model-Version"] = holder.version or "none"
        logger.info(
            "request",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "duration_ms": round((time.perf_counter() - started) * 1000, 2),
                "model_version": holder.version,
            },
        )
        return response

    def require_model() -> ModelBundle:
        bundle = holder.get()
        if bundle is None:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detail=holder.error)
        return bundle

    @app.get("/health", response_model=HealthResponse, tags=["ops"])
    def health() -> HealthResponse:
        """Liveness: the process is up. Does not require a model."""
        return HealthResponse(status="ok", model_version=holder.version)

    @app.get(
        "/ready",
        response_model=ReadyResponse,
        tags=["ops"],
        responses={503: {"model": ReadyResponse}},
    )
    def ready(response: Response) -> ReadyResponse:
        """Readiness: a model is loaded and can serve predictions."""
        bundle = holder.get()
        if bundle is None:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
            return ReadyResponse(status="not_ready", model_version=None, detail=holder.error)
        return ReadyResponse(status="ready", model_version=bundle.version)

    @app.get("/v1/model", response_model=ModelInfo, tags=["model"])
    def model_info() -> ModelInfo:
        meta = require_model().metadata
        return ModelInfo.model_validate(meta.model_dump())

    @app.post("/v1/predict", response_model=PredictResponse, tags=["model"])
    def predict(body: PredictRequest) -> PredictResponse:
        if len(body.instances) > settings.max_batch_size:
            raise HTTPException(
                status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"at most {settings.max_batch_size} instances per request",
            )
        bundle = require_model()
        rows = pd.DataFrame([item.model_dump() for item in body.instances])
        preds = bundle.predict(rows)
        return PredictResponse(
            model_version=bundle.version,
            predictions=[
                Prediction(timestamp=item.timestamp, predicted_count=round(float(p), 2))
                for item, p in zip(body.instances, preds, strict=True)
            ],
        )

    @app.post("/v1/explain", response_model=ExplainResponse, tags=["model"])
    def explain(
        body: PredictRequest,
        top: int | None = Query(None, ge=1, description="Return only the largest effects."),
    ) -> ExplainResponse:
        """Predictions with SHAP contributions, each shown as a multiplier on the count."""
        limit = min(settings.max_batch_size, MAX_EXPLAIN_INSTANCES)
        if len(body.instances) > limit:
            raise HTTPException(
                status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"at most {limit} instances per explanation request",
            )
        bundle = require_model()
        rows = pd.DataFrame([item.model_dump() for item in body.instances])
        preds = bundle.predict(rows)
        details = per_row(holder.explainer(bundle).explain(rows), top=top)
        return ExplainResponse(
            model_version=bundle.version,
            explanations=[
                Explanation(
                    timestamp=item.timestamp,
                    predicted_count=round(float(p), 2),
                    base_count=d["base_count"],
                    contributions=[Contribution(**c) for c in d["contributions"]],
                )
                for item, p, d in zip(body.instances, preds, details, strict=True)
            ],
        )

    return app

"""CrediScore scoring API (plan section 1, contract 3).

Endpoints: `GET /health`, `GET /model-info`, `POST /predict`,
`POST /predict/batch`, `GET /metrics` (Prometheus), and a demo page on
`/ui` (`/` redirects there). The model is loaded once
at startup (lifespan) by `crediscore.api.service.load_served_model`; if it
cannot be loaded, `/health` answers 503 `{"status": "unavailable",
"model_version": null}` and the scoring endpoints answer 503 with the reason.

Environment:
- `CREDISCORE_MODEL_DIR`: if set, a `train` output directory (`model.joblib`,
  `thresholds.json`), served as version "local";
- else `CREDISCORE_MODEL_URI` (default `models:/crediscore@champion`), loaded
  from the MLflow registry at `MLFLOW_TRACKING_URI`;
- `CREDISCORE_PARAMS` (default `params.yaml`): features and the optional
  threshold override (D9);
- `CREDISCORE_DRIFT_REPORT` (default `reports/drift/latest.json`): drift
  gauges of `/metrics`, re-read at each scrape.

Usage:
    poetry run uvicorn crediscore.api.main:app --host 0.0.0.0 --port 8000

    curl -X POST localhost:8000/predict -H "Content-Type: application/json"
        -d '{"AMT_INCOME_TOTAL": 135000, "EXT_SOURCE_2": 0.3}'
"""

import logging
import math
import os
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, cast

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from crediscore.api.schemas import (
    Application,
    BatchRequest,
    BatchResponse,
    Decision,
    HealthResponse,
    ModelInfo,
    PredictResponse,
    ShapUnit,
    TopFactor,
)
from crediscore.api.service import (
    ModelLoadError,
    Prediction,
    ServedModel,
    load_served_model,
    predict_frame,
)
from crediscore.config import load_params
from crediscore.monitoring.metrics import ApiMetrics

logger = logging.getLogger(__name__)

DEFAULT_MODEL_URI = "models:/crediscore@champion"
DEFAULT_PARAMS = "params.yaml"
DEFAULT_DRIFT_REPORT = "reports/drift/latest.json"
STATIC_DIR = Path(__file__).resolve().parent / "static"  # demo page, /ui

ENDPOINTS = frozenset(
    {"/health", "/model-info", "/predict", "/predict/batch", "/metrics"}
)
PROBA_DECIMALS = 4


def model_ref() -> str:
    """The model to serve: CREDISCORE_MODEL_DIR, else CREDISCORE_MODEL_URI."""
    return os.environ.get("CREDISCORE_MODEL_DIR") or os.environ.get(
        "CREDISCORE_MODEL_URI", DEFAULT_MODEL_URI
    )


def load_from_env() -> ServedModel:
    """Load params and the model named by the environment.

    Raises:
        ModelLoadError: If params or the model cannot be loaded.
    """
    try:
        params = load_params(os.environ.get("CREDISCORE_PARAMS", DEFAULT_PARAMS))
    except Exception as exc:
        raise ModelLoadError(f"params: {type(exc).__name__}: {exc}") from exc
    return load_served_model(model_ref(), params)


def json_safe(value: Any) -> Any:
    """Replace NaN / Infinity (invalid JSON) by their text, recursively."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [json_safe(v) for v in value]
    return value


async def validation_error(_: Request, exc: Exception) -> JSONResponse:
    """422 like FastAPI's, but a rejected NaN / Infinity input stays valid JSON."""
    errors = exc.errors() if isinstance(exc, RequestValidationError) else []
    return JSONResponse(
        status_code=422, content={"detail": json_safe(jsonable_encoder(errors))}
    )


def to_response(served: ServedModel, pred: Prediction) -> PredictResponse:
    """Contract 3 response; proba rounded AFTER the decision was taken."""
    return PredictResponse(
        model_version=served.version,
        proba=round(pred.proba, PROBA_DECIMALS),
        decision=cast(Decision, pred.decision),  # validated by pydantic
        threshold_low=served.low,
        threshold_high=served.high,
        shap_unit=cast(ShapUnit, served.shap_unit),
        top_factors=[TopFactor(**f._asdict()) for f in pred.factors],
    )


def create_app(drift_report: Path | None = None) -> FastAPI:
    """Build the API with its own metrics registry.

    Args:
        drift_report: Drift report of the gauges; default from
            CREDISCORE_DRIFT_REPORT.

    Returns:
        The FastAPI application (the model is loaded at startup).
    """
    report = drift_report or Path(
        os.environ.get("CREDISCORE_DRIFT_REPORT", DEFAULT_DRIFT_REPORT)
    )
    metrics = ApiMetrics(drift_report=report)
    served: dict[str, ServedModel] = {}
    error: dict[str, str] = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        served.clear()
        error.clear()
        try:
            served["model"] = load_from_env()
        except ModelLoadError as exc:
            error["reason"] = str(exc)
            logger.error("model not loaded: %s", exc)
        metrics.set_model_version(served["model"].version if served else None)
        yield

    app = FastAPI(
        title="CrediScore API",
        description="Explainable credit scoring: decision, probability, SHAP factors",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.add_exception_handler(RequestValidationError, validation_error)

    def current() -> ServedModel:
        if "model" not in served:
            reason = error.get("reason", "startup not run")
            raise HTTPException(status_code=503, detail=f"model not loaded: {reason}")
        return served["model"]

    @app.middleware("http")
    async def record(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        path = request.url.path
        endpoint = path if path in ENDPOINTS else "other"
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            metrics.observe_request(endpoint, status, time.perf_counter() - start)

    @app.get("/health", response_model=HealthResponse)
    def health(response: Response) -> HealthResponse:
        if "model" not in served:
            response.status_code = 503
            return HealthResponse(status="unavailable", model_version=None)
        return HealthResponse(status="healthy", model_version=served["model"].version)

    @app.get("/model-info", response_model=ModelInfo)
    def model_info() -> ModelInfo:
        s = current()
        return ModelInfo(
            model_name=s.name,
            model_version=s.version,
            model_uri=s.uri,
            threshold_low=s.low,
            threshold_high=s.high,
            shap_unit=cast(ShapUnit, s.shap_unit),
            loaded_at=s.loaded_at,
        )

    def score(applications: list[Application]) -> list[PredictResponse]:
        s = current()
        raw = pd.DataFrame([a.model_dump() for a in applications])
        preds = predict_frame(s, raw)
        metrics.observe_predictions(
            [p.proba for p in preds], [p.decision for p in preds]
        )
        return [to_response(s, p) for p in preds]

    @app.post("/predict", response_model=PredictResponse)
    def predict(application: Application) -> PredictResponse:
        return score([application])[0]

    @app.post("/predict/batch", response_model=BatchResponse)
    def predict_batch(batch: BatchRequest) -> BatchResponse:
        predictions = score(batch.applications)
        return BatchResponse(model_version=current().version, predictions=predictions)

    @app.get("/metrics")
    def prometheus_metrics() -> Response:
        return Response(
            content=metrics.render(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse("/ui/")

    # Demo page: a form that calls /predict and shows the SHAP factors.
    app.mount("/ui", StaticFiles(directory=STATIC_DIR, html=True), name="ui")
    return app


app = create_app()

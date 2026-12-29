"""Model loading and scoring of the API, without HTTP (contract 2 sections 5-10).

`load_served_model(ref, params)` loads the served model once, from a `train`
output directory (`model.joblib` + `thresholds.json`, version "local") or a
`models:/` URI of the MLflow registry. It fails closed (`ModelLoadError`) on
anything inconsistent:
- `thresholds.json` is the source of truth (contract 2 section 10); with a
  `models:/` URI the version tags `threshold_low/high` must equal it exactly,
  and the `shap_unit` tag must equal the unit of the explainer built from the
  model;
- an alias (`@champion`) is resolved once to its version number, and exactly
  that version is loaded and reported;
- D9: `params.threshold.low` and `.high`, each optional, replace the model's
  thresholds when set (logged as a warning); then low <= high and both in
  [0, 1] are checked.

`predict_frame(served, raw)` follows the serving path of contract 2
section 10 exactly: `fix_days_employed` -> `add_derived_features` ->
`params.features.all`, numerics as float64 -> `predict_proba` -> `decide` on
the unrounded float64 probability -> SHAP `Explainer.explain` (top 3). The
probability is returned unrounded; rounding is the response's job.

Usage:
    from crediscore.api.service import load_served_model, predict_frame

    served = load_served_model("models:/crediscore@champion", params)
    predict_frame(served, pd.DataFrame([application.model_dump()]))
"""

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from crediscore.api.schemas import raw_fields
from crediscore.config import FeaturesConfig, Params, ThresholdConfig
from crediscore.data.featurize import add_derived_features, fix_days_employed
from crediscore.explain.shap_explainer import Explainer, Factor
from crediscore.models.evaluate import load_model, registry_version
from crediscore.models.registry import MODEL_NAME
from crediscore.models.threshold import decide

logger = logging.getLogger(__name__)

LOCAL_VERSION = "local"


class ModelLoadError(RuntimeError):
    """The model cannot be served: the API answers 503."""


@dataclass(frozen=True)
class ServedModel:
    """Everything the API needs to score, built once at startup."""

    model: Any
    low: float
    high: float
    shap_unit: str
    version: str
    uri: str
    explainer: Explainer
    features: FeaturesConfig
    name: str
    loaded_at: datetime


class Prediction(NamedTuple):
    """One scored row: unrounded probability, D4 code, top 3 SHAP factors."""

    proba: float
    decision: str
    factors: list[Factor]


def model_input(raw: pd.DataFrame, params: Params | FeaturesConfig) -> pd.DataFrame:
    """Raw request rows -> model input (contract 2 sections 3 and 9).

    Args:
        raw: One row per application, every raw field present (None if missing).
        params: Parameters, or just their `features` section.

    Returns:
        Exactly `features.all`, numerics as float64.
    """
    features = params.features if isinstance(params, Params) else params
    X = add_derived_features(fix_days_employed(raw))[features.all].copy()
    X[features.numeric] = X[features.numeric].astype("float64")
    return X


def override_thresholds(
    low: float, high: float, threshold: ThresholdConfig
) -> tuple[float, float]:
    """Apply the optional manual override of params.yaml (D9).

    Args:
        low: The model's low cut (thresholds.json).
        high: The model's high cut.
        threshold: `params.threshold`; `low` and `high` each optional.

    Returns:
        (low, high) with each set value replacing the model's.
    """
    new_low = low if threshold.low is None else threshold.low
    new_high = high if threshold.high is None else threshold.high
    if (new_low, new_high) != (low, high):
        logger.warning(
            "threshold override from params.yaml (D9): low %r -> %r, high %r -> %r",
            low,
            new_low,
            high,
            new_high,
        )
    return new_low, new_high


def _check_thresholds(low: float, high: float) -> None:
    try:
        decide(np.empty(0), low, high)  # validates the cuts only
    except ValueError as exc:
        raise ModelLoadError(f"invalid thresholds: {exc}") from exc


def _tag_float(tags: dict[str, str], key: str) -> float:
    try:
        return float(tags[key])
    except (KeyError, ValueError) as exc:
        raise ModelLoadError(f"version tag {key} missing or not a number") from exc


def load_served_model(ref: str, params: Params) -> ServedModel:
    """Load the model to serve, its thresholds and its SHAP explainer.

    Args:
        ref: A `train` output directory, or `models:/<name>@<alias>` /
            `models:/<name>/<n>`.
        params: Validated parameters (features, threshold override).

    Returns:
        The served model, its version ("local" for a directory) and thresholds.

    Raises:
        ModelLoadError: If anything is missing or inconsistent (the API then
            answers 503).
    """
    try:
        if ref.startswith("models:/"):
            version = registry_version(ref)
            name, number = version.name, str(version.version)
            model, th = load_model(f"models:/{name}/{number}")
            tags: dict[str, str] = dict(version.tags)
        else:
            name, number, tags = MODEL_NAME, LOCAL_VERSION, {}
            model, th = load_model(ref)
        low, high = float(th["low"]), float(th["high"])
        explainer = Explainer(model)
    except ModelLoadError:
        raise
    except Exception as exc:  # any loader failure: fail closed, keep the reason
        raise ModelLoadError(f"{type(exc).__name__}: {exc}") from exc
    if number != LOCAL_VERSION:
        tag_low = _tag_float(tags, "threshold_low")
        tag_high = _tag_float(tags, "threshold_high")
        if (tag_low, tag_high) != (low, high):
            raise ModelLoadError(
                f"threshold tags ({tag_low}, {tag_high}) differ from "
                f"thresholds.json ({low}, {high})"
            )
        if tags.get("shap_unit") != explainer.unit:
            raise ModelLoadError(
                f"shap_unit tag {tags.get('shap_unit')!r} differs from the "
                f"explainer unit {explainer.unit!r}"
            )
    low, high = override_thresholds(low, high, params.threshold)
    _check_thresholds(low, high)
    served = ServedModel(
        model=model,
        low=low,
        high=high,
        shap_unit=explainer.unit,
        version=number,
        uri=ref,
        explainer=explainer,
        features=params.features,
        name=name,
        loaded_at=datetime.now(timezone.utc),
    )
    try:  # smoke test: the model accepts the params features
        predict_frame(served, pd.DataFrame([dict.fromkeys(raw_fields(params))]))
    except Exception as exc:
        raise ModelLoadError(f"model cannot score a request: {exc}") from exc
    logger.info(
        "serving %s version %s (%s), low=%r high=%r", name, number, ref, low, high
    )
    return served


def predict_frame(served: ServedModel, raw: pd.DataFrame) -> list[Prediction]:
    """Score raw rows in one vectorised call (contract 2 section 10).

    Args:
        served: The loaded model.
        raw: One row per application, every raw field present (None if missing).

    Returns:
        One `Prediction` per row, in order; `proba` unrounded.
    """
    X = model_input(raw, served.features)
    proba = np.asarray(served.model.predict_proba(X)[:, 1], dtype=np.float64)
    decisions = decide(proba, served.low, served.high)
    factors = served.explainer.explain(X)
    return [
        Prediction(float(p), str(d), f)
        for p, d, f in zip(proba, decisions, factors, strict=True)
    ]

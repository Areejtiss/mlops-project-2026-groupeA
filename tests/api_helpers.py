"""Helpers of the API tests: a small served model and raw request rows.

The model is a calibrated LightGBM (30 trees, contract 2 section 2) fitted on
`tests/fixtures/ci_sample.parquet`, saved as `model.joblib` +
`thresholds.json`, as the `train` stage writes them. No MLflow server needed.
"""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from crediscore.config import Params, load_params
from crediscore.data.featurize import DAYS_EMPLOYED_SENTINEL, DAYS_PER_YEAR
from crediscore.models.train import fit_model, prepare_xy

PARAMS_FILE = Path(__file__).resolve().parents[1] / "params.yaml"
CI_SAMPLE = Path(__file__).resolve().parent / "fixtures" / "ci_sample.parquet"


def load_sample() -> pd.DataFrame:
    """The committed 5 000-row featurized sample."""
    return pd.read_parquet(CI_SAMPLE)


def fit_small_model(params: Params, sample: pd.DataFrame) -> tuple[Any, float, float]:
    """A small calibrated LightGBM and thresholds giving the three zones."""
    X, y = prepare_xy(sample, params)
    model = fit_model(X, y, "lightgbm", params, model_params={"n_estimators": 30})
    proba = model.predict_proba(X)[:, 1]
    low, high = (float(q) for q in np.quantile(proba, [0.5, 0.85]))
    return model, low, high


def write_model_dir(path: Path, model: Any, low: float, high: float) -> Path:
    """Write model.joblib and thresholds.json as the `train` stage does."""
    path.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path / "model.joblib")
    (path / "thresholds.json").write_text(
        json.dumps({"low": low, "high": high}), encoding="utf-8"
    )
    return path


def raw_rows(sample: pd.DataFrame, params: Params) -> list[dict[str, Any]]:
    """Raw request fields rebuilt from featurized rows (inverse of featurize).

    DAYS_BIRTH comes back from AGE_YEARS, DAYS_EMPLOYED from EMPLOYED_YEARS or
    the 365243 sentinel; the 8 derived features are dropped; missing = None.
    """
    from crediscore.api.schemas import Application

    raw = sample.copy()
    raw["DAYS_BIRTH"] = -raw["AGE_YEARS"] * DAYS_PER_YEAR
    raw["DAYS_EMPLOYED"] = np.where(
        raw["DAYS_EMPLOYED_ANOM"] == 1,
        float(DAYS_EMPLOYED_SENTINEL),
        -raw["EMPLOYED_YEARS"] * DAYS_PER_YEAR,
    )
    fields = list(Application.model_fields)
    out = raw[fields].astype(object).where(raw[fields].notna(), None)
    return [
        {
            k: (float(v) if isinstance(v, (int, float, np.number)) else v)
            for k, v in r.items()
        }
        for r in out.to_dict(orient="records")
    ]


def params() -> Params:
    """The real params.yaml."""
    return load_params(PARAMS_FILE)


ENV_VARS = (
    "CREDISCORE_MODEL_DIR",
    "CREDISCORE_MODEL_URI",
    "CREDISCORE_PARAMS",
    "CREDISCORE_DRIFT_REPORT",
)


@contextmanager
def api_client(**env: str) -> Iterator[TestClient]:
    """A started app (lifespan run) with only the given CREDISCORE_* env vars."""
    from crediscore.api.main import create_app

    with pytest.MonkeyPatch.context() as mp:
        for var in ENV_VARS:
            mp.delenv(var, raising=False)
        for var, value in env.items():
            mp.setenv(var, value)
        with TestClient(create_app()) as client:
            yield client

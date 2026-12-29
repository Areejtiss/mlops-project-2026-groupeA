"""Latency of `/predict` and of SHAP per row (SYNOPSIS: p95 < 150 ms, SHAP <
50 ms/row). The CI bounds are generous; the measured values are printed
(`pytest -s`) and reported in docs/rapport."""

import time
from collections.abc import Iterator
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api_helpers import (
    PARAMS_FILE,
    api_client,
    fit_small_model,
    load_sample,
    params,
    raw_rows,
    write_model_dir,
)
from crediscore.api.schemas import Application
from crediscore.api.service import model_input
from crediscore.explain.shap_explainer import Explainer

N_CALLS = 200
CI_P95_BOUND_S = 1.0  # generous: shared CI runners; SYNOPSIS target is 0.150


@pytest.fixture(scope="module")
def setup(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[tuple[TestClient, Any, list[dict[str, Any]]]]:
    p = params()
    sample = load_sample()
    model, low, high = fit_small_model(p, sample)
    path = write_model_dir(tmp_path_factory.mktemp("lat"), model, low, high)
    rows = raw_rows(sample.iloc[:N_CALLS], p)
    with api_client(
        CREDISCORE_MODEL_DIR=str(path), CREDISCORE_PARAMS=str(PARAMS_FILE)
    ) as c:
        yield c, model, rows


@pytest.mark.slow
def test_predict_p95_latency(
    setup: tuple[TestClient, Any, list[dict[str, Any]]],
) -> None:
    client, _, rows = setup
    client.post("/predict", json=rows[0])  # warm-up
    times = []
    for row in rows:
        start = time.perf_counter()
        r = client.post("/predict", json=row)
        times.append(time.perf_counter() - start)
        assert r.status_code == 200
    p50, p95 = np.percentile(times, [50, 95])
    print(f"\n/predict, {len(times)} calls: p50 {p50*1e3:.1f} ms, p95 {p95*1e3:.1f} ms")
    assert p95 < CI_P95_BOUND_S


@pytest.mark.slow
def test_shap_per_row_latency(
    setup: tuple[TestClient, Any, list[dict[str, Any]]],
) -> None:
    _, model, rows = setup
    p = params()
    explainer = Explainer(model)
    frames = [
        model_input(pd.DataFrame([Application(**r).model_dump()]), p) for r in rows
    ]
    explainer.explain(frames[0])
    times = []
    for X in frames:
        start = time.perf_counter()
        explainer.explain(X)
        times.append(time.perf_counter() - start)
    p50, p95 = np.percentile(times, [50, 95])
    print(f"\nSHAP explain, 1 row per call: p50 {p50*1e3:.1f} ms, p95 {p95*1e3:.1f} ms")
    assert p95 < CI_P95_BOUND_S

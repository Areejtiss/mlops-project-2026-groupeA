"""Tests for the scoring API (plan section 1, contract 2 sections 3-6 and 9-10).

A small calibrated LightGBM fitted on the CI sample is served from a local
directory (`CREDISCORE_MODEL_DIR`): no MLflow server.
"""

import json
import logging
import shutil
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families

from api_helpers import (
    PARAMS_FILE,
    api_client,
    fit_small_model,
    load_sample,
    raw_rows,
    write_model_dir,
)
from crediscore.api import schemas
from crediscore.api.schemas import Application
from crediscore.api.service import model_input
from crediscore.config import Params, load_params
from crediscore.data.featurize import output_columns
from crediscore.data.schema import DERIVED_FEATURES
from crediscore.models.threshold import decide

RESPONSE_KEYS = {
    "model_version",
    "proba",
    "decision",
    "threshold_low",
    "threshold_high",
    "shap_unit",
    "top_factors",
}


@pytest.fixture(scope="module")
def params() -> Params:
    return load_params(PARAMS_FILE)


@pytest.fixture(scope="module")
def sample() -> pd.DataFrame:
    return load_sample()


@pytest.fixture(scope="module")
def fitted(params: Params, sample: pd.DataFrame) -> tuple[Any, float, float]:
    return fit_small_model(params, sample)


@pytest.fixture(scope="module")
def model_dir(
    fitted: tuple[Any, float, float], tmp_path_factory: pytest.TempPathFactory
) -> Path:
    model, low, high = fitted
    return write_model_dir(tmp_path_factory.mktemp("model"), model, low, high)


@pytest.fixture(scope="module")
def drift_report(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("drift") / "latest.json"
    path.write_text(
        json.dumps(
            {
                "timestamp": "2026-11-25T00:14:29+00:00",
                "drift_share": 0.1707,
                "psi": {"AMT_INCOME_TOTAL": 0.2624, "EXT_SOURCE_2": 0.01},
                "ks": {},
                "chi2": {},
                "auc_drop": 0.0091,
                "alert": True,
                "prediction": None,
                "fairness": None,
            }
        ),
        encoding="utf-8",
    )
    return path


@pytest.fixture(scope="module")
def client(model_dir: Path, drift_report: Path) -> Iterator[TestClient]:
    with api_client(
        CREDISCORE_MODEL_DIR=str(model_dir),
        CREDISCORE_PARAMS=str(PARAMS_FILE),
        CREDISCORE_DRIFT_REPORT=str(drift_report),
    ) as c:
        yield c


@pytest.fixture(scope="module")
def rows(sample: pd.DataFrame, params: Params) -> list[dict[str, Any]]:
    return raw_rows(sample.iloc[:50], params)


def metric_samples(text: str) -> dict[tuple[str, tuple[tuple[str, str], ...]], float]:
    out = {}
    for family in text_string_to_metric_families(text):
        for s in family.samples:
            out[(s.name, tuple(sorted(s.labels.items())))] = s.value
    return out


# --- input schema ---------------------------------------------------------------


def test_request_fields_are_the_raw_inputs_derived_from_params(params: Params) -> None:
    derived = [c for c in params.features.numeric if c in DERIVED_FEATURES]
    sources = [
        s for f in derived for s in DERIVED_FEATURES[f] if s not in params.features.all
    ]
    numeric = [c for c in params.features.numeric if c not in DERIVED_FEATURES]
    expected = numeric + list(dict.fromkeys(sources)) + params.features.categorical
    assert list(Application.model_fields) == expected
    assert (
        len(numeric) == 23 and "DAYS_BIRTH" in expected and "DAYS_EMPLOYED" in expected
    )
    assert schemas.raw_fields(params) == expected


def test_request_fields_are_all_optional_with_the_right_types(params: Params) -> None:
    empty = Application()
    assert all(v is None for v in empty.model_dump().values())
    for name, field in Application.model_fields.items():
        kind = str if name in params.features.categorical else float
        assert field.annotation == (kind | None), name


@pytest.mark.parametrize(
    "extra",
    [
        {"CODE_GENDER": "F"},
        {"SK_ID_CURR": 100002},
        {"TARGET": 0},
        {"AGE_YEARS": 30.0},
        {"UNKNOWN": 1},
        {"AMT_CREDIT": "a lot"},
        {"AMT_CREDIT": "1.5"},
        {"AMT_CREDIT": True},
        {"OCCUPATION_TYPE": 5},
        {"EXT_SOURCE_2": [0.5]},
    ],
)
def test_bad_request_gives_422(
    client: TestClient, rows: list[dict[str, Any]], extra: dict[str, Any]
) -> None:
    r = client.post("/predict", json={**rows[0], **extra})
    assert r.status_code == 422, r.text


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_numbers_give_422(client: TestClient, literal: str) -> None:
    body = '{"AMT_INCOME_TOTAL": %s}' % literal
    r = client.post(
        "/predict", content=body, headers={"Content-Type": "application/json"}
    )
    assert r.status_code == 422, r.text


def test_every_field_missing_is_still_scored(client: TestClient) -> None:
    r = client.post("/predict", json={})
    assert r.status_code == 200, r.text
    assert set(r.json()) == RESPONSE_KEYS


# --- health, model-info ------------------------------------------------------------


def test_health_reports_the_local_version(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "healthy", "model_version": "local"}


def test_model_info(
    client: TestClient, model_dir: Path, fitted: tuple[Any, float, float]
) -> None:
    _, low, high = fitted
    r = client.get("/model-info")
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {
        "model_name",
        "model_version",
        "model_uri",
        "threshold_low",
        "threshold_high",
        "shap_unit",
        "loaded_at",
    }
    assert body["model_name"] == "crediscore"
    assert body["model_version"] == "local"
    assert body["model_uri"] == str(model_dir)
    assert (body["threshold_low"], body["threshold_high"]) == (low, high)
    assert body["shap_unit"] == "log_odds"
    loaded = datetime.fromisoformat(body["loaded_at"])
    assert loaded.utcoffset() == timezone.utc.utcoffset(None)
    assert abs((datetime.now(timezone.utc) - loaded).total_seconds()) < 3600


# --- /predict ------------------------------------------------------------------


def test_predict_follows_the_serving_path(
    client: TestClient,
    rows: list[dict[str, Any]],
    fitted: tuple[Any, float, float],
    params: Params,
) -> None:
    model, low, high = fitted
    X = model_input(pd.DataFrame([Application(**rows[0]).model_dump()]), params)
    proba = float(model.predict_proba(X)[:, 1][0])
    r = client.post("/predict", json=rows[0])
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body) == RESPONSE_KEYS
    assert body["model_version"] == "local"
    assert body["proba"] == round(proba, 4)
    assert body["decision"] == str(decide([proba], low, high)[0])
    assert (body["threshold_low"], body["threshold_high"]) == (low, high)
    assert body["shap_unit"] == "log_odds"
    factors = body["top_factors"]
    assert len(factors) == 3
    assert all(set(f) == {"feature", "value", "contribution"} for f in factors)
    assert all(f["feature"] in params.features.all for f in factors)
    contrib = [abs(f["contribution"]) for f in factors]
    assert contrib == sorted(contrib, reverse=True)


def test_the_three_decisions_are_served(
    client: TestClient, rows: list[dict[str, Any]]
) -> None:
    r = client.post("/predict/batch", json={"applications": rows})
    assert r.status_code == 200, r.text
    seen = {p["decision"] for p in r.json()["predictions"]}
    assert seen == {"ACCEPTE", "A_ETUDIER", "REFUSE"}


def test_decision_uses_the_unrounded_probability(
    fitted: tuple[Any, float, float],
    rows: list[dict[str, Any]],
    params: Params,
    tmp_path: Path,
) -> None:
    """A cut between the proba and its 4-decimal rounding: only the unrounded
    proba gives the right decision."""
    model, _, _ = fitted
    X = model_input(pd.DataFrame([Application(**rows[0]).model_dump()]), params)
    p = float(model.predict_proba(X)[:, 1][0])
    rounded = round(p, 4)
    assert rounded != p
    cut = (p + rounded) / 2
    write_model_dir(tmp_path, model, cut, 1.0)
    expected = str(decide([p], cut, 1.0)[0])
    assert expected != str(decide([rounded], cut, 1.0)[0])
    with api_client(
        CREDISCORE_MODEL_DIR=str(tmp_path), CREDISCORE_PARAMS=str(PARAMS_FILE)
    ) as c:
        body = c.post("/predict", json=rows[0]).json()
    assert body["decision"] == expected
    assert body["proba"] == rounded


# --- /predict/batch --------------------------------------------------------------


def test_batch_keeps_the_order_and_matches_single_predictions(
    client: TestClient, rows: list[dict[str, Any]]
) -> None:
    batch = rows[:8][::-1]
    r = client.post("/predict/batch", json={"applications": batch})
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body) == {"model_version", "predictions"}
    assert body["model_version"] == "local"
    singles = [client.post("/predict", json=row).json() for row in batch]
    assert len(body["predictions"]) == len(batch)
    for got, want in zip(body["predictions"], singles):
        assert got["proba"] == want["proba"]
        assert got["decision"] == want["decision"]
        assert [f["feature"] for f in got["top_factors"]] == [
            f["feature"] for f in want["top_factors"]
        ]
        np.testing.assert_allclose(
            [f["contribution"] for f in got["top_factors"]],
            [f["contribution"] for f in want["top_factors"]],
            rtol=1e-9,
        )


@pytest.mark.parametrize("n", [0, 1001])
def test_batch_size_out_of_bounds_gives_422(client: TestClient, n: int) -> None:
    r = client.post("/predict/batch", json={"applications": [{}] * n})
    assert r.status_code == 422


def test_batch_of_1000_is_accepted(client: TestClient) -> None:
    r = client.post("/predict/batch", json={"applications": [{}] * 1000})
    assert r.status_code == 200
    assert len(r.json()["predictions"]) == 1000


def test_batch_rejects_a_sensitive_column_in_one_item(
    client: TestClient, rows: list[dict[str, Any]]
) -> None:
    items = [rows[0], {**rows[1], "CODE_GENDER": "M"}]
    r = client.post("/predict/batch", json={"applications": items})
    assert r.status_code == 422


# --- parity with featurize (contract 2 section 3) ---------------------------------


def test_api_features_equal_the_featurize_output(
    sample: pd.DataFrame, params: Params
) -> None:
    """The API rebuilds, from raw fields, the very columns `featurize` wrote."""
    rows = raw_rows(sample, params)
    frame = pd.DataFrame([Application(**r).model_dump() for r in rows])
    X = model_input(frame, params)
    features = [c for c in output_columns(params) if c in params.features.all]
    assert list(X.columns) == features == params.features.all
    assert (X[params.features.numeric].dtypes == "float64").all()
    expected = sample[params.features.all].reset_index(drop=True)
    pd.testing.assert_frame_equal(
        X[params.features.numeric],
        expected[params.features.numeric].astype("float64"),
        check_exact=False,
        rtol=1e-9,
        atol=1e-9,
    )
    cat = params.features.categorical
    assert X[cat].isna().equals(expected[cat].isna())
    assert (X[cat].fillna("<NA>") == expected[cat].fillna("<NA>")).all().all()


# --- /metrics --------------------------------------------------------------------


def test_metrics_count_requests_decisions_and_expose_drift(
    model_dir: Path, drift_report: Path, rows: list[dict[str, Any]]
) -> None:
    with api_client(
        CREDISCORE_MODEL_DIR=str(model_dir),
        CREDISCORE_PARAMS=str(PARAMS_FILE),
        CREDISCORE_DRIFT_REPORT=str(drift_report),
    ) as c:
        decisions = [c.post("/predict", json=r).json()["decision"] for r in rows[:5]]
        batch = c.post("/predict/batch", json={"applications": rows[5:9]}).json()
        decisions += [p["decision"] for p in batch["predictions"]]
        c.post("/predict", json={"CODE_GENDER": "F"})
        c.get("/health")
        r = c.get("/metrics")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/plain")
    s = metric_samples(r.text)
    req = "crediscore_requests_total"
    assert s[(req, (("endpoint", "/predict"), ("status", "200")))] == 5
    assert s[(req, (("endpoint", "/predict"), ("status", "422")))] == 1
    assert s[(req, (("endpoint", "/predict/batch"), ("status", "200")))] == 1
    assert s[(req, (("endpoint", "/health"), ("status", "200")))] == 1
    lat = "crediscore_request_latency_seconds_count"
    assert s[(lat, (("endpoint", "/predict"),))] == 6
    for d in ("ACCEPTE", "A_ETUDIER", "REFUSE"):
        assert s[("crediscore_decisions_total", (("decision", d),))] == (
            decisions.count(d)
        )
    assert s[("crediscore_proba_count", ())] == 9
    assert s[("crediscore_model_info", (("version", "local"),))] == 1
    assert s[("crediscore_drift_alert", ())] == 1
    assert s[("crediscore_drift_share", ())] == pytest.approx(0.1707)
    assert s[("crediscore_feature_psi", (("feature", "AMT_INCOME_TOTAL"),))] == (
        pytest.approx(0.2624)
    )
    assert s[("crediscore_auc_drop", ())] == pytest.approx(0.0091)


def test_unknown_paths_share_one_endpoint_label(client: TestClient) -> None:
    for i in range(3):
        client.get(f"/no-such-page-{i}")
    s = metric_samples(client.get("/metrics").text)
    labels = {
        dict(lab)["endpoint"] for name, lab in s if name == "crediscore_requests_total"
    }
    assert not any(e.startswith("/no-such-page") for e in labels)
    assert "other" in labels


# --- model loading failures -----------------------------------------------------


def test_missing_model_gives_503_everywhere_but_metrics(tmp_path: Path) -> None:
    with api_client(
        CREDISCORE_MODEL_DIR=str(tmp_path / "absent"),
        CREDISCORE_PARAMS=str(PARAMS_FILE),
    ) as c:
        health = c.get("/health")
        info = c.get("/model-info")
        pred = c.post("/predict", json={})
        batch = c.post("/predict/batch", json={"applications": [{}]})
        metrics = c.get("/metrics")
    assert health.status_code == 503
    assert health.json() == {"status": "unavailable", "model_version": None}
    for r in (info, pred, batch):
        assert r.status_code == 503
        assert "model not loaded" in r.json()["detail"]
    assert metrics.status_code == 200
    assert "crediscore_model_info{" not in metrics.text


def test_unreadable_params_gives_503(model_dir: Path, tmp_path: Path) -> None:
    with api_client(
        CREDISCORE_MODEL_DIR=str(model_dir),
        CREDISCORE_PARAMS=str(tmp_path / "absent.yaml"),
    ) as c:
        assert c.get("/health").status_code == 503


# --- manual threshold override (D9) -----------------------------------------------


def params_with(tmp_path: Path, **threshold: float) -> Path:
    raw = yaml.safe_load(PARAMS_FILE.read_text(encoding="utf-8"))
    raw["threshold"].update(threshold)
    path = tmp_path / "params.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def test_threshold_override_replaces_only_what_is_set_and_is_logged(
    model_dir: Path,
    fitted: tuple[Any, float, float],
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _, low, high = fitted
    forced = low / 2
    with caplog.at_level(logging.WARNING, logger="crediscore.api.service"):
        with api_client(
            CREDISCORE_MODEL_DIR=str(model_dir),
            CREDISCORE_PARAMS=str(params_with(tmp_path, low=forced)),
        ) as c:
            info = c.get("/model-info").json()
            pred = c.post("/predict", json={}).json()
    assert (info["threshold_low"], info["threshold_high"]) == (forced, high)
    assert (pred["threshold_low"], pred["threshold_high"]) == (forced, high)
    assert "override" in caplog.text and str(forced) in caplog.text


def test_override_above_the_model_high_fails_closed(
    model_dir: Path, fitted: tuple[Any, float, float], tmp_path: Path
) -> None:
    _, _, high = fitted
    path = params_with(tmp_path, low=min(1.0, high + 0.05))
    with api_client(
        CREDISCORE_MODEL_DIR=str(model_dir), CREDISCORE_PARAMS=str(path)
    ) as c:
        assert c.get("/health").status_code == 503


def test_thresholds_out_of_range_fail_closed(
    fitted: tuple[Any, float, float], tmp_path: Path
) -> None:
    model, _, _ = fitted
    write_model_dir(tmp_path, model, 0.2, 1.5)
    with api_client(
        CREDISCORE_MODEL_DIR=str(tmp_path), CREDISCORE_PARAMS=str(PARAMS_FILE)
    ) as c:
        assert c.get("/health").status_code == 503


def test_default_app_object_is_importable() -> None:
    from crediscore.api.main import app

    assert app.title == "CrediScore API"


def test_copied_model_dir_serves_the_same_answer(
    client: TestClient, model_dir: Path, rows: list[dict[str, Any]], tmp_path: Path
) -> None:
    copy = tmp_path / "copy"
    shutil.copytree(model_dir, copy)
    with api_client(
        CREDISCORE_MODEL_DIR=str(copy), CREDISCORE_PARAMS=str(PARAMS_FILE)
    ) as c:
        assert (
            c.post("/predict", json=rows[3]).json()
            == client.post("/predict", json=rows[3]).json()
        )

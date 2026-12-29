"""The API loads its model from the MLflow registry (plan section 1, D9).

A temporary sqlite tracking store holds one `train` run, registered as
`crediscore` v1 with its version tags (threshold_low/high, shap_unit) and the
alias `champion`. No MLflow server.
"""

import json
import os
import shutil
from collections.abc import Iterator
from pathlib import Path

import mlflow
import pytest

from api_helpers import CI_SAMPLE, PARAMS_FILE, api_client
from crediscore.models import train as train_module
from crediscore.models.registry import MODEL_NAME, register


@pytest.fixture(scope="module")
def tracked(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A sqlite store with one registered version, alias champion."""
    base = tmp_path_factory.mktemp("registry")
    old_cwd, old_uri = Path.cwd(), os.environ.get("MLFLOW_TRACKING_URI")
    uri = f"sqlite:///{(base / 'mlflow.db').as_posix()}"
    os.chdir(base)
    os.environ["MLFLOW_TRACKING_URI"] = uri
    mlflow.set_tracking_uri(uri)
    try:
        train_module.main(
            ["--params", str(PARAMS_FILE), "--train", str(CI_SAMPLE)]
            + ["--output-dir", "m1"]
        )
        client = mlflow.MlflowClient()
        run_id = mlflow.search_runs(
            experiment_names=["crediscore"], output_format="list"
        )[0].info.run_id
        version, _ = register(client, run_id)
        client.set_registered_model_alias(MODEL_NAME, "champion", version)
    finally:
        os.chdir(old_cwd)
        if old_uri is None:
            os.environ.pop("MLFLOW_TRACKING_URI", None)
        else:
            os.environ["MLFLOW_TRACKING_URI"] = old_uri
    return base


@pytest.fixture
def store(
    tracked: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[Path]:
    """A private copy of the store (tests change tags), artifacts in place."""
    shutil.copy(tracked / "mlflow.db", tmp_path / "mlflow.db")
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.chdir(tracked)  # relative artifact root ./mlruns
    mlflow.set_tracking_uri(uri)
    yield tracked


def thresholds(tracked: Path) -> dict[str, float]:
    return json.loads((tracked / "m1" / "thresholds.json").read_text("utf-8"))


def test_champion_alias_is_resolved_to_its_version_number(store: Path) -> None:
    th = thresholds(store)
    with api_client(CREDISCORE_PARAMS=str(PARAMS_FILE)) as c:  # default URI
        health = c.get("/health")
        info = c.get("/model-info").json()
        pred = c.post("/predict", json={}).json()
    assert health.status_code == 200
    assert health.json() == {"status": "healthy", "model_version": "1"}
    assert info["model_name"] == "crediscore"
    assert info["model_version"] == "1"
    assert info["model_uri"] == "models:/crediscore@champion"
    assert (info["threshold_low"], info["threshold_high"]) == (th["low"], th["high"])
    assert info["shap_unit"] == "log_odds"
    assert pred["model_version"] == "1"


def test_a_numbered_uri_is_served(store: Path) -> None:
    with api_client(
        CREDISCORE_MODEL_URI="models:/crediscore/1", CREDISCORE_PARAMS=str(PARAMS_FILE)
    ) as c:
        assert c.get("/health").json() == {"status": "healthy", "model_version": "1"}


@pytest.mark.parametrize(
    ("tag", "value"),
    [
        ("threshold_low", "0.0001"),
        ("threshold_high", "0.99"),
        ("shap_unit", "probability"),
    ],
)
def test_version_tags_differing_from_the_model_fail_closed(
    store: Path, tag: str, value: str
) -> None:
    mlflow.MlflowClient().set_model_version_tag(MODEL_NAME, "1", tag, value)
    with api_client(CREDISCORE_PARAMS=str(PARAMS_FILE)) as c:
        r = c.get("/health")
        pred = c.post("/predict", json={})
    assert r.status_code == 503
    assert pred.status_code == 503
    assert tag.split("_")[0] in pred.json()["detail"]


def test_missing_version_tag_fails_closed(store: Path) -> None:
    mlflow.MlflowClient().delete_model_version_tag(MODEL_NAME, "1", "threshold_low")
    with api_client(CREDISCORE_PARAMS=str(PARAMS_FILE)) as c:
        assert c.get("/health").status_code == 503


def test_unknown_alias_fails_closed(store: Path) -> None:
    with api_client(
        CREDISCORE_MODEL_URI="models:/crediscore@nobody",
        CREDISCORE_PARAMS=str(PARAMS_FILE),
    ) as c:
        assert c.get("/health").status_code == 503


def test_model_dir_takes_precedence_over_the_uri(store: Path) -> None:
    with api_client(
        CREDISCORE_MODEL_DIR=str(store / "m1"),
        CREDISCORE_MODEL_URI="models:/crediscore@nobody",
        CREDISCORE_PARAMS=str(PARAMS_FILE),
    ) as c:
        assert c.get("/health").json() == {
            "status": "healthy",
            "model_version": "local",
        }

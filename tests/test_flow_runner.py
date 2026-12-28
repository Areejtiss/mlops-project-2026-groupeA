"""Tests for the side effects of the flows: subprocesses and MLflow lookups."""

import sys
from pathlib import Path

import mlflow
import pandas as pd
import pytest
from mlflow import MlflowClient

from crediscore.data.refresh import file_md5
from crediscore.flows.runner import (
    DATA_EXPERIMENT,
    HASH_TAG,
    download_refreshed_file,
    log_refreshed_file,
    model_version_hash,
    run_module,
)
from crediscore.flows.steps import MODEL_NAME, StepError


@pytest.fixture
def tracking(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MlflowClient:
    monkeypatch.chdir(tmp_path)
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow.set_tracking_uri(uri)
    return MlflowClient()


def add_version(client: MlflowClient, alias: str, tags: dict[str, str]) -> None:
    try:
        client.create_registered_model(MODEL_NAME)
    except mlflow.exceptions.MlflowException:
        pass
    version = client.create_model_version(MODEL_NAME, source="models/x", tags=tags)
    client.set_registered_model_alias(MODEL_NAME, alias, version.version)


def test_run_module_returns_the_exit_code() -> None:
    assert run_module(["json.tool", "--help"]) == 0
    assert run_module(["crediscore.no_such_module"]) != 0


def test_run_module_uses_this_interpreter(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[list[str]] = []

    class Done:
        returncode = 7

    def fake_run(cmd: list[str], check: bool) -> Done:
        seen.append(cmd)
        return Done()

    monkeypatch.setattr("crediscore.flows.runner.subprocess.run", fake_run)
    assert run_module(["a.b", "--x"]) == 7
    assert seen == [[sys.executable, "-m", "a.b", "--x"]]


def test_no_registered_model_means_no_champion(tracking: MlflowClient) -> None:
    assert model_version_hash("champion") is None


def test_registered_model_without_the_alias_means_no_champion(
    tracking: MlflowClient,
) -> None:
    add_version(tracking, "challenger", {"train_data_hash": "abc"})
    assert model_version_hash("champion") is None
    assert model_version_hash("challenger") == "abc"


def test_champion_hash_is_its_train_data_hash_tag(tracking: MlflowClient) -> None:
    add_version(tracking, "champion", {"train_data_hash": "d41d8cd9"})
    assert model_version_hash("champion") == "d41d8cd9"


def test_champion_without_the_tag_is_an_error(tracking: MlflowClient) -> None:
    add_version(tracking, "champion", {})
    with pytest.raises(StepError, match="train_data_hash"):
        model_version_hash("champion")


def test_unreachable_mlflow_is_an_error_not_a_bootstrap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_TIMEOUT", "2")
    mlflow.set_tracking_uri("http://127.0.0.1:9")
    with pytest.raises(mlflow.exceptions.MlflowException):
        model_version_hash("champion")


def test_refreshed_file_round_trips_through_mlflow(
    tracking: MlflowClient, tmp_path: Path
) -> None:
    path = tmp_path / "train_x.parquet"
    pd.DataFrame({"a": [1, 2, 3]}).to_parquet(path)
    md5 = file_md5(path)
    log_refreshed_file(path, md5)
    got = download_refreshed_file(md5, tmp_path / "restored")
    assert got is not None and file_md5(got) == md5
    assert download_refreshed_file("0" * 32, tmp_path / "restored") is None


def test_logging_a_refreshed_file_does_not_use_the_fluent_api(
    tracking: MlflowClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # mlflow.start_run/end_run print "🏃 View run ..." for an http server,
    # which crashes on a Windows console or a redirected cp1252 stdout.
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("fluent MLflow API used")

    monkeypatch.setattr(mlflow, "start_run", forbidden)
    monkeypatch.setattr(mlflow, "end_run", forbidden)
    path = tmp_path / "train_y.parquet"
    pd.DataFrame({"a": [4, 5]}).to_parquet(path)
    md5 = file_md5(path)
    log_refreshed_file(path, md5)
    experiment = tracking.get_experiment_by_name(DATA_EXPERIMENT)
    assert experiment is not None
    (run,) = tracking.search_runs([experiment.experiment_id])
    assert run.info.status == "FINISHED"
    assert run.info.run_name == "refresh"
    assert run.data.tags[HASH_TAG] == md5

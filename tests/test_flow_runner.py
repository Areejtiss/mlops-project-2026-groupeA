"""Tests for the side effects of the flows: subprocesses and MLflow lookups."""

import io
import os
import sys
from pathlib import Path

import mlflow
import pandas as pd
import pytest
from mlflow import MlflowClient
from mlflow.protos.databricks_pb2 import INVALID_PARAMETER_VALUE

from crediscore.data.refresh import file_md5
from crediscore.flows.runner import (
    DATA_EXPERIMENT,
    HASH_TAG,
    MONITORING_EXPERIMENT,
    download_refreshed_file,
    log_drift_report,
    log_refreshed_file,
    model_version_hash,
    run_module,
    tolerant_stdout,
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


def test_a_cp1252_stdout_accepts_mlflows_emoji(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding="cp1252"))
    with pytest.raises(UnicodeEncodeError):
        print("\U0001f3c3 View run")
    tolerant_stdout()
    print("\U0001f3c3 View run")
    sys.stdout.flush()
    assert raw.getvalue().endswith(b"? View run" + os.linesep.encode())


def test_tolerant_stdout_leaves_other_streams_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    buffer = io.StringIO()
    monkeypatch.setattr(sys, "stdout", buffer)
    tolerant_stdout()
    assert sys.stdout is buffer


def test_a_refreshed_run_is_finished_named_and_tagged(
    tracking: MlflowClient, tmp_path: Path
) -> None:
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


def test_a_failed_refresh_run_does_not_hide_the_good_one(
    tracking: MlflowClient, tmp_path: Path
) -> None:
    path = tmp_path / "train_z.parquet"
    pd.DataFrame({"a": [7, 8]}).to_parquet(path)
    md5 = file_md5(path)
    log_refreshed_file(path, md5)
    experiment = tracking.get_experiment_by_name(DATA_EXPERIMENT)
    assert experiment is not None
    broken = tracking.create_run(
        experiment.experiment_id, run_name="refresh", tags={HASH_TAG: md5}
    )
    tracking.set_terminated(broken.info.run_id, status="FAILED")
    got = download_refreshed_file(md5, tmp_path / "restored")
    assert got is not None and file_md5(got) == md5


def test_a_downloaded_file_with_another_md5_is_an_error(
    tracking: MlflowClient, tmp_path: Path
) -> None:
    path = tmp_path / "train_w.parquet"
    pd.DataFrame({"a": [9]}).to_parquet(path)
    log_refreshed_file(path, "0" * 32)  # tag that does not match the bytes
    with pytest.raises(StepError, match="md5 is not"):
        download_refreshed_file("0" * 32, tmp_path / "restored")


def test_an_invalid_alias_error_is_not_read_as_no_champion(
    monkeypatch: pytest.MonkeyPatch, tracking: MlflowClient
) -> None:
    # Only "alias ... not found" means no champion; any other invalid-alias
    # error must surface instead of triggering a bootstrap retrain.
    def broken(self: MlflowClient, name: str, alias: str) -> None:
        raise mlflow.exceptions.MlflowException(
            "invalid alias name 'champion!'", error_code=INVALID_PARAMETER_VALUE
        )

    monkeypatch.setattr(MlflowClient, "get_model_version_by_alias", broken)
    with pytest.raises(mlflow.exceptions.MlflowException, match="invalid alias"):
        model_version_hash("champion")


def test_a_failed_upload_marks_the_run_failed_and_raises(
    monkeypatch: pytest.MonkeyPatch, tracking: MlflowClient, tmp_path: Path
) -> None:
    path = tmp_path / "train_v.parquet"
    pd.DataFrame({"a": [1]}).to_parquet(path)

    def broken(self: MlflowClient, run_id: str, local_path: str) -> None:
        raise OSError("artifact store full")

    monkeypatch.setattr(MlflowClient, "log_artifact", broken)
    with pytest.raises(OSError, match="store full"):
        log_refreshed_file(path, file_md5(path))
    experiment = tracking.get_experiment_by_name(DATA_EXPERIMENT)
    assert experiment is not None
    (run,) = tracking.search_runs([experiment.experiment_id])
    assert run.info.status == "FAILED"
    assert download_refreshed_file(file_md5(path), tmp_path / "restored") is None


def drift_files(tmp_path: Path) -> list[Path]:
    report = tmp_path / "2026-12-29_060000.json"
    report.write_text('{"alert": true}', "utf-8")
    html = tmp_path / "2026-12-29_060000.html"
    html.write_text("<html/>", "utf-8")
    return [report, html]


def test_a_drift_report_is_archived_with_its_tags(
    tracking: MlflowClient, tmp_path: Path
) -> None:
    files = drift_files(tmp_path)
    log_drift_report(files, {"alert": "true", "batch": "b.parquet"})
    experiment = tracking.get_experiment_by_name(MONITORING_EXPERIMENT)
    assert experiment is not None
    (run,) = tracking.search_runs([experiment.experiment_id])
    assert run.info.status == "FINISHED"
    assert run.info.run_name == "drift"
    assert run.data.tags["alert"] == "true"
    assert run.data.tags["batch"] == "b.parquet"
    names = sorted(a.path for a in tracking.list_artifacts(run.info.run_id))
    assert names == ["2026-12-29_060000.html", "2026-12-29_060000.json"]


def test_a_failed_drift_upload_marks_the_run_failed(
    monkeypatch: pytest.MonkeyPatch, tracking: MlflowClient, tmp_path: Path
) -> None:
    files = drift_files(tmp_path)

    def broken(self: MlflowClient, run_id: str, local_path: str) -> None:
        raise OSError("artifact store full")

    monkeypatch.setattr(MlflowClient, "log_artifact", broken)
    with pytest.raises(OSError, match="store full"):
        log_drift_report(files, {"alert": "false"})
    experiment = tracking.get_experiment_by_name(MONITORING_EXPERIMENT)
    assert experiment is not None
    (run,) = tracking.search_runs([experiment.experiment_id])
    assert run.info.status == "FAILED"


def test_run_script_returns_the_scripts_exit_code(tmp_path: Path) -> None:
    from crediscore.flows.runner import run_script

    script = tmp_path / "exit_three.py"
    script.write_text(
        "import sys\nsys.exit(3 if sys.argv[1:] == ['--version', '4'] else 9)\n",
        "utf-8",
    )
    assert run_script(script, ["--version", "4"]) == 3

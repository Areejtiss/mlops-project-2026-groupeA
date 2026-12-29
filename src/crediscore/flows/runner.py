"""Side effects of the flows: subprocesses and MLflow lookups.

The only flow module that touches the outside world. Tests replace these
functions with fakes; `steps.py` holds the decisions.

In code:
    code = run_module(train_command(path, params))  # python -m crediscore.models.train
    champion_md5 = model_version_hash("champion")   # None before the first model
    log_refreshed_file(path, md5); download_refreshed_file(md5, REFRESHED_DIR)
    log_drift_report([report_json, report_html], {"alert": "true"})
"""

import io
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from crediscore.data.refresh import file_md5
from crediscore.flows.steps import MODEL_NAME, StepError

DATA_EXPERIMENT = "crediscore-data"  # MLflow experiment of the refreshed files
MONITORING_EXPERIMENT = "crediscore-monitoring"  # archived drift reports
HASH_TAG = "train_data_hash"  # same tag as the training runs (contract 2)


def run_module(args: Sequence[str]) -> int:
    """Run ``python -m <args>`` with this interpreter, return its exit code."""
    return subprocess.run([sys.executable, "-m", *args], check=False).returncode


def run_dvc(args: Sequence[str]) -> int:
    """Run a DVC command (``python -m dvc <args>``), return its exit code."""
    return run_module(["dvc", *args])


def _is_missing(err: MlflowException) -> bool:
    """True when MLflow says the model or the alias does not exist."""
    if err.error_code == "RESOURCE_DOES_NOT_EXIST":
        return True
    message = str(err).lower()
    return (
        err.error_code == "INVALID_PARAMETER_VALUE"
        and "alias" in message
        and ("not found" in message)
    )


def model_version_hash(alias: str) -> str | None:
    """`train_data_hash` tag of the model version behind ``@alias``.

    Args:
        alias: "champion" or "challenger".

    Returns:
        The md5 of the file that version was trained on, None when the alias
        (or the registered model) does not exist yet.

    Raises:
        StepError: If the version has no `train_data_hash` tag.
        MlflowException: On any other MLflow error (server down...): a
            failure must never look like "no champion" (that would retrain).
    """
    try:
        version = MlflowClient().get_model_version_by_alias(MODEL_NAME, alias)
    except MlflowException as err:
        if _is_missing(err):
            return None
        raise
    tag = version.tags.get(HASH_TAG)
    if not tag:
        raise StepError(f"{MODEL_NAME}@{alias} has no {HASH_TAG} tag")
    return str(tag)


def tolerant_stdout() -> None:
    """Never crash on a character stdout cannot encode.

    MLflow writes "\U0001f3c3 View run ..." when a run ends (http server);
    on Windows a redirected stdout (Prefect worker, log file) is cp1252 and
    the write raises UnicodeEncodeError. Same guard as crediscore.models.train.
    """
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="replace")


def _log_files(
    experiment_name: str, run_name: str, files: Sequence[Path], tags: dict[str, str]
) -> None:
    """One MLflow run holding ``files``; FAILED and re-raised if an upload fails."""
    tolerant_stdout()
    client = MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name)
    experiment_id = (
        client.create_experiment(experiment_name)
        if experiment is None
        else experiment.experiment_id
    )
    run = client.create_run(experiment_id, run_name=run_name, tags=tags)
    try:
        for path in files:
            client.log_artifact(run.info.run_id, str(path))
    except BaseException:
        client.set_terminated(run.info.run_id, status="FAILED")
        raise
    client.set_terminated(run.info.run_id)


def log_refreshed_file(path: Path, md5: str) -> None:
    """Keep a training file (refreshed or not) in MLflow, findable by its md5."""
    _log_files(DATA_EXPERIMENT, "refresh", [path], {HASH_TAG: md5})


def log_drift_report(files: Sequence[Path], tags: dict[str, str]) -> None:
    """Archive a drift report (JSON and HTML) in MLflow, with its tags."""
    _log_files(MONITORING_EXPERIMENT, "drift", files, tags)


def download_refreshed_file(md5: str, dest_dir: Path) -> Path | None:
    """Fetch the refreshed training file with this md5 from MLflow.

    Returns:
        The downloaded file, None if no finished `refresh` run carries this md5.

    Raises:
        StepError: If the downloaded file does not have this md5.
    """
    experiment = mlflow.get_experiment_by_name(DATA_EXPERIMENT)
    if experiment is None:
        return None
    runs = MlflowClient().search_runs(
        [experiment.experiment_id],
        filter_string=f"tags.{HASH_TAG} = '{md5}' and attributes.status = 'FINISHED'",
        max_results=1,
    )
    if not runs:
        return None
    dest_dir.mkdir(parents=True, exist_ok=True)
    run_id = runs[0].info.run_id
    artifacts = MlflowClient().list_artifacts(run_id)
    if not artifacts:
        return None
    local = mlflow.artifacts.download_artifacts(
        run_id=run_id, artifact_path=artifacts[0].path, dst_path=str(dest_dir)
    )
    if file_md5(Path(local)) != md5:
        raise StepError(f"run {run_id} holds a file whose md5 is not {md5}")
    return Path(local)


def run_script(path: Path, args: Sequence[str]) -> int:
    """Run ``python <path> <args>`` with this interpreter, return its exit code."""
    return subprocess.run([sys.executable, str(path), *args], check=False).returncode

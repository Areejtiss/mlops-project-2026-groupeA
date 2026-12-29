"""Prefect flow `crediscore-monitoring`: drift check, retraining trigger.

Usage:
    poetry run python -m crediscore.flows.monitoring_flow --trigger subflow
    poetry run python -m crediscore.flows.monitoring_flow \
        --current data/simulated/economic_crisis.parquet --trigger none

Scheduled every morning (prefect.yaml). One run:

1. No `@champion` yet: trigger the training flow (bootstrap, hand-off
   section 1) without any drift check. Status `bootstrap_triggered`.
2. The batch to check: ``--current`` if given, else the newest file of
   data/incoming/ whose md5 is not in reports/monitoring/processed.json.
   None: status `no_new_batch`.
3. `detect_drift` (1 retry: loading the champion from MLflow can fail
   once): Achraf's drift CLI against the test set, with the champion so the
   AUC drop is measured. Its `alert` key (contract 4) is the only decision.
   `archive_drift_report` (1 retry) then keeps the timestamped JSON and HTML
   report in MLflow (experiment `crediscore-monitoring`, tags alert, batch,
   drift_share), before any trigger.
4. Alert: trigger the training flow with the batch as new data, through the
   `crediscore-training` deployment (production), as a subflow (local demo,
   no server) or not at all. The batch is marked processed once the drift
   check is done and the trigger sent (also with trigger "none", and when
   the training flow refuses it as invalid data: it would fail again).

Status of a run: bootstrap_triggered / bootstrap_not_triggered, no_new_batch,
no_alert, retraining_triggered / alert_not_triggered (a subflow run adds
the training status in brackets).
"""

import argparse
import json
from pathlib import Path
from typing import Literal

from prefect import flow, get_run_logger, task
from prefect.artifacts import create_markdown_artifact
from prefect.deployments import run_deployment

from crediscore.config import load_params
from crediscore.data.refresh import file_md5
from crediscore.flows import runner
from crediscore.flows.steps import (
    StepError,
    drift_command,
    drift_summary,
    pick_new_batch,
    read_alert,
)
from crediscore.flows.training_flow import InvalidBatchError, training_flow

Trigger = Literal["deployment", "subflow", "none"]

INCOMING_DIR = Path("data/incoming")
PROCESSED_FILE = Path("reports/monitoring/processed.json")
DRIFT_DIR = Path("reports/drift")
REFERENCE = Path("data/processed/test.parquet")
TRAINING_DEPLOYMENT = "crediscore-training/crediscore-training"


def read_processed(path: Path) -> list[str]:
    """md5 of the batches already handled (empty before the first run)."""
    if not path.is_file():
        return []
    return [str(md5) for md5 in json.loads(path.read_text("utf-8"))]


def mark_processed(path: Path, md5: str) -> None:
    """Add ``md5`` to the processed batches (written atomically)."""
    done = read_processed(path)
    if md5 in done:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps([*done, md5], indent=2), "utf-8")
    tmp.replace(path)


def next_incoming(incoming: Path, processed: Path) -> tuple[Path, str] | None:
    """Newest unprocessed parquet file of ``incoming`` and its md5."""
    candidates = [
        (path, path.stat().st_mtime, file_md5(path))
        for path in incoming.glob("*.parquet")
    ]
    return pick_new_batch(candidates, read_processed(processed))


def latest_html(out_dir: Path) -> Path | None:
    """The newest HTML drift report (timestamped by the drift CLI)."""
    reports = sorted(out_dir.glob("*.html"), key=lambda p: p.stat().st_mtime)
    return reports[-1] if reports else None


def drift_report_files(out_dir: Path) -> list[Path]:
    """The JSON and HTML of the newest drift report, to archive.

    Raises:
        StepError: If there is no HTML report (the drift CLI always writes one).
    """
    html = latest_html(out_dir)
    if html is None:
        raise StepError(f"no HTML drift report in {out_dir}")
    report = html.with_suffix(".json")
    return [report if report.is_file() else out_dir / "latest.json", html]


@task(retries=1, retry_delay_seconds=10)
def archive_drift_report(current: Path) -> None:
    """Keep the newest drift report in MLflow (S6: archived HTML reports)."""
    report = json.loads((DRIFT_DIR / "latest.json").read_text("utf-8"))
    tags = {
        "alert": str(read_alert(report)).lower(),
        "batch": str(current),
        "drift_share": str(report.get("drift_share")),
    }
    runner.log_drift_report(drift_report_files(DRIFT_DIR), tags)


@task(retries=1, retry_delay_seconds=10)
def detect_drift(
    current: Path,
    reference: Path,
    with_model: bool,
    key_features: list[str],
    params_file: Path,
) -> bool:
    """Run the drift CLI; return its alert and publish a summary artifact."""
    code = runner.run_module(
        drift_command(current, reference, DRIFT_DIR, with_model, params_file)
    )
    if code != 0:
        raise StepError(f"drift report failed with exit code {code}")
    report = json.loads((DRIFT_DIR / "latest.json").read_text("utf-8"))
    alert = read_alert(report)
    text = drift_summary(report, key_features)
    html = latest_html(DRIFT_DIR)
    text += f"\n\n- batch: `{current}`"
    if html is not None:
        text += f"\n- full report: `{html}`"
    create_markdown_artifact(text, key="crediscore-drift")
    return alert


def trigger_training(mode: Trigger, new_batches: list[str], params_file: str) -> str:
    """Start the training flow; returns what was done, for the status."""
    if mode == "none":
        return "alert_not_triggered"
    if mode == "subflow":
        try:
            result = training_flow(
                new_batches=new_batches, sync=False, params_file=params_file
            )
        except InvalidBatchError as err:
            # validate_batch refused the batch (e.g. repeated ids): checking
            # it again every morning would fail the same way.
            get_run_logger().warning("training refused the batch: %s", err)
            return "retraining_refused (invalid batch)"
        return f"retraining_triggered ({result.status})"
    # timeout=0: fire and return, the retraining has its own run (~1 min)
    run_deployment(
        TRAINING_DEPLOYMENT,
        parameters={"new_batches": new_batches, "params_file": params_file},
        timeout=0,
    )
    return "retraining_triggered"


@flow(name="crediscore-monitoring")
def monitoring_flow(
    current: str | None = None,
    trigger: Trigger = "deployment",
    with_model: bool = True,
    retrain_on_batch: bool = True,
    params_file: str = "params.yaml",
) -> str:
    """Check the newest batch for drift and trigger retraining on an alert.

    Args:
        current: Batch to check; default the newest unprocessed incoming one.
        trigger: How to start the training flow on an alert.
        with_model: Measure the AUC drop with the champion (concept drift).
        retrain_on_batch: Add the checked batch to the training data. Off for
            a batch that is not new labelled data (e.g. a scenario drawn
            from the test set: retraining on it would leak the test set).
        params_file: Location of params.yaml.

    Returns:
        The status of the run.
    """
    key_features = load_params(params_file).monitoring.key_features
    if runner.model_version_hash("champion") is None:
        if trigger == "none":
            return "bootstrap_not_triggered"
        return trigger_training(trigger, [], params_file).replace(
            "retraining", "bootstrap"
        )
    if current is not None:
        batch, md5 = Path(current), None
    else:
        picked = next_incoming(INCOMING_DIR, PROCESSED_FILE)
        if picked is None:
            return "no_new_batch"
        batch, md5 = picked
    alert = detect_drift(batch, REFERENCE, with_model, key_features, Path(params_file))
    archive_drift_report(batch)
    if alert:
        status = trigger_training(
            trigger, [str(batch)] if retrain_on_batch else [], params_file
        )
    else:
        status = "no_alert"
    if md5 is not None:
        mark_processed(PROCESSED_FILE, md5)
    return status


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point: one local run of the flow."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--current", default=None)
    parser.add_argument(
        "--trigger", choices=["deployment", "subflow", "none"], default="subflow"
    )
    parser.add_argument("--no-model", action="store_true")
    parser.add_argument("--no-retrain-on-batch", action="store_true")
    args = parser.parse_args(argv)
    status = monitoring_flow(
        current=args.current,
        trigger=args.trigger,
        with_model=not args.no_model,
        retrain_on_batch=not args.no_retrain_on_batch,
    )
    print(f"monitoring flow: {status}")


if __name__ == "__main__":
    main()

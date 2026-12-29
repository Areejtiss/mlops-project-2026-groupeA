"""Prefect flow `crediscore-training`: refresh, retrain, register, promote.

Usage:
    poetry run python -m crediscore.flows.training_flow
    poetry run python -m crediscore.flows.training_flow \
        --new-batch data/incoming/batch_1.parquet

It chains Achraf's command-line tools as the hand-off describes
(docs/handoff/boucle-reentrainement.md, section 2) and reads their exit codes:

1. `sync_data`: `dvc pull` (2 retries, the remote can be flaky).
2. `validate_raw`: `python -m crediscore.data.validate`, no retry: invalid
   raw data stops the flow before anything is trained.
3. `prepare_training_file`: new labelled batches are validated (blocking),
   appended to the champion's training file and written once under their
   md5 in data/refreshed/.
4. md5 guard (`training_decision`): same data as the champion -> stop.
5. `archive_training_file`: the file about to be trained on (refreshed or
   train.parquet itself) is logged to MLflow (experiment `crediscore-data`),
   so the champion's file can always be found again, even after a new
   train.parquet replaces the one a bootstrap champion learnt from.
6. `train` (1 retry), `register` (no retry: each success adds a version),
   `promote` (1 retry on a real error; a refusal is an answer, not an error).

The flow never writes to Git or DVC. Status of a run: skipped_same_data,
bootstrap_pending, already_champion, promoted or kept_champion; the version
to deploy (if any) is shown in a Prefect markdown artifact.
"""

import argparse
import json
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
from prefect import flow, task
from prefect.artifacts import create_markdown_artifact

from crediscore.config import Params, load_params
from crediscore.data.holdout import HOLDOUT_FILE
from crediscore.data.refresh import (
    REFRESHED_DIR,
    file_md5,
    find_training_file,
    refresh_training_data,
    validate_batch,
    write_refreshed,
)
from crediscore.flows import runner
from crediscore.flows.steps import (
    PromotionOutcome,
    RegistryOutcome,
    StepError,
    promote_command,
    promotion_outcome,
    registry_command,
    registry_outcome,
    train_command,
    training_decision,
)

TRAIN_FILE = "train.parquet"
TEST_FILE = "test.parquet"
PROMOTION_DIR = Path("reports/promotion")  # one fresh decision file per call


class InvalidBatchError(ValueError):
    """A new batch cannot become training data (it will never be accepted)."""


@dataclass(frozen=True)
class TrainingResult:
    """Outcome of one run of the training flow."""

    status: str
    train_md5: str
    version: str | None = None
    failed: list[str] = field(default_factory=list)


def base_training_file(
    champion_hash: str | None, processed: Path, refreshed: Path
) -> Path:
    """The file the champion was trained on (train.parquet before any model).

    Looked for locally (train.parquet, then data/refreshed/), else downloaded
    from its MLflow `refresh` run.

    Raises:
        StepError: If no file with the champion's md5 can be found.
    """
    train = processed / TRAIN_FILE
    if champion_hash is None:
        return train
    local = [train, *sorted(refreshed.glob("train_*.parquet"))]
    found = find_training_file(champion_hash, local)
    if found is None:
        found = runner.download_refreshed_file(champion_hash, refreshed)
    if found is None:
        raise StepError(
            f"no training file with the champion's md5 {champion_hash}"
            " (not in data/refreshed/ nor in MLflow)"
        )
    return found


def build_training_file(
    base: Path, new_batches: Sequence[Path], params: Params, refreshed: Path
) -> Path:
    """Validate the new batches and write the refreshed training file.

    Args:
        base: The champion's training file.
        new_batches: New labelled, featurized batches, oldest first.
        params: Validated parameters.
        refreshed: Directory of the refreshed files.

    Returns:
        ``base`` itself without new batches, else the refreshed file.

    Raises:
        InvalidBatchError: If a batch is invalid (nothing is written then).
    """
    if not new_batches:
        return base
    processed = Path(params.data.processed_dir)
    forbidden = pd.concat(
        pd.read_parquet(processed / name, columns=[params.id_col])[params.id_col]
        for name in (TEST_FILE, HOLDOUT_FILE)
    )
    batches = [pd.read_parquet(path) for path in new_batches]
    for path, batch in zip(new_batches, batches):
        try:
            validate_batch(batch, params, forbidden)
        except ValueError as err:
            raise InvalidBatchError(f"{path}: {err}") from err
    refreshed_df = refresh_training_data(pd.read_parquet(base), batches, params)
    return write_refreshed(refreshed_df, refreshed)


@task(retries=2, retry_delay_seconds=10)
def sync_data() -> None:
    """Fetch the versioned data of the current commit (`dvc pull`)."""
    code = runner.run_dvc(["pull"])
    if code != 0:
        raise StepError(f"dvc pull failed with exit code {code}")


@task
def validate_raw(params_file: Path) -> None:
    """Blocking validation of the raw file (no retry)."""
    code = runner.run_module(["crediscore.data.validate", "--params", str(params_file)])
    if code != 0:
        raise StepError(f"raw data validation failed with exit code {code}")


@task
def prepare_training_file(
    new_batches: list[str], champion_hash: str | None, params: Params, refreshed: Path
) -> tuple[Path, str]:
    """Training file of this run and its md5."""
    base = base_training_file(champion_hash, Path(params.data.processed_dir), refreshed)
    path = build_training_file(base, [Path(b) for b in new_batches], params, refreshed)
    return path, file_md5(path)


@task(retries=1, retry_delay_seconds=5)
def archive_training_file(train_file: Path, md5: str) -> None:
    """Log the file a challenger is trained on to MLflow, findable by md5."""
    runner.log_refreshed_file(train_file, md5)


@task(retries=1, retry_delay_seconds=5)
def train(train_file: Path, params_file: Path) -> None:
    """Retrain the champion's model on ``train_file`` (models/challenger)."""
    code = runner.run_module(train_command(train_file, params_file))
    if code != 0:
        raise StepError(f"train failed with exit code {code}")


@task(retries=0)
def register(train_file: Path, params_file: Path) -> RegistryOutcome:
    """Register the run as @challenger. Never retried (hand-off 2.3)."""
    return registry_outcome(
        runner.run_module(registry_command(train_file, params_file))
    )


@task(retries=1, retry_delay_seconds=5)
def promote(holdout: Path, params_file: Path) -> PromotionOutcome:
    """Challenger against champion; the decision goes to a fresh file.

    A fresh path per call means an old decision can never be read by mistake
    when `promote` stops before writing (hand-off 2.4).
    """
    PROMOTION_DIR.mkdir(parents=True, exist_ok=True)
    output = PROMOTION_DIR / f"promotion_{uuid.uuid4().hex}.json"
    code = runner.run_module(promote_command(holdout, output, params_file))
    decision = json.loads(output.read_text("utf-8")) if output.is_file() else None
    return promotion_outcome(code, decision)


def result_markdown(result: TrainingResult) -> str:
    """What the training run did, for the Prefect UI."""
    lines = [
        "## Training run",
        "",
        f"- status: **{result.status}**",
        f"- training data md5: `{result.train_md5}`",
    ]
    if result.status == "promoted":
        lines.append(f"- version to deploy: **crediscore v{result.version}**")
    if result.failed:
        lines.append(f"- refused checks: {', '.join(result.failed)}")
    return "\n".join(lines)


@flow(name="crediscore-training")
def training_flow(
    new_batches: list[str] | None = None,
    sync: bool = True,
    params_file: str = "params.yaml",
    refreshed_dir: str = str(REFRESHED_DIR),
) -> TrainingResult:
    """Retrain on the champion's data plus ``new_batches``, then promote.

    Args:
        new_batches: Paths of new labelled batches (featurized), oldest first.
        sync: Run `dvc pull` first (off for a local demo already in sync).
        params_file: Location of params.yaml.
        refreshed_dir: Where refreshed training files are written.

    Returns:
        The status, the md5 of the training data, the promoted version or the
        refused checks.
    """
    params = load_params(params_file)
    params_path = Path(params_file)
    if sync:
        sync_data()
    validate_raw(params_path)
    champion_hash = runner.model_version_hash("champion")
    train_file, md5 = prepare_training_file(
        list(new_batches or []), champion_hash, params, Path(refreshed_dir)
    )
    challenger_hash = (
        runner.model_version_hash("challenger") if champion_hash is None else None
    )
    decision = training_decision(md5, champion_hash, challenger_hash)
    if decision == "skip_same_data":
        result = TrainingResult("skipped_same_data", md5)
    elif decision == "bootstrap_pending":
        result = TrainingResult("bootstrap_pending", md5)
    else:
        archive_training_file(train_file, md5)
        train(train_file, params_path)
        if register(train_file, params_path) is RegistryOutcome.ALREADY_CHAMPION:
            result = TrainingResult("already_champion", md5)
        else:
            holdout = Path(params.data.processed_dir) / HOLDOUT_FILE
            outcome = promote(holdout, params_path)
            status = "promoted" if outcome.promoted else "kept_champion"
            result = TrainingResult(status, md5, outcome.version, outcome.failed)
    create_markdown_artifact(result_markdown(result), key="crediscore-training")
    return result


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point: one local run of the flow."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--new-batch", action="append", default=[], dest="batches")
    parser.add_argument("--no-sync", action="store_true", help="skip dvc pull")
    args = parser.parse_args(argv)
    result = training_flow(new_batches=args.batches, sync=not args.no_sync)
    print(f"training flow: {result.status} (data md5 {result.train_md5})")


if __name__ == "__main__":
    main()

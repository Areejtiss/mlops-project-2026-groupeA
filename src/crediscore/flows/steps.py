"""Pure decisions of the Prefect flows: commands, exit codes, guards.

The flows only chain Achraf's command-line tools (hand-off
docs/handoff/boucle-reentrainement.md) and read their exit codes. Every
decision lives here, as plain functions tested without Prefect or MLflow.

In code:
    cmd = train_command(Path("data/refreshed/train_ab12.parquet"), Path("params.yaml"))
    outcome = registry_outcome(code)          # REGISTERED / ALREADY_CHAMPION
    result = promotion_outcome(code, decision)
    if training_decision(md5, champion_hash, challenger_hash) == "train": ...
"""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Literal

MODEL_NAME = "crediscore"  # Model Registry name (contract 2)
CHAMPION_URI = f"models:/{MODEL_NAME}@champion"
CHAMPION_PARAMS = Path("configs/champion_model_params.json")
CHALLENGER_DIR = Path("models/challenger")  # never models/: DVC's train output
METRICS_FILE = Path("reports/metrics.json")  # D5 age anchor for the drift report
DEPLOY_SCRIPT = Path("scripts/deploy_blue_green.py")  # Iyed's Blue/Green switch

TrainingDecision = Literal["train", "skip_same_data", "bootstrap_pending"]


class StepError(RuntimeError):
    """A step failed for real (not a refusal): the Prefect task must fail."""


class RegistryOutcome(Enum):
    """What `registry --select` did (hand-off section 2, step 3)."""

    REGISTERED = 0  # a new version, alias @challenger
    ALREADY_CHAMPION = 3  # the selected run is the champion's: nothing to do


@dataclass(frozen=True)
class PromotionOutcome:
    """What `promote` decided (hand-off section 2, step 4)."""

    promoted: bool
    version: str | None
    failed: list[str] = field(default_factory=list)


def drift_command(
    current: Path, reference: Path, out_dir: Path, with_model: bool, params_file: Path
) -> list[str]:
    """Drift report of ``current`` against ``reference`` (contract 4).

    With the champion, the report also measures the AUC drop (concept drift);
    before the first champion exists it compares the data only. Every command
    reads the flow's ``params_file``, never a default params.yaml.
    """
    cmd = [
        "crediscore.monitoring.drift",
        "--reference",
        str(reference),
        "--current",
        str(current),
        "--out-dir",
        str(out_dir),
    ]
    if with_model:
        cmd += ["--model", CHAMPION_URI, "--metrics", str(METRICS_FILE)]
    return cmd + ["--params", str(params_file)]


def train_command(train_file: Path, params_file: Path) -> list[str]:
    """Retrain the champion's model, frozen hyper-parameters, new data."""
    return [
        "crediscore.models.train",
        "--model",
        "lightgbm",
        "--model-params",
        str(CHAMPION_PARAMS),
        "--train",
        str(train_file),
        "--output-dir",
        str(CHALLENGER_DIR),
        "--params",
        str(params_file),
    ]


def deploy_command(version: str) -> list[str]:
    """Arguments of the Blue/Green script for ``crediscore v<version>``.

    Args:
        version: The promoted Model Registry version.

    Returns:
        ``["--version", version]`` (docs/handoff/deploiement-apres-promotion.md).
    """
    return ["--version", version]


def registry_command(train_file: Path, params_file: Path) -> list[str]:
    """Register the best run trained on ``train_file`` as @challenger."""
    return [
        "crediscore.models.registry",
        "--select",
        "--train",
        str(train_file),
        "--params",
        str(params_file),
    ]


def promote_command(holdout: Path, output: Path, params_file: Path) -> list[str]:
    """Challenger against champion on the hold-out; decision in ``output``."""
    return [
        "crediscore.models.promote",
        "--data",
        str(holdout),
        "--output",
        str(output),
        "--params",
        str(params_file),
    ]


def registry_outcome(code: int) -> RegistryOutcome:
    """Read the exit code of `registry --select`.

    Raises:
        StepError: On any code other than 0 or 3 (no valid candidate, error).
    """
    if code == 0:
        return RegistryOutcome.REGISTERED
    if code == 3:
        return RegistryOutcome.ALREADY_CHAMPION
    raise StepError(f"registry --select failed with exit code {code}")


def promotion_outcome(
    code: int, decision: Mapping[str, Any] | None
) -> PromotionOutcome:
    """Read the exit code of `promote` and the decision file it wrote.

    Exit code 1 means both "the gate refused the challenger" and "an error
    happened", so the decision file tells them apart.

    Args:
        code: Exit code of `promote`.
        decision: The JSON it wrote to a fresh path, None if no file appeared.

    Returns:
        The decision; ``failed`` lists the refused checks.

    Raises:
        StepError: On an error, a missing decision, an unexpected exit code,
            a code that contradicts the decision, a ``failed`` that is not a
            list, or no challenger to judge
            (this is only called right after a registration).
    """
    if code not in (0, 1):
        raise StepError(f"promote stopped with exit code {code}")
    if decision is None:
        raise StepError(f"promote exited {code} but wrote no decision file")
    raw_failed = decision.get("failed", [])
    if not isinstance(raw_failed, list):
        raise StepError(f"promote decision 'failed' is not a list: {raw_failed!r}")
    failed = [str(item) for item in raw_failed]
    if failed and failed[0] == "error":
        raise StepError("promote failed: " + " ".join(failed[1:]))
    if failed and failed[0] in ("no_challenger", "already_champion"):
        # Only called after `registry` registered a challenger: a vanished
        # one means an earlier attempt may have moved @champion already.
        raise StepError(
            f"promote answered {failed[0]} right after registration:"
            " check the registry (@champion may have moved)"
        )
    promoted = bool(decision.get("promote"))
    if promoted != (code == 0):
        raise StepError(f"promote exit code {code} and decision {promoted} disagree")
    version = decision.get("challenger_version")
    return PromotionOutcome(promoted, None if version is None else str(version), failed)


def read_alert(report: Mapping[str, Any]) -> bool:
    """The `alert` key of a drift report (the only one that decides).

    Raises:
        StepError: If the key is missing or not a boolean.
    """
    alert = report.get("alert")
    if not isinstance(alert, bool):
        raise StepError(f"drift report has no boolean 'alert' key (got {alert!r})")
    return alert


def _fmt(value: Any) -> str:
    return "n/a" if value is None else f"{float(value):.3f}"


def drift_summary(report: Mapping[str, Any], key_features: Sequence[str]) -> str:
    """Markdown summary of a drift report, shown as a Prefect artifact."""
    psi = report.get("psi") or {}
    lines = [
        "## Drift report",
        "",
        f"- alert: {'**yes**' if report.get('alert') else 'no'}",
        f"- drift_share: {_fmt(report.get('drift_share'))}",
        f"- auc_drop: {_fmt(report.get('auc_drop'))}",
    ]
    lines += [f"- PSI {name}: {_fmt(psi.get(name))}" for name in key_features]
    return "\n".join(lines)


def training_decision(
    train_md5: str, champion_hash: str | None, challenger_hash: str | None
) -> TrainingDecision:
    """Should the training flow train on a file with md5 ``train_md5``?

    - champion trained on the same file: "skip_same_data" (hand-off: a
      persistent drift must not retrain on unchanged data every day);
    - no champion yet and a challenger already trained on this file: the
      gate refused the first model, "bootstrap_pending" (a human must look);
    - otherwise "train" (new data, or the very first model).
    """
    if champion_hash is not None:
        return "skip_same_data" if champion_hash == train_md5 else "train"
    if challenger_hash == train_md5:
        return "bootstrap_pending"
    return "train"


def pick_new_batch(
    candidates: Sequence[tuple[Path, float, str]], processed: Collection[str]
) -> tuple[Path, str] | None:
    """Newest incoming batch not processed yet.

    Args:
        candidates: (path, modification time, md5) of each incoming file.
        processed: md5 of the batches already handled.

    Returns:
        (path, md5) of the newest new batch, None if there is none.
    """
    for path, _, md5 in sorted(candidates, key=lambda c: c[1], reverse=True):
        if md5 not in processed:
            return path, md5
    return None

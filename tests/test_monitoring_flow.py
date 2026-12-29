"""Tests for the Prefect monitoring flow, with a scripted fake runner."""

import json
import os
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest
from prefect.testing.utilities import prefect_test_harness

from crediscore.data.refresh import file_md5
from crediscore.flows import monitoring_flow as mf
from crediscore.flows import runner
from crediscore.flows.steps import CHAMPION_URI, StepError
from crediscore.flows.training_flow import InvalidBatchError, TrainingResult

ROOT = Path(__file__).resolve().parents[1]
PARAMS = str(ROOT / "params.yaml")
DRIFT = "crediscore.monitoring.drift"


@pytest.fixture(scope="module", autouse=True)
def harness() -> Iterator[None]:
    with prefect_test_harness():
        yield


class Fake:
    """Fake runner (drift CLI, champion lookup) and fake triggers."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.codes: list[int] = [0]
        self.alert: object = True
        self.champion: str | None = "c" * 32
        self.subflows: list[dict[str, Any]] = []
        self.deployments: list[tuple[str, dict[str, Any], Any]] = []
        self.archived: list[tuple[list[Path], dict[str, str]]] = []
        self.archive_error: Exception | None = None
        self.archive_attempts = 0
        self.events: list[str] = []  # order of archive and trigger

    def run_module(self, args: Sequence[str]) -> int:
        self.calls.append(list(args))
        code = self.codes.pop(0) if len(self.codes) > 1 else self.codes[0]
        if code == 0:
            out = Path(args[args.index("--out-dir") + 1])
            out.mkdir(parents=True, exist_ok=True)
            report = {"alert": self.alert, "drift_share": 0.4, "psi": {}}
            (out / "latest.json").write_text(json.dumps(report), "utf-8")
            (out / "2026-12-28_060000.json").write_text(json.dumps(report), "utf-8")
            (out / "2026-12-28_060000.html").write_text("<html/>", "utf-8")
        return code

    def log_drift_report(self, files: Sequence[Path], tags: dict[str, str]) -> None:
        self.archive_attempts += 1
        if self.archive_error is not None:
            raise self.archive_error
        self.archived.append((list(files), tags))
        self.events.append("archive")

    def model_version_hash(self, alias: str) -> str | None:
        assert alias == "champion"
        return self.champion

    def training_flow(self, **kwargs: Any) -> TrainingResult:
        self.subflows.append(kwargs)
        self.events.append("trigger")
        return TrainingResult("kept_champion", "abc")

    def run_deployment(
        self, name: str, parameters: dict[str, Any], timeout: Any
    ) -> None:
        self.deployments.append((name, parameters, timeout))
        self.events.append("trigger")

    def drifted(self) -> list[str]:
        return [Path(c[c.index("--current") + 1]).name for c in self.calls]


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Fake:
    fake = Fake()
    monkeypatch.setattr(runner, "run_module", fake.run_module)
    monkeypatch.setattr(runner, "model_version_hash", fake.model_version_hash)
    monkeypatch.setattr(runner, "log_drift_report", fake.log_drift_report)
    monkeypatch.setattr(mf, "training_flow", fake.training_flow)
    monkeypatch.setattr(mf, "run_deployment", fake.run_deployment)
    monkeypatch.setattr(
        mf, "detect_drift", mf.detect_drift.with_options(retry_delay_seconds=0)
    )
    monkeypatch.setattr(
        mf,
        "archive_drift_report",
        mf.archive_drift_report.with_options(retry_delay_seconds=0),
    )
    monkeypatch.chdir(tmp_path)
    return fake


def incoming(name: str, content: bytes, mtime: float) -> Path:
    path = Path("data/incoming") / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    os.utime(path, (mtime, mtime))
    return path


def run(**kwargs: Any) -> str:
    return mf.monitoring_flow(params_file=PARAMS, **kwargs)


# --- bootstrap and batch choice --------------------------------------------


def test_no_champion_triggers_the_bootstrap_without_drift(fake: Fake) -> None:
    fake.champion = None
    assert run(trigger="subflow") == "bootstrap_triggered (kept_champion)"
    assert fake.subflows == [{"new_batches": [], "sync": False, "params_file": PARAMS}]
    assert fake.calls == []


def test_bootstrap_through_the_deployment(fake: Fake) -> None:
    fake.champion = None
    assert run() == "bootstrap_triggered"
    assert fake.deployments == [
        (mf.TRAINING_DEPLOYMENT, {"new_batches": [], "params_file": PARAMS}, 0)
    ]


def test_bootstrap_not_triggered_in_none_mode(fake: Fake) -> None:
    fake.champion = None
    assert run(trigger="none") == "bootstrap_not_triggered"
    assert fake.subflows == [] and fake.deployments == []


def test_no_incoming_batch_ends_the_run(fake: Fake) -> None:
    assert run() == "no_new_batch"
    assert fake.calls == []


def test_the_newest_unprocessed_batch_is_checked_then_marked(fake: Fake) -> None:
    incoming("old.parquet", b"old", 1_000)
    new = incoming("new.parquet", b"new", 2_000)
    assert run(trigger="none") == "alert_not_triggered"
    assert fake.drifted() == ["new.parquet"]
    assert mf.read_processed(mf.PROCESSED_FILE) == [file_md5(new)]
    run(trigger="none")
    assert fake.drifted() == ["new.parquet", "old.parquet"]
    assert run(trigger="none") == "no_new_batch"


def test_an_explicit_batch_is_not_marked_processed(fake: Fake) -> None:
    assert run(current="crisis.parquet", trigger="none") == "alert_not_triggered"
    assert fake.drifted() == ["crisis.parquet"]
    assert not mf.PROCESSED_FILE.exists()


# --- drift and trigger -----------------------------------------------------


def test_the_drift_cli_gets_the_champion_and_the_test_set(fake: Fake) -> None:
    run(current="b.parquet", trigger="none")
    cmd = fake.calls[0]
    assert cmd[0] == DRIFT
    assert cmd[cmd.index("--reference") + 1] == str(mf.REFERENCE)
    assert cmd[cmd.index("--model") + 1] == CHAMPION_URI
    assert cmd[cmd.index("--params") + 1] == PARAMS


def test_without_model_the_drift_cli_compares_data_only(fake: Fake) -> None:
    run(current="b.parquet", trigger="none", with_model=False)
    assert "--model" not in fake.calls[0]


def test_no_alert_triggers_nothing_and_marks_the_batch(fake: Fake) -> None:
    fake.alert = False
    batch = incoming("b.parquet", b"b", 1_000)
    assert run(trigger="subflow") == "no_alert"
    assert fake.subflows == []
    assert mf.read_processed(mf.PROCESSED_FILE) == [file_md5(batch)]


def test_an_alert_retrains_on_the_batch_as_a_subflow(fake: Fake) -> None:
    batch = incoming("b.parquet", b"b", 1_000)
    assert run(trigger="subflow") == "retraining_triggered (kept_champion)"
    assert fake.subflows == [
        {"new_batches": [str(batch)], "sync": False, "params_file": PARAMS}
    ]


def test_an_alert_fires_the_deployment_without_waiting(fake: Fake) -> None:
    assert run(current="b.parquet") == "retraining_triggered"
    assert fake.deployments == [
        (
            mf.TRAINING_DEPLOYMENT,
            {"new_batches": ["b.parquet"], "params_file": PARAMS},
            0,
        )
    ]


def test_a_test_set_scenario_is_never_added_to_the_training_data(
    fake: Fake,
) -> None:
    run(current="crisis.parquet", trigger="subflow", retrain_on_batch=False)
    assert fake.subflows == [{"new_batches": [], "sync": False, "params_file": PARAMS}]


def test_the_drift_summary_is_published(fake: Fake) -> None:
    run(current="b.parquet", trigger="none")
    assert Path("reports/drift/latest.json").is_file()
    assert mf.latest_html(mf.DRIFT_DIR) == Path("reports/drift/2026-12-28_060000.html")


# --- failures --------------------------------------------------------------


def test_a_failing_drift_cli_is_retried_once_then_fails(fake: Fake) -> None:
    batch = incoming("b.parquet", b"b", 1_000)
    fake.codes = [1]
    with pytest.raises(StepError, match="drift report failed"):
        run(trigger="subflow")
    assert len(fake.calls) == 2
    assert fake.subflows == []
    assert file_md5(batch) not in mf.read_processed(mf.PROCESSED_FILE)


def test_a_report_without_a_boolean_alert_fails(fake: Fake) -> None:
    fake.alert = "yes"
    with pytest.raises(StepError, match="alert"):
        run(current="b.parquet", trigger="subflow")
    assert fake.subflows == []


# --- helpers ---------------------------------------------------------------


def test_mark_processed_keeps_order_and_ignores_repeats(tmp_path: Path) -> None:
    path = tmp_path / "m" / "processed.json"
    assert mf.read_processed(path) == []
    for md5 in ("a", "b", "a"):
        mf.mark_processed(path, md5)
    assert mf.read_processed(path) == ["a", "b"]


def test_latest_html_without_report(tmp_path: Path) -> None:
    assert mf.latest_html(tmp_path) is None


def test_cli_defaults_to_a_local_subflow(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake_flow(**kwargs: Any) -> str:
        seen.update(kwargs)
        return "no_alert"

    monkeypatch.setattr(mf, "monitoring_flow", fake_flow)
    mf.main(["--current", "x.parquet", "--no-model", "--no-retrain-on-batch"])
    assert seen == {
        "current": "x.parquet",
        "trigger": "subflow",
        "with_model": False,
        "retrain_on_batch": False,
    }


# --- review fixes (adversarial review of lot B) ----------------------------


def test_the_reference_is_the_test_set() -> None:
    assert mf.REFERENCE == Path("data/processed/test.parquet")


def test_latest_html_is_the_newest(tmp_path: Path) -> None:
    for name, mtime in (("b.html", 2_000), ("a.html", 1_000), ("c.html", 1_500)):
        (tmp_path / name).write_text("x", "utf-8")
        os.utime(tmp_path / name, (mtime, mtime))
    assert mf.latest_html(tmp_path) == tmp_path / "b.html"


def test_a_batch_refused_by_training_is_marked_and_not_retried(
    fake: Fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refusing_flow(**kwargs: Any) -> TrainingResult:
        raise InvalidBatchError("b.parquet: invalid training batch: 3 repeated ids")

    monkeypatch.setattr(mf, "training_flow", refusing_flow)
    batch = incoming("b.parquet", b"b", 1_000)
    assert run(trigger="subflow") == "retraining_refused (invalid batch)"
    assert mf.read_processed(mf.PROCESSED_FILE) == [file_md5(batch)]
    assert run(trigger="subflow") == "no_new_batch"


def test_the_params_file_is_passed_to_the_training_flow(fake: Fake) -> None:
    run(current="b.parquet", trigger="subflow")
    run(current="b.parquet")
    assert fake.subflows[0]["params_file"] == PARAMS
    assert fake.deployments[0][1]["params_file"] == PARAMS


def test_other_training_errors_fail_and_keep_the_batch(
    fake: Fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A corrupt promote decision is a ValueError too (JSONDecodeError): it
    # must fail the run, not consume a good batch as "invalid".
    def broken_flow(**kwargs: Any) -> TrainingResult:
        raise json.JSONDecodeError("Expecting value", "", 0)

    monkeypatch.setattr(mf, "training_flow", broken_flow)
    batch = incoming("b.parquet", b"b", 1_000)
    with pytest.raises(json.JSONDecodeError):
        run(trigger="subflow")
    assert file_md5(batch) not in mf.read_processed(mf.PROCESSED_FILE)


# --- archived drift reports (lot D, S6) -------------------------------------


def test_the_drift_report_is_archived_before_the_trigger(fake: Fake) -> None:
    run(current="b.parquet", trigger="subflow")
    ((files, tags),) = fake.archived
    assert files == [
        Path("reports/drift/2026-12-28_060000.json"),
        Path("reports/drift/2026-12-28_060000.html"),
    ]
    assert tags == {"alert": "true", "batch": "b.parquet", "drift_share": "0.4"}
    assert fake.events == ["archive", "trigger"]


def test_a_report_without_alert_is_archived_too(fake: Fake) -> None:
    fake.alert = False
    assert run(current="b.parquet", trigger="none") == "no_alert"
    ((_, tags),) = fake.archived
    assert tags["alert"] == "false"


def test_without_a_timestamped_json_latest_is_archived(
    fake: Fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_json(args: Sequence[str]) -> int:
        code = Fake.run_module(fake, args)
        Path("reports/drift/2026-12-28_060000.json").unlink()
        return code

    monkeypatch.setattr(runner, "run_module", no_json)
    run(current="b.parquet", trigger="none")
    assert fake.archived[0][0][0] == Path("reports/drift/latest.json")


def test_no_html_report_is_an_error(
    fake: Fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_html(args: Sequence[str]) -> int:
        code = Fake.run_module(fake, args)
        Path("reports/drift/2026-12-28_060000.html").unlink()
        return code

    monkeypatch.setattr(runner, "run_module", no_html)
    with pytest.raises(StepError, match="HTML"):
        run(current="b.parquet", trigger="none")
    assert fake.archived == []


def test_a_failed_archive_is_retried_once_then_leaves_the_batch_unprocessed(
    fake: Fake,
) -> None:
    fake.archive_error = OSError("MLflow down")
    incoming("b1.parquet", b"one", 1_000)
    with pytest.raises(OSError, match="MLflow down"):
        run(trigger="subflow")
    assert fake.archive_attempts == 2
    assert fake.subflows == []
    assert not mf.PROCESSED_FILE.exists()

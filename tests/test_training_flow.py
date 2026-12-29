"""Tests for the Prefect training flow, with a scripted fake runner.

No MLflow, no DVC, no model is trained: `runner` is replaced by a fake that
records each command and answers with scripted exit codes. The flow runs for
real under Prefect's test harness, so retries are exercised too.
"""

import json
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from prefect.testing.utilities import prefect_test_harness

from crediscore.data.refresh import file_md5
from crediscore.flows import runner
from crediscore.flows import training_flow as tf
from crediscore.flows.steps import StepError

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "ci_sample.parquet"
PARAMS = str(ROOT / "params.yaml")


@pytest.fixture(scope="module", autouse=True)
def harness() -> Iterator[None]:
    with prefect_test_harness():
        yield


class FakeRunner:
    """Scripted stand-in for crediscore.flows.runner."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []
        self.codes: dict[str, list[int]] = {}  # module -> codes, last one sticks
        self.decisions: list[dict[str, Any] | None] = []  # what promote writes
        self.hashes: dict[str, str | None] = {"champion": None, "challenger": None}
        self.logged: list[tuple[Path, str]] = []
        self.downloads: list[str] = []
        self.download_result: Path | None = None
        self.scripts: list[tuple[Path, list[str]]] = []
        self.script_code = 0

    def _code(self, module: str) -> int:
        codes = self.codes.get(module, [0])
        return codes.pop(0) if len(codes) > 1 else codes[0]

    def run_module(self, args: Sequence[str]) -> int:
        self.calls.append(list(args))
        if args[0] == "crediscore.models.promote":
            decision = (
                self.decisions.pop(0)
                if len(self.decisions) > 1
                else (self.decisions[0] if self.decisions else None)
            )
            if decision is not None:
                output = Path(args[args.index("--output") + 1])
                output.write_text(json.dumps(decision), "utf-8")
        return self._code(args[0])

    def run_dvc(self, args: Sequence[str]) -> int:
        return self.run_module(["dvc", *args])

    def model_version_hash(self, alias: str) -> str | None:
        return self.hashes[alias]

    def log_refreshed_file(self, path: Path, md5: str) -> None:
        self.logged.append((path, md5))

    def download_refreshed_file(self, md5: str, dest_dir: Path) -> Path | None:
        self.downloads.append(md5)
        return self.download_result

    def run_script(self, path: Path, args: Sequence[str]) -> int:
        self.scripts.append((path, list(args)))
        return self.script_code

    def modules(self) -> list[str]:
        return [call[0] for call in self.calls]

    def train_file(self) -> Path:
        train = next(c for c in self.calls if c[0] == "crediscore.models.train")
        return Path(train[train.index("--train") + 1])


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FakeRunner:
    """A fake runner, a working directory with the processed files."""
    fake = FakeRunner()
    for name in (
        "run_module",
        "run_dvc",
        "model_version_hash",
        "log_refreshed_file",
        "download_refreshed_file",
        "run_script",
    ):
        monkeypatch.setattr(runner, name, getattr(fake, name))
    for name in ("sync_data", "train", "promote"):
        monkeypatch.setattr(
            tf, name, getattr(tf, name).with_options(retry_delay_seconds=0)
        )
    monkeypatch.chdir(tmp_path)
    rows = pd.read_parquet(FIXTURE)
    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)
    rows.iloc[:3000].to_parquet(processed / "train.parquet", index=False)
    rows.iloc[3000:3500].to_parquet(processed / "test.parquet", index=False)
    rows.iloc[3500:4000].to_parquet(processed / "holdout.parquet", index=False)
    rows.iloc[4000:].to_parquet(tmp_path / "batch.parquet", index=False)
    return fake


def train_md5() -> str:
    return file_md5(Path("data/processed/train.parquet"))


def run(**kwargs: Any) -> tf.TrainingResult:
    return tf.training_flow(params_file=PARAMS, **kwargs)


PROMOTED = {"promote": True, "challenger_version": 4, "failed": []}
REFUSED = {"promote": False, "challenger_version": 5, "failed": ["cost", "recall"]}
TRAIN, REGISTRY, PROMOTE = (
    "crediscore.models.train",
    "crediscore.models.registry",
    "crediscore.models.promote",
)


# --- happy paths -----------------------------------------------------------


def test_bootstrap_trains_registers_and_promotes(fake: FakeRunner) -> None:
    fake.decisions = [PROMOTED]
    result = run()
    assert result.status == "promoted"
    assert result.version == "4"
    assert result.train_md5 == train_md5()
    assert fake.modules() == [
        "dvc",
        "crediscore.data.validate",
        TRAIN,
        REGISTRY,
        PROMOTE,
    ]
    assert fake.train_file() == Path("data/processed/train.parquet")
    # Archived even unrefreshed: a later train.parquet must not lose it.
    assert fake.logged == [(Path("data/processed/train.parquet"), train_md5())]


def test_every_command_reads_the_flows_params_file(fake: FakeRunner) -> None:
    fake.decisions = [PROMOTED]
    run()
    readers = [c for c in fake.calls if c[0] != "dvc"]
    assert [c[0] for c in readers] == [
        "crediscore.data.validate",
        TRAIN,
        REGISTRY,
        PROMOTE,
    ]
    for call in readers:
        assert call[call.index("--params") + 1] == PARAMS


def test_same_data_as_the_champion_is_not_retrained(fake: FakeRunner) -> None:
    fake.hashes["champion"] = train_md5()
    result = run()
    assert result.status == "skipped_same_data"
    assert TRAIN not in fake.modules()
    assert fake.logged == []  # nothing trained, nothing archived


def test_new_batch_refreshes_the_data_and_keeps_a_better_champion(
    fake: FakeRunner,
) -> None:
    fake.hashes["champion"] = train_md5()
    fake.codes[PROMOTE] = [1]
    fake.decisions = [REFUSED]
    result = run(new_batches=["batch.parquet"])
    assert result.status == "kept_champion"
    assert result.failed == ["cost", "recall"]
    refreshed = fake.train_file()
    assert refreshed.parent == Path("data/refreshed")
    assert result.train_md5 == file_md5(refreshed) != train_md5()
    assert len(pd.read_parquet(refreshed)) == 4000  # 3000 train + 1000 new
    assert fake.logged == [(refreshed, result.train_md5)]


def test_the_refresh_starts_from_the_champions_refreshed_file(
    fake: FakeRunner, tmp_path: Path
) -> None:
    rows = pd.read_parquet(FIXTURE)
    champion_file = tmp_path / "data" / "refreshed" / "train_previous.parquet"
    champion_file.parent.mkdir(parents=True)
    rows.iloc[:2000].to_parquet(champion_file, index=False)
    fake.hashes["champion"] = file_md5(champion_file)
    fake.decisions = [PROMOTED]
    run(new_batches=["batch.parquet"])
    assert len(pd.read_parquet(fake.train_file())) == 3000  # 2000 + 1000


def test_a_missing_champion_file_is_downloaded(
    fake: FakeRunner, tmp_path: Path
) -> None:
    rows = pd.read_parquet(FIXTURE)
    elsewhere = tmp_path / "downloaded.parquet"
    rows.iloc[:1000].to_parquet(elsewhere, index=False)
    fake.hashes["champion"] = file_md5(elsewhere)
    fake.download_result = elsewhere
    assert run().status == "skipped_same_data"
    assert fake.downloads == [file_md5(elsewhere)]


def test_already_champion_stops_before_promotion(fake: FakeRunner) -> None:
    fake.codes[REGISTRY] = [3]
    assert run().status == "already_champion"
    assert PROMOTE not in fake.modules()


def test_a_refused_bootstrap_is_not_retrained(fake: FakeRunner) -> None:
    fake.hashes["challenger"] = train_md5()
    assert run().status == "bootstrap_pending"
    assert TRAIN not in fake.modules()
    assert fake.logged == []


def test_a_challenger_on_other_data_does_not_block_the_bootstrap(
    fake: FakeRunner,
) -> None:
    fake.hashes["challenger"] = "0" * 32
    fake.decisions = [PROMOTED]
    assert run().status == "promoted"


def test_without_sync_dvc_is_not_called(fake: FakeRunner) -> None:
    fake.decisions = [PROMOTED]
    run(sync=False)
    assert "dvc" not in fake.modules()


def test_each_promotion_attempt_writes_a_fresh_file(fake: FakeRunner) -> None:
    fake.decisions = [PROMOTED]
    run()
    run()
    outputs = [c[c.index("--output") + 1] for c in fake.calls if c[0] == PROMOTE]
    assert len(set(outputs)) == 2


def test_the_result_artifact_names_the_version_to_deploy() -> None:
    text = tf.result_markdown(tf.TrainingResult("promoted", "abc", "7"))
    assert "version to deploy: **crediscore v7**" in text
    kept = tf.result_markdown(tf.TrainingResult("kept_champion", "abc", "8", ["x"]))
    assert "version to deploy" not in kept
    assert "refused checks: x" in kept


# --- failures --------------------------------------------------------------


def test_invalid_raw_data_stops_the_flow_without_retry(fake: FakeRunner) -> None:
    fake.codes["crediscore.data.validate"] = [1]
    with pytest.raises(StepError, match="validation"):
        run()
    assert fake.modules().count("crediscore.data.validate") == 1
    assert TRAIN not in fake.modules()


def test_a_batch_that_leaks_test_rows_is_refused(
    fake: FakeRunner, tmp_path: Path
) -> None:
    leaked = pd.read_parquet("data/processed/test.parquet")
    leaked.to_parquet(tmp_path / "leaked.parquet", index=False)
    with pytest.raises(tf.InvalidBatchError, match="leaked.parquet.*would leak"):
        run(new_batches=["leaked.parquet"])
    assert TRAIN not in fake.modules()
    assert not Path("data/refreshed").exists()
    assert fake.logged == []


def test_dvc_pull_is_retried_twice(fake: FakeRunner) -> None:
    fake.codes["dvc"] = [1]
    with pytest.raises(StepError, match="dvc pull"):
        run()
    assert fake.modules() == ["dvc"] * 3


def test_train_is_retried_once(fake: FakeRunner) -> None:
    fake.codes[TRAIN] = [1]
    with pytest.raises(StepError, match="train failed"):
        run()
    assert fake.modules().count(TRAIN) == 2
    assert REGISTRY not in fake.modules()


def test_a_registry_failure_is_never_retried(fake: FakeRunner) -> None:
    fake.codes[REGISTRY] = [2]
    with pytest.raises(StepError, match="registry"):
        run()
    assert fake.modules().count(REGISTRY) == 1
    assert PROMOTE not in fake.modules()


def test_promote_without_a_decision_fails_after_one_retry(fake: FakeRunner) -> None:
    fake.codes[PROMOTE] = [1]
    fake.decisions = []
    with pytest.raises(StepError, match="no decision"):
        run()
    assert fake.modules().count(PROMOTE) == 2


def test_a_promote_error_is_retried_then_succeeds(fake: FakeRunner) -> None:
    fake.codes[PROMOTE] = [1, 0]
    fake.decisions = [{"promote": False, "failed": ["error", "boom"]}, PROMOTED]
    result = run()
    assert result.status == "promoted"
    assert fake.modules().count(PROMOTE) == 2


def test_an_unknown_champion_file_fails(fake: FakeRunner) -> None:
    fake.hashes["champion"] = "f" * 32
    with pytest.raises(StepError, match="champion's md5"):
        run()
    assert fake.downloads == ["f" * 32]
    assert TRAIN not in fake.modules()


def test_cli_passes_the_batches(
    fake: FakeRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    def fake_flow(**kwargs: Any) -> tf.TrainingResult:
        seen.update(kwargs)
        return tf.TrainingResult("skipped_same_data", "abc")

    monkeypatch.setattr(tf, "training_flow", fake_flow)
    tf.main(["--new-batch", "a.parquet", "--new-batch", "b.parquet", "--no-sync"])
    assert seen == {"new_batches": ["a.parquet", "b.parquet"], "sync": False}


# --- review fixes (adversarial review of lot B) ----------------------------


def test_promotion_is_judged_on_the_holdout_never_the_test_set(
    fake: FakeRunner,
) -> None:
    fake.decisions = [PROMOTED]
    run()
    promote = next(c for c in fake.calls if c[0] == PROMOTE)
    assert promote[promote.index("--data") + 1] == str(
        Path("data/processed/holdout.parquet")
    )


def test_a_batch_that_leaks_holdout_rows_is_refused(
    fake: FakeRunner, tmp_path: Path
) -> None:
    leaked = pd.read_parquet("data/processed/holdout.parquet").iloc[:1]
    fresh = pd.read_parquet("batch.parquet").iloc[:99]
    pd.concat([fresh, leaked]).to_parquet(tmp_path / "leaky.parquet", index=False)
    with pytest.raises(ValueError, match="1 rows of the test or hold-out"):
        run(new_batches=["leaky.parquet"])
    assert TRAIN not in fake.modules()


def test_a_promotion_retry_that_finds_no_challenger_fails_loudly(
    fake: FakeRunner,
) -> None:
    fake.codes[PROMOTE] = [1]
    fake.decisions = [
        {"promote": False, "failed": ["error", "tag write failed"]},
        {"promote": False, "failed": ["no_challenger"]},
    ]
    with pytest.raises(StepError, match="check the registry"):
        run()


def test_register_is_explicitly_never_retried() -> None:
    assert tf.register.retries == 0


# --- deploy after promotion (lot D2) ---------------------------------------


def deploy_script() -> Path:
    script = Path("scripts/deploy_blue_green.py")
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text("", "utf-8")
    return script


def test_a_promoted_version_is_deployed(fake: FakeRunner) -> None:
    script = deploy_script()
    fake.decisions = [PROMOTED]
    result = run()
    assert result.status == "promoted"
    assert result.deployed is True
    assert fake.scripts == [(script, ["--version", "4"])]


def test_a_failed_deploy_fails_the_flow_without_retry(fake: FakeRunner) -> None:
    deploy_script()
    fake.script_code = 1
    fake.decisions = [PROMOTED]
    with pytest.raises(StepError, match="exit code 1.*v4 is @champion"):
        run()
    assert len(fake.scripts) == 1


def test_deploy_is_explicitly_never_retried() -> None:
    assert tf.deploy.retries == 0


def test_without_the_deploy_script_nothing_is_deployed(fake: FakeRunner) -> None:
    fake.decisions = [PROMOTED]
    result = run()
    assert result.status == "promoted"
    assert result.deployed is False
    assert fake.scripts == []


def test_a_kept_champion_is_never_deployed(fake: FakeRunner) -> None:
    deploy_script()
    fake.codes[PROMOTE] = [1]
    fake.decisions = [REFUSED]
    result = run()
    assert result.status == "kept_champion"
    assert result.deployed is False
    assert fake.scripts == []


def test_same_data_is_never_deployed(fake: FakeRunner) -> None:
    deploy_script()
    fake.hashes["champion"] = train_md5()
    assert run().status == "skipped_same_data"
    assert fake.scripts == []


def test_already_champion_is_never_deployed(fake: FakeRunner) -> None:
    deploy_script()
    fake.codes[REGISTRY] = [3]
    assert run().status == "already_champion"
    assert fake.scripts == []


def test_a_promotion_without_a_version_fails_before_deploying(
    fake: FakeRunner,
) -> None:
    deploy_script()
    fake.decisions = [{"promote": True, "failed": []}]
    with pytest.raises(StepError, match="no version to deploy"):
        run()
    assert fake.scripts == []


def test_the_result_artifact_says_whether_it_was_deployed() -> None:
    done = tf.result_markdown(tf.TrainingResult("promoted", "abc", "7", deployed=True))
    assert "- deployed: yes" in done
    missing = tf.result_markdown(tf.TrainingResult("promoted", "abc", "7"))
    assert "- deployed: no (deploy script missing)" in missing
    kept = tf.result_markdown(tf.TrainingResult("kept_champion", "abc", "8", ["x"]))
    assert "deployed" not in kept

"""Tests for the pure decisions of the Prefect flows (no Prefect, no MLflow)."""

from pathlib import Path

import pytest

from crediscore.flows.steps import (
    PromotionOutcome,
    RegistryOutcome,
    StepError,
    drift_command,
    drift_summary,
    pick_new_batch,
    promote_command,
    promotion_outcome,
    read_alert,
    registry_command,
    registry_outcome,
    train_command,
    training_decision,
)

TRAIN = Path("data/refreshed/train_abc.parquet")
PARAMS = Path("cfg/other_params.yaml")

# --- commands (hand-off section 2) -----------------------------------------


def test_drift_command_with_the_champion() -> None:
    cmd = drift_command(
        Path("data/incoming/b.parquet"),
        Path("data/processed/test.parquet"),
        Path("reports/drift"),
        with_model=True,
        params_file=PARAMS,
    )
    assert cmd == [
        "crediscore.monitoring.drift",
        "--reference",
        str(Path("data/processed/test.parquet")),
        "--current",
        str(Path("data/incoming/b.parquet")),
        "--out-dir",
        str(Path("reports/drift")),
        "--model",
        "models:/crediscore@champion",
        "--metrics",
        str(Path("reports/metrics.json")),
        "--params",
        str(PARAMS),
    ]


def test_drift_command_without_a_champion_has_no_model() -> None:
    cmd = drift_command(Path("c"), Path("r"), Path("o"), False, PARAMS)
    assert "--model" not in cmd and "--metrics" not in cmd


def test_train_command_uses_the_frozen_champion_params() -> None:
    assert train_command(TRAIN, PARAMS) == [
        "crediscore.models.train",
        "--model",
        "lightgbm",
        "--model-params",
        str(Path("configs/champion_model_params.json")),
        "--train",
        str(TRAIN),
        "--output-dir",
        str(Path("models/challenger")),
        "--params",
        str(PARAMS),
    ]


def test_registry_command_passes_the_same_training_file() -> None:
    assert registry_command(TRAIN, PARAMS) == [
        "crediscore.models.registry",
        "--select",
        "--train",
        str(TRAIN),
        "--params",
        str(PARAMS),
    ]


def test_promote_command_writes_a_fresh_decision_file() -> None:
    out = Path("reports/promotion/run1.json")
    holdout = Path("data/processed/holdout.parquet")
    assert promote_command(holdout, out, PARAMS) == [
        "crediscore.models.promote",
        "--data",
        str(holdout),
        "--output",
        str(out),
        "--params",
        str(PARAMS),
    ]


# --- exit codes ------------------------------------------------------------


def test_registry_codes() -> None:
    assert registry_outcome(0) is RegistryOutcome.REGISTERED
    assert registry_outcome(3) is RegistryOutcome.ALREADY_CHAMPION
    for code in (1, 2, -9):
        with pytest.raises(StepError, match="registry"):
            registry_outcome(code)


def test_promotion_code_0_is_a_promotion_with_the_version() -> None:
    decision = {"promote": True, "failed": [], "challenger_version": "4"}
    assert promotion_outcome(0, decision) == PromotionOutcome(True, "4", [])


def test_promotion_code_1_with_failed_checks_keeps_the_champion() -> None:
    decision = {"promote": False, "failed": ["auc", "cost"], "challenger_version": "4"}
    assert promotion_outcome(1, decision) == PromotionOutcome(
        False, "4", ["auc", "cost"]
    )


def test_promotion_error_is_raised_not_read_as_a_refusal() -> None:
    decision = {"promote": False, "failed": ["error", "MLflow down"]}
    with pytest.raises(StepError, match="MLflow down"):
        promotion_outcome(1, decision)


def test_promotion_without_a_decision_file_is_an_error() -> None:
    for code in (0, 1):
        with pytest.raises(StepError, match="no decision"):
            promotion_outcome(code, None)


def test_promotion_code_and_decision_must_agree() -> None:
    with pytest.raises(StepError, match="disagree"):
        promotion_outcome(0, {"promote": False, "failed": ["auc"]})
    with pytest.raises(StepError, match="disagree"):
        promotion_outcome(1, {"promote": True, "failed": []})


def test_promotion_unexpected_code_is_an_error() -> None:
    with pytest.raises(StepError, match="exit code 2"):
        promotion_outcome(2, {"promote": False, "failed": []})


# --- drift report (contract 4) ---------------------------------------------


def test_read_alert() -> None:
    assert read_alert({"alert": True}) is True
    assert read_alert({"alert": False}) is False


@pytest.mark.parametrize("report", [{}, {"alert": "yes"}, {"alert": None}])
def test_read_alert_needs_a_boolean(report: dict[str, object]) -> None:
    with pytest.raises(StepError, match="alert"):
        read_alert(report)


def test_drift_summary_lists_the_reasons() -> None:
    report = {
        "alert": True,
        "drift_share": 0.4,
        "auc_drop": 0.05,
        "psi": {"AMT_INCOME_TOTAL": 0.26, "EXT_SOURCE_2": 0.01},
    }
    text = drift_summary(report, ["AMT_INCOME_TOTAL", "EXT_SOURCE_2"])
    assert "alert: **yes**" in text
    assert "0.400" in text and "0.050" in text and "0.260" in text


def test_drift_summary_handles_missing_values() -> None:
    text = drift_summary({"alert": False, "drift_share": 0.0, "auc_drop": None}, [])
    assert "alert: no" in text and "auc_drop: n/a" in text


# --- training decision (hand-off: md5 guard, bootstrap) --------------------


def test_new_data_against_the_champion_is_trained() -> None:
    assert training_decision("new", champion_hash="old", challenger_hash=None) == (
        "train"
    )


def test_same_data_as_the_champion_is_skipped() -> None:
    assert training_decision("same", "same", None) == "skip_same_data"


def test_without_champion_the_first_model_is_trained() -> None:
    assert training_decision("x", None, None) == "train"
    assert training_decision("x", None, "other") == "train"


def test_without_champion_a_refused_bootstrap_is_not_retried() -> None:
    assert training_decision("x", None, "x") == "bootstrap_pending"


# --- incoming batches ------------------------------------------------------


def test_pick_the_newest_unprocessed_batch() -> None:
    candidates = [
        (Path("a.parquet"), 1.0, "md5a"),
        (Path("c.parquet"), 3.0, "md5c"),
        (Path("b.parquet"), 2.0, "md5b"),
    ]
    assert pick_new_batch(candidates, processed=set()) == (Path("c.parquet"), "md5c")
    assert pick_new_batch(candidates, processed={"md5c"}) == (
        Path("b.parquet"),
        "md5b",
    )
    assert pick_new_batch(candidates, {"md5a", "md5b", "md5c"}) is None
    assert pick_new_batch([], set()) is None


@pytest.mark.parametrize("reason", ["no_challenger", "already_champion"])
def test_a_vanished_challenger_after_registration_is_an_error(reason: str) -> None:
    # Review of lot B: a retried promote whose first attempt moved @champion
    # answers no_challenger; reading it as a refusal would hide the promotion.
    with pytest.raises(StepError, match="check the registry"):
        promotion_outcome(1, {"promote": False, "failed": [reason]})


@pytest.mark.parametrize("failed", ["error", {"error": 1}, 3])
def test_a_failed_field_that_is_not_a_list_is_an_error(failed: object) -> None:
    # A string would be read character by character ("e", "r", ...).
    with pytest.raises(StepError, match="not a list"):
        promotion_outcome(1, {"promote": False, "failed": failed})


def test_a_decision_without_a_version_has_no_version() -> None:
    outcome = promotion_outcome(1, {"promote": False, "failed": ["cost"]})
    assert outcome.version is None


def test_deploy_command_names_the_version() -> None:
    from crediscore.flows.steps import DEPLOY_SCRIPT, deploy_command

    assert DEPLOY_SCRIPT == Path("scripts/deploy_blue_green.py")
    assert deploy_command("4") == ["--version", "4"]

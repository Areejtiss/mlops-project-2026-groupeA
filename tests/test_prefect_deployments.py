"""prefect.yaml points at real flows, and the demo command feeds data/incoming/."""

from pathlib import Path

import pandas as pd
import pytest
import yaml

from crediscore.config import load_params
from crediscore.flows import demo
from crediscore.flows.monitoring_flow import TRAINING_DEPLOYMENT, monitoring_flow
from crediscore.flows.training_flow import training_flow

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "ci_sample.parquet"


@pytest.fixture(scope="module")
def deployments() -> dict[str, dict[str, object]]:
    spec = yaml.safe_load((ROOT / "prefect.yaml").read_text("utf-8"))
    return {d["name"]: d for d in spec["deployments"]}


def test_entrypoints_name_the_flows(deployments: dict[str, dict[str, object]]) -> None:
    for name, flow in (
        ("crediscore-training", training_flow),
        ("crediscore-monitoring", monitoring_flow),
    ):
        path, func = str(deployments[name]["entrypoint"]).split(":")
        assert (ROOT / path).is_file()
        assert func == flow.fn.__name__
        assert flow.name == name


def test_the_trigger_targets_the_training_deployment(
    deployments: dict[str, dict[str, object]],
) -> None:
    flow_name, deployment = TRAINING_DEPLOYMENT.split("/")
    assert flow_name == training_flow.name
    assert deployment in deployments


def test_one_run_at_a_time_and_a_daily_schedule(
    deployments: dict[str, dict[str, object]],
) -> None:
    for spec in deployments.values():
        assert spec["concurrency_limit"] == 1
        assert spec["work_pool"] == {"name": "crediscore-pool"}
    assert "schedules" not in deployments["crediscore-training"]
    assert deployments["crediscore-monitoring"]["schedules"] == [
        {"cron": "0 6 * * *", "timezone": "Europe/Paris"}
    ]


def test_demo_drops_a_batch_with_a_scenario() -> None:
    params = load_params(ROOT / "params.yaml")
    batch = pd.read_parquet(FIXTURE)
    same = demo.prepare_batch(batch, None, params.drift, params.target)
    assert same is batch
    drifted = demo.prepare_batch(batch, "concept_drift", params.drift, params.target)
    assert drifted[params.target].sum() > batch[params.target].sum()
    assert demo.incoming_name(2, "concept_drift") == "batch_2_concept_drift.parquet"
    assert demo.incoming_name(1, None) == "batch_1.parquet"


def test_demo_cli_writes_into_incoming(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(demo, "PRODUCTION_DIR", tmp_path / "production")
    monkeypatch.setattr(demo, "load_params", lambda: load_params(ROOT / "params.yaml"))
    (tmp_path / "production").mkdir()
    pd.read_parquet(FIXTURE).to_parquet(tmp_path / "production" / "batch_1.parquet")
    demo.main(["--batch", "1", "--incoming", str(tmp_path / "in")])
    assert len(pd.read_parquet(tmp_path / "in" / "batch_1.parquet")) == 5000

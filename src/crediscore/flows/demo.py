"""Drop a production batch into data/incoming/ for the monitoring flow.

Usage:
    poetry run python -m crediscore.flows.demo --batch 1
    poetry run python -m crediscore.flows.demo --batch 1 --scenario concept_drift

The monitoring flow checks the newest unprocessed file of data/incoming/.
In production that folder is fed by the data team; for a demo this command
copies production batch ``--batch`` (data/production/, DVC stage
`production`), optionally passed through a drift scenario first.

`inclusion_campaign` resamples with replacement, so its batch repeats client
ids: the monitoring flow sees the drift, but the training flow refuses it as
training data (by design, see crediscore.data.refresh.validate_batch).
"""

import argparse
from pathlib import Path

import pandas as pd

from crediscore.config import DriftConfig, load_params
from crediscore.data.production import PRODUCTION_DIR, batch_path
from crediscore.monitoring.simulator import SCENARIOS, simulate

INCOMING_DIR = Path("data/incoming")


def incoming_name(number: int, scenario: str | None) -> str:
    """File name of the dropped batch, e.g. batch_1_concept_drift.parquet."""
    suffix = f"_{scenario}" if scenario else ""
    return f"batch_{number}{suffix}.parquet"


def prepare_batch(
    batch: pd.DataFrame, scenario: str | None, config: DriftConfig, target: str
) -> pd.DataFrame:
    """The batch as is, or after the scenario."""
    if scenario is None:
        return batch
    return simulate(scenario, batch, config, target)


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batch", type=int, required=True, help="numbered from 1")
    parser.add_argument("--scenario", choices=SCENARIOS, default=None)
    parser.add_argument("--incoming", type=Path, default=INCOMING_DIR)
    args = parser.parse_args(argv)
    params = load_params()
    source = batch_path(PRODUCTION_DIR, args.batch)
    batch = prepare_batch(
        pd.read_parquet(source), args.scenario, params.drift, params.target
    )
    args.incoming.mkdir(parents=True, exist_ok=True)
    out = args.incoming / incoming_name(args.batch, args.scenario)
    batch.to_parquet(out, index=False)
    print(f"Wrote {out} ({len(batch):,} rows) from {source}")


if __name__ == "__main__":
    main()

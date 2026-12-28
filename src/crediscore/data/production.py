"""DVC stage `production` - labelled batches of future traffic for the loop.

Usage:
    poetry run python -m crediscore.data.production

The retraining loop needs new labelled data that no evaluation has read.
`featurize` samples `data.sample_size` raw rows (train and test) and `holdout`
draws `data.holdout_size` more for promotion. This stage takes rows from what
is left, so a model retrained on these batches never sees a test or hold-out
row: `data.production_batches` disjoint batches of about
`data.production_batch_size` rows, stratified on the target, seeded with
`data.random_state`, featurized exactly like the sample.

Output: data/production/batch_1.parquet ... batch_<n>.parquet
"""

from pathlib import Path

import pandas as pd

from crediscore.config import Params, load_params
from crediscore.data.featurize import (
    FEATURES_FILE,
    add_derived_features,
    drop_sparse_columns,
    fix_days_employed,
    output_columns,
)
from crediscore.data.holdout import HOLDOUT_FILE
from crediscore.data.sampling import stratified_sample
from crediscore.data.schema import required_raw_columns

PRODUCTION_DIR = Path("data/production")


def batch_path(directory: Path, number: int) -> Path:
    """File of production batch ``number`` (numbered from 1)."""
    return directory / f"batch_{number}.parquet"


def production_batches(
    raw: pd.DataFrame, used_ids: pd.Series, params: Params
) -> list[pd.DataFrame]:
    """Draw and featurize the production batches.

    Args:
        raw: The raw application file.
        used_ids: `id_col` of every row already used (sample and hold-out).
        params: Validated parameters.

    Returns:
        `data.production_batches` disjoint featurized batches.

    Raises:
        ValueError: If too few unused raw rows remain.
    """
    data = params.data
    rest = raw[~raw[params.id_col].isin(used_ids)]
    needed = data.production_batches * data.production_batch_size
    if len(rest) < needed:
        raise ValueError(
            f"only {len(rest)} unused raw rows, the production pool needs {needed}"
        )
    batches = []
    for number in range(data.production_batches):
        batch = stratified_sample(
            rest, params.target, data.production_batch_size, data.random_state + number
        )
        rest = rest.drop(index=batch.index)
        batch, _ = drop_sparse_columns(
            batch, data.missing_threshold, keep=required_raw_columns(params)
        )
        batch = add_derived_features(fix_days_employed(batch))
        batches.append(batch[output_columns(params)].reset_index(drop=True))
    return batches


def main() -> None:
    """Command-line entry point (DVC stage `production`)."""
    params = load_params()
    processed = Path(params.data.processed_dir)
    used = pd.concat(
        pd.read_parquet(processed / name, columns=[params.id_col])[params.id_col]
        for name in (FEATURES_FILE, HOLDOUT_FILE)
    )
    batches = production_batches(pd.read_csv(params.data.raw_path), used, params)
    PRODUCTION_DIR.mkdir(parents=True, exist_ok=True)
    for number, batch in enumerate(batches, start=1):
        path = batch_path(PRODUCTION_DIR, number)
        batch.to_parquet(path, index=False)
        print(
            f"Wrote {path}: {len(batch):,} rows, "
            f"default rate {batch[params.target].mean():.4f}"
        )


if __name__ == "__main__":
    main()

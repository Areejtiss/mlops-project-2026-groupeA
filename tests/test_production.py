"""Tests for the production pool (labelled batches for the retraining loop).

The batches are raw rows outside the featurize sample AND outside the
promotion hold-out, so a model retrained on them never sees a test or
hold-out row.
"""

from pathlib import Path

import pandas as pd
import pytest

from crediscore.config import Params, load_params
from crediscore.data.featurize import featurize, output_columns
from crediscore.data.holdout import holdout
from crediscore.data.production import batch_path, production_batches
from test_holdout import raw_frame, small

ROOT = Path(__file__).resolve().parents[1]
RATE_TOLERANCE = 0.01


@pytest.fixture
def params() -> Params:
    return load_params(ROOT / "params.yaml")


@pytest.fixture
def synth(params: Params) -> tuple[pd.DataFrame, pd.Series, Params]:
    p = small(
        params,
        sample_size=1000,
        holdout_size=600,
        production_batches=3,
        production_batch_size=400,
    )
    raw = raw_frame(p, n=3000)
    features = featurize(raw, p)
    held = holdout(raw, features[p.id_col], p)
    used = pd.concat([features[p.id_col], held[p.id_col]])
    return raw, used, p


def test_batches_have_the_requested_count_and_size(
    synth: tuple[pd.DataFrame, pd.Series, Params],
) -> None:
    raw, used, p = synth
    batches = production_batches(raw, used, p)
    assert len(batches) == 3
    for batch in batches:
        assert abs(len(batch) - 400) <= 2  # one row per class of rounding


def test_batches_avoid_the_sample_and_the_holdout(
    synth: tuple[pd.DataFrame, pd.Series, Params],
) -> None:
    raw, used, p = synth
    for batch in production_batches(raw, used, p):
        assert not set(batch[p.id_col]) & set(used)


def test_batches_are_disjoint(
    synth: tuple[pd.DataFrame, pd.Series, Params],
) -> None:
    raw, used, p = synth
    ids = [set(b[p.id_col]) for b in production_batches(raw, used, p)]
    assert sum(len(s) for s in ids) == len(set().union(*ids))


def test_batches_keep_the_default_rate(
    synth: tuple[pd.DataFrame, pd.Series, Params],
) -> None:
    raw, used, p = synth
    rate = raw[p.target].mean()
    for batch in production_batches(raw, used, p):
        assert batch[p.target].mean() == pytest.approx(rate, abs=RATE_TOLERANCE)


def test_batches_are_featurized_like_the_sample(
    synth: tuple[pd.DataFrame, pd.Series, Params],
) -> None:
    raw, used, p = synth
    for batch in production_batches(raw, used, p):
        assert list(batch.columns) == output_columns(p)
        assert batch["EMPLOYED_YEARS"].isna().any()  # sentinel fixed


def test_batches_are_reproducible(
    synth: tuple[pd.DataFrame, pd.Series, Params],
) -> None:
    raw, used, p = synth
    for a, b in zip(production_batches(raw, used, p), production_batches(raw, used, p)):
        pd.testing.assert_frame_equal(a, b)


def test_too_few_unused_rows_is_rejected(
    synth: tuple[pd.DataFrame, pd.Series, Params],
) -> None:
    raw, used, p = synth
    greedy = small(p, production_batches=10, production_batch_size=400)
    with pytest.raises(ValueError, match="production"):
        production_batches(raw, used, greedy)


def test_batch_files_are_numbered_from_one() -> None:
    assert batch_path(Path("data/production"), 1) == Path(
        "data/production/batch_1.parquet"
    )

"""Tests for the training-data refresh of the retraining loop."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from crediscore.config import Params, load_params
from crediscore.data.refresh import (
    find_training_file,
    refresh_training_data,
    validate_batch,
    write_refreshed,
)
from crediscore.models.train import file_md5

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "ci_sample.parquet"


@pytest.fixture
def params() -> Params:
    return load_params(ROOT / "params.yaml")


@pytest.fixture
def frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(training base, new labelled batch, forbidden test/hold-out rows)."""
    rows = pd.read_parquet(FIXTURE)
    return rows.iloc[:3000], rows.iloc[3000:4000], rows.iloc[4000:]


# --- validate_batch --------------------------------------------------------


def test_a_clean_batch_is_accepted(
    frames: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame], params: Params
) -> None:
    _, batch, forbidden = frames
    validate_batch(batch, params, forbidden_ids=forbidden[params.id_col])


def test_a_batch_with_test_or_holdout_rows_is_rejected(
    frames: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame], params: Params
) -> None:
    _, batch, forbidden = frames
    leaky = pd.concat([batch, forbidden.iloc[:3]])
    with pytest.raises(ValueError, match="3 rows of the test or hold-out"):
        validate_batch(leaky, params, forbidden_ids=forbidden[params.id_col])


def test_an_unlabelled_batch_is_rejected(
    frames: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame], params: Params
) -> None:
    _, batch, forbidden = frames
    with pytest.raises(ValueError, match="TARGET"):
        validate_batch(batch.drop(columns=["TARGET"]), params, forbidden[params.id_col])
    partly = batch.assign(TARGET=batch["TARGET"].astype(float))
    partly.iloc[0, partly.columns.get_loc("TARGET")] = np.nan
    with pytest.raises(ValueError, match="missing label"):
        validate_batch(partly, params, forbidden[params.id_col])


def test_a_batch_with_labels_outside_0_1_is_rejected(
    frames: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame], params: Params
) -> None:
    _, batch, forbidden = frames
    odd = batch.assign(TARGET=batch["TARGET"].replace({1: 2}))
    with pytest.raises(ValueError, match="0 or 1"):
        validate_batch(odd, params, forbidden[params.id_col])


def test_a_batch_with_repeated_clients_is_rejected(
    frames: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame], params: Params
) -> None:
    _, batch, forbidden = frames
    resampled = pd.concat([batch, batch.iloc[:5]])  # e.g. an inclusion batch
    with pytest.raises(ValueError, match="repeated"):
        validate_batch(resampled, params, forbidden[params.id_col])


def test_a_batch_with_other_columns_is_rejected(
    frames: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame], params: Params
) -> None:
    _, batch, forbidden = frames
    with pytest.raises(ValueError, match="columns"):
        validate_batch(batch.assign(EXTRA=1), params, forbidden[params.id_col])
    with pytest.raises(ValueError, match="columns"):
        validate_batch(batch.iloc[:, ::-1], params, forbidden[params.id_col])


def test_an_empty_batch_is_rejected(
    frames: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame], params: Params
) -> None:
    _, batch, forbidden = frames
    with pytest.raises(ValueError, match="empty"):
        validate_batch(batch.iloc[:0], params, forbidden[params.id_col])


# --- refresh_training_data -------------------------------------------------


def test_refresh_appends_the_new_batches(
    frames: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame], params: Params
) -> None:
    base, batch, _ = frames
    out = refresh_training_data(base, [batch.iloc[:500], batch.iloc[500:]], params)
    assert len(out) == len(base) + len(batch)
    assert list(out.columns) == list(base.columns)
    assert out.index.equals(pd.RangeIndex(len(out)))


def test_refresh_keeps_the_most_recent_label_of_a_client(
    frames: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame], params: Params
) -> None:
    base, _, _ = frames
    again = base.iloc[:10].assign(TARGET=1 - base["TARGET"].iloc[:10])
    out = refresh_training_data(base, [again], params)
    assert len(out) == len(base)
    relabelled = out.set_index(params.id_col).loc[again[params.id_col], "TARGET"]
    assert relabelled.tolist() == again["TARGET"].tolist()


def test_refresh_does_not_modify_its_inputs(
    frames: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame], params: Params
) -> None:
    base, batch, _ = frames
    before = base.copy(), batch.copy()
    refresh_training_data(base, [batch], params)
    pd.testing.assert_frame_equal(base, before[0])
    pd.testing.assert_frame_equal(batch, before[1])


def test_refresh_needs_a_batch(
    frames: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame], params: Params
) -> None:
    with pytest.raises(ValueError, match="no new batch"):
        refresh_training_data(frames[0], [], params)


# --- content-addressed files -----------------------------------------------


def test_refreshed_file_is_named_after_its_md5(
    frames: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame], tmp_path: Path
) -> None:
    base, _, _ = frames
    path = write_refreshed(base, tmp_path)
    assert path.parent == tmp_path
    assert path.name == f"train_{file_md5(path)[:12]}.parquet"
    assert list(tmp_path.iterdir()) == [path]  # no temporary file left


def test_writing_the_same_data_twice_gives_the_same_file(
    frames: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame], tmp_path: Path
) -> None:
    base, _, _ = frames
    first = write_refreshed(base, tmp_path)
    assert write_refreshed(base, tmp_path) == first
    assert len(list(tmp_path.iterdir())) == 1


def test_find_training_file_by_md5(
    frames: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame], tmp_path: Path
) -> None:
    base, batch, _ = frames
    a = write_refreshed(base, tmp_path / "refreshed")
    b = write_refreshed(batch, tmp_path / "refreshed")
    train = tmp_path / "train.parquet"
    batch.iloc[:10].to_parquet(train)
    candidates = [train, *sorted((tmp_path / "refreshed").glob("*.parquet"))]
    assert find_training_file(file_md5(a), candidates) == a
    assert find_training_file(file_md5(b), candidates) == b
    assert find_training_file(file_md5(train), candidates) == train
    assert find_training_file("0" * 32, candidates) is None
    # A missing candidate (train.parquet not pulled yet) is skipped.
    assert find_training_file(file_md5(a), [tmp_path / "missing.parquet", a]) == a


# --- review fixes (adversarial review of lot B) ----------------------------


def test_a_single_repeated_id_is_refused(
    frames: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame], params: Params
) -> None:
    _, batch, forbidden = frames
    once = pd.concat([batch, batch.iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError, match="1 repeated client id"):
        validate_batch(once, params, forbidden[params.id_col])


def test_a_single_leaked_row_is_refused(
    frames: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame], params: Params
) -> None:
    _, batch, forbidden = frames
    leaky = pd.concat([batch, forbidden.iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError, match="1 rows of the test or hold-out"):
        validate_batch(leaky, params, forbidden[params.id_col])

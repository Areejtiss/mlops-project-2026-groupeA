"""Training-data refresh for the retraining loop (training_flow).

A retraining only makes sense on new data. The flow takes the champion's
training file, appends new LABELLED batches (production traffic whose outcome
is now known) and trains the challenger on the result.

Rules:
    - every new batch passes `validate_batch` first (blocking): same columns
      as the featurized sample, labels 0/1 without gaps, no repeated client,
      and no row of the test set or the promotion hold-out (that would leak);
    - the refresh is cumulative: the base is the CHAMPION's training file,
      never a rejected challenger's;
    - a refreshed file is content addressed, data/refreshed/train_<md5>.parquet,
      written once and never overwritten, so the champion's `train_data_hash`
      always names an existing file.

In code:
    validate_batch(batch, params, forbidden_ids=test_and_holdout_ids)
    refreshed = refresh_training_data(base, [batch], params)
    path = write_refreshed(refreshed, REFRESHED_DIR)
    base_path = find_training_file(champion_md5, candidates)
"""

import hashlib
import os
import tempfile
from collections.abc import Iterable, Sequence
from pathlib import Path

import pandas as pd

from crediscore.config import Params
from crediscore.data.featurize import output_columns

REFRESHED_DIR = Path("data/refreshed")
# Characters of the md5 kept in a refreshed file name.
NAME_MD5_CHARS = 12


def file_md5(path: Path) -> str:
    """md5 of a file's bytes (same as crediscore.models.train.file_md5)."""
    return hashlib.md5(path.read_bytes()).hexdigest()


def validate_batch(
    batch: pd.DataFrame, params: Params, forbidden_ids: Iterable[object]
) -> None:
    """Check that a new labelled batch can become training data.

    Args:
        batch: The new batch, featurized.
        params: Validated parameters.
        forbidden_ids: `id_col` of the test set and of the promotion hold-out.

    Raises:
        ValueError: With every problem found, if any.
    """
    problems: list[str] = []
    if batch.empty:
        problems.append("the batch is empty")
    expected = output_columns(params)
    if list(batch.columns) != expected:
        problems.append(
            f"columns differ from the featurized sample: missing "
            f"{sorted(set(expected) - set(batch.columns))}, extra "
            f"{sorted(set(batch.columns) - set(expected))} (order matters too)"
        )
    target = params.target
    if target not in batch.columns:
        problems.append(f"no {target} column: an unlabelled batch cannot be trained on")
    else:
        labels = batch[target]
        if labels.isna().any():
            problems.append(f"{int(labels.isna().sum())} missing label(s) in {target}")
        if not labels.dropna().isin([0, 1]).all():
            problems.append(f"{target} values must be 0 or 1")
    if params.id_col in batch.columns:
        ids = batch[params.id_col]
        repeated = int(ids.duplicated().sum())
        if repeated:
            problems.append(f"{repeated} repeated client id(s) (resampled traffic?)")
        leaked = int(ids.isin(set(forbidden_ids)).sum())
        if leaked:
            problems.append(f"{leaked} rows of the test or hold-out set would leak")
    if problems:
        raise ValueError("invalid training batch: " + "; ".join(problems))


def refresh_training_data(
    base: pd.DataFrame, batches: Sequence[pd.DataFrame], params: Params
) -> pd.DataFrame:
    """Append new batches to the base; a client's most recent row wins.

    Args:
        base: The champion's training data.
        batches: New validated batches, oldest first.
        params: Validated parameters.

    Returns:
        The refreshed training data, with a fresh index.

    Raises:
        ValueError: If ``batches`` is empty (nothing would change).
    """
    if not batches:
        raise ValueError("no new batch: the training data would not change")
    combined = pd.concat([base, *batches], ignore_index=True)
    latest = ~combined[params.id_col].duplicated(keep="last")
    return combined[latest].reset_index(drop=True)


def write_refreshed(df: pd.DataFrame, directory: Path) -> Path:
    """Write ``df`` once, under a name derived from its md5.

    Args:
        df: The refreshed training data.
        directory: Where refreshed files live (created if needed).

    Returns:
        ``directory/train_<md5 first 12 chars>.parquet``; an existing file
        with the same content is reused, never overwritten.
    """
    directory.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(suffix=".parquet", dir=directory)
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        df.to_parquet(tmp, index=False)
        final = directory / f"train_{file_md5(tmp)[:NAME_MD5_CHARS]}.parquet"
        if final.exists():
            tmp.unlink()
        else:
            tmp.replace(final)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return final


def find_training_file(md5: str, candidates: Iterable[Path]) -> Path | None:
    """The first candidate file whose md5 is ``md5``, None if there is none."""
    for path in candidates:
        if path.is_file() and file_md5(path) == md5:
            return path
    return None

"""Drift simulation: turn a clean batch into a "drifted" one.

Used to test the drift detection module (monitoring/drift.py) and the
monitoring flow, which needs realistic shifted traffic.

Three scenarios (SYNOPSIS section 5), one method each:
    economic_crisis     lower incomes, bigger loans, shorter employment
                        (data drift on the financial columns);
    inclusion_campaign  more young and thin-file applicants, more missing
                        external scores (data drift on who applies);
    concept_drift       one income group defaults more, the features do not
                        move (only a labelled batch can show it, via the AUC).

Usage:
    poetry run python -m crediscore.monitoring.simulator
        [--scenario economic_crisis|inclusion_campaign|concept_drift]
        [--input data/processed/test.parquet]
        [--output data/simulated/<scenario>.parquet]

In code:
    sim = DriftSimulator(params.drift)
    drifted = sim.economic_crisis(batch)            # seed from params.yaml
    drifted = sim.inclusion_campaign(batch, seed=3) # another reproducible draw
    drifted = sim.concept_drift(batch, target=params.target)

Scenarios work on featurized data (the output of the featurize stage). They
never modify the input DataFrame. Batches drawn from test.parquet serve drift
DETECTION only: they must never become training data (test rows would leak).
"""

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

from crediscore.config import DriftConfig, load_params
from crediscore.data.featurize import EXT_SOURCES, ext_source_flags, safe_divide
from crediscore.data.split import TEST_FILE

OUTPUT_DIR = Path("data/simulated")
SCENARIOS = ("economic_crisis", "inclusion_campaign", "concept_drift")

INCOME_COLS = ["AMT_INCOME_TOTAL"]
# Bigger loans for the same duration: credit and annuity grow together.
CREDIT_COLS = ["AMT_CREDIT", "AMT_ANNUITY"]
EMPLOYMENT_COLS = ["EMPLOYED_YEARS"]
# Derived from the columns above: recomputed so the batch stays consistent.
RATIO_COLS = ["ANNUITY_INCOME_RATIO", "CREDIT_INCOME_RATIO", "CREDIT_TERM"]
ECONOMIC_CRISIS_COLS = INCOME_COLS + CREDIT_COLS + EMPLOYMENT_COLS + RATIO_COLS

AGE_COL = "AGE_YEARS"
THIN_FILE_COL = "IS_THIN_FILE"
MISSING_COUNT_COL = "EXT_SOURCE_MISSING_COUNT"
BUREAU_COL = "AMT_REQ_CREDIT_BUREAU_YEAR"
INCLUSION_COLS = [AGE_COL, THIN_FILE_COL, MISSING_COUNT_COL, BUREAU_COL, *EXT_SOURCES]
INCOME_TYPE_COL = "NAME_INCOME_TYPE"

# Raking stops when both margins are this close to their targets.
RAKING_TOL = 1e-9
RAKING_MAX_ITER = 1000


def default_output(scenario: str) -> Path:
    """Where the CLI writes a scenario's batch by default."""
    return OUTPUT_DIR / f"{scenario}.parquet"


def _require(df: pd.DataFrame, cols: Sequence[str], scenario: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{scenario} needs columns {missing}")


def rake_probabilities(
    young: npt.NDArray[np.bool_],
    thin: npt.NDArray[np.bool_],
    young_share: float,
    thin_share: float,
    max_iter: int = RAKING_MAX_ITER,
    tol: float = RAKING_TOL,
) -> npt.NDArray[np.float64]:
    """Row probabilities that give both target shares (iterative raking).

    The 2 x 2 table (young x thin file) of the batch is rescaled, one margin
    at a time, until the young share and the thin-file share both reach their
    targets. Inside a cell every row keeps the same probability, so the
    dependence between age and thin file inside each group is preserved.

    Args:
        young: One flag per row, True if the applicant is young.
        thin: One flag per row, True if the applicant is thin file.
        young_share: Target share of young applicants, in ]0, 1[.
        thin_share: Target share of thin-file applicants, in ]0, 1[.
        max_iter: Raking iterations before giving up.
        tol: Largest accepted gap between a margin and its target.

    Returns:
        One probability per row, summing to 1.

    Raises:
        ValueError: If a group needed by a target is empty, or if the empty
            cells make the two targets impossible to reach together.
    """
    young = np.asarray(young, dtype=bool)
    thin = np.asarray(thin, dtype=bool)
    if not young.any() or young.all():
        raise ValueError("no applicant under the age limit, or no older one")
    if not thin.any() or thin.all():
        raise ValueError("no thin-file applicant, or no other one")

    counts = np.array(
        [
            [np.sum(young & thin), np.sum(young & ~thin)],
            [np.sum(~young & thin), np.sum(~young & ~thin)],
        ],
        dtype=float,
    )  # rows: young / older, columns: thin / not thin
    mass = counts / counts.sum()
    row_target = np.array([young_share, 1 - young_share])
    col_target = np.array([thin_share, 1 - thin_share])
    for _ in range(max_iter):
        mass *= (row_target / mass.sum(axis=1))[:, None]
        mass *= col_target / mass.sum(axis=0)
        if np.abs(mass.sum(axis=1) - row_target).max() < tol:
            break
    else:
        raise ValueError(
            f"cannot reach {young_share:.0%} young and {thin_share:.0%} thin file "
            f"with this batch (cells: {counts.astype(int).tolist()})"
        )

    per_row = np.divide(mass, counts, out=np.zeros_like(mass), where=counts > 0)
    probs: npt.NDArray[np.float64] = np.where(
        young,
        np.where(thin, per_row[0, 0], per_row[0, 1]),
        np.where(thin, per_row[1, 0], per_row[1, 1]),
    )
    normalized: npt.NDArray[np.float64] = probs / probs.sum()
    return normalized


class DriftSimulator:
    """Generate drifted copies of a batch, one method per scenario."""

    def __init__(self, config: DriftConfig) -> None:
        self.config = config

    def _rng(self, seed: int | None) -> np.random.Generator:
        return np.random.default_rng(self.config.seed if seed is None else seed)

    @staticmethod
    def _shift(
        values: pd.Series, factor: float, noise_std: float, rng: np.random.Generator
    ) -> pd.Series:
        """values * factor * (1 + N(0, noise_std)), never negative, NaN kept."""
        noise = 1 + rng.normal(0.0, noise_std, size=len(values))
        return (values * factor * noise).clip(lower=0)

    def economic_crisis(
        self, df: pd.DataFrame, seed: int | None = None
    ) -> pd.DataFrame:
        """Economic crisis: lower incomes, bigger loans, shorter employment.

        Income is multiplied by ``income_factor``, credit and annuity by
        ``credit_factor``, employment seniority by ``employment_factor``, each
        with its own gaussian noise. The income/credit ratios are recomputed.
        Every other column is left exactly as it was.

        Args:
            df: Featurized batch (must contain ``ECONOMIC_CRISIS_COLS``).
            seed: Random seed; defaults to ``drift.seed`` from params.yaml.

        Returns:
            A drifted copy of ``df`` (same rows, columns and index).

        Raises:
            ValueError: If a required column is missing.
        """
        _require(df, ECONOMIC_CRISIS_COLS, "economic_crisis")
        cfg = self.config.economic_crisis
        rng = self._rng(seed)
        out = df.copy()
        for cols, factor in [
            (INCOME_COLS, cfg.income_factor),
            (CREDIT_COLS, cfg.credit_factor),
            (EMPLOYMENT_COLS, cfg.employment_factor),
        ]:
            for col in cols:
                out[col] = self._shift(out[col], factor, cfg.noise_std, rng)

        out["ANNUITY_INCOME_RATIO"] = safe_divide(
            out["AMT_ANNUITY"], out["AMT_INCOME_TOTAL"]
        )
        out["CREDIT_INCOME_RATIO"] = safe_divide(
            out["AMT_CREDIT"], out["AMT_INCOME_TOTAL"]
        )
        out["CREDIT_TERM"] = safe_divide(out["AMT_ANNUITY"], out["AMT_CREDIT"])
        return out

    def inclusion_campaign(
        self, df: pd.DataFrame, seed: int | None = None
    ) -> pd.DataFrame:
        """Inclusion campaign: more young and thin-file applicants.

        1. The rows are redrawn with replacement, same batch size, with the
           probabilities of ``rake_probabilities``: about ``young_share`` of
           applicants under ``young_max_age`` and ``resample_thin_file_share``
           of thin-file applicants.
        2. In each EXT_SOURCE column, ``ext_source_missing_rate`` of the
           present values become missing (bureaus know these clients less).
        3. EXT_SOURCE_MISSING_COUNT and IS_THIN_FILE are recomputed with the
           featurize rule, so the final thin-file share is above step 1's.

        Every row is a copy of a real client: only the EXT_SOURCE columns and
        the two flags can differ. SK_ID_CURR may repeat (draw with
        replacement), so such a batch is traffic, never training data.

        Args:
            df: Featurized batch (must contain ``INCLUSION_COLS``).
            seed: Random seed; defaults to ``drift.seed`` from params.yaml.

        Returns:
            A drifted batch with the columns of ``df`` and a fresh index.

        Raises:
            ValueError: If a required column is missing, or if the batch
                cannot reach the target shares (see ``rake_probabilities``).
        """
        _require(df, INCLUSION_COLS, "inclusion_campaign")
        cfg = self.config.inclusion_campaign
        rng = self._rng(seed)

        # Missing age or flag counts as "not young" / "not thin" (NA-safe).
        young = (df[AGE_COL] < cfg.young_max_age).to_numpy(dtype=bool, na_value=False)
        thin = (df[THIN_FILE_COL] == 1).to_numpy(dtype=bool, na_value=False)
        try:
            probs = rake_probabilities(
                young, thin, cfg.young_share, cfg.resample_thin_file_share
            )
        except ValueError as err:
            if "age limit" in str(err):
                raise ValueError(
                    f"no applicant under {cfg.young_max_age:g} (or no older one)"
                ) from err
            raise
        rows = rng.choice(len(df), size=len(df), replace=True, p=probs)
        out = df.iloc[rows].reset_index(drop=True)

        for col in EXT_SOURCES:
            present = out[col].notna().to_numpy()
            removed = present & (rng.random(len(out)) < cfg.ext_source_missing_rate)
            out.loc[removed, col] = np.nan
        count, is_thin = ext_source_flags(out[EXT_SOURCES], out[BUREAU_COL])
        out[MISSING_COUNT_COL] = count.astype(df[MISSING_COUNT_COL].dtype)
        out[THIN_FILE_COL] = is_thin.astype(df[THIN_FILE_COL].dtype)
        return out

    def concept_drift(
        self, df: pd.DataFrame, target: str, seed: int | None = None
    ) -> pd.DataFrame:
        """Concept drift: one income group defaults more, features unchanged.

        In the ``income_type`` group of NAME_INCOME_TYPE, ``flip_share`` of the
        good payers (target 0) become defaults (target 1). No feature moves,
        so data drift tests stay quiet: the drift shows in the AUC of a
        labelled batch (``auc_drop``, contract 4) and in label-based fairness
        gaps. Missing labels stay missing.

        Args:
            df: Labelled featurized batch.
            target: Name of the target column (``params.target``).
            seed: Random seed; defaults to ``drift.seed`` from params.yaml.

        Returns:
            A copy of ``df`` with some labels of the group set to 1.

        Raises:
            ValueError: If the target or NAME_INCOME_TYPE is missing, if the
                group has no row in the batch, or if no label would change
                (no good payer, or too few for ``flip_share`` to round to 1).
        """
        _require(df, [target, INCOME_TYPE_COL], "concept_drift")
        cfg = self.config.concept_drift
        group = df[INCOME_TYPE_COL] == cfg.income_type
        if not group.any():
            raise ValueError(f"no '{cfg.income_type}' applicant in the batch")

        # Positions, not index labels: a duplicated label must not flip
        # rows outside the group.
        good = np.flatnonzero((group & (df[target] == 0)).to_numpy())
        size = round(cfg.flip_share * len(good))
        if size == 0:
            raise ValueError(
                f"no label to flip: {len(good)} good payer(s) in '{cfg.income_type}'"
                f", flip_share {cfg.flip_share}"
            )
        flipped = self._rng(seed).choice(good, size=size, replace=False)
        out = df.copy()
        out[target] = out[target].mask(np.isin(np.arange(len(out)), flipped), 1)
        return out


def simulate(
    scenario: str, batch: pd.DataFrame, config: DriftConfig, target: str
) -> pd.DataFrame:
    """Run one scenario by name (the CLI's dispatch)."""
    sim = DriftSimulator(config)
    if scenario == "economic_crisis":
        return sim.economic_crisis(batch)
    if scenario == "inclusion_campaign":
        return sim.inclusion_campaign(batch)
    if scenario == "concept_drift":
        return sim.concept_drift(batch, target=target)
    raise ValueError(f"unknown scenario {scenario!r}, expected one of {SCENARIOS}")


def summary(
    scenario: str,
    before: pd.DataFrame,
    after: pd.DataFrame,
    target: str,
    config: DriftConfig,
) -> list[str]:
    """Human-readable before/after lines printed by the CLI."""
    if scenario == "economic_crisis":
        cols = INCOME_COLS + CREDIT_COLS + EMPLOYMENT_COLS
        return [
            f"  {c:<26} mean {before[c].mean():>12,.2f} -> {after[c].mean():>12,.2f}"
            for c in cols
        ]
    if scenario == "inclusion_campaign":
        age = config.inclusion_campaign.young_max_age
        label = f"share under {age:g}"
        lines = [
            f"  {label:<26} {(before[AGE_COL] < age).mean():.3f} -> "
            f"{(after[AGE_COL] < age).mean():.3f}",
            f"  {'thin-file share':<26} {before[THIN_FILE_COL].mean():.3f} -> "
            f"{after[THIN_FILE_COL].mean():.3f}",
        ]
        lines += [
            f"  {c + ' missing':<26} {before[c].isna().mean():.3f} -> "
            f"{after[c].isna().mean():.3f}"
            for c in EXT_SOURCES
        ]
        return lines
    rates = [df.groupby(INCOME_TYPE_COL)[target].mean() for df in (before, after)]
    return [
        f"  default rate {group:<22} {rates[0][group]:.3f} -> {rates[1][group]:.3f}"
        for group in rates[0].index
    ]


def main(argv: Sequence[str] | None = None) -> None:
    """Write one drifted version of a batch (the test set by default)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenario", choices=SCENARIOS, default=SCENARIOS[0])
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    params = load_params()
    source = args.input or Path(params.data.processed_dir) / TEST_FILE
    out_path = args.output or default_output(args.scenario)
    batch = pd.read_parquet(source)
    drifted = simulate(args.scenario, batch, params.drift, params.target)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    drifted.to_parquet(out_path, index=False)
    print(f"Wrote {out_path}: {len(drifted):,} rows ({args.scenario} on {source})")
    for line in summary(args.scenario, batch, drifted, params.target, params.drift):
        print(line)


if __name__ == "__main__":
    main()

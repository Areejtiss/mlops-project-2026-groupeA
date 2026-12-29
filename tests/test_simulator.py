"""Tests for the DriftSimulator (economic crisis scenario)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from crediscore.config import DriftConfig, load_params
from crediscore.data.featurize import ext_source_flags
from crediscore.monitoring.simulator import (
    CREDIT_COLS,
    ECONOMIC_CRISIS_COLS,
    EMPLOYMENT_COLS,
    INCLUSION_COLS,
    INCOME_COLS,
    SCENARIOS,
    DriftSimulator,
    default_output,
    main,
    rake_probabilities,
    summary,
)

PARAMS_FILE = Path(__file__).resolve().parents[1] / "params.yaml"
FIXTURE = Path(__file__).resolve().parent / "fixtures" / "ci_sample.parquet"


@pytest.fixture
def config() -> DriftConfig:
    return load_params(PARAMS_FILE).drift


@pytest.fixture
def batch() -> pd.DataFrame:
    """The committed 5k fixture: real featurized rows, available in CI."""
    return pd.read_parquet(FIXTURE)


@pytest.fixture
def drifted(config: DriftConfig, batch: pd.DataFrame) -> pd.DataFrame:
    return DriftSimulator(config).economic_crisis(batch)


def mean_ratio(after: pd.DataFrame, before: pd.DataFrame, col: str) -> float:
    return float(after[col].mean() / before[col].mean())


def test_income_drops(
    config: DriftConfig, batch: pd.DataFrame, drifted: pd.DataFrame
) -> None:
    factor = config.economic_crisis.income_factor
    for col in INCOME_COLS:
        assert mean_ratio(drifted, batch, col) == pytest.approx(factor, abs=0.01)


def test_credit_grows(
    config: DriftConfig, batch: pd.DataFrame, drifted: pd.DataFrame
) -> None:
    factor = config.economic_crisis.credit_factor
    for col in CREDIT_COLS:
        assert mean_ratio(drifted, batch, col) == pytest.approx(factor, abs=0.01)


def test_employment_shrinks(
    config: DriftConfig, batch: pd.DataFrame, drifted: pd.DataFrame
) -> None:
    factor = config.economic_crisis.employment_factor
    for col in EMPLOYMENT_COLS:
        assert mean_ratio(drifted, batch, col) == pytest.approx(factor, abs=0.01)


def test_debt_burden_increases(batch: pd.DataFrame, drifted: pd.DataFrame) -> None:
    # Lower income and higher loans: both ratios to income go up.
    for col in ["ANNUITY_INCOME_RATIO", "CREDIT_INCOME_RATIO"]:
        assert drifted[col].mean() > batch[col].mean() * 1.4


def test_ratios_are_consistent(drifted: pd.DataFrame) -> None:
    expected = drifted["AMT_CREDIT"] / drifted["AMT_INCOME_TOTAL"]
    pd.testing.assert_series_equal(
        drifted["CREDIT_INCOME_RATIO"], expected, check_names=False
    )


def test_other_columns_are_unchanged(
    batch: pd.DataFrame, drifted: pd.DataFrame
) -> None:
    others = [c for c in batch.columns if c not in ECONOMIC_CRISIS_COLS]
    assert "TARGET" in others and "EXT_SOURCE_2" in others
    pd.testing.assert_frame_equal(drifted[others], batch[others])


def test_missing_values_stay_missing(
    batch: pd.DataFrame, drifted: pd.DataFrame
) -> None:
    # EMPLOYED_YEARS is NaN for the DAYS_EMPLOYED anomaly: it must not be filled.
    assert batch["EMPLOYED_YEARS"].isna().any()
    pd.testing.assert_series_equal(
        drifted["EMPLOYED_YEARS"].isna(), batch["EMPLOYED_YEARS"].isna()
    )


def test_no_negative_amounts(drifted: pd.DataFrame) -> None:
    assert (drifted[INCOME_COLS + CREDIT_COLS].dropna() >= 0).all().all()


def test_same_seed_gives_same_batch(config: DriftConfig, batch: pd.DataFrame) -> None:
    sim = DriftSimulator(config)
    pd.testing.assert_frame_equal(
        sim.economic_crisis(batch), sim.economic_crisis(batch)
    )


def test_different_seed_gives_different_batch(
    config: DriftConfig, batch: pd.DataFrame
) -> None:
    sim = DriftSimulator(config)
    a = sim.economic_crisis(batch, seed=1)
    b = sim.economic_crisis(batch, seed=2)
    assert not a["AMT_INCOME_TOTAL"].equals(b["AMT_INCOME_TOTAL"])


def test_input_is_not_modified(config: DriftConfig, batch: pd.DataFrame) -> None:
    original = batch.copy()
    DriftSimulator(config).economic_crisis(batch)
    pd.testing.assert_frame_equal(batch, original)


def test_zero_noise_applies_exact_factors(
    config: DriftConfig, batch: pd.DataFrame
) -> None:
    crisis = config.economic_crisis.model_copy(update={"noise_std": 0.0})
    exact = DriftSimulator(config.model_copy(update={"economic_crisis": crisis}))
    drifted = exact.economic_crisis(batch)
    np.testing.assert_allclose(
        drifted["AMT_INCOME_TOTAL"], batch["AMT_INCOME_TOTAL"] * crisis.income_factor
    )


def test_missing_column_is_rejected(config: DriftConfig, batch: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="AMT_CREDIT"):
        DriftSimulator(config).economic_crisis(batch.drop(columns=["AMT_CREDIT"]))


# --- inclusion campaign ----------------------------------------------------

EXT_COLS = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
# Recomputed or emptied by the scenario; every other column is a copy.
INCLUSION_CHANGED = EXT_COLS + ["EXT_SOURCE_MISSING_COUNT", "IS_THIN_FILE"]


def young_share(df: pd.DataFrame, max_age: float) -> float:
    return float((df["AGE_YEARS"] < max_age).mean())


def with_inclusion(config: DriftConfig, **changes: float) -> DriftSimulator:
    campaign = config.inclusion_campaign.model_copy(update=changes)
    return DriftSimulator(config.model_copy(update={"inclusion_campaign": campaign}))


@pytest.fixture
def included(config: DriftConfig, batch: pd.DataFrame) -> pd.DataFrame:
    return DriftSimulator(config).inclusion_campaign(batch)


def test_inclusion_reaches_the_young_share(
    config: DriftConfig, batch: pd.DataFrame, included: pd.DataFrame
) -> None:
    campaign = config.inclusion_campaign
    assert young_share(batch, campaign.young_max_age) < 0.2
    assert young_share(included, campaign.young_max_age) == pytest.approx(
        campaign.young_share, abs=0.02
    )


def test_inclusion_reaches_the_thin_file_share_before_missing_values(
    config: DriftConfig, batch: pd.DataFrame
) -> None:
    sim = with_inclusion(config, ext_source_missing_rate=0.0)
    out = sim.inclusion_campaign(batch)
    target = config.inclusion_campaign.resample_thin_file_share
    assert out["IS_THIN_FILE"].mean() == pytest.approx(target, abs=0.02)


def test_inclusion_injects_missing_external_scores(
    batch: pd.DataFrame, included: pd.DataFrame
) -> None:
    for col in EXT_COLS:
        assert included[col].isna().mean() > batch[col].isna().mean()
    assert included["IS_THIN_FILE"].mean() > batch["IS_THIN_FILE"].mean()


def test_inclusion_flags_follow_the_featurize_rule(included: pd.DataFrame) -> None:
    count, thin = ext_source_flags(
        included[EXT_COLS], included["AMT_REQ_CREDIT_BUREAU_YEAR"]
    )
    assert included["EXT_SOURCE_MISSING_COUNT"].tolist() == count.tolist()
    assert included["IS_THIN_FILE"].tolist() == thin.tolist()


def test_inclusion_rows_are_copies_of_real_clients(
    batch: pd.DataFrame, included: pd.DataFrame
) -> None:
    assert len(included) == len(batch)
    assert list(included.columns) == list(batch.columns)
    others = [c for c in batch.columns if c not in INCLUSION_CHANGED]
    source = batch.set_index("SK_ID_CURR").loc[included["SK_ID_CURR"], others[1:]]
    pd.testing.assert_frame_equal(
        included[others[1:]].reset_index(drop=True),
        source.reset_index(drop=True),
    )


def test_inclusion_only_removes_external_scores(
    batch: pd.DataFrame, included: pd.DataFrame
) -> None:
    source = batch.set_index("SK_ID_CURR").loc[included["SK_ID_CURR"], EXT_COLS]
    kept = included[EXT_COLS].notna().to_numpy()
    np.testing.assert_array_equal(
        included[EXT_COLS].to_numpy()[kept], source.to_numpy()[kept]
    )


def test_inclusion_is_reproducible(config: DriftConfig, batch: pd.DataFrame) -> None:
    sim = DriftSimulator(config)
    pd.testing.assert_frame_equal(
        sim.inclusion_campaign(batch), sim.inclusion_campaign(batch)
    )
    assert not sim.inclusion_campaign(batch, seed=1).equals(
        sim.inclusion_campaign(batch, seed=2)
    )


def test_inclusion_does_not_modify_the_input(
    config: DriftConfig, batch: pd.DataFrame
) -> None:
    original = batch.copy()
    DriftSimulator(config).inclusion_campaign(batch)
    pd.testing.assert_frame_equal(batch, original)


def test_inclusion_needs_its_columns(config: DriftConfig, batch: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="AGE_YEARS"):
        DriftSimulator(config).inclusion_campaign(batch.drop(columns=["AGE_YEARS"]))


def test_inclusion_without_young_applicants_is_rejected(
    config: DriftConfig, batch: pd.DataFrame
) -> None:
    old = batch[batch["AGE_YEARS"] >= 30]
    with pytest.raises(ValueError, match="no applicant under"):
        DriftSimulator(config).inclusion_campaign(old)


def test_inclusion_with_unreachable_targets_is_rejected(
    config: DriftConfig, batch: pd.DataFrame
) -> None:
    # No young thin-file client: 70% young + 80% thin file needs that cell.
    young_thin = (batch["AGE_YEARS"] < 30) & (batch["IS_THIN_FILE"] == 1)
    sim = with_inclusion(config, young_share=0.7, resample_thin_file_share=0.8)
    with pytest.raises(ValueError, match="cannot reach"):
        sim.inclusion_campaign(batch[~young_thin])


# --- weighted resampling (raking) ------------------------------------------


def test_raking_reaches_both_margins() -> None:
    young = np.array([True] * 10 + [False] * 90)
    thin = np.array([True, False] * 50)
    probs = rake_probabilities(young, thin, young_share=0.5, thin_share=0.3)
    assert probs.sum() == pytest.approx(1.0)
    assert probs[young].sum() == pytest.approx(0.5)
    assert probs[thin].sum() == pytest.approx(0.3)


def test_raking_keeps_equal_weights_inside_a_cell() -> None:
    young = np.array([True, True, False, False, False])
    thin = np.array([True, True, True, False, False])
    probs = rake_probabilities(young, thin, young_share=0.5, thin_share=0.6)
    assert probs[0] == pytest.approx(probs[1])
    assert probs[3] == pytest.approx(probs[4])


def test_raking_rejects_an_empty_margin() -> None:
    young = np.zeros(10, dtype=bool)
    thin = np.array([True, False] * 5)
    with pytest.raises(ValueError, match="no applicant under"):
        rake_probabilities(young, thin, young_share=0.5, thin_share=0.5)
    with pytest.raises(ValueError, match="thin-file"):
        rake_probabilities(thin, np.ones(10, dtype=bool), 0.5, 0.5)


# --- concept drift ---------------------------------------------------------

GROUP = "NAME_INCOME_TYPE"


@pytest.fixture
def relabelled(config: DriftConfig, batch: pd.DataFrame) -> pd.DataFrame:
    return DriftSimulator(config).concept_drift(batch, target="TARGET")


def test_concept_drift_does_not_move_any_feature(
    batch: pd.DataFrame, relabelled: pd.DataFrame
) -> None:
    features = [c for c in batch.columns if c != "TARGET"]
    pd.testing.assert_frame_equal(relabelled[features], batch[features])


def test_concept_drift_turns_good_payers_of_the_group_into_defaults(
    config: DriftConfig, batch: pd.DataFrame, relabelled: pd.DataFrame
) -> None:
    group = batch[GROUP] == config.concept_drift.income_type
    changed = relabelled["TARGET"] != batch["TARGET"]
    assert changed.any()
    assert group[changed].all()
    assert (batch.loc[changed, "TARGET"] == 0).all()
    assert (relabelled.loc[changed, "TARGET"] == 1).all()
    good = (group & (batch["TARGET"] == 0)).sum()
    assert changed.sum() == round(config.concept_drift.flip_share * good)


def test_concept_drift_raises_only_the_group_default_rate(
    config: DriftConfig, batch: pd.DataFrame, relabelled: pd.DataFrame
) -> None:
    group = batch[GROUP] == config.concept_drift.income_type
    assert relabelled.loc[group, "TARGET"].mean() > batch.loc[group, "TARGET"].mean()
    pd.testing.assert_series_equal(
        relabelled.loc[~group, "TARGET"], batch.loc[~group, "TARGET"]
    )


def test_concept_drift_leaves_missing_labels_missing(
    config: DriftConfig, batch: pd.DataFrame
) -> None:
    unlabelled = batch["TARGET"].astype("float64")
    group = batch.index[batch[GROUP] == config.concept_drift.income_type]
    unlabelled.loc[group[:50]] = np.nan
    partly = batch.assign(TARGET=unlabelled)
    out = DriftSimulator(config).concept_drift(partly, target="TARGET")
    assert out.loc[group[:50], "TARGET"].isna().all()


def test_concept_drift_is_reproducible(
    config: DriftConfig, batch: pd.DataFrame
) -> None:
    sim = DriftSimulator(config)
    a = sim.concept_drift(batch, target="TARGET")
    pd.testing.assert_frame_equal(a, sim.concept_drift(batch, target="TARGET"))
    b = sim.concept_drift(batch, target="TARGET", seed=99)
    assert not a["TARGET"].equals(b["TARGET"])


def test_concept_drift_does_not_modify_the_input(
    config: DriftConfig, batch: pd.DataFrame
) -> None:
    original = batch.copy()
    DriftSimulator(config).concept_drift(batch, target="TARGET")
    pd.testing.assert_frame_equal(batch, original)


@pytest.mark.parametrize("col", ["TARGET", GROUP])
def test_concept_drift_needs_its_columns(
    config: DriftConfig, batch: pd.DataFrame, col: str
) -> None:
    with pytest.raises(ValueError, match=col):
        DriftSimulator(config).concept_drift(batch.drop(columns=[col]), "TARGET")


def test_concept_drift_needs_the_group_in_the_batch(
    config: DriftConfig, batch: pd.DataFrame
) -> None:
    others = batch[batch[GROUP] != config.concept_drift.income_type]
    with pytest.raises(ValueError, match="Commercial associate"):
        DriftSimulator(config).concept_drift(others, target="TARGET")


# --- command line ----------------------------------------------------------


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_cli_writes_each_scenario(tmp_path: Path, scenario: str) -> None:
    out = tmp_path / f"{scenario}.parquet"
    main(["--scenario", scenario, "--input", str(FIXTURE), "--output", str(out)])
    written = pd.read_parquet(out)
    assert len(written) == len(pd.read_parquet(FIXTURE))


def test_cli_default_output_is_named_after_the_scenario() -> None:
    assert default_output("concept_drift") == Path(
        "data/simulated/concept_drift.parquet"
    )


def test_cli_rejects_an_unknown_scenario(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(["--scenario", "alien_invasion", "--input", str(FIXTURE)])


# --- review fixes (adversarial review of lot A) ------------------------------


def test_concept_drift_flips_only_the_group_with_a_duplicated_index(
    config: DriftConfig, batch: pd.DataFrame
) -> None:
    doubled = batch.set_axis(np.arange(len(batch)) // 2)  # every label twice
    out = DriftSimulator(config).concept_drift(doubled, target="TARGET")
    group = (doubled[GROUP] == config.concept_drift.income_type).to_numpy()
    changed = out["TARGET"].to_numpy() != doubled["TARGET"].to_numpy()
    assert changed.any()
    assert group[changed].all()
    good = int((group & (doubled["TARGET"].to_numpy() == 0)).sum())
    assert changed.sum() == round(config.concept_drift.flip_share * good)


def test_concept_drift_that_would_flip_nothing_is_rejected(
    config: DriftConfig, batch: pd.DataFrame
) -> None:
    group = batch[GROUP] == config.concept_drift.income_type
    only_defaults = batch[~group | (batch["TARGET"] == 1)]
    with pytest.raises(ValueError, match="no label to flip"):
        DriftSimulator(config).concept_drift(only_defaults, target="TARGET")
    few = batch[~group | batch.index.isin(batch.index[group][:3])]
    with pytest.raises(ValueError, match="no label to flip"):
        DriftSimulator(config).concept_drift(few, target="TARGET")


def test_injection_hits_every_external_score(
    config: DriftConfig, batch: pd.DataFrame
) -> None:
    # Same seed, same resampled rows: only the injection differs.
    no_injection = with_inclusion(config, ext_source_missing_rate=0.0)
    before = no_injection.inclusion_campaign(batch)
    after = DriftSimulator(config).inclusion_campaign(batch)
    rate = config.inclusion_campaign.ext_source_missing_rate
    for col in EXT_COLS:
        present = before[col].notna()
        removed = after.loc[present, col].isna().mean()
        assert removed == pytest.approx(rate, abs=0.03), col


def test_inclusion_keeps_the_flag_dtypes_and_a_fresh_index(
    batch: pd.DataFrame, included: pd.DataFrame
) -> None:
    for col in INCLUSION_CHANGED:
        assert included[col].dtype == batch[col].dtype, col
    assert included.index.equals(pd.RangeIndex(len(batch)))


def test_ext_source_flags_are_integers() -> None:
    ext = pd.DataFrame({c: [0.5, np.nan] for c in EXT_COLS})
    count, thin = ext_source_flags(ext, pd.Series([1.0, np.nan]))
    assert count.dtype.kind == "i" and thin.dtype.kind == "i"


@pytest.mark.parametrize("col", INCLUSION_COLS)
def test_inclusion_needs_each_of_its_columns(
    config: DriftConfig, batch: pd.DataFrame, col: str
) -> None:
    with pytest.raises(ValueError, match=col):
        DriftSimulator(config).inclusion_campaign(batch.drop(columns=[col]))


def test_inclusion_with_only_young_applicants_is_rejected(
    config: DriftConfig, batch: pd.DataFrame
) -> None:
    young = batch[batch["AGE_YEARS"] < 30]
    with pytest.raises(ValueError, match="no applicant under"):
        DriftSimulator(config).inclusion_campaign(young)


def test_inclusion_accepts_nullable_flags(
    config: DriftConfig, batch: pd.DataFrame
) -> None:
    nullable = batch.astype({"AGE_YEARS": "Float64", "IS_THIN_FILE": "Int8"})
    nullable.loc[nullable.index[:5], ["AGE_YEARS", "IS_THIN_FILE"]] = pd.NA
    out = DriftSimulator(config).inclusion_campaign(nullable)
    assert len(out) == len(batch)


def test_raking_reaches_the_tolerance_on_an_unbalanced_table() -> None:
    young = np.array([True] * 3 + [False] * 997)
    thin = np.array([True] * 2 + [False] + [True] * 100 + [False] * 897)
    probs = rake_probabilities(young, thin, young_share=0.4, thin_share=0.7)
    assert abs(probs[young].sum() - 0.4) < 1e-9
    assert abs(probs[thin].sum() - 0.7) < 1e-9


def test_raking_reads_integer_flags_as_booleans() -> None:
    young = np.array([1, 1, 0, 0, 0, 0])
    thin = np.array([1, 0, 1, 0, 1, 0])
    probs = rake_probabilities(young, thin, young_share=0.5, thin_share=0.5)
    assert (probs >= 0).all()
    assert probs[young == 1].sum() == pytest.approx(0.5)


def test_flip_share_of_one_is_allowed(config: DriftConfig, batch: pd.DataFrame) -> None:
    concept = config.concept_drift.model_copy(update={"flip_share": 1.0})
    sim = DriftSimulator(config.model_copy(update={"concept_drift": concept}))
    out = sim.concept_drift(batch, target="TARGET")
    group = batch[GROUP] == concept.income_type
    assert (out.loc[group, "TARGET"] == 1).all()


def test_cli_inclusion_raises_the_young_share(tmp_path: Path) -> None:
    out = tmp_path / "inclusion.parquet"
    main(
        [
            "--scenario",
            "inclusion_campaign",
            "--input",
            str(FIXTURE),
            "--output",
            str(out),
        ]
    )
    assert (
        young_share(pd.read_parquet(out), 30)
        > young_share(pd.read_parquet(FIXTURE), 30) + 0.1
    )


def test_summary_uses_the_configured_age_limit(
    config: DriftConfig, batch: pd.DataFrame, included: pd.DataFrame
) -> None:
    lines = summary("inclusion_campaign", batch, included, "TARGET", config)
    young_line = next(line for line in lines if "share under" in line)
    assert f"under {config.inclusion_campaign.young_max_age:g}" in young_line
    expected = young_share(included, config.inclusion_campaign.young_max_age)
    assert young_line.rstrip().endswith(f"{expected:.3f}")

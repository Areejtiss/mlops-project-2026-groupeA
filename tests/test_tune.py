"""Tests for the Optuna search on the fit part (L3-2)."""

import pandas as pd
import pytest

from crediscore.config import Params
from crediscore.models.train import prepare_xy
from crediscore.models.tune import SEARCH_SPACES, tune


def run(name: str, params: Params, df: pd.DataFrame, n_trials: int, **kw: object):
    X, y = prepare_xy(df, params)
    return tune(
        X,
        y,
        name,
        numeric=params.features.numeric,
        categorical=params.features.categorical,
        seed=params.data.random_state,
        n_trials=n_trials,
        **kw,
    )


def test_only_the_boosted_models_are_tuned() -> None:
    assert sorted(SEARCH_SPACES) == ["lightgbm", "xgboost"]


@pytest.mark.parametrize("name", ["lightgbm", "xgboost"])
def test_best_params_are_deterministic_with_the_seed(
    name: str, params: Params, synthetic_frame: pd.DataFrame
) -> None:
    best, value = run(name, params, synthetic_frame, 2)
    again, value_again = run(name, params, synthetic_frame, 2)
    assert best == again
    assert value == value_again
    assert 0.6 < value <= 1  # mean CV ROC-AUC on a learnable frame


def test_every_trial_is_reported_with_its_params_and_cv_auc(
    params: Params, synthetic_frame: pd.DataFrame
) -> None:
    seen: list[tuple[int, dict[str, object], float]] = []
    best, value = run(
        "lightgbm",
        params,
        synthetic_frame,
        3,
        on_trial=lambda n, hp, auc: seen.append((n, hp, auc)),
    )
    assert [n for n, _, _ in seen] == [0, 1, 2]
    assert value == max(auc for _, _, auc in seen)
    assert best == next(hp for _, hp, auc in seen if auc == value)
    assert set(best) == {
        "n_estimators",
        "learning_rate",
        "num_leaves",
        "min_child_samples",
        "subsample",
        "colsample_bytree",
        "reg_alpha",
        "reg_lambda",
    }


def test_untunable_model_is_rejected(
    params: Params, synthetic_frame: pd.DataFrame
) -> None:
    with pytest.raises(ValueError, match="no search space for 'logreg'"):
        run("logreg", params, synthetic_frame, 2)


def test_cv_is_5_fold_stratified_seeded_and_keeps_the_imbalance_weight(
    params: Params, synthetic_frame: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np

    from crediscore.models import tune as tune_module

    seen: list[tuple[object, object]] = []

    def fake_cv(pipe: object, X: object, y: object, *, cv: object, scoring: str):
        seen.append((pipe, cv))
        return np.array([0.7] * 5)

    monkeypatch.setattr(tune_module, "cross_val_score", fake_cv)
    run("xgboost", params, synthetic_frame, 1)
    ((pipe, cv),) = seen
    assert (cv.n_splits, cv.shuffle, cv.random_state) == (
        5,
        True,
        params.data.random_state,
    )
    y = synthetic_frame[params.target]
    weight = pipe.named_steps["model"].get_params()["scale_pos_weight"]
    assert weight == pytest.approx((y == 0).sum() / (y == 1).sum())


class RecordingTrial:
    """Stands in for optuna.Trial and records each suggest call."""

    def __init__(self) -> None:
        self.calls: dict[str, tuple[str, float, float, bool]] = {}

    def suggest_int(self, name: str, low: int, high: int) -> int:
        self.calls[name] = ("int", low, high, False)
        return low

    def suggest_float(
        self, name: str, low: float, high: float, *, log: bool = False
    ) -> float:
        self.calls[name] = ("float", low, high, log)
        return low


def test_search_spaces_are_pinned() -> None:
    lgbm, xgb = RecordingTrial(), RecordingTrial()
    SEARCH_SPACES["lightgbm"](lgbm)  # type: ignore[arg-type]
    SEARCH_SPACES["xgboost"](xgb)  # type: ignore[arg-type]
    # Lot 8: widened (lower learning rate, more trees, L1, row subsampling).
    assert lgbm.calls == {
        "n_estimators": ("int", 100, 1000, False),
        "learning_rate": ("float", 0.01, 0.2, True),
        "num_leaves": ("int", 8, 128, False),
        "min_child_samples": ("int", 20, 500, False),
        "subsample": ("float", 0.5, 1.0, False),
        "colsample_bytree": ("float", 0.3, 1.0, False),
        "reg_alpha": ("float", 1e-3, 10.0, True),
        "reg_lambda": ("float", 1e-3, 10.0, True),
    }
    assert xgb.calls == {
        "n_estimators": ("int", 100, 1000, False),
        "learning_rate": ("float", 0.01, 0.2, True),
        "max_depth": ("int", 3, 10, False),
        "min_child_weight": ("float", 1.0, 50.0, True),
        "subsample": ("float", 0.5, 1.0, False),
        "colsample_bytree": ("float", 0.3, 1.0, False),
        "reg_alpha": ("float", 1e-3, 10.0, True),
        "reg_lambda": ("float", 1e-3, 10.0, True),
    }


def constraints(params: Params) -> dict[str, float]:
    return {
        "cost_fn": params.cost.cost_fn,
        "cost_fp": params.cost.cost_fp,
        "cost_review": params.cost.cost_review,
        "min_recall": params.threshold.min_recall,
        "max_review_share": params.threshold.max_review_share,
    }


def test_default_objective_is_auc_and_unchanged(
    params: Params, synthetic_frame: pd.DataFrame
) -> None:
    assert run("lightgbm", params, synthetic_frame, 2) == run(
        "lightgbm", params, synthetic_frame, 2, objective="auc"
    )


def test_cost_objective_is_deterministic_and_minimized(
    params: Params, synthetic_frame: pd.DataFrame
) -> None:
    # LightGBM only: the cost path is the same for every model (XGBoost: +30 s).
    name = "lightgbm"
    seen: list[float] = []
    kw = {"objective": "cost", "costs": constraints(params)}
    best, value = run(
        name, params, synthetic_frame, 3, on_trial=lambda n, hp, v: seen.append(v), **kw
    )
    assert run(name, params, synthetic_frame, 3, **kw) == (best, value)
    assert value == min(seen)  # minimized, not maximized
    accept_all = params.cost.cost_fn * synthetic_frame[params.target].mean()
    assert 0 < value < accept_all


def test_cost_objective_is_the_mean_fold_business_cost_under_the_constraints(
    params: Params, synthetic_frame: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np
    from sklearn.model_selection import StratifiedKFold

    from crediscore.models import tune as tune_module
    from crediscore.models.cost import business_cost
    from crediscore.models.pipeline import build_pipeline, calibrate
    from crediscore.models.threshold import decide, optimize_thresholds

    calls: list[dict[str, object]] = []

    def spy(y: object, p: object, **kw: float) -> tuple[float, float]:
        calls.append({"n": len(p), **kw})  # type: ignore[arg-type]
        return optimize_thresholds(y, p, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(tune_module, "optimize_thresholds", spy)
    c = constraints(params)
    trials: list[tuple[dict[str, object], float]] = []
    run(
        "lightgbm",
        params,
        synthetic_frame,
        1,
        objective="cost",
        costs=c,
        on_trial=lambda n, hp, v: trials.append((hp, v)),
    )
    ((hp, value),) = trials
    # 5 calls, one per held-out fold (2 000 rows -> 400), with the D3/D8 limits.
    assert len(calls) == 5
    assert {call["n"] for call in calls} == {len(synthetic_frame) // 5}
    for call in calls:
        assert call["min_recall"] == params.threshold.min_recall
        assert call["max_review_share"] == params.threshold.max_review_share

    # Independent recomputation: calibrated fit on the fold's train part,
    # thresholds on its held-out part, business cost per file there.
    X, y = prepare_xy(synthetic_frame, params)
    seed = params.data.random_state
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    per_fold = []
    for tr, te in folds.split(X, y):
        pipe = build_pipeline(
            "lightgbm",
            params.features.numeric,
            params.features.categorical,
            seed,
            dict(hp),
        )
        p = calibrate(pipe).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
        low, high = optimize_thresholds(y[te], p, **c)
        decisions = decide(p, low, high)
        costs = {k: c[k] for k in ("cost_fn", "cost_fp", "cost_review")}
        per_fold.append(business_cost(y[te], decisions, **costs) / len(te))
    assert value == pytest.approx(float(np.mean(per_fold)))


def test_cost_objective_needs_the_costs_and_objectives_are_checked(
    params: Params, synthetic_frame: pd.DataFrame
) -> None:
    with pytest.raises(ValueError, match="costs"):
        run("lightgbm", params, synthetic_frame, 1, objective="cost")
    with pytest.raises(ValueError, match="unknown objective 'recall'"):
        run("lightgbm", params, synthetic_frame, 1, objective="recall")


def test_auc_objective_is_the_mean_of_the_fold_scores(
    params: Params, synthetic_frame: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np

    from crediscore.models import tune as tune_module

    def fake_cv(pipe: object, X: object, y: object, *, cv: object, scoring: str):
        assert scoring == "roc_auc"
        return np.array([0.6, 0.7, 0.7, 0.9, 1.0])  # mean 0.78, median 0.7

    monkeypatch.setattr(tune_module, "cross_val_score", fake_cv)
    _, value = run("lightgbm", params, synthetic_frame, 1)
    assert value == pytest.approx(0.78)

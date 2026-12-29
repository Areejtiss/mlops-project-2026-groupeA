"""Optuna search of the boosted models' hyperparameters on the fit part (L3-2).

Everything runs on the fit part only (80 % of train; validation and test are
never read here), with a 5-fold stratified CV and
`TPESampler(seed=params.data.random_state)`. Two objectives:

- `auc` (default, L3-2): mean ROC-AUC of the uncalibrated pipeline,
  maximized. Calibration is left out: isotonic calibration is monotone, so it
  barely moves the ranking that ROC-AUC measures, and it would multiply the
  cost by 6.
- `cost` (lot 8): per fold, the calibrated pipeline (contract 2) is fitted on
  the fold's train part, the 3-zone thresholds are optimized on its held-out
  part under the D3/D8 constraints, and the business cost per file is scored
  there; the mean over the folds is minimized. This is what `train` does with
  the validation set, repeated 5 times inside the fit part.

Search spaces, widened in lot 8 for 60-100 trials (lot 3 used 100-600 trees,
learning rate from 0.02, 15-127 leaves / depth 3-8, min_child_samples
20-300, colsample_bytree from 0.5, no subsample or reg_alpha):

| LightGBM | range | XGBoost | range |
|---|---|---|---|
| n_estimators | 100-1000 | n_estimators | 100-1000 |
| learning_rate | 0.01-0.2 (log) | learning_rate | 0.01-0.2 (log) |
| num_leaves | 8-128 | max_depth | 3-10 |
| min_child_samples | 20-500 | min_child_weight | 1-50 (log) |
| subsample | 0.5-1.0 | subsample | 0.5-1.0 |
| colsample_bytree | 0.3-1.0 | colsample_bytree | 0.3-1.0 |
| reg_alpha | 1e-3-10 (log) | reg_alpha | 1e-3-10 (log) |
| reg_lambda | 1e-3-10 (log) | reg_lambda | 1e-3-10 (log) |

A lower learning rate needs more trees; there is no early stopping inside the
folds (calibration's own CV would need a third split per fold), so
`n_estimators` stays a searched parameter. LightGBM's `subsample` acts
because `build_pipeline` sets `subsample_freq=1`.

Entry point: `python -m crediscore.models.train --model lightgbm --tune 25`
(the best params then go through the normal fit + calibration + thresholds).

Usage:
    from crediscore.models.tune import tune

    best, cv_auc = tune(X_fit, y_fit, "lightgbm", numeric=num, categorical=cat,
                        seed=42, n_trials=25, on_trial=print)
    costs = {"cost_fn": 5, "cost_fp": 1, "cost_review": 0.3,
             "min_recall": 0.65, "max_review_share": 0.15}
    best, cv_cost = tune(X_fit, y_fit, "lightgbm", numeric=num, categorical=cat,
                         seed=42, n_trials=80, objective="cost", costs=costs)
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from crediscore.models.pipeline import build_pipeline, calibrate, imbalance_params
from crediscore.models.threshold import optimize_thresholds, zone_metrics

TrialCallback = Callable[[int, dict[str, Any], float], None]
# Objective -> name of the CV metric it optimizes (MLflow metric suffix).
OBJECTIVES = {"auc": "roc_auc", "cost": "cost_per_file"}
COST_KEYS = ("cost_fn", "cost_fp", "cost_review")


def _lightgbm_space(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 8, 128),
        "min_child_samples": trial.suggest_int("min_child_samples", 20, 500),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
    }


def _xgboost_space(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "min_child_weight": trial.suggest_float(
            "min_child_weight", 1.0, 50.0, log=True
        ),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
    }


SEARCH_SPACES: dict[str, Callable[[optuna.Trial], dict[str, Any]]] = {
    "lightgbm": _lightgbm_space,
    "xgboost": _xgboost_space,
}


def cv_cost_per_file(
    pipe: Pipeline,
    X: pd.DataFrame,
    y: np.ndarray,
    folds: StratifiedKFold,
    costs: dict[str, float],
) -> float:
    """Mean business cost per file of the calibrated pipeline over the folds.

    Args:
        pipe: Unfitted pipeline from `build_pipeline`.
        X: Fit-part features.
        y: Fit-part labels.
        folds: The CV splitter.
        costs: `cost_fn`, `cost_fp`, `cost_review`, `min_recall`,
            `max_review_share` (params.yaml values).

    Returns:
        Mean over the folds of the held-out cost per file at the thresholds
        optimized on that held-out part. The thresholds see the part they
        are scored on, so the figure is optimistic (about 2 % on the real fit
        part): it ranks trials, validation gives the unbiased cost.
    """
    per_fold = []
    for tr, te in folds.split(X, y):
        model = calibrate(pipe).fit(X.iloc[tr], y[tr])
        proba = model.predict_proba(X.iloc[te])[:, 1]
        low, high = optimize_thresholds(y[te], proba, **costs)
        zone_costs = {k: costs[k] for k in COST_KEYS}
        per_fold.append(zone_metrics(y[te], proba, low, high, **zone_costs))
    return float(np.mean([m["cost_per_file"] for m in per_fold]))


def tune(
    X: pd.DataFrame,
    y: np.ndarray,
    name: str,
    *,
    numeric: list[str],
    categorical: list[str],
    seed: int,
    n_trials: int,
    on_trial: TrialCallback | None = None,
    objective: str = "auc",
    costs: dict[str, float] | None = None,
) -> tuple[dict[str, Any], float]:
    """Seeded TPE search of the 5-fold CV objective on (X, y).

    Args:
        X: Fit-part features (never validation or test rows).
        y: Fit-part labels.
        name: "lightgbm" or "xgboost".
        numeric: Numeric columns the pipeline uses.
        categorical: Categorical columns the pipeline uses.
        seed: Seed of the sampler, the folds and the models.
        n_trials: Number of trials.
        on_trial: Called after each trial with (number, params, cv value),
            e.g. to log a nested MLflow run.
        objective: "auc" (maximize the CV ROC-AUC) or "cost" (minimize the CV
            business cost per file).
        costs: Required by "cost": `cost_fn`, `cost_fp`, `cost_review`,
            `min_recall`, `max_review_share`.

    Returns:
        (best params, best mean CV value: ROC-AUC or cost per file).

    Raises:
        ValueError: If `name` has no search space, `objective` is unknown, or
            "cost" comes without `costs`.
    """
    if name not in SEARCH_SPACES:
        raise ValueError(
            f"no search space for {name!r}, expected {sorted(SEARCH_SPACES)}"
        )
    if objective not in OBJECTIVES:
        raise ValueError(
            f"unknown objective {objective!r}, expected {sorted(OBJECTIVES)}"
        )
    if objective == "cost" and costs is None:
        raise ValueError("the cost objective needs the costs and constraints")
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    balance = imbalance_params(name, y)

    def run_trial(trial: optuna.Trial) -> float:
        hp = SEARCH_SPACES[name](trial)
        pipe = build_pipeline(name, numeric, categorical, seed, {**balance, **hp})
        if objective == "cost" and costs is not None:
            value = cv_cost_per_file(pipe, X, y, folds, costs)
        else:
            scores = cross_val_score(pipe, X, y, cv=folds, scoring="roc_auc")
            value = float(np.mean(scores))
        if on_trial is not None:
            on_trial(trial.number, hp, value)
        return value

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="minimize" if objective == "cost" else "maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    study.optimize(run_trial, n_trials=n_trials)
    return dict(study.best_params), float(study.best_value)

"""Train a gradient-boosted model: pick hyperparameters on the validation window, then refit
on train + validation. The test window is never read here."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import ParameterGrid

from ride_demand import tracking
from ride_demand.config import Params, Settings
from ride_demand.features import FEATURE_COLUMNS, TARGET
from ride_demand.io_utils import write_json
from ride_demand.metrics import report, seasonal_naive
from ride_demand.model_store import ModelMetadata, save_bundle
from ride_demand.split import time_split, window

logger = logging.getLogger(__name__)

ALGORITHM = "HistGradientBoostingRegressor(loss=poisson)"
TREE_PREDICTOR = "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"


def make_model(config: dict[str, Any], seed: int) -> HistGradientBoostingRegressor:
    # Poisson loss suits non-negative counts; early stopping is off so a fit is
    # deterministic and uses exactly the rows it is given.
    return HistGradientBoostingRegressor(
        loss="poisson",
        early_stopping=False,
        random_state=seed,
        **config,
    )


def _fit_predict(
    config: dict[str, Any], seed: int, train: pd.DataFrame, score_on: pd.DataFrame
) -> np.ndarray:
    model = make_model(config, seed).fit(train[FEATURE_COLUMNS], train[TARGET])
    preds = np.asarray(model.predict(score_on[FEATURE_COLUMNS]), dtype=np.float64)
    return np.clip(preds, 0.0, None)


def train(params: Params, settings: Settings) -> ModelMetadata:
    import mlflow

    table = pd.read_parquet(params.paths.features)
    split = time_split(table, params.split)
    windows = split.describe()
    grid = list(ParameterGrid(params.train.grid.model_dump()))
    seed = params.train.seed
    logger.info("training", extra={"configs": len(grid), "windows": windows})

    tracking.setup(settings, params.tracking.experiment)
    baseline_val = report(split.validation[TARGET], seasonal_naive(split.validation))
    with mlflow.start_run(run_name="train") as run:
        mlflow.log_params({"seed": seed, "algorithm": ALGORITHM, "configs": len(grid)})
        mlflow.log_dict(windows, "split.json")
        results: list[dict[str, Any]] = []
        for i, config in enumerate(grid):
            preds = _fit_predict(config, seed, split.train, split.validation)
            scores = report(split.validation[TARGET], preds)
            results.append({"config": config, "validation": scores})
            with mlflow.start_run(run_name=f"config-{i}", nested=True):
                mlflow.log_params(config)
                mlflow.log_metrics({f"val_{k}": v for k, v in scores.items()})
        best = min(results, key=lambda r: (r["validation"]["rmse"], r["validation"]["mae"]))
        mlflow.log_params({f"best_{k}": v for k, v in best["config"].items()})
        mlflow.log_metrics({f"val_{k}": v for k, v in best["validation"].items()})
        mlflow.log_metrics({f"baseline_val_{k}": v for k, v in baseline_val.items()})

        # Refit the chosen configuration on everything before the test window.
        fit_rows = pd.concat([split.train, split.validation], ignore_index=True)
        final = make_model(best["config"], seed).fit(fit_rows[FEATURE_COLUMNS], fit_rows[TARGET])
        training_window = window(fit_rows)
        metadata = save_bundle(
            final,
            params.paths.candidate,
            algorithm=ALGORITHM,
            hyperparameters={**best["config"], "random_state": seed},
            training_window=training_window,
            selection={"validation": best["validation"], "baseline_validation": baseline_val},
            mlflow_run_id=run.info.run_id,
        )
        mlflow.set_tags({"model_version": metadata.model_version, "stage": "candidate"})
        mlflow.sklearn.log_model(
            sk_model=final,
            name="model",
            input_example=fit_rows[FEATURE_COLUMNS].head(5),
            pip_requirements=[f"scikit-learn=={sklearn.__version__}"],
            # MLflow stores sklearn models with skops, which asks for the types to trust.
            # This model was fitted a few lines above, so its tree predictor is trusted.
            skops_trusted_types=[TREE_PREDICTOR],
        )

    summary = {
        "windows": windows,
        "refit_window": training_window,
        "best_config": best["config"],
        "validation": {"model": best["validation"], "baseline": baseline_val},
        "grid": results,
    }
    write_json(params.paths.reports / "train.json", summary)
    logger.info(
        "candidate trained",
        extra={"model_version": metadata.model_version, "validation": best["validation"]},
    )
    return metadata

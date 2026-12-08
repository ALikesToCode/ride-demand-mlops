"""Score the candidate and the seasonal naive baseline on the time-based holdout."""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from ride_demand import tracking
from ride_demand.config import Params, Settings
from ride_demand.features import REQUEST_COLUMNS, TARGET
from ride_demand.io_utils import write_json
from ride_demand.metrics import relative_improvement, report, seasonal_naive
from ride_demand.model_store import ModelBundle, load_bundle
from ride_demand.slices import slice_report
from ride_demand.split import time_split, window

logger = logging.getLogger(__name__)


def holdout(params: Params) -> pd.DataFrame:
    table = pd.read_parquet(params.paths.features)
    return time_split(table, params.split).test


def score(bundle: ModelBundle, rows: pd.DataFrame) -> dict[str, float]:
    return report(rows[TARGET], bundle.predict(rows[REQUEST_COLUMNS]))


def evaluate(params: Params, settings: Settings) -> dict[str, Any]:
    import mlflow

    test = holdout(params)
    bundle = load_bundle(params.paths.candidate)
    model_pred = bundle.predict(test[REQUEST_COLUMNS])
    baseline_pred = seasonal_naive(test)
    model_scores = report(test[TARGET], model_pred)
    baseline_scores = report(test[TARGET], baseline_pred)
    result: dict[str, Any] = {
        "holdout": window(test),
        "model": model_scores,
        "baseline_seasonal_naive": baseline_scores,
        "improvement_vs_baseline": {
            k: round(relative_improvement(model_scores[k], baseline_scores[k]), 4)
            for k in model_scores
        },
    }
    write_json(params.paths.reports / "metrics.json", result)
    write_json(params.paths.reports / "slices.json", slice_report(test, model_pred, baseline_pred))
    with tracking.resume_run(settings, bundle.metadata.mlflow_run_id) as run:
        if run is not None:
            mlflow.log_metrics({f"test_{k}": v for k, v in model_scores.items()})
            mlflow.log_metrics({f"baseline_test_{k}": v for k, v in baseline_scores.items()})
    logger.info("holdout evaluated", extra={"model_version": bundle.version, **result})
    return result

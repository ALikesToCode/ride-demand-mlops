"""Regression metrics and the seasonal naive baseline."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pandas as pd

from ride_demand.features import lag_column

# Hourly rentals repeat weekly: the same hour one week earlier is the naive seasonal forecast.
SEASONAL_PERIOD_HOURS = 168

ArrayLike = npt.ArrayLike


def rmse(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    err = np.asarray(y_true, dtype="float64") - np.asarray(y_pred, dtype="float64")
    return float(np.sqrt(np.mean(err**2)))


def mae(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    err = np.asarray(y_true, dtype="float64") - np.asarray(y_pred, dtype="float64")
    return float(np.mean(np.abs(err)))


def report(y_true: ArrayLike, y_pred: ArrayLike) -> dict[str, float]:
    return {"rmse": round(rmse(y_true, y_pred), 4), "mae": round(mae(y_true, y_pred), 4)}


def relative_improvement(new: float, old: float) -> float:
    """Fraction by which ``new`` error is lower than ``old`` error (positive = better)."""
    if old <= 0:
        return 0.0 if new >= old else float("inf")
    return (old - new) / old


def seasonal_naive(table: pd.DataFrame) -> pd.Series:
    """Predict each hour with the count observed at the same hour one week earlier."""
    return table[lag_column(SEASONAL_PERIOD_HOURS)].astype("float64")

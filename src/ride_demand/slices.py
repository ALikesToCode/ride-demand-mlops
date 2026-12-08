"""Holdout error broken down by slice.

The data has no protected attribute, so instead of a fairness audit this asks where the
model is weak: by season, weather, time of day and type of day. Each slice reports the
model and the seasonal naive baseline on the same rows.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from ride_demand.features import TARGET
from ride_demand.metrics import relative_improvement, report

SEASON_BY_MONTH = {
    12: "winter", 1: "winter", 2: "winter",
    3: "spring", 4: "spring", 5: "spring",
    6: "summer", 7: "summer", 8: "summer",
    9: "autumn", 10: "autumn", 11: "autumn",
}  # fmt: skip
WEATHER = {1: "clear", 2: "mist or cloud", 3: "light rain or snow", 4: "heavy rain"}
HOUR_BANDS = [
    (0, 5, "00-05 night"),
    (6, 9, "06-09 morning peak"),
    (10, 15, "10-15 midday"),
    (16, 19, "16-19 evening peak"),
    (20, 23, "20-23 late"),
]
DIMENSIONS = ["season", "weather", "hour_band", "day_type"]


def _hour_band(hour: int) -> str:
    for low, high, label in HOUR_BANDS:
        if low <= hour <= high:
            return label
    raise ValueError(f"hour out of range: {hour}")


def slice_labels(rows: pd.DataFrame) -> pd.DataFrame:
    """One label column per dimension, computed from the feature table's columns."""
    return pd.DataFrame(
        {
            "season": rows["month"].astype(int).map(SEASON_BY_MONTH),
            "weather": rows["weathersit"].astype(int).map(WEATHER),
            "hour_band": rows["hour"].astype(int).map(_hour_band),
            "day_type": np.where(rows["workingday"] == 1, "working day", "weekend or holiday"),
        },
        index=rows.index,
    )


def slice_report(
    rows: pd.DataFrame,
    model_pred: npt.ArrayLike,
    baseline_pred: npt.ArrayLike,
) -> dict[str, list[dict[str, Any]]]:
    frame = slice_labels(rows).assign(
        actual=rows[TARGET].to_numpy(dtype=np.float64),
        model=np.asarray(model_pred, dtype=np.float64),
        baseline=np.asarray(baseline_pred, dtype=np.float64),
    )
    out: dict[str, list[dict[str, Any]]] = {}
    for dim in DIMENSIONS:
        entries = []
        for label, part in frame.groupby(dim, sort=True):
            model_scores = report(part["actual"], part["model"])
            baseline_scores = report(part["actual"], part["baseline"])
            entries.append(
                {
                    "slice": str(label),
                    "rows": len(part),
                    "mean_actual": round(float(part["actual"].mean()), 2),
                    "model": model_scores,
                    "baseline": baseline_scores,
                    "rmse_improvement": round(
                        relative_improvement(model_scores["rmse"], baseline_scores["rmse"]), 4
                    ),
                }
            )
        out[dim] = entries
    return out

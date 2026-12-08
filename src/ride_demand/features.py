"""Feature pipeline.

The model forecasts the rental count for one hour. Its inputs are calendar fields, the
weather for that hour, and the counts observed exactly one day and one week earlier. Lags
are joined on timestamps, never on row positions, because the source has missing hours:
shifting rows would silently pair an hour with the wrong past value.

``model_inputs`` is the single function that turns request-shaped rows into the model
matrix; training and serving both call it, so they cannot disagree about a feature.
"""

from __future__ import annotations

import logging
from typing import Final

import pandas as pd

logger = logging.getLogger(__name__)

TARGET: Final = "cnt"
TIMESTAMP: Final = "timestamp"
LAG_HOURS: Final = (24, 168)
LAG_COLUMNS: Final = [f"cnt_lag_{h}h" for h in LAG_HOURS]
WEATHER_COLUMNS: Final = ["weathersit", "temp", "atemp", "hum", "windspeed"]
CALENDAR_COLUMNS: Final = ["hour", "dayofweek", "month", "holiday", "workingday"]
FEATURE_COLUMNS: Final = [*CALENDAR_COLUMNS, *WEATHER_COLUMNS, *LAG_COLUMNS]
# What a caller has to send for one prediction: the hour, whether it is a public holiday,
# the weather, and the two lagged counts. Everything else is derived from the timestamp.
REQUEST_COLUMNS: Final = [TIMESTAMP, "holiday", *WEATHER_COLUMNS, *LAG_COLUMNS]


def lag_column(hours: int) -> str:
    return f"cnt_lag_{hours}h"


def add_lags(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``cnt_lag_{h}h`` = the count observed exactly ``h`` hours before each row.

    The value is NaN when that earlier hour is absent from the data.
    """
    if df[TIMESTAMP].duplicated().any():
        raise ValueError("timestamps must be unique to compute lags")
    counts = pd.Series(df[TARGET].to_numpy(), index=pd.DatetimeIndex(df[TIMESTAMP]))
    out = df.copy()
    for hours in LAG_HOURS:
        past = counts.copy()
        past.index = past.index + pd.Timedelta(hours=hours)
        out[lag_column(hours)] = out[TIMESTAMP].map(past).astype("float64")
    return out


def model_inputs(rows: pd.DataFrame) -> pd.DataFrame:
    """Build the model matrix (columns in ``FEATURE_COLUMNS`` order, all float64)."""
    missing = [c for c in REQUEST_COLUMNS if c not in rows.columns]
    if missing:
        raise KeyError(f"missing input columns: {missing}")
    ts = pd.DatetimeIndex(pd.to_datetime(rows[TIMESTAMP]))
    holiday = rows["holiday"].astype("int64").to_numpy()
    dayofweek = ts.day_of_week.to_numpy()
    frame = pd.DataFrame(
        {
            "hour": ts.hour.to_numpy(),
            "dayofweek": dayofweek,
            "month": ts.month.to_numpy(),
            "holiday": holiday,
            "workingday": ((dayofweek < 5) & (holiday == 0)).astype("int64"),
            **{c: rows[c].to_numpy() for c in WEATHER_COLUMNS},
            **{c: rows[c].to_numpy() for c in LAG_COLUMNS},
        },
        index=rows.index,
    )
    return frame[FEATURE_COLUMNS].astype("float64")


def build_feature_table(validated: pd.DataFrame) -> pd.DataFrame:
    """From validated hourly rows, build ``timestamp`` + ``FEATURE_COLUMNS`` + target.

    Rows whose lagged hours are missing (the first week, and hours next to gaps in the
    source) are dropped so the model and the baseline are always scored on the same rows.
    """
    lagged = add_lags(validated[[TIMESTAMP, "holiday", *WEATHER_COLUMNS, TARGET]])
    complete = lagged.dropna(subset=LAG_COLUMNS)
    dropped = len(lagged) - len(complete)
    table = pd.concat(
        [
            complete[[TIMESTAMP]].reset_index(drop=True),
            model_inputs(complete).reset_index(drop=True),
            complete[[TARGET]].reset_index(drop=True),
        ],
        axis=1,
    )
    table[TARGET] = table[TARGET].astype("int64")
    logger.info("feature table built", extra={"rows": len(table), "dropped_without_lags": dropped})
    return table

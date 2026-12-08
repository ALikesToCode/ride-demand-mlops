from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest

from ride_demand.schema import DataValidationError, validate_raw


def test_valid_frame_gets_sorted_hourly_timestamps(raw_frame: pd.DataFrame) -> None:
    out = validate_raw(raw_frame.sample(frac=1.0, random_state=1))
    assert "instant" not in out.columns
    assert out["timestamp"].is_monotonic_increasing
    first = out.iloc[0]
    assert first["timestamp"] == pd.Timestamp(first["dteday"]) + pd.Timedelta(hours=first["hr"])


def _set(column: str, value: Any, row: int = 5) -> Callable[[pd.DataFrame], pd.DataFrame]:
    def change(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        if df[column].dtype.kind in "iu" and isinstance(value, float):
            df[column] = df[column].astype("float64")
        df.loc[row, column] = value
        return df

    return change


BAD_INPUTS: dict[str, tuple[Callable[[pd.DataFrame], pd.DataFrame], str]] = {
    "temperature above range": (_set("temp", 1.7), "in_range"),
    "missing humidity": (_set("hum", np.nan), "hum"),
    "negative count": (_set("casual", -3), "greater_than_or_equal_to"),
    "unknown weather code": (_set("weathersit", 7), "isin"),
    "total is not the sum": (_set("cnt", 10_000), "cnt_equals_casual_plus_registered"),
    "weekday disagrees with date": (_set("weekday", 3, row=0), "weekday_matches_date"),
    "working day on a weekend": (_set("workingday", 1, row=0), "workingday_is_weekday_and_not"),
    "duplicate hour": (
        lambda df: pd.concat([df, df.iloc[[10]].assign(instant=len(df) + 1)], ignore_index=True),
        "multiple_fields_uniqueness",
    ),
    "unexpected column": (lambda df: df.assign(extra=1), "column_in_schema"),
    "missing column": (lambda df: df.drop(columns=["windspeed"]), "column_in_dataframe"),
}


@pytest.mark.parametrize("case", list(BAD_INPUTS))
def test_bad_input_fails_validation(raw_frame: pd.DataFrame, case: str) -> None:
    corrupt, expected = BAD_INPUTS[case]
    with pytest.raises(DataValidationError) as info:
        validate_raw(corrupt(raw_frame))
    assert expected in str(info.value)
    assert info.value.summary, "the error lists which checks failed"


def test_all_failures_are_reported_together(raw_frame: pd.DataFrame) -> None:
    broken = _set("hum", 2.0)(_set("temp", -1.0)(raw_frame))
    with pytest.raises(DataValidationError) as info:
        validate_raw(broken)
    columns = {item["column"] for item in info.value.summary}
    assert {"temp", "hum"} <= columns

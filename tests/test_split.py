from __future__ import annotations

from datetime import date

import pandas as pd
import pytest
from pydantic import ValidationError

from ride_demand.config import SplitParams
from ride_demand.split import LeakageError, TimeSplit, assert_no_leakage, time_split

PARAMS = SplitParams(validation_start=date(2011, 5, 1), test_start=date(2011, 6, 1))


def test_parts_are_ordered_and_disjoint(feature_table: pd.DataFrame) -> None:
    split = time_split(feature_table, PARAMS)
    assert split.train["timestamp"].max() < pd.Timestamp("2011-05-01")
    assert split.validation["timestamp"].min() >= pd.Timestamp("2011-05-01")
    assert split.validation["timestamp"].max() < pd.Timestamp("2011-06-01")
    assert split.test["timestamp"].min() >= pd.Timestamp("2011-06-01")
    assert sum(len(p) for p in split.parts().values()) == len(feature_table)


def test_start_and_end_restrict_the_window(feature_table: pd.DataFrame) -> None:
    params = PARAMS.model_copy(update={"start": date(2011, 3, 1), "end": date(2011, 6, 10)})
    split = time_split(feature_table, params)
    assert split.train["timestamp"].min() >= pd.Timestamp("2011-03-01")
    assert split.test["timestamp"].max() < pd.Timestamp("2011-06-11")
    assert split.test["timestamp"].max() >= pd.Timestamp("2011-06-10 23:00")


def test_shuffled_input_is_still_split_by_time(feature_table: pd.DataFrame) -> None:
    shuffled = feature_table.sample(frac=1.0, random_state=3)
    split = time_split(shuffled, PARAMS)
    assert split.train["timestamp"].is_monotonic_increasing
    assert split.train["timestamp"].max() < split.validation["timestamp"].min()


def test_overlapping_parts_are_rejected(feature_table: pd.DataFrame) -> None:
    split = time_split(feature_table, PARAMS)
    leaky = TimeSplit(
        train=pd.concat([split.train, split.test.head(5)]),
        validation=split.validation,
        test=split.test,
    )
    with pytest.raises(LeakageError, match="train overlaps"):
        assert_no_leakage(leaky)


def test_empty_part_is_rejected(feature_table: pd.DataFrame) -> None:
    params = SplitParams(validation_start=date(2011, 5, 1), test_start=date(2013, 1, 1))
    with pytest.raises(LeakageError, match="test split is empty"):
        time_split(feature_table, params)


@pytest.mark.parametrize(
    "raw",
    [
        {"validation_start": "2011-06-01", "test_start": "2011-05-01"},
        {"validation_start": "2011-05-01", "test_start": "2011-06-01", "start": "2011-05-02"},
        {"validation_start": "2011-05-01", "test_start": "2011-06-01", "end": "2011-05-15"},
    ],
)
def test_misordered_dates_are_rejected(raw: dict[str, str]) -> None:
    with pytest.raises(ValidationError):
        SplitParams.model_validate(raw)

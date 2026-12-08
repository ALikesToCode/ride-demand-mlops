"""Time-based train / validation / test split: no later period leaks into an earlier one."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd

from ride_demand.config import SplitParams
from ride_demand.features import TIMESTAMP


class LeakageError(AssertionError):
    """A split would let information from the future into training."""


@dataclass(frozen=True)
class TimeSplit:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame

    def describe(self) -> dict[str, dict[str, object]]:
        return {name: window(part) for name, part in self.parts().items()}

    def parts(self) -> dict[str, pd.DataFrame]:
        return {"train": self.train, "validation": self.validation, "test": self.test}


def window(part: pd.DataFrame) -> dict[str, object]:
    return {
        "rows": len(part),
        "start": str(part[TIMESTAMP].min()) if len(part) else None,
        "end": str(part[TIMESTAMP].max()) if len(part) else None,
    }


def _ts(day: date) -> pd.Timestamp:
    return pd.Timestamp(day)


def restrict(table: pd.DataFrame, params: SplitParams) -> pd.DataFrame:
    """Keep only rows inside the optional [start, end] window (end is inclusive, whole day)."""
    ts = table[TIMESTAMP]
    mask = pd.Series(True, index=table.index)
    if params.start is not None:
        mask &= ts >= _ts(params.start)
    if params.end is not None:
        mask &= ts < _ts(params.end) + pd.Timedelta(days=1)
    return table.loc[mask]


def time_split(table: pd.DataFrame, params: SplitParams) -> TimeSplit:
    data = restrict(table, params).sort_values(TIMESTAMP, kind="stable")
    ts = data[TIMESTAMP]
    validation_start, test_start = _ts(params.validation_start), _ts(params.test_start)
    split = TimeSplit(
        train=data.loc[ts < validation_start].reset_index(drop=True),
        validation=data.loc[(ts >= validation_start) & (ts < test_start)].reset_index(drop=True),
        test=data.loc[ts >= test_start].reset_index(drop=True),
    )
    assert_no_leakage(split)
    return split


def assert_no_leakage(split: TimeSplit) -> None:
    """Every part must be non-empty and strictly later than the part before it."""
    names = list(split.parts())
    frames = list(split.parts().values())
    for name, part in zip(names, frames, strict=True):
        if part.empty:
            raise LeakageError(f"{name} split is empty; check the split dates")
    for (earlier_name, earlier), (later_name, later) in zip(
        zip(names, frames, strict=True),
        zip(names[1:], frames[1:], strict=True),
        strict=False,
    ):
        if earlier[TIMESTAMP].max() >= later[TIMESTAMP].min():
            raise LeakageError(f"{earlier_name} overlaps or follows {later_name}")

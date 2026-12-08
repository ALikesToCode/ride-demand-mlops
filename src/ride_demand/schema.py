"""Schema for the raw hourly file. Validation fails loudly so bad input stops the pipeline."""

from __future__ import annotations

import logging

import pandas as pd
import pandera.pandas as pa

logger = logging.getLogger(__name__)

_INT = "int64"
_FLOAT = "float64"


def _unit(name: str) -> pa.Column:
    """A weather variable that the source publishes scaled to the 0-1 range."""
    return pa.Column(_FLOAT, pa.Check.in_range(0.0, 1.0), nullable=False, coerce=True, title=name)


def _count(name: str) -> pa.Column:
    return pa.Column(_INT, pa.Check.ge(0), nullable=False, coerce=True, title=name)


def _weekday_matches_date(df: pd.DataFrame) -> pd.Series:
    # The source numbers weekdays from Sunday = 0; pandas numbers them from Monday = 0.
    matches: pd.Series = df["weekday"] == (df["dteday"].dt.day_of_week + 1) % 7
    return matches


def _workingday_rule(df: pd.DataFrame) -> pd.Series:
    expected = df["weekday"].between(1, 5) & (df["holiday"] == 0)
    return df["workingday"] == expected.astype("int64")


RAW_SCHEMA = pa.DataFrameSchema(
    columns={
        "instant": pa.Column(_INT, pa.Check.ge(1), unique=True, coerce=True),
        "dteday": pa.Column("datetime64[ns]", nullable=False, coerce=True),
        "season": pa.Column(_INT, pa.Check.isin([1, 2, 3, 4]), coerce=True),
        "yr": pa.Column(_INT, pa.Check.ge(0), coerce=True),
        "mnth": pa.Column(_INT, pa.Check.in_range(1, 12), coerce=True),
        "hr": pa.Column(_INT, pa.Check.in_range(0, 23), coerce=True),
        "holiday": pa.Column(_INT, pa.Check.isin([0, 1]), coerce=True),
        "weekday": pa.Column(_INT, pa.Check.in_range(0, 6), coerce=True),
        "workingday": pa.Column(_INT, pa.Check.isin([0, 1]), coerce=True),
        "weathersit": pa.Column(_INT, pa.Check.isin([1, 2, 3, 4]), coerce=True),
        "temp": _unit("temp"),
        "atemp": _unit("atemp"),
        "hum": _unit("hum"),
        "windspeed": _unit("windspeed"),
        "casual": _count("casual"),
        "registered": _count("registered"),
        "cnt": _count("cnt"),
    },
    checks=[
        pa.Check(
            lambda df: df["cnt"] == df["casual"] + df["registered"],
            name="cnt_equals_casual_plus_registered",
        ),
        pa.Check(lambda df: df["mnth"] == df["dteday"].dt.month, name="month_matches_date"),
        pa.Check(_weekday_matches_date, name="weekday_matches_date"),
        pa.Check(_workingday_rule, name="workingday_is_weekday_and_not_holiday"),
    ],
    unique=["dteday", "hr"],
    strict=True,
    ordered=False,
    name="raw_hourly_rentals",
)


class DataValidationError(ValueError):
    """Raised when the raw data violates the schema. ``summary`` lists each failed check."""

    def __init__(self, summary: list[dict[str, object]]) -> None:
        self.summary = summary
        lines = [
            f"- {item['column'] or '<frame>'}: {item['check']} failed {item['failures']}x "
            f"(e.g. {item['examples']})"
            for item in summary
        ]
        super().__init__("raw data failed validation:\n" + "\n".join(lines))


def _summarise(errors: pa.errors.SchemaErrors) -> list[dict[str, object]]:
    cases = errors.failure_cases
    summary: list[dict[str, object]] = []
    for (column, check), group in cases.groupby(["column", "check"], dropna=False, sort=True):
        summary.append(
            {
                "column": None if pd.isna(column) else str(column),
                "check": str(check),
                "failures": len(group),
                "examples": [str(v) for v in group["failure_case"].head(3)],
            }
        )
    return summary


def validate_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Validate the raw frame and return it typed, sorted, with an hourly ``timestamp``."""
    try:
        valid = RAW_SCHEMA.validate(df, lazy=True)
    except pa.errors.SchemaErrors as exc:
        raise DataValidationError(_summarise(exc)) from exc
    out = valid.drop(columns=["instant"])
    out.insert(0, "timestamp", out["dteday"] + pd.to_timedelta(out["hr"], unit="h"))
    out = out.sort_values("timestamp", kind="stable").reset_index(drop=True)
    logger.info(
        "raw data valid",
        extra={
            "rows": len(out),
            "first": str(out["timestamp"].iloc[0]),
            "last": str(out["timestamp"].iloc[-1]),
        },
    )
    return out

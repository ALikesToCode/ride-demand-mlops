from __future__ import annotations

import pandas as pd
import pytest

from ride_demand.features import (
    FEATURE_COLUMNS,
    LAG_HOURS,
    REQUEST_COLUMNS,
    add_lags,
    build_feature_table,
    lag_column,
    model_inputs,
)


def test_lags_join_on_timestamps_not_row_positions(validated: pd.DataFrame) -> None:
    lagged = add_lags(validated)
    counts = validated.set_index("timestamp")["cnt"]
    for hours in LAG_HOURS:
        col = lag_column(hours)
        for _, row in lagged.dropna(subset=[col]).sample(200, random_state=hours).iterrows():
            assert row[col] == counts[row["timestamp"] - pd.Timedelta(hours=hours)]


def test_lag_is_missing_when_the_past_hour_is_missing(validated: pd.DataFrame) -> None:
    ts = validated["timestamp"]
    gap = pd.date_range(ts.min(), ts.max(), freq="h").difference(pd.DatetimeIndex(ts))
    assert len(gap) > 0, "the synthetic data has gaps"
    lagged = add_lags(validated).set_index("timestamp")
    checked = 0
    for missing in gap:
        after = missing + pd.Timedelta(hours=24)
        if after in lagged.index:
            assert pd.isna(lagged.loc[after, "cnt_lag_24h"])
            checked += 1
    assert checked > 0


def test_features_ignore_the_future(validated: pd.DataFrame) -> None:
    """Rewriting every count after a cut-off must not change any feature before it."""
    cutoff = validated["timestamp"].iloc[len(validated) // 2]
    tampered = validated.copy()
    future = tampered["timestamp"] > cutoff
    tampered.loc[future, "cnt"] = tampered.loc[future, "cnt"] * 10 + 999
    tampered.loc[future, "temp"] = 0.0

    def past(frame: pd.DataFrame) -> pd.DataFrame:
        table = build_feature_table(frame)
        before: pd.DataFrame = table.loc[table["timestamp"] <= cutoff].reset_index(drop=True)
        return before

    pd.testing.assert_frame_equal(past(validated), past(tampered))


def test_target_and_its_parts_are_not_features() -> None:
    assert not {"cnt", "casual", "registered", "instant"} & set(FEATURE_COLUMNS)


def test_rows_without_both_lags_are_dropped(feature_table: pd.DataFrame) -> None:
    assert feature_table[FEATURE_COLUMNS].notna().all().all()
    first = feature_table["timestamp"].min()
    assert first >= pd.Timestamp("2011-01-01") + pd.Timedelta(hours=max(LAG_HOURS))


def test_serving_path_rebuilds_training_features(feature_table: pd.DataFrame) -> None:
    """Training/serving skew check: request-shaped rows give the stored feature rows."""
    rebuilt = model_inputs(feature_table[REQUEST_COLUMNS])
    pd.testing.assert_frame_equal(rebuilt, feature_table[FEATURE_COLUMNS])


def test_workingday_is_derived_from_date_and_holiday() -> None:
    rows = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                ["2012-12-24 08:00", "2012-12-25 08:00", "2012-12-29 08:00"]
            ),
            "holiday": [False, True, False],
            "weathersit": [1, 1, 1],
            "temp": [0.3] * 3,
            "atemp": [0.3] * 3,
            "hum": [0.5] * 3,
            "windspeed": [0.1] * 3,
            "cnt_lag_24h": [100] * 3,
            "cnt_lag_168h": [100] * 3,
        }
    )
    out = model_inputs(rows)
    # Monday working, Tuesday holiday, Saturday weekend.
    assert out["workingday"].tolist() == [1.0, 0.0, 0.0]
    assert out["dayofweek"].tolist() == [0.0, 1.0, 5.0]


def test_missing_request_column_is_an_error() -> None:
    with pytest.raises(KeyError, match="cnt_lag_168h"):
        model_inputs(pd.DataFrame({c: [1] for c in REQUEST_COLUMNS if c != "cnt_lag_168h"}))


def test_duplicate_timestamps_are_rejected(validated: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="unique"):
        add_lags(pd.concat([validated, validated.iloc[[3]]]))

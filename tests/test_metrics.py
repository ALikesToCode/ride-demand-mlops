from __future__ import annotations

import math

import pandas as pd
import pytest

from ride_demand.metrics import mae, relative_improvement, report, rmse, seasonal_naive


def test_rmse_and_mae_known_values() -> None:
    assert rmse([1, 2, 3], [1, 2, 3]) == 0.0
    assert rmse([0, 0], [3, 4]) == pytest.approx(math.sqrt(12.5))
    assert mae([0, 0], [3, -4]) == 3.5
    assert report([0, 0], [3, 4]) == {"rmse": 3.5355, "mae": 3.5}


def test_relative_improvement() -> None:
    assert relative_improvement(80, 100) == pytest.approx(0.2)
    assert relative_improvement(120, 100) == pytest.approx(-0.2)
    assert relative_improvement(0, 0) == 0.0


def test_seasonal_naive_uses_same_hour_last_week(feature_table: pd.DataFrame) -> None:
    pd.testing.assert_series_equal(
        seasonal_naive(feature_table), feature_table["cnt_lag_168h"], check_names=False
    )

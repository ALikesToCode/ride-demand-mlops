from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ride_demand.metrics import rmse, seasonal_naive
from ride_demand.slices import DIMENSIONS, slice_labels, slice_report
from tests.conftest import Workspace


def test_every_hour_gets_one_label_per_dimension(feature_table: pd.DataFrame) -> None:
    labels = slice_labels(feature_table)
    assert list(labels.columns) == DIMENSIONS
    assert labels.notna().all().all()
    morning = feature_table["hour"] == 8
    assert set(labels.loc[morning, "hour_band"]) == {"06-09 morning peak"}


def test_slices_partition_the_rows_and_match_direct_scores(feature_table: pd.DataFrame) -> None:
    rows = feature_table.tail(500)
    model_pred = rows["cnt"].to_numpy() * 0.9
    baseline = seasonal_naive(rows)
    report = slice_report(rows, model_pred, baseline)
    for dim in DIMENSIONS:
        assert sum(s["rows"] for s in report[dim]) == len(rows)
    labels = slice_labels(rows)
    clear = (labels["weather"] == "clear").to_numpy()
    entry = next(s for s in report["weather"] if s["slice"] == "clear")
    expected = rmse(rows["cnt"].to_numpy()[clear], model_pred[clear])
    assert entry["model"]["rmse"] == pytest.approx(expected, abs=1e-4)


def test_evaluate_writes_slices(workspace: Workspace) -> None:
    from ride_demand.io_utils import read_json

    slices = read_json(workspace.params.paths.reports / "slices.json")
    assert set(slices) == set(DIMENSIONS)
    assert all(np.isfinite(s["model"]["rmse"]) for s in slices["hour_band"])

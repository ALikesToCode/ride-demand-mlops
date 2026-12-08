from __future__ import annotations

import pandas as pd
import pytest

from ride_demand.batch import BatchInputError, predict_batch
from ride_demand.features import REQUEST_COLUMNS
from tests.conftest import Workspace


def test_batch_scores_every_row(workspace: Workspace, feature_table: pd.DataFrame) -> None:
    src = workspace.root / "in.csv"
    feature_table[REQUEST_COLUMNS].tail(10).assign(site="dc").to_csv(src, index=False)
    out = workspace.root / "out" / "pred.csv"
    summary = predict_batch(src, out, workspace.params.paths.candidate)
    scored = pd.read_csv(out)
    assert summary["rows"] == 10
    assert scored["model_version"].nunique() == 1
    assert (scored["predicted_count"] >= 0).all()
    assert "site" in scored.columns  # extra columns pass through


def test_batch_reports_invalid_rows_by_line(
    workspace: Workspace, feature_table: pd.DataFrame
) -> None:
    rows = feature_table[REQUEST_COLUMNS].tail(4).copy()
    rows["hum"] = rows["hum"].astype("float64")
    rows.loc[rows.index[2], "hum"] = 4.0
    src = workspace.root / "bad.csv"
    rows.to_csv(src, index=False)
    with pytest.raises(BatchInputError, match=r"line 4, hum"):
        predict_batch(src, workspace.root / "o.csv", workspace.params.paths.candidate)


def test_batch_requires_columns(workspace: Workspace) -> None:
    src = workspace.root / "cols.csv"
    pd.DataFrame({"timestamp": ["2011-06-01T00:00:00"]}).to_csv(src, index=False)
    with pytest.raises(BatchInputError, match="missing columns"):
        predict_batch(src, workspace.root / "o.csv", workspace.params.paths.candidate)

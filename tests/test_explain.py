from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from ride_demand.explain import Explainer, global_importance, per_row, run_explain
from ride_demand.features import FEATURE_COLUMNS, REQUEST_COLUMNS
from ride_demand.io_utils import read_json
from ride_demand.model_store import load_bundle
from tests.conftest import Workspace


def test_contributions_add_up_to_the_prediction(
    workspace: Workspace, feature_table: pd.DataFrame
) -> None:
    bundle = load_bundle(workspace.params.paths.candidate)
    rows = feature_table[REQUEST_COLUMNS].tail(50)
    explained = Explainer(bundle).explain(rows)
    assert explained.values.shape == (50, len(FEATURE_COLUMNS))
    rebuilt = np.exp(explained.base + explained.values.sum(axis=1))
    np.testing.assert_allclose(rebuilt, bundle.predict(rows), rtol=1e-4)


def test_per_row_is_sorted_and_can_be_trimmed(
    workspace: Workspace, feature_table: pd.DataFrame
) -> None:
    bundle = load_bundle(workspace.params.paths.candidate)
    explained = Explainer(bundle).explain(feature_table[REQUEST_COLUMNS].tail(3))
    full = per_row(explained)
    effects = [abs(c["shap_log"]) for c in full[0]["contributions"]]
    assert effects == sorted(effects, reverse=True)
    assert len(full[0]["contributions"]) == len(FEATURE_COLUMNS)
    assert len(per_row(explained, top=3)[0]["contributions"]) == 3
    first = full[0]["contributions"][0]
    assert first["multiplier"] == pytest.approx(math.exp(first["shap_log"]), rel=1e-3)


def test_global_summary_ranks_every_feature(workspace: Workspace) -> None:
    summary = run_explain(workspace.params)
    assert read_json(workspace.params.paths.reports / "shap_summary.json") == summary
    names = [f["feature"] for f in summary["features"]]
    assert sorted(names) == sorted(FEATURE_COLUMNS)
    values = [f["mean_abs_shap_log"] for f in summary["features"]]
    assert values == sorted(values, reverse=True)


def test_global_importance_on_known_values() -> None:
    from ride_demand.explain import Explained

    values = np.zeros((2, len(FEATURE_COLUMNS)))
    values[:, FEATURE_COLUMNS.index("hour")] = [1.0, -1.0]
    explained = Explained(np.zeros(2), values, pd.DataFrame())
    top = global_importance(explained)[0]
    assert top == {"feature": "hour", "mean_abs_shap_log": 1.0, "typical_multiplier": 2.718}

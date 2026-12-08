from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ride_demand.config import DriftParams
from ride_demand.drift import (
    categorical_histogram,
    compute_drift,
    numeric_histogram,
    psi,
    render_html,
    run_drift,
)
from tests.conftest import SYNTHETIC_PARAMS, Workspace

RNG = np.random.default_rng(0)


def test_identical_distributions_have_near_zero_psi() -> None:
    sample = RNG.normal(size=5000)
    assert psi(numeric_histogram(sample, sample, bins=10)) == pytest.approx(0.0, abs=1e-12)


def test_shifted_distribution_crosses_the_threshold() -> None:
    ref = RNG.normal(0, 1, 5000)
    small = psi(numeric_histogram(ref, RNG.normal(0.05, 1, 5000), bins=10))
    large = psi(numeric_histogram(ref, RNG.normal(1.0, 1, 5000), bins=10))
    assert small < 0.1 < 0.2 < large


def test_bins_cover_values_outside_the_reference_range() -> None:
    hist = numeric_histogram(np.arange(100.0), np.array([-50.0, 500.0]), bins=4)
    assert hist.current[0] == 0.5
    assert hist.current[-1] == 0.5
    assert hist.reference.sum() == pytest.approx(1.0)


def test_categorical_psi_counts_unseen_categories() -> None:
    hist = categorical_histogram([1, 1, 2, 2], [1, 2, 3, 3])
    assert hist.labels == ["1", "2", "3"]
    assert hist.reference[2] == 0.0
    assert psi(hist) > 0.2


def test_season_drift_flags_temperature_not_hour(feature_table: pd.DataFrame) -> None:
    params = DriftParams.model_validate(SYNTHETIC_PARAMS["drift"])
    report, histograms = compute_drift(feature_table, params)
    assert report["features"]["temp"]["drifted"]
    assert not report["features"]["hour"]["drifted"]
    assert report["features"]["hour"]["psi"] < 0.05
    assert report["retrain_triggered"]
    assert set(histograms) == set(params.features)
    html_text = render_html(report, histograms)
    assert "Retraining triggered" in html_text
    assert html_text.count("<svg") == len(params.features)


def test_trigger_needs_enough_drifted_features(feature_table: pd.DataFrame) -> None:
    raw = {**SYNTHETIC_PARAMS["drift"], "min_drifted_features": 10}
    report, _ = compute_drift(feature_table, DriftParams.model_validate(raw))
    assert report["drifted_features"]
    assert not report["retrain_triggered"]


def test_unknown_feature_is_an_error(feature_table: pd.DataFrame) -> None:
    raw = {**SYNTHETIC_PARAMS["drift"], "features": ["temp", "season"]}
    with pytest.raises(KeyError, match="season"):
        compute_drift(feature_table, DriftParams.model_validate(raw))


def test_run_drift_writes_json_and_html(workspace: Workspace) -> None:
    report = run_drift(workspace.params)
    reports = workspace.params.paths.reports
    assert (reports / "drift.json").exists()
    assert (reports / "drift.html").read_text().startswith("<!doctype html>")
    assert report["reference"]["rows"] > 0

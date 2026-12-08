from __future__ import annotations

import pandas as pd
import pytest

from ride_demand.io_utils import read_json
from ride_demand.model_store import BundleError, load_bundle, read_metadata
from tests.conftest import Workspace


def test_training_never_sees_the_holdout(workspace: Workspace) -> None:
    meta = read_metadata(workspace.params.paths.candidate)
    refit_end = pd.Timestamp(meta.training_window["end"])
    assert refit_end < pd.Timestamp(workspace.params.split.test_start)
    train_report = read_json(workspace.params.paths.reports / "train.json")
    assert len(train_report["grid"]) == 2
    assert train_report["windows"]["test"]["rows"] > 0


def test_candidate_beats_baseline_on_synthetic_holdout(workspace: Workspace) -> None:
    metrics = read_json(workspace.params.paths.reports / "metrics.json")
    assert metrics["model"]["rmse"] < metrics["baseline_seasonal_naive"]["rmse"]
    assert metrics["improvement_vs_baseline"]["rmse"] > 0.1


def test_tampered_model_file_is_refused(workspace: Workspace) -> None:
    (workspace.params.paths.candidate / "model.joblib").write_bytes(b"tampered")
    with pytest.raises(BundleError, match="checksum"):
        load_bundle(workspace.params.paths.candidate)

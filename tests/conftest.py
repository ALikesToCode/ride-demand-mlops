from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from ride_demand.config import Params, Settings
from tests.synthetic import make_raw

SYNTHETIC_PARAMS: dict[str, Any] = {
    "data": {
        "url": "https://example.invalid/data.zip",
        "sha256": "0" * 64,
        "member": "hour.csv",
    },
    "split": {"validation_start": "2011-05-01", "test_start": "2011-06-01"},
    "train": {
        "seed": 0,
        "grid": {"learning_rate": [0.1], "max_leaf_nodes": [15, 31], "max_iter": [60]},
    },
    "promotion": {"min_improvement_vs_baseline": 0.1, "min_improvement_vs_production": 0.02},
    "drift": {
        "reference": {"start": "2011-01-08", "end": "2011-02-28"},
        "current": {"start": "2011-05-01", "end": "2011-06-30"},
        "features": ["temp", "hum", "weathersit", "hour", "cnt"],
        "categorical": ["weathersit"],
        "bins": 10,
        "psi_threshold": 0.2,
        "min_drifted_features": 1,
    },
    "tracking": {"experiment": "tests"},
}


def make_params(root: Path, **overrides: Any) -> Params:
    raw = {**SYNTHETIC_PARAMS, **overrides}
    raw["paths"] = {
        "raw": root / "data/raw/hour.csv",
        "validated": root / "data/validated/hour.parquet",
        "features": root / "data/features/features.parquet",
        "candidate": root / "models/candidate",
        "registry": root / "models/registry",
        "production": root / "models/production",
        "reports": root / "reports",
    }
    return Params.model_validate(raw)


def make_settings(root: Path) -> Settings:
    return Settings(
        _env_file=None,
        model_dir=root / "models/production",
        mlflow_tracking_uri=f"sqlite:///{root}/mlruns/mlflow.db",
    )


@dataclass(frozen=True)
class Workspace:
    root: Path
    params: Params
    settings: Settings


@pytest.fixture(scope="session")
def raw_frame() -> pd.DataFrame:
    return make_raw()


@pytest.fixture(scope="session")
def validated(raw_frame: pd.DataFrame) -> pd.DataFrame:
    from ride_demand.schema import validate_raw

    return validate_raw(raw_frame)


@pytest.fixture(scope="session")
def feature_table(validated: pd.DataFrame) -> pd.DataFrame:
    from ride_demand.features import build_feature_table

    return build_feature_table(validated)


@pytest.fixture(scope="session")
def _trained(tmp_path_factory: pytest.TempPathFactory, feature_table: pd.DataFrame) -> Workspace:
    """Features on disk and one trained, evaluated (not promoted) candidate."""
    from ride_demand.evaluate import evaluate
    from ride_demand.train import train

    root = tmp_path_factory.mktemp("trained")
    params, settings = make_params(root), make_settings(root)
    params.paths.features.parent.mkdir(parents=True)
    feature_table.to_parquet(params.paths.features, index=False)
    train(params, settings)
    evaluate(params, settings)
    return Workspace(root, params, settings)


@pytest.fixture
def workspace(_trained: Workspace, tmp_path: Path) -> Workspace:
    """A private copy of the trained workspace that a test may change freely."""
    root = tmp_path / "ws"
    shutil.copytree(_trained.root, root, symlinks=True)
    return Workspace(root, make_params(root), make_settings(root))

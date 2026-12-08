"""Pipeline parameters (params.yaml) and runtime settings (environment variables)."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_PARAMS = Path("params.yaml")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DataParams(_Strict):
    url: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    member: str = "hour.csv"


class PathParams(_Strict):
    raw: Path = Path("data/raw/hour.csv")
    validated: Path = Path("data/validated/hour.parquet")
    features: Path = Path("data/features/features.parquet")
    candidate: Path = Path("models/candidate")
    registry: Path = Path("models/registry")
    production: Path = Path("models/production")
    reports: Path = Path("reports")


class SplitParams(_Strict):
    """Time-based split. Rows before ``validation_start`` train the model, rows from
    ``validation_start`` up to ``test_start`` select hyperparameters, and rows from
    ``test_start`` onwards are the holdout. ``start``/``end`` optionally restrict the
    data to a smaller window (used for the CI sample run)."""

    start: date | None = None
    validation_start: date
    test_start: date
    end: date | None = None

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.validation_start >= self.test_start:
            raise ValueError("validation_start must be before test_start")
        if self.start is not None and self.start >= self.validation_start:
            raise ValueError("start must be before validation_start")
        if self.end is not None and self.end < self.test_start:
            raise ValueError("end must not be before test_start")
        return self


class GridParams(_Strict):
    learning_rate: list[float] = Field(min_length=1)
    max_leaf_nodes: list[int] = Field(min_length=1)
    max_iter: list[int] = Field(min_length=1)
    min_samples_leaf: list[int] = Field(default=[20], min_length=1)
    l2_regularization: list[float] = Field(default=[0.0], min_length=1)


class TrainParams(_Strict):
    seed: int = 42
    grid: GridParams


class PromotionParams(_Strict):
    min_improvement_vs_baseline: float = Field(ge=0.0, lt=1.0)
    min_improvement_vs_production: float = Field(ge=0.0, lt=1.0)


class Window(_Strict):
    start: date
    end: date

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.start > self.end:
            raise ValueError("window start must not be after its end")
        return self


class DriftParams(_Strict):
    reference: Window
    current: Window
    features: list[str] = Field(min_length=1)
    categorical: list[str] = Field(default_factory=list)
    bins: int = Field(default=10, ge=2, le=50)
    psi_threshold: float = Field(default=0.2, gt=0.0)
    min_drifted_features: int = Field(default=1, ge=1)


class TrackingParams(_Strict):
    experiment: str = "ride-demand"


class Params(_Strict):
    data: DataParams
    paths: PathParams = PathParams()
    split: SplitParams
    train: TrainParams
    promotion: PromotionParams
    drift: DriftParams
    tracking: TrackingParams = TrackingParams()


def load_params(path: Path = DEFAULT_PARAMS) -> Params:
    with path.open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return Params.model_validate(raw)


class Settings(BaseSettings):
    """Runtime settings read from the environment (and an optional ``.env`` file)."""

    model_config = SettingsConfigDict(
        env_prefix="RIDE_",
        env_file=".env",
        extra="ignore",
        protected_namespaces=(),
        validate_by_name=True,
        validate_by_alias=True,
    )

    model_dir: Path = Path("models/production")
    log_level: str = "INFO"
    max_batch_size: int = Field(default=1000, ge=1)
    mlflow_tracking_uri: str = Field(
        default="sqlite:///mlruns/mlflow.db",
        validation_alias="MLFLOW_TRACKING_URI",
    )

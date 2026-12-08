"""On-disk model bundles and the local registry the promotion gate writes to.

A bundle is a directory holding ``model.joblib`` and ``metadata.json``. Promoted bundles
are copied to ``registry/<version>/`` and ``production`` is a relative symlink to one of
them, swapped atomically, so a reader never sees a half-written model and every version
that ever served stays available for rollback.

Only load bundles this pipeline wrote: joblib files are pickles and can run code.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from pydantic import BaseModel, ConfigDict

from ride_demand.features import FEATURE_COLUMNS, model_inputs

MODEL_FILE = "model.joblib"
METADATA_FILE = "metadata.json"


class ModelMetadata(BaseModel):
    model_config = ConfigDict(protected_namespaces=(), extra="forbid")

    model_version: str
    created_at: datetime
    algorithm: str
    hyperparameters: dict[str, Any]
    feature_columns: list[str]
    training_window: dict[str, Any]
    selection: dict[str, Any]
    mlflow_run_id: str | None = None
    sklearn_version: str
    model_sha256: str


class BundleError(RuntimeError):
    """A model bundle is missing, corrupt, or incompatible with this code."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class ModelBundle:
    estimator: Any
    metadata: ModelMetadata
    path: Path

    @property
    def version(self) -> str:
        return self.metadata.model_version

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        """Predict hourly counts for request-shaped rows (see ``features.REQUEST_COLUMNS``)."""
        preds = np.asarray(self.estimator.predict(model_inputs(rows)), dtype="float64")
        return np.clip(preds, 0.0, None)


def save_bundle(
    estimator: Any,
    directory: Path,
    *,
    algorithm: str,
    hyperparameters: dict[str, Any],
    training_window: dict[str, Any],
    selection: dict[str, Any],
    mlflow_run_id: str | None,
    created_at: datetime | None = None,
) -> ModelMetadata:
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    model_path = directory / MODEL_FILE
    joblib.dump(estimator, model_path)
    sha = _sha256(model_path)
    created = created_at or datetime.now(tz=UTC)
    metadata = ModelMetadata(
        model_version=f"{created:%Y%m%dT%H%M%SZ}-{sha[:8]}",
        created_at=created,
        algorithm=algorithm,
        hyperparameters=hyperparameters,
        feature_columns=list(FEATURE_COLUMNS),
        training_window=training_window,
        selection=selection,
        mlflow_run_id=mlflow_run_id,
        sklearn_version=sklearn.__version__,
        model_sha256=sha,
    )
    (directory / METADATA_FILE).write_text(metadata.model_dump_json(indent=2) + "\n")
    return metadata


def read_metadata(directory: Path) -> ModelMetadata:
    path = directory / METADATA_FILE
    if not path.is_file():
        raise BundleError(f"no {METADATA_FILE} in {directory}")
    return ModelMetadata.model_validate_json(path.read_text())


def load_bundle(directory: Path) -> ModelBundle:
    metadata = read_metadata(directory)
    model_path = directory / MODEL_FILE
    if not model_path.is_file():
        raise BundleError(f"no {MODEL_FILE} in {directory}")
    if _sha256(model_path) != metadata.model_sha256:
        raise BundleError(f"{model_path} does not match the checksum in its metadata")
    if metadata.feature_columns != FEATURE_COLUMNS:
        raise BundleError(
            f"bundle {metadata.model_version} expects features {metadata.feature_columns}, "
            f"this code builds {FEATURE_COLUMNS}"
        )
    estimator = joblib.load(model_path)
    return ModelBundle(estimator=estimator, metadata=metadata, path=directory.resolve())


def current_production(production: Path) -> ModelBundle | None:
    """The bundle ``production`` points at, or None before the first promotion."""
    if not production.exists():
        return None
    return load_bundle(production)


def promote_bundle(candidate: Path, registry: Path, production: Path) -> Path:
    """Copy ``candidate`` into the registry and point ``production`` at it atomically."""
    metadata = read_metadata(candidate)
    target = registry / metadata.model_version
    if not target.exists():
        staging = registry / f".staging-{metadata.model_version}"
        if staging.exists():
            shutil.rmtree(staging)
        registry.mkdir(parents=True, exist_ok=True)
        shutil.copytree(candidate, staging)
        staging.replace(target)
    if production.exists() and not production.is_symlink():
        raise BundleError(f"{production} exists and is not a symlink; refusing to replace it")
    production.parent.mkdir(parents=True, exist_ok=True)
    link_target = os.path.relpath(target, production.parent)
    tmp_link = production.with_name(f".{production.name}.tmp")
    if tmp_link.is_symlink() or tmp_link.exists():
        tmp_link.unlink()
    tmp_link.symlink_to(link_target, target_is_directory=True)
    tmp_link.replace(production)
    return target


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")

"""MLflow helpers. MLflow is imported lazily so the service image does not need it."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from ride_demand.config import Settings

# MLflow prints an editor hint on import and sends usage telemetry by default. Keep the
# pipeline's output to its own JSON logs and keep it offline; either can be re-enabled
# by setting the variable explicitly.
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

_LOCAL_SQLITE = "sqlite:///"


def _artifact_root(tracking_uri: str) -> str | None:
    """Keep artifacts next to a local SQLite store, e.g. ``mlruns/artifacts``."""
    if tracking_uri.startswith(_LOCAL_SQLITE):
        db_path = Path(tracking_uri.removeprefix(_LOCAL_SQLITE))
        db_path.parent.mkdir(parents=True, exist_ok=True)
        return (db_path.parent / "artifacts").resolve().as_uri()
    return None


def setup(settings: Settings, experiment: str) -> str:
    """Point MLflow at the configured store and return the experiment id."""
    import mlflow

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    existing = mlflow.get_experiment_by_name(experiment)
    if existing is not None:
        mlflow.set_experiment(experiment_id=existing.experiment_id)
        return str(existing.experiment_id)
    experiment_id = mlflow.create_experiment(
        experiment, artifact_location=_artifact_root(settings.mlflow_tracking_uri)
    )
    mlflow.set_experiment(experiment_id=experiment_id)
    return str(experiment_id)


@contextmanager
def resume_run(settings: Settings, run_id: str | None) -> Iterator[Any]:
    """Re-open the training run so later stages can attach metrics and tags to it."""
    import mlflow

    if run_id is None:
        yield None
        return
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    with mlflow.start_run(run_id=run_id) as run:
        yield run

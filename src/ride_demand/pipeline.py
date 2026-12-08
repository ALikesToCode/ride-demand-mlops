"""Pipeline stages as plain functions. ``dvc.yaml`` calls them through the CLI one stage at a
time; ``run_all`` chains them in-process for environments without DVC (and for CI)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from ride_demand.config import Params, Settings
from ride_demand.data import download_dataset
from ride_demand.features import REQUEST_COLUMNS, build_feature_table
from ride_demand.io_utils import write_json
from ride_demand.split import time_split

logger = logging.getLogger(__name__)


def download(params: Params, *, force: bool = False) -> Path:
    dest = params.paths.raw
    if dest.exists() and not force:
        logger.info("raw data present, skipping download", extra={"path": str(dest)})
        return dest
    return download_dataset(params.data.url, params.data.sha256, params.data.member, dest)


def validate(params: Params) -> pd.DataFrame:
    from ride_demand.schema import validate_raw

    valid = validate_raw(pd.read_csv(params.paths.raw))
    params.paths.validated.parent.mkdir(parents=True, exist_ok=True)
    valid.to_parquet(params.paths.validated, index=False)
    return valid


def features(params: Params) -> pd.DataFrame:
    table = build_feature_table(pd.read_parquet(params.paths.validated))
    params.paths.features.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(params.paths.features, index=False)
    return table


def retrain(params: Params, settings: Settings) -> dict[str, Any]:
    """Train a candidate, score it on the holdout, and let the gate decide."""
    from ride_demand.evaluate import evaluate
    from ride_demand.promote import promote
    from ride_demand.train import train

    train(params, settings)
    evaluate(params, settings)
    return promote(params, settings)


def run_all(params: Params, settings: Settings, *, force_download: bool = False) -> dict[str, Any]:
    from ride_demand.drift import run_drift
    from ride_demand.explain import run_explain

    download(params, force=force_download)
    validate(params)
    features(params)
    decision = retrain(params, settings)
    run_explain(params)
    drift = run_drift(params)
    return {"promotion": decision, "drift": drift}


def monitor(params: Params, settings: Settings, *, retrain_on_drift: bool) -> dict[str, Any]:
    """Run the drift check; if it triggers and ``retrain_on_drift`` is set, retrain.

    The retraining outcome goes to ``reports/retrain.json`` so the drift report itself
    stays a pure function of the data and parameters.
    """
    from ride_demand.drift import run_drift

    report = run_drift(params)
    outcome: dict[str, Any] = {"retrain_triggered": report["retrain_triggered"]}
    if report["retrain_triggered"] and retrain_on_drift:
        decision = retrain(params, settings)
        outcome |= {
            "retrained": True,
            "drifted_features": report["drifted_features"],
            "promoted": decision["promoted"],
            "reason": decision["reason"],
            "candidate_version": decision["candidate_version"],
            "production_version_after": decision["production_version_after"],
        }
        write_json(params.paths.reports / "retrain.json", outcome)
    else:
        outcome["retrained"] = False
    return outcome


def sample_requests(params: Params, rows: int) -> pd.DataFrame:
    """The last ``rows`` hours of the holdout, shaped as prediction requests."""
    table = pd.read_parquet(params.paths.features)
    test = time_split(table, params.split).test.tail(rows)
    out = test[REQUEST_COLUMNS].copy()
    out["holiday"] = out["holiday"].astype(bool)
    for col in ("weathersit", "cnt_lag_24h", "cnt_lag_168h"):
        out[col] = out[col].astype("int64")
    return out.reset_index(drop=True)

"""Batch prediction: CSV in, CSV out, with the model version on every row."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import ValidationError

from ride_demand.features import REQUEST_COLUMNS
from ride_demand.model_store import load_bundle
from ride_demand.schemas import HourInput

logger = logging.getLogger(__name__)

MAX_REPORTED_ERRORS = 20


class BatchInputError(ValueError):
    """The input file has missing columns or invalid rows."""


def _validate_rows(frame: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUEST_COLUMNS if c not in frame.columns]
    if missing:
        raise BatchInputError(f"input is missing columns: {missing}")
    errors: list[str] = []
    clean: list[dict[str, Any]] = []
    for position, record in enumerate(frame[REQUEST_COLUMNS].to_dict(orient="records")):
        try:
            clean.append(HourInput.model_validate(record).model_dump())
        except ValidationError as exc:
            line = position + 2  # 1-based, after the header line
            for err in exc.errors():
                field = ".".join(str(p) for p in err["loc"])
                errors.append(f"line {line}, {field}: {err['msg']}")
    if errors:
        shown = "\n".join(errors[:MAX_REPORTED_ERRORS])
        more = len(errors) - MAX_REPORTED_ERRORS
        suffix = f"\n... and {more} more" if more > 0 else ""
        raise BatchInputError(f"{len(errors)} invalid values:\n{shown}{suffix}")
    return pd.DataFrame(clean, index=frame.index)


def predict_batch(input_path: Path, output_path: Path, model_dir: Path) -> dict[str, Any]:
    frame = pd.read_csv(input_path)
    if frame.empty:
        raise BatchInputError(f"{input_path} has no rows")
    rows = _validate_rows(frame)
    bundle = load_bundle(model_dir)
    out = frame.copy()
    out["predicted_count"] = bundle.predict(rows).round(2)
    out["model_version"] = bundle.version
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)
    summary = {"rows": len(out), "model_version": bundle.version, "output": str(output_path)}
    logger.info("batch scored", extra=summary)
    return summary

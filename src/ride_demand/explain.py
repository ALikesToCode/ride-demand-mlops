"""SHAP explanations for the gradient-boosted model.

The model uses a Poisson loss, so internally it predicts log(count), and SHAP values are
additive in that log space: log(prediction) = base + sum(contributions). A contribution
of ``v`` therefore multiplies the expected count by ``exp(v)``, which is how the API and
the reports present them: "rain this hour: x0.55", "last week's count: x1.8".
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from ride_demand.config import Params
from ride_demand.features import FEATURE_COLUMNS, model_inputs
from ride_demand.io_utils import write_json
from ride_demand.model_store import ModelBundle, load_bundle

logger = logging.getLogger(__name__)

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class Explained:
    base: FloatArray  # log-space expected value, one per row
    values: FloatArray  # log-space contributions, rows x FEATURE_COLUMNS
    inputs: pd.DataFrame  # the model matrix the values refer to


class Explainer:
    """Wraps ``shap.TreeExplainer`` for one bundle; building it is the slow part."""

    def __init__(self, bundle: ModelBundle) -> None:
        import shap

        self.version = bundle.version
        self._explainer = shap.TreeExplainer(bundle.estimator)

    def explain(self, rows: pd.DataFrame) -> Explained:
        inputs = model_inputs(rows)
        result = self._explainer(inputs)
        values = np.asarray(result.values, dtype=np.float64)
        base = np.broadcast_to(
            np.asarray(result.base_values, dtype=np.float64).reshape(-1), (len(inputs),)
        )
        return Explained(base=np.array(base), values=values, inputs=inputs)


def per_row(explained: Explained, top: int | None = None) -> list[dict[str, Any]]:
    """Per-row contributions, largest effect first, as multipliers on the expected count."""
    rows: list[dict[str, Any]] = []
    for i in range(len(explained.base)):
        contributions: list[dict[str, Any]] = [
            {
                "feature": feature,
                "value": float(explained.inputs.iloc[i][feature]),
                "shap_log": round(float(explained.values[i, j]), 5),
                "multiplier": round(float(np.exp(explained.values[i, j])), 4),
            }
            for j, feature in enumerate(FEATURE_COLUMNS)
        ]
        contributions.sort(key=lambda c: abs(c["shap_log"]), reverse=True)
        rows.append(
            {
                "base_count": round(float(np.exp(explained.base[i])), 2),
                "contributions": contributions[:top] if top else contributions,
            }
        )
    return rows


def global_importance(explained: Explained) -> list[dict[str, Any]]:
    """Mean absolute SHAP value per feature (log space), largest first."""
    mean_abs = np.abs(explained.values).mean(axis=0)
    ranked = sorted(zip(FEATURE_COLUMNS, mean_abs, strict=True), key=lambda x: -x[1])
    return [
        {
            "feature": feature,
            "mean_abs_shap_log": round(float(value), 4),
            "typical_multiplier": round(float(np.exp(value)), 3),
        }
        for feature, value in ranked
    ]


def run_explain(params: Params) -> dict[str, Any]:
    """Global SHAP summary of the candidate on the holdout, written to reports/."""
    from ride_demand.evaluate import holdout

    test = holdout(params)
    bundle = load_bundle(params.paths.candidate)
    explained = Explainer(bundle).explain(test)
    summary = {
        "rows": len(test),
        "base_count": round(float(np.exp(explained.base[0])), 2),
        "features": global_importance(explained),
    }
    write_json(params.paths.reports / "shap_summary.json", summary)
    logger.info("explanations computed", extra={"rows": len(test)})
    return summary

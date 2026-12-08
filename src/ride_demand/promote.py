"""Promotion gate.

A candidate replaces the production model only if, on the same holdout window, its RMSE is
lower than the seasonal naive baseline's by ``min_improvement_vs_baseline`` and lower than
the current production model's by ``min_improvement_vs_production``. Every decision, either
way, is written to ``reports/promotion.json``, appended to a local decision log, and tagged
on the candidate's MLflow run.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

from ride_demand import tracking
from ride_demand.config import Params, PromotionParams, Settings
from ride_demand.evaluate import holdout, score
from ride_demand.features import TARGET
from ride_demand.io_utils import write_json
from ride_demand.metrics import relative_improvement, report, seasonal_naive
from ride_demand.model_store import (
    BundleError,
    append_jsonl,
    current_production,
    load_bundle,
    promote_bundle,
)
from ride_demand.split import window

logger = logging.getLogger(__name__)

DECISION_LOG = "promotion_log.jsonl"


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    improvement: float | None
    required: float
    detail: str


@dataclass(frozen=True)
class Decision:
    promoted: bool
    checks: list[Check]

    @property
    def reason(self) -> str:
        failed = [c.detail for c in self.checks if not c.passed]
        return "all checks passed" if self.promoted else "; ".join(failed)


def decide(
    candidate_rmse: float,
    baseline_rmse: float,
    production_rmse: float | None,
    rules: PromotionParams,
) -> Decision:
    """Pure decision rule; the caller supplies RMSEs measured on one shared holdout."""
    vs_baseline = relative_improvement(candidate_rmse, baseline_rmse)
    checks = [
        Check(
            name="beats_baseline",
            passed=vs_baseline >= rules.min_improvement_vs_baseline,
            improvement=round(vs_baseline, 4),
            required=rules.min_improvement_vs_baseline,
            detail=(
                f"RMSE {candidate_rmse:.2f} vs seasonal naive {baseline_rmse:.2f} "
                f"({vs_baseline:+.1%}, need >= {rules.min_improvement_vs_baseline:.0%})"
            ),
        )
    ]
    if production_rmse is None:
        checks.append(
            Check(
                name="beats_production",
                passed=True,
                improvement=None,
                required=rules.min_improvement_vs_production,
                detail="no production model yet",
            )
        )
    else:
        vs_production = relative_improvement(candidate_rmse, production_rmse)
        checks.append(
            Check(
                name="beats_production",
                passed=vs_production >= rules.min_improvement_vs_production,
                improvement=round(vs_production, 4),
                required=rules.min_improvement_vs_production,
                detail=(
                    f"RMSE {candidate_rmse:.2f} vs production {production_rmse:.2f} "
                    f"({vs_production:+.1%}, need >= {rules.min_improvement_vs_production:.0%})"
                ),
            )
        )
    return Decision(promoted=all(c.passed for c in checks), checks=checks)


def promote(params: Params, settings: Settings, now: datetime | None = None) -> dict[str, Any]:
    import mlflow

    paths = params.paths
    test = holdout(params)
    candidate = load_bundle(paths.candidate)
    candidate_scores = score(candidate, test)
    baseline_scores = report(test[TARGET], seasonal_naive(test))

    production_note: str | None = None
    try:
        production = current_production(paths.production)
    except BundleError as exc:
        # Code changes can make an old bundle unloadable; it could not serve either, so the
        # candidate is judged against the baseline alone and the reason is recorded.
        production, production_note = None, f"production model unusable: {exc}"
    production_scores = score(production, test) if production is not None else None

    decision = decide(
        candidate_scores["rmse"],
        baseline_scores["rmse"],
        production_scores["rmse"] if production_scores else None,
        params.promotion,
    )
    if decision.promoted:
        promote_bundle(paths.candidate, paths.registry, paths.production)

    record: dict[str, Any] = {
        "decided_at": (now or datetime.now(tz=UTC)).isoformat(timespec="seconds"),
        "promoted": decision.promoted,
        "reason": decision.reason,
        "candidate_version": candidate.version,
        "production_version_before": production.version if production else None,
        "production_version_after": candidate.version
        if decision.promoted
        else (production.version if production else None),
        "holdout": window(test),
        "rmse": {
            "candidate": candidate_scores["rmse"],
            "baseline_seasonal_naive": baseline_scores["rmse"],
            "production": production_scores["rmse"] if production_scores else None,
        },
        "mae": {
            "candidate": candidate_scores["mae"],
            "baseline_seasonal_naive": baseline_scores["mae"],
            "production": production_scores["mae"] if production_scores else None,
        },
        "rules": params.promotion.model_dump(),
        "checks": [asdict(c) for c in decision.checks],
    }
    if production_note:
        record["note"] = production_note
    write_json(paths.reports / "promotion.json", record)
    append_jsonl(paths.registry.parent / DECISION_LOG, record)
    with tracking.resume_run(settings, candidate.metadata.mlflow_run_id) as run:
        if run is not None:
            mlflow.set_tags(
                {
                    "promotion.promoted": str(decision.promoted).lower(),
                    "promotion.reason": decision.reason[:500],
                    "stage": "production" if decision.promoted else "rejected",
                }
            )
    logger.info(
        "promotion decided",
        extra={
            "promoted": decision.promoted,
            "reason": decision.reason,
            "candidate_version": candidate.version,
        },
    )
    return record

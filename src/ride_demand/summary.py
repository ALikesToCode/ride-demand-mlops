"""Render the report files as Markdown tables (the README numbers come from this)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ride_demand.io_utils import read_json


def _table(header: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def render_summary(reports: Path) -> str:
    out: list[str] = []
    metrics_path = reports / "metrics.json"
    if metrics_path.exists():
        m = read_json(metrics_path)
        h = m["holdout"]
        out.append(f"Holdout: {h['start']} to {h['end']} ({h['rows']} hours)\n\n")
        imp = m["improvement_vs_baseline"]
        out.append(
            _table(
                ["model", "RMSE", "MAE"],
                [
                    ["seasonal naive (same hour last week)", *_pair(m["baseline_seasonal_naive"])],
                    ["gradient boosting (candidate)", *_pair(m["model"])],
                    ["improvement vs baseline", f"{imp['rmse']:.1%}", f"{imp['mae']:.1%}"],
                ],
            )
        )
    slices_path = reports / "slices.json"
    if slices_path.exists():
        out.append("\nHoldout RMSE by slice (model vs seasonal naive):\n\n")
        rows = [
            [
                dim.replace("_", " "),
                s["slice"],
                s["rows"],
                f"{s['mean_actual']:.0f}",
                f"{s['model']['rmse']:.2f}",
                f"{s['baseline']['rmse']:.2f}",
                f"{s['rmse_improvement']:.1%}",
            ]
            for dim, entries in read_json(slices_path).items()
            for s in entries
        ]
        out.append(
            _table(
                ["dimension", "slice", "hours", "mean rentals", "model RMSE", "naive RMSE", "gain"],
                rows,
            )
        )
    shap_path = reports / "shap_summary.json"
    if shap_path.exists():
        shap_summary = read_json(shap_path)
        out.append(
            f"\nMean absolute SHAP value on the holdout ({shap_summary['rows']} hours; "
            f"base count {shap_summary['base_count']}):\n\n"
        )
        out.append(
            _table(
                ["feature", "mean abs SHAP (log)", "typical multiplier"],
                [
                    [
                        f["feature"],
                        f"{f['mean_abs_shap_log']:.3f}",
                        f"x{f['typical_multiplier']:.2f}",
                    ]
                    for f in shap_summary["features"]
                ],
            )
        )
    promotion_path = reports / "promotion.json"
    if promotion_path.exists():
        p = read_json(promotion_path)
        verdict = "promoted" if p["promoted"] else "rejected"
        out.append(f"\nPromotion gate: {verdict} ({p['reason']})\n")
    drift_path = reports / "drift.json"
    if drift_path.exists():
        d = read_json(drift_path)
        r, c = d["reference"], d["current"]
        out.append(
            f"\nDrift: reference {r['start']} to {r['end']} vs current {c['start']} to {c['end']}"
            f" (PSI threshold {d['psi_threshold']})\n\n"
        )
        rows = [
            [
                name,
                f"{f['psi']:.3f}",
                f"{f['ks_statistic']:.3f}",
                f"{f['reference_mean']:.3f}",
                f"{f['current_mean']:.3f}",
                "drift" if f["drifted"] else "ok",
            ]
            for name, f in d["features"].items()
        ]
        out.append(_table(["feature", "PSI", "KS", "ref mean", "cur mean", "status"], rows))
        trigger = "triggered" if d["retrain_triggered"] else "not triggered"
        out.append(f"\nRetraining {trigger} ({len(d['drifted_features'])} drifted features)\n")
    return "".join(out) if out else "no reports yet; run the pipeline first\n"


def _pair(scores: dict[str, float]) -> list[str]:
    return [f"{scores['rmse']:.2f}", f"{scores['mae']:.2f}"]

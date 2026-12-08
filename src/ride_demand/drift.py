"""Drift monitoring: compare a reference window with a current window, feature by feature.

For each monitored column the report gives the population stability index (PSI, on bins cut
at reference quantiles, or on categories) and the two-sample Kolmogorov-Smirnov statistic.
A column counts as drifted when its PSI reaches ``psi_threshold``; when at least
``min_drifted_features`` columns drift, the report sets ``retrain_triggered``.
"""

from __future__ import annotations

import html
import logging
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats

from ride_demand.config import DriftParams, Params, Window
from ride_demand.features import TIMESTAMP
from ride_demand.io_utils import write_json

logger = logging.getLogger(__name__)

EPSILON = 1e-4

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class Histogram:
    labels: list[str]
    reference: FloatArray
    current: FloatArray


def _proportions(counts: npt.NDArray[np.integer[Any]]) -> FloatArray:
    total = counts.sum()
    if total == 0:
        raise ValueError("cannot compute proportions of an empty sample")
    return np.asarray(counts / total, dtype=np.float64)


def numeric_histogram(reference: npt.ArrayLike, current: npt.ArrayLike, bins: int) -> Histogram:
    ref = np.asarray(reference, dtype=np.float64)
    cur = np.asarray(current, dtype=np.float64)
    # Interior cut points at reference quantiles; ties (e.g. many zeros) merge bins.
    cuts = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1]))
    n = len(cuts) + 1
    ref_counts = np.bincount(np.searchsorted(cuts, ref, side="right"), minlength=n)
    cur_counts = np.bincount(np.searchsorted(cuts, cur, side="right"), minlength=n)
    edges = ["-inf", *[f"{c:.3g}" for c in cuts], "inf"]
    labels = [f"({edges[i]}, {edges[i + 1]}]" for i in range(n)]
    return Histogram(labels, _proportions(ref_counts), _proportions(cur_counts))


def categorical_histogram(reference: npt.ArrayLike, current: npt.ArrayLike) -> Histogram:
    ref = pd.Series(np.asarray(reference))
    cur = pd.Series(np.asarray(current))
    categories = sorted(set(ref.unique()) | set(cur.unique()))
    ref_counts = ref.value_counts().reindex(categories, fill_value=0).to_numpy(dtype=np.int64)
    cur_counts = cur.value_counts().reindex(categories, fill_value=0).to_numpy(dtype=np.int64)
    labels = [str(int(c)) if float(c).is_integer() else str(c) for c in categories]
    return Histogram(labels, _proportions(ref_counts), _proportions(cur_counts))


def psi(histogram: Histogram) -> float:
    ref = np.clip(histogram.reference, EPSILON, None)
    cur = np.clip(histogram.current, EPSILON, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def _sig(x: float, digits: int = 4) -> float:
    return float(f"{x:.{digits}g}")


def _slice(table: pd.DataFrame, win: Window) -> pd.DataFrame:
    ts = table[TIMESTAMP]
    start = pd.Timestamp(win.start)
    end = pd.Timestamp(win.end) + pd.Timedelta(days=1)
    part = table.loc[(ts >= start) & (ts < end)]
    if part.empty:
        raise ValueError(f"no rows between {win.start} and {win.end}")
    return part


def _window_info(part: pd.DataFrame, start: date, end: date) -> dict[str, Any]:
    return {"start": str(start), "end": str(end), "rows": len(part)}


def compute_drift(
    table: pd.DataFrame, params: DriftParams
) -> tuple[dict[str, Any], dict[str, Histogram]]:
    missing = [f for f in params.features if f not in table.columns]
    if missing:
        raise KeyError(f"drift features not in the feature table: {missing}")
    reference = _slice(table, params.reference)
    current = _slice(table, params.current)
    features: dict[str, Any] = {}
    histograms: dict[str, Histogram] = {}
    for name in params.features:
        ref, cur = reference[name].to_numpy(), current[name].to_numpy()
        hist = (
            categorical_histogram(ref, cur)
            if name in params.categorical
            else numeric_histogram(ref, cur, params.bins)
        )
        ks = stats.ks_2samp(ref, cur)
        value = psi(hist)
        histograms[name] = hist
        features[name] = {
            "psi": round(value, 4),
            "ks_statistic": round(float(ks.statistic), 4),
            "ks_pvalue": _sig(float(ks.pvalue)),
            "drifted": value >= params.psi_threshold,
            "reference_mean": round(float(np.mean(ref)), 4),
            "current_mean": round(float(np.mean(cur)), 4),
        }
    drifted = [name for name, f in features.items() if f["drifted"]]
    report = {
        "reference": _window_info(reference, params.reference.start, params.reference.end),
        "current": _window_info(current, params.current.start, params.current.end),
        "psi_threshold": params.psi_threshold,
        "min_drifted_features": params.min_drifted_features,
        "features": features,
        "drifted_features": drifted,
        "retrain_triggered": len(drifted) >= params.min_drifted_features,
    }
    return report, histograms


def _bars_svg(hist: Histogram, width: int = 260, height: int = 70) -> str:
    n = len(hist.labels)
    peak = max(float(hist.reference.max()), float(hist.current.max()), EPSILON)
    slot = width / n
    bar = max(slot / 2 - 1, 1)
    parts = [f'<svg width="{width}" height="{height}" role="img" aria-label="histogram">']
    for i, label in enumerate(hist.labels):
        for j, (series, cls) in enumerate(((hist.reference, "ref"), (hist.current, "cur"))):
            h = float(series[i]) / peak * (height - 4)
            x = i * slot + j * bar
            parts.append(
                f'<rect class="{cls}" x="{x:.1f}" y="{height - h:.1f}" width="{bar:.1f}" '
                f'height="{h:.1f}"><title>{html.escape(label)}: {series[i]:.1%}</title></rect>'
            )
    parts.append("</svg>")
    return "".join(parts)


def render_html(report: dict[str, Any], histograms: dict[str, Histogram]) -> str:
    ref, cur = report["reference"], report["current"]
    verdict = "Retraining triggered" if report["retrain_triggered"] else "No retraining needed"
    rows = []
    for name, f in report["features"].items():
        state = "drift" if f["drifted"] else "ok"
        rows.append(
            f'<tr class="{state}"><th scope="row">{html.escape(name)}</th>'
            f"<td>{f['psi']:.3f}</td><td>{f['ks_statistic']:.3f}</td>"
            f"<td>{f['ks_pvalue']:.3g}</td><td>{f['reference_mean']:.3f}</td>"
            f"<td>{f['current_mean']:.3f}</td><td>{state}</td>"
            f"<td>{_bars_svg(histograms[name])}</td></tr>"
        )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Drift report</title>
<style>
body{{font:14px/1.45 system-ui,sans-serif;margin:2rem;color:#1d2433}}
table{{border-collapse:collapse}}
th,td{{padding:.35rem .6rem;border-bottom:1px solid #d9dee7;text-align:right}}
th[scope=row]{{text-align:left}}
tr.drift td:nth-child(7){{color:#b42318;font-weight:600}}
.ref{{fill:#8094b8}} .cur{{fill:#e07b39}} .verdict{{font-weight:600}}
</style></head><body>
<h1>Feature drift</h1>
<p>Reference window {ref["start"]} to {ref["end"]} ({ref["rows"]} hours);
current window {cur["start"]} to {cur["end"]} ({cur["rows"]} hours).</p>
<p class="verdict">{verdict}: {len(report["drifted_features"])} of {len(report["features"])}
features have PSI &ge; {report["psi_threshold"]} (trigger at {report["min_drifted_features"]}).</p>
<table><thead><tr><th>feature</th><th>PSI</th><th>KS stat</th><th>KS p-value</th>
<th>ref mean</th><th>cur mean</th><th>status</th>
<th>bins: <span style="color:#8094b8">reference</span> /
<span style="color:#e07b39">current</span></th>
</tr></thead><tbody>
{"".join(rows)}
</tbody></table></body></html>
"""


def run_drift(params: Params) -> dict[str, Any]:
    table = pd.read_parquet(params.paths.features)
    report, histograms = compute_drift(table, params.drift)
    write_json(params.paths.reports / "drift.json", report)
    out = params.paths.reports / "drift.html"
    Path(out).write_text(render_html(report, histograms), encoding="utf-8")
    logger.info(
        "drift computed",
        extra={
            "drifted_features": report["drifted_features"],
            "retrain_triggered": report["retrain_triggered"],
        },
    )
    return report

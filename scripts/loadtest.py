"""Closed-loop load test for the prediction API.

``--concurrency`` workers each send ``POST /v1/predict`` back to back for ``--duration``
seconds, after a warm-up that is not counted. Prints throughput, errors and latency
percentiles as JSON. Latency includes the client's own overhead, so run the client on a
machine (or cores) that the server is not using when the numbers matter.

    uv run python scripts/loadtest.py --url http://127.0.0.1:8000 \
        --body requests.json --concurrency 16 --duration 30
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path
from typing import Any

import httpx2 as httpx


async def _worker(
    client: httpx.AsyncClient,
    body: dict[str, Any],
    stop_at: float,
    latencies: list[float],
    errors: list[str],
) -> None:
    while time.perf_counter() < stop_at:
        started = time.perf_counter()
        try:
            response = await client.post("/v1/predict", json=body)
        except httpx.HTTPError as exc:
            errors.append(type(exc).__name__)
            continue
        elapsed = time.perf_counter() - started
        if response.status_code == 200:
            latencies.append(elapsed)
        else:
            errors.append(str(response.status_code))


async def _phase(
    client: httpx.AsyncClient, body: dict[str, Any], workers: int, seconds: float
) -> tuple[list[float], list[str], float]:
    latencies: list[float] = []
    errors: list[str] = []
    started = time.perf_counter()
    stop_at = started + seconds
    await asyncio.gather(
        *(_worker(client, body, stop_at, latencies, errors) for _ in range(workers))
    )
    return latencies, errors, time.perf_counter() - started


async def run(args: argparse.Namespace) -> dict[str, Any]:
    body = json.loads(Path(args.body).read_text(encoding="utf-8"))
    limits = httpx.Limits(max_connections=args.concurrency)
    async with httpx.AsyncClient(base_url=args.url, limits=limits, timeout=30.0) as client:
        await _phase(client, body, args.concurrency, args.warmup)
        latencies, errors, elapsed = await _phase(client, body, args.concurrency, args.duration)
    if len(latencies) < 2:
        raise SystemExit(f"too few successful requests ({len(latencies)}); errors: {errors[:5]}")
    cuts = statistics.quantiles(latencies, n=100)
    ms = 1000.0
    return {
        "url": args.url,
        "concurrency": args.concurrency,
        "duration_s": round(elapsed, 1),
        "instances_per_request": len(body["instances"]),
        "requests_ok": len(latencies),
        "errors": len(errors),
        "throughput_rps": round(len(latencies) / elapsed, 1),
        "latency_ms": {
            "mean": round(statistics.fmean(latencies) * ms, 2),
            "p50": round(cuts[49] * ms, 2),
            "p95": round(cuts[94] * ms, 2),
            "p99": round(cuts[98] * ms, 2),
            "max": round(max(latencies) * ms, 2),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--body", default="requests.json", help="JSON body for /v1/predict")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--duration", type=float, default=30.0, help="measured seconds")
    parser.add_argument("--warmup", type=float, default=5.0, help="unmeasured seconds first")
    args = parser.parse_args()
    print(json.dumps(asyncio.run(run(args)), indent=2))


if __name__ == "__main__":
    main()

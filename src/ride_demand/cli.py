"""Command line entry point: ``ride-demand <command>``.

Pipeline modules (MLflow, pandera, DVC helpers) are imported inside the commands that use
them, so ``serve`` and ``predict-batch`` work in the slim service image.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from ride_demand.config import DEFAULT_PARAMS, Params, Settings, load_params
from ride_demand.logging_utils import configure_logging

logger = logging.getLogger("ride_demand.cli")

EXIT_INVALID_INPUT = 2
EXIT_DRIFT = 3
EXIT_UNEXPECTED_DECISION = 4

Handler = Callable[[argparse.Namespace], int]


def _params(args: argparse.Namespace) -> Params:
    return load_params(Path(args.params))


def _print(payload: Any) -> None:
    print(json.dumps(payload, indent=2, default=str))


def cmd_download(args: argparse.Namespace) -> int:
    from ride_demand.pipeline import download

    download(_params(args), force=args.force)
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    from ride_demand.pipeline import validate

    validate(_params(args))
    return 0


def cmd_features(args: argparse.Namespace) -> int:
    from ride_demand.pipeline import features

    features(_params(args))
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from ride_demand.train import train

    meta = train(_params(args), Settings())
    _print({"candidate_version": meta.model_version, "selection": meta.selection})
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    from ride_demand.evaluate import evaluate

    _print(evaluate(_params(args), Settings()))
    return 0


def cmd_promote(args: argparse.Namespace) -> int:
    from ride_demand.promote import promote

    record = promote(_params(args), Settings())
    _print(record)
    if args.expect and (args.expect == "promoted") != record["promoted"]:
        logger.error("unexpected promotion decision", extra={"expected": args.expect})
        return EXIT_UNEXPECTED_DECISION
    return 0


def cmd_explain(args: argparse.Namespace) -> int:
    from ride_demand.explain import run_explain

    _print(run_explain(_params(args)))
    return 0


def cmd_drift(args: argparse.Namespace) -> int:
    from ride_demand.drift import run_drift

    report = run_drift(_params(args))
    _print({k: report[k] for k in ("drifted_features", "retrain_triggered")})
    return EXIT_DRIFT if args.fail_on_drift and report["retrain_triggered"] else 0


def cmd_monitor(args: argparse.Namespace) -> int:
    from ride_demand.pipeline import monitor

    _print(monitor(_params(args), Settings(), retrain_on_drift=args.retrain))
    return 0


def cmd_pipeline(args: argparse.Namespace) -> int:
    from ride_demand.pipeline import run_all

    result = run_all(_params(args), Settings(), force_download=args.force_download)
    promotion = result["promotion"]
    _print(
        {
            "promoted": promotion["promoted"],
            "reason": promotion["reason"],
            "candidate_version": promotion["candidate_version"],
            "drifted_features": result["drift"]["drifted_features"],
        }
    )
    return 0


def cmd_predict_batch(args: argparse.Namespace) -> int:
    from ride_demand.batch import predict_batch

    model_dir = Path(args.model_dir) if args.model_dir else Settings().model_dir
    _print(predict_batch(Path(args.input), Path(args.output), model_dir))
    return 0


def cmd_sample_requests(args: argparse.Namespace) -> int:
    from ride_demand.pipeline import sample_requests

    frame = sample_requests(_params(args), args.rows)
    if args.format == "json":
        frame["timestamp"] = frame["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S")
        text = json.dumps({"instances": frame.to_dict(orient="records")}, indent=2) + "\n"
    else:
        text = frame.to_csv(index=False, date_format="%Y-%m-%dT%H:%M:%S")
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


def cmd_summary(args: argparse.Namespace) -> int:
    from ride_demand.summary import render_summary

    sys.stdout.write(render_summary(_params(args).paths.reports))
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from ride_demand.service.app import create_app

    settings = Settings()
    configure_logging(args.log_level or settings.log_level)
    uvicorn.run(
        create_app(settings),
        host=args.host,
        port=args.port,
        log_config=None,
        access_log=False,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ride-demand", description=__doc__)
    parser.add_argument(
        "--params", default=str(DEFAULT_PARAMS), help="pipeline parameters file (YAML)"
    )
    parser.add_argument("--log-level", default=None, help="overrides RIDE_LOG_LEVEL")
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name: str, handler: Handler, help_text: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help_text, description=help_text)
        p.set_defaults(handler=handler)
        return p

    p = add("download", cmd_download, "download the raw data and verify its checksum")
    p.add_argument("--force", action="store_true", help="download even if the file exists")
    add("validate", cmd_validate, "validate the raw data against the schema")
    add("features", cmd_features, "build the feature table")
    add("train", cmd_train, "train a candidate model (MLflow-tracked)")
    add("evaluate", cmd_evaluate, "score candidate and baseline on the holdout")
    p = add("promote", cmd_promote, "run the promotion gate and record the decision")
    p.add_argument(
        "--expect",
        choices=["promoted", "rejected"],
        help=f"exit {EXIT_UNEXPECTED_DECISION} unless the gate decides this",
    )
    add("explain", cmd_explain, "global SHAP summary of the candidate on the holdout")
    p = add("drift", cmd_drift, "compare reference and current windows (PSI, KS)")
    p.add_argument(
        "--fail-on-drift",
        action="store_true",
        help=f"exit {EXIT_DRIFT} when retraining is triggered",
    )
    p = add("monitor", cmd_monitor, "drift check, retraining when it triggers")
    p.add_argument("--retrain", action="store_true", help="retrain and re-gate on drift")
    p = add("pipeline", cmd_pipeline, "run every stage in-process (no DVC needed)")
    p.add_argument("--force-download", action="store_true")
    p = add("predict-batch", cmd_predict_batch, "score a CSV of hours")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--model-dir", default=None, help="defaults to RIDE_MODEL_DIR")
    p = add("sample-requests", cmd_sample_requests, "write holdout hours as request inputs")
    p.add_argument("--rows", type=int, default=24)
    p.add_argument("--format", choices=["csv", "json"], default="csv")
    p.add_argument("--output", default=None, help="file to write; stdout if omitted")
    add("summary", cmd_summary, "print the report numbers as Markdown tables")
    p = add("serve", cmd_serve, "run the prediction API")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command != "serve":
        configure_logging(args.log_level or Settings().log_level)
    handler: Handler = args.handler
    try:
        return handler(args)
    except Exception as exc:
        # Known input problems exit with a short message instead of a traceback.
        from ride_demand.batch import BatchInputError

        known: tuple[type[Exception], ...] = (BatchInputError,)
        try:
            from ride_demand.schema import DataValidationError

            known = (*known, DataValidationError)
        except ImportError:  # pandera is not installed in the service image
            pass
        if isinstance(exc, known):
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_INVALID_INPUT
        raise


if __name__ == "__main__":
    raise SystemExit(main())

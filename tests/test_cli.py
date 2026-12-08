from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from ride_demand.cli import EXIT_DRIFT, EXIT_INVALID_INPUT, EXIT_UNEXPECTED_DECISION, main
from ride_demand.io_utils import read_json
from ride_demand.model_store import promote_bundle
from tests.conftest import Workspace


def _write_params(ws: Workspace) -> Path:
    path = ws.root / "params.yaml"
    path.write_text(yaml.safe_dump(ws.params.model_dump(mode="json")))
    return path


@pytest.fixture
def cli_env(workspace: Workspace, monkeypatch: pytest.MonkeyPatch) -> Workspace:
    monkeypatch.chdir(workspace.root)  # no stray .env from the repo
    monkeypatch.setenv("MLFLOW_TRACKING_URI", workspace.settings.mlflow_tracking_uri)
    monkeypatch.setenv("RIDE_MODEL_DIR", str(workspace.params.paths.production))
    return workspace


def test_cli_promote_expect_flags(cli_env: Workspace) -> None:
    params = str(_write_params(cli_env))
    assert main(["--params", params, "promote", "--expect", "promoted"]) == 0
    assert main(["--params", params, "promote", "--expect", "promoted"]) == (
        EXIT_UNEXPECTED_DECISION
    )
    assert main(["--params", params, "promote", "--expect", "rejected"]) == 0


def test_cli_drift_can_fail_on_drift(cli_env: Workspace) -> None:
    params = str(_write_params(cli_env))
    assert main(["--params", params, "drift"]) == 0
    assert main(["--params", params, "drift", "--fail-on-drift"]) == EXIT_DRIFT


def test_cli_validate_exits_cleanly_on_bad_data(
    cli_env: Workspace, raw_frame: pd.DataFrame, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = cli_env.params.paths.raw
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw_frame.assign(temp=raw_frame["temp"] + 5).to_csv(raw, index=False)
    assert main(["--params", str(_write_params(cli_env)), "validate"]) == EXIT_INVALID_INPUT
    assert "temp" in capsys.readouterr().err


def test_monitor_retrains_when_drift_triggers(cli_env: Workspace) -> None:
    paths = cli_env.params.paths
    promote_bundle(paths.candidate, paths.registry, paths.production)
    params = str(_write_params(cli_env))
    assert main(["--params", params, "monitor", "--retrain"]) == 0
    outcome = read_json(paths.reports / "retrain.json")
    assert outcome["retrain_triggered"]
    assert outcome["retrained"]
    # Same data and seed: the retrained candidate cannot clear the production margin.
    assert outcome["promoted"] is False


def test_cli_batch_and_sample_requests(cli_env: Workspace) -> None:
    paths = cli_env.params.paths
    promote_bundle(paths.candidate, paths.registry, paths.production)
    params = str(_write_params(cli_env))
    requests_csv = cli_env.root / "req.csv"
    assert (
        main(["--params", params, "sample-requests", "--rows", "5", "--output", str(requests_csv)])
        == 0
    )
    out = cli_env.root / "pred.csv"
    assert (
        main(
            [
                "--params",
                params,
                "predict-batch",
                "--input",
                str(requests_csv),
                "--output",
                str(out),
            ]
        )
        == 0
    )
    assert len(pd.read_csv(out)) == 5
    body = cli_env.root / "req.json"
    assert (
        main(
            [
                "--params",
                params,
                "sample-requests",
                "--rows",
                "2",
                "--format",
                "json",
                "--output",
                str(body),
            ]
        )
        == 0
    )
    assert len(json.loads(body.read_text())["instances"]) == 2


def test_cli_summary(cli_env: Workspace, capsys: pytest.CaptureFixture[str]) -> None:
    params = str(_write_params(cli_env))
    assert main(["--params", params, "summary"]) == 0
    assert "seasonal naive" in capsys.readouterr().out

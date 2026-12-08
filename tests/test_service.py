from __future__ import annotations

import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from ride_demand.config import Settings
from ride_demand.features import REQUEST_COLUMNS
from ride_demand.model_store import promote_bundle, read_metadata
from ride_demand.service.app import create_app
from tests.conftest import Workspace


def _instances(feature_table: pd.DataFrame, n: int = 3) -> list[dict[str, Any]]:
    rows = feature_table[REQUEST_COLUMNS].tail(n).copy()
    rows["timestamp"] = rows["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S")
    rows["holiday"] = rows["holiday"].astype(bool)
    for col in ("weathersit", "cnt_lag_24h", "cnt_lag_168h"):
        rows[col] = rows[col].astype(int)
    return [{str(k): v for k, v in r.items()} for r in rows.to_dict(orient="records")]


@pytest.fixture
def served(workspace: Workspace) -> Iterator[tuple[TestClient, Workspace]]:
    paths = workspace.params.paths
    promote_bundle(paths.candidate, paths.registry, paths.production)
    settings = Settings(_env_file=None, model_dir=paths.production, max_batch_size=5)
    with TestClient(create_app(settings)) as client:
        yield client, workspace


@pytest.fixture
def empty_client(tmp_path: Path) -> Iterator[TestClient]:
    settings = Settings(_env_file=None, model_dir=tmp_path / "missing")
    with TestClient(create_app(settings)) as client:
        yield client


def test_health_is_up_without_a_model(empty_client: TestClient) -> None:
    response = empty_client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_version": None}
    assert response.headers["X-Model-Version"] == "none"


def test_not_ready_without_a_model(empty_client: TestClient) -> None:
    response = empty_client.get("/ready")
    assert response.status_code == 503
    assert response.json()["status"] == "not_ready"
    assert empty_client.post("/v1/predict", json={"instances": []}).status_code == 422


def test_predict_returns_counts_and_model_version(
    served: tuple[TestClient, Workspace], feature_table: pd.DataFrame
) -> None:
    client, ws = served
    version = read_metadata(ws.params.paths.candidate).model_version
    assert client.get("/ready").json() == {
        "status": "ready",
        "model_version": version,
        "detail": None,
    }
    response = client.post("/v1/predict", json={"instances": _instances(feature_table)})
    assert response.status_code == 200
    body = response.json()
    assert body["model_version"] == version
    assert response.headers["X-Model-Version"] == version
    assert len(body["predictions"]) == 3
    assert all(p["predicted_count"] >= 0 for p in body["predictions"])


def test_predictions_match_the_bundle(
    served: tuple[TestClient, Workspace], feature_table: pd.DataFrame
) -> None:
    from ride_demand.model_store import load_bundle

    client, ws = served
    expected = load_bundle(ws.params.paths.production).predict(feature_table.tail(3))
    got = client.post("/v1/predict", json={"instances": _instances(feature_table)}).json()
    assert [p["predicted_count"] for p in got["predictions"]] == pytest.approx(expected, abs=0.01)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("timestamp", "2011-06-30T08:30:00"),
        ("timestamp", "2011-06-30T08:00:00+02:00"),
        ("temp", 1.5),
        ("weathersit", 0),
        ("cnt_lag_24h", -1),
    ],
)
def test_invalid_input_is_rejected(
    served: tuple[TestClient, Workspace], feature_table: pd.DataFrame, field: str, value: object
) -> None:
    client, _ = served
    instance = _instances(feature_table, 1)[0] | {field: value}
    response = client.post("/v1/predict", json={"instances": [instance]})
    assert response.status_code == 422
    assert response.headers["X-Model-Version"] != "none"


def test_unknown_field_is_rejected(
    served: tuple[TestClient, Workspace], feature_table: pd.DataFrame
) -> None:
    client, _ = served
    instance = _instances(feature_table, 1)[0] | {"cnt": 10}
    assert client.post("/v1/predict", json={"instances": [instance]}).status_code == 422


def test_batch_size_limit(
    served: tuple[TestClient, Workspace], feature_table: pd.DataFrame
) -> None:
    client, _ = served
    response = client.post("/v1/predict", json={"instances": _instances(feature_table, 6)})
    assert response.status_code == 413


def test_model_info(served: tuple[TestClient, Workspace]) -> None:
    client, ws = served
    info = client.get("/v1/model").json()
    meta = read_metadata(ws.params.paths.candidate)
    assert info["model_version"] == meta.model_version
    assert info["feature_columns"] == meta.feature_columns


def test_request_id_is_echoed(served: tuple[TestClient, Workspace]) -> None:
    client, _ = served
    response = client.get("/health", headers={"X-Request-ID": "abc123"})
    assert response.headers["X-Request-ID"] == "abc123"


def test_promotion_is_picked_up_without_restart(
    served: tuple[TestClient, Workspace], tmp_path: Path
) -> None:
    client, ws = served
    paths = ws.params.paths
    before = client.get("/ready").json()["model_version"]
    newer = tmp_path / "newer"
    shutil.copytree(paths.candidate, newer)
    meta_file = newer / "metadata.json"
    meta_file.write_text(meta_file.read_text().replace(before, "20990101T000000Z-newer"))
    promote_bundle(newer, paths.registry, paths.production)
    assert client.get("/ready").json()["model_version"] == "20990101T000000Z-newer"


def test_broken_new_target_keeps_the_last_good_model(
    served: tuple[TestClient, Workspace], tmp_path: Path
) -> None:
    client, ws = served
    paths = ws.params.paths
    before = client.get("/ready").json()["model_version"]
    broken = tmp_path / "broken"
    shutil.copytree(paths.candidate, broken)
    (broken / "metadata.json").write_text(
        (broken / "metadata.json").read_text().replace(before, "20990101T000000Z-broken")
    )
    (broken / "model.joblib").write_bytes(b"not a model")
    promote_bundle(broken, paths.registry, paths.production)
    response = client.get("/ready")
    assert response.status_code == 200
    assert response.json()["model_version"] == before


def test_explain_matches_predict(
    served: tuple[TestClient, Workspace], feature_table: pd.DataFrame
) -> None:
    client, _ = served
    body = {"instances": _instances(feature_table)}
    predicted = client.post("/v1/predict", json=body).json()
    response = client.post("/v1/explain", params={"top": 4}, json=body)
    assert response.status_code == 200
    explained = response.json()
    assert explained["model_version"] == predicted["model_version"]
    for exp, pred in zip(explained["explanations"], predicted["predictions"], strict=True):
        assert exp["predicted_count"] == pred["predicted_count"]
        assert len(exp["contributions"]) == 4


def test_explain_has_a_smaller_limit(
    served: tuple[TestClient, Workspace], feature_table: pd.DataFrame
) -> None:
    client, _ = served
    body = {"instances": _instances(feature_table, 6)}
    assert client.post("/v1/explain", json=body).status_code == 413

from __future__ import annotations

from pathlib import Path

import pytest

from ride_demand.config import PromotionParams
from ride_demand.io_utils import read_json
from ride_demand.model_store import BundleError, load_bundle, promote_bundle
from ride_demand.promote import decide, promote
from tests.conftest import Workspace

RULES = PromotionParams(min_improvement_vs_baseline=0.10, min_improvement_vs_production=0.02)


class TestDecide:
    def test_first_model_needs_only_to_beat_the_baseline(self) -> None:
        decision = decide(80.0, 100.0, None, RULES)
        assert decision.promoted
        assert decision.checks[1].detail == "no production model yet"

    def test_small_gain_over_baseline_is_rejected(self) -> None:
        decision = decide(95.0, 100.0, None, RULES)
        assert not decision.promoted
        assert "seasonal naive" in decision.reason

    def test_must_beat_production_by_the_margin(self) -> None:
        decision = decide(79.0, 100.0, 80.0, RULES)  # 1.25% better than production
        assert not decision.promoted
        assert decision.checks[0].passed
        assert not decision.checks[1].passed
        assert "production" in decision.reason

    def test_clear_win_over_both_is_promoted(self) -> None:
        assert decide(70.0, 100.0, 80.0, RULES).promoted

    def test_exactly_the_margin_passes(self) -> None:
        assert decide(90.0, 100.0, None, RULES).promoted

    def test_worse_than_production_is_rejected(self) -> None:
        assert not decide(85.0, 100.0, 80.0, RULES).promoted


def test_gate_promotes_then_rejects_the_same_model(workspace: Workspace) -> None:
    paths = workspace.params.paths
    first = promote(workspace.params, workspace.settings)
    assert first["promoted"]
    assert paths.production.is_symlink()
    assert load_bundle(paths.production).version == first["candidate_version"]

    second = promote(workspace.params, workspace.settings)
    assert not second["promoted"]
    assert second["production_version_before"] == first["candidate_version"]
    assert second["production_version_after"] == first["candidate_version"]
    assert second["rmse"]["production"] == second["rmse"]["candidate"]

    log = (paths.registry.parent / "promotion_log.jsonl").read_text().splitlines()
    assert len(log) == 2
    assert read_json(paths.reports / "promotion.json")["promoted"] is False


def test_unusable_production_model_is_recorded(workspace: Workspace) -> None:
    paths = workspace.params.paths
    promote(workspace.params, workspace.settings)
    model_file = paths.production / "model.joblib"
    model_file.write_bytes(b"corrupted")
    record = promote(workspace.params, workspace.settings)
    assert record["promoted"]
    assert "production model unusable" in record["note"]


def test_promotion_swaps_the_symlink_and_keeps_history(
    workspace: Workspace, tmp_path: Path
) -> None:
    paths = workspace.params.paths
    promote_bundle(paths.candidate, paths.registry, paths.production)
    first = load_bundle(paths.production).version
    other = tmp_path / "other"
    meta = (paths.candidate / "metadata.json").read_text().replace(first, "20990101T000000Z-x")
    other.mkdir()
    (other / "model.joblib").write_bytes((paths.candidate / "model.joblib").read_bytes())
    (other / "metadata.json").write_text(meta)
    promote_bundle(other, paths.registry, paths.production)
    assert load_bundle(paths.production).version == "20990101T000000Z-x"
    assert sorted(p.name for p in paths.registry.iterdir()) == sorted([first, "20990101T000000Z-x"])


def test_refuses_to_replace_a_real_directory(workspace: Workspace) -> None:
    paths = workspace.params.paths
    paths.production.mkdir(parents=True)
    with pytest.raises(BundleError, match="not a symlink"):
        promote_bundle(paths.candidate, paths.registry, paths.production)

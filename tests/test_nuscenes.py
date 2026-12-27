"""The nuScenes ingest on a tiny hand-made set of tables in the real layout."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from dsdbench.data.nuscenes_ingest import ingest_nuscenes, record_track
from dsdbench.data.pipeline import run_pipeline
from dsdbench.data.sim_generator import generate_matched, generate_replay
from dsdbench.models.common import to_own_frame

N_LABELS = 27  # 13 s at 2 Hz: windows start at 0, 3 and 6 s


def _quat(yaw: float) -> list[float]:
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


@pytest.fixture
def tables(tmp_path: Path) -> Path:
    """Per scene: a car on a gentle left curve at 8 m/s, a parked car, a walker."""
    out = tmp_path / "v1.0-test"
    out.mkdir()
    instance = {"car": "vehicle.car", "parked": "vehicle.car", "walker": "human.pedestrian.adult"}
    rows: dict[str, list[dict]] = {
        "category": [{"token": c, "name": c} for c in sorted(set(instance.values()))],
        "instance": [],
        "scene": [],
        "sample": [],
        "sample_annotation": [],
    }
    for scene in range(12):
        rows["scene"].append({"token": f"s{scene}", "name": f"scene-{scene:04d}"})
        for name, category in instance.items():
            rows["instance"].append({"token": f"{name}{scene}", "category_token": category})
        for k in range(N_LABELS):
            sample = f"s{scene}k{k}"
            t = 0.5 * k
            rows["sample"].append(
                {"token": sample, "scene_token": f"s{scene}", "timestamp": int((1e9 + t) * 1e6)}
            )
            yaw = 0.02 * t * (scene + 1) / 12
            r = 8.0 * t / yaw if yaw else 0.0
            place = {
                "car": (1000 + r * math.sin(yaw), 500 + r * (1 - math.cos(yaw)), yaw),
                "parked": (1010.0, 510.0, 0.3),
                "walker": (1000 + 1.5 * t, 490.0, 0.0),
            }
            for name, (x, y, h) in place.items():
                rows["sample_annotation"].append(
                    {
                        "sample_token": sample,
                        "instance_token": f"{name}{scene}",
                        "translation": [x, y, 1.0],
                        "rotation": _quat(h),
                    }
                )
    for name, table in rows.items():
        (out / f"{name}.json").write_text(json.dumps(table))
    return tmp_path


def test_keeps_moving_vehicles_only(tables: Path):
    segments, stats = ingest_nuscenes(tables, "v1.0-test")
    assert {s.agent_token[:3] for s in segments} == {"car"}
    assert len(segments) == 12 * 3
    assert stats["skipped_slow_window"] == 12 * 3
    seg = segments[0]
    assert seg.t.size == 61
    assert (seg.x[0], seg.y[0]) == pytest.approx((0.0, 0.0), abs=0.05)
    np.testing.assert_allclose(seg.speed, 8.0, atol=0.05)


def test_acceleration_is_fitted_to_the_labels(tables: Path):
    segments, _ = ingest_nuscenes(tables, "v1.0-test")
    assert segments[0].fit is not None
    assert segments[0].fit.speed0 == pytest.approx(8.0, abs=0.02)
    assert segments[0].fit.accel == pytest.approx(0.0, abs=0.01)


def test_recording_keeps_a_straight_line_straight():
    t_obs = np.arange(13) * 0.5
    t, x, _, _, speed, yaw_rate = record_track(t_obs, 5.0 * t_obs, 0 * t_obs, 0 * t_obs)
    np.testing.assert_allclose(x, 5.0 * t, atol=1e-9)
    np.testing.assert_allclose(speed, 5.0, atol=1e-9)
    np.testing.assert_allclose(yaw_rate, 0.0, atol=1e-9)


def test_both_simulators_stay_near_an_easy_track(tables: Path):
    segments, _ = ingest_nuscenes(tables, "v1.0-test")
    clean = {"pos_noise_std": 0.0, "heading_noise_std": 0.0, "steer_noise_std": 0.0}
    clean |= {"steer_bias": 0.0, "latency_steps": 0}
    for sims in (generate_replay(segments), generate_matched(segments, fixed_override=clean)):
        for real, sim in zip(segments, sims, strict=True):
            assert np.hypot(real.x - sim.segment.x, real.y - sim.segment.y).max() < 0.5
            assert sim.segment.t.size == 61


@pytest.mark.parametrize("simulator", ["fitted", "constant_speed", "replay"])
def test_pipeline_runs_on_nuscenes_tables(tables: Path, tmp_path: Path, simulator: str):
    manifest = run_pipeline(
        tmp_path / simulator, nuscenes_root=tables, version="v1.0-test", simulator=simulator
    )
    assert manifest["n_real_segments"] == manifest["n_sim_segments"] == 36


def test_a_perfect_simulator_matches_the_smoothed_real_side(tables: Path, tmp_path: Path):
    run_pipeline(
        tmp_path, nuscenes_root=tables, version="v1.0-test", simulator="replay", smooth_real=True
    )
    rows = pq.read_table(tmp_path / "segments.parquet").to_pydict()
    source = np.array(rows["source"])
    assert (source == "real").sum() == (source == "sim").sum() == 36 * 61
    for name in ("x", "y", "heading", "speed", "yaw_rate"):
        values = np.array(rows[name])
        np.testing.assert_allclose(values[source == "real"], values[source == "sim"], atol=1e-9)


def test_own_frame_removes_position_and_direction():
    t = np.arange(61) / 10.0
    east = np.stack([t, 5 * t, 0 * t, 0 * t, 0 * t + 5, 0 * t], axis=1)
    north = np.stack([t, 0 * t + 90, 5 * t - 40, 0 * t + np.pi / 2, 0 * t + 5, 0 * t], axis=1)
    out = to_own_frame(np.stack([east, north]))
    np.testing.assert_allclose(out[0], out[1], atol=1e-9)

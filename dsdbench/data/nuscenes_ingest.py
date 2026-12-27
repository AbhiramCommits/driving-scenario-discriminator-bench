"""Ingest driving trajectories from nuScenes (or a synthetic fallback) and cut them
into fixed-rate, fixed-length per-agent segments.

nuScenes labels every road user twice a second. ``ingest_nuscenes`` reads those
labels straight from the JSON tables (the ``v1.0-*_meta`` archive is enough; no
sensor data is needed), keeps moving vehicles, and cuts each track into 6 s
windows with 50 % overlap. ``record_track`` turns the 2 Hz labels of a window
into 10 Hz channels. Simulated segments go through the same function at the same
label times, so interpolation cannot give the simulator away.

``--synthetic-fallback`` generates a deterministic stand-in dataset from
map-free spline paths, so CI can run the pipeline without a download.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from dsdbench._sim import SimConfig, State, rollout

logger = logging.getLogger(__name__)

FS_HZ = 10.0
WINDOW_S = 6.0
OVERLAP = 0.5

_SYNTHETIC_TEMPLATES = ("cruise", "cut_in", "merge", "turn_left")
# Note: "stop_go" is intentionally not a synthetic template: the simulator's
# longitudinal control is a constant acceleration, so it cannot reproduce a
# stop-and-go speed profile and its sim counterpart would be trivially
# detectable (see README Limitations).


@dataclass
class RawSegment:
    """One fixed-length segment of a single agent's trajectory.

    All arrays are float64 with shape (61,) for the default 6 s / 10 Hz
    settings. ``heading`` is continuous (unwrapped), in radians. ``fit`` is set
    on nuScenes segments only.
    """

    scene_id: str
    agent_token: str
    t: np.ndarray
    x: np.ndarray
    y: np.ndarray
    heading: np.ndarray
    speed: np.ndarray
    yaw_rate: np.ndarray
    fit: TrackFit | None = field(default=None, kw_only=True)


@dataclass
class TrackFit:
    """What the simulator needs to start from a labelled track."""

    t_obs: np.ndarray  # label times, starting at 0
    x_obs: np.ndarray
    y_obs: np.ndarray
    heading0: float
    speed0: float  # speed and acceleration of the best constant-acceleration
    accel: float  # fit to the distance travelled


def cut_windows(
    t: ArrayLike,
    x: ArrayLike,
    y: ArrayLike,
    heading: ArrayLike,
    speed: ArrayLike,
    yaw_rate: ArrayLike,
    *,
    scene_id: str = "",
    agent_token: str = "",
    window_s: float = WINDOW_S,
    overlap: float = OVERLAP,
    fs: float = FS_HZ,
) -> list[RawSegment]:
    """Cut a uniformly sampled track into fixed-length overlapping windows.

    ``overlap`` is the fraction of shared duration between consecutive windows
    (0.5 = 50 %). A track shorter than one window yields no segments; the last
    window may extend past the exact end only when the track is long enough to
    contain it fully.
    """
    t_arr = np.asarray(t, dtype=np.float64)
    if t_arr.size == 0:
        return []
    window_n = int(round(fs * window_s)) + 1
    step_n = int(round(fs * window_s * (1.0 - overlap)))
    n_windows = (t_arr.size - window_n) // step_n + 1 if t_arr.size >= window_n else 0

    arrays = {
        name: np.asarray(arr, dtype=np.float64)
        for name, arr in (
            ("x", x),
            ("y", y),
            ("heading", heading),
            ("speed", speed),
            ("yaw_rate", yaw_rate),
        )
    }
    segments: list[RawSegment] = []
    for k in range(n_windows):
        i0 = k * step_n
        i1 = i0 + window_n
        segments.append(
            RawSegment(
                scene_id=scene_id,
                agent_token=agent_token,
                t=t_arr[i0:i1].copy(),
                x=arrays["x"][i0:i1].copy(),
                y=arrays["y"][i0:i1].copy(),
                heading=arrays["heading"][i0:i1].copy(),
                speed=arrays["speed"][i0:i1].copy(),
                yaw_rate=arrays["yaw_rate"][i0:i1].copy(),
            )
        )
    return segments


# ---------------------------------------------------------------------------
# nuScenes ingestion
# ---------------------------------------------------------------------------


def ingest_nuscenes(
    root: str | Path,
    version: str = "v1.0-mini",
    *,
    category: str = "vehicle.",
    min_mean_speed: float = 1.0,
) -> tuple[list[RawSegment], dict[str, int]]:
    """Read the nuScenes tables under ``root/version`` and return segments.

    Keeps road users whose category starts with ``category`` and windows with a
    mean speed of at least ``min_mean_speed`` m/s, because most labelled
    vehicles are parked.
    """
    tables = Path(root) / version

    def load(name: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = json.loads((tables / f"{name}.json").read_text())
        return rows

    categories = {c["token"] for c in load("category") if c["name"].startswith(category)}
    instances = {i["token"] for i in load("instance") if i["category_token"] in categories}
    scene_names = {s["token"]: str(s["name"]) for s in load("scene")}
    samples = {
        s["token"]: (scene_names[s["scene_token"]], s["timestamp"] / 1e6) for s in load("sample")
    }

    tracks: dict[tuple[str, str], list[tuple[float, float, float, float]]] = defaultdict(list)
    for ann in load("sample_annotation"):
        if ann["instance_token"] not in instances:
            continue
        scene_id, stamp = samples[ann["sample_token"]]
        x, y = ann["translation"][:2]
        tracks[(scene_id, ann["instance_token"])].append(
            (stamp, float(x), float(y), _quat_to_yaw(ann["rotation"]))
        )

    stats = {
        "n_scenes": len(scene_names),
        "n_instances": len(tracks),
        "n_runs": 0,
        "n_segments": 0,
        "skipped_short_track": 0,
        "skipped_slow_window": 0,
    }
    segments: list[RawSegment] = []
    for (scene_id, token), rows in sorted(tracks.items()):
        obs = np.asarray(sorted(rows), dtype=np.float64)
        windows = 0
        for run in _split_runs(obs):
            stats["n_runs"] += 1
            for window in _label_windows(run):
                windows += 1
                seg = _segment_from_labels(window, scene_id, token)
                if float(seg.speed.mean()) < min_mean_speed:
                    stats["skipped_slow_window"] += 1
                else:
                    segments.append(seg)
        if windows == 0:
            stats["skipped_short_track"] += 1
    stats["n_segments"] = len(segments)
    logger.info("nuScenes ingest: %s", stats)
    return segments, stats


def _quat_to_yaw(rotation: Sequence[float]) -> float:
    w, x, y, z = rotation
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _split_runs(obs: np.ndarray, max_gap_s: float = 1.0) -> list[np.ndarray]:
    """Split (t, x, y, heading) rows at gaps longer than ``max_gap_s`` seconds."""
    return np.split(obs, np.flatnonzero(np.diff(obs[:, 0]) > max_gap_s) + 1)


def _label_windows(run: np.ndarray) -> list[np.ndarray]:
    """Cut a run of labels into windows that each span at least ``WINDOW_S``."""
    windows: list[np.ndarray] = []
    start = 0
    while True:
        t = run[:, 0] - run[start, 0]
        stop = int(np.searchsorted(t, WINDOW_S - 1e-3))
        if stop >= len(run):
            return windows
        windows.append(run[start : stop + 1])
        start = int(np.searchsorted(t, WINDOW_S * (1.0 - OVERLAP) - 0.05))


def record_track(
    t_obs: np.ndarray, x: np.ndarray, y: np.ndarray, heading: np.ndarray
) -> tuple[np.ndarray, ...]:
    """Turn sparse labels into 10 Hz (t, x, y, heading, speed, yaw_rate) channels.

    Linear interpolation, a 5-sample moving average, then differentiation. The
    ends are extended in a straight line so the average does not flatten them.
    """
    pad = 2
    n = int(round(FS_HZ * WINDOW_S)) + 1
    grid = np.arange(n) / FS_HZ
    smooth = []
    for values in (x, y, np.unwrap(heading)):
        v = np.interp(grid, t_obs, values)
        steps = np.arange(1, pad + 1)
        v = np.concatenate((v[0] - (v[1] - v[0]) * steps[::-1], v, v[-1] + (v[-1] - v[-2]) * steps))
        smooth.append(np.convolve(v, np.full(2 * pad + 1, 1.0 / (2 * pad + 1)), mode="valid"))
    x_s, y_s, h_s = smooth
    speed = np.hypot(np.gradient(x_s, 1.0 / FS_HZ), np.gradient(y_s, 1.0 / FS_HZ))
    return grid, x_s, y_s, h_s, speed, np.gradient(h_s, 1.0 / FS_HZ)


def _segment_from_labels(window: np.ndarray, scene_id: str, agent_token: str) -> RawSegment:
    t_obs, x, y, heading = window.T
    t_obs = t_obs - t_obs[0]
    # Start at the origin: map coordinates say nothing about realism.
    x, y = x - x[0], y - y[0]
    distance = np.concatenate(([0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))))
    basis = np.column_stack((t_obs, 0.5 * t_obs**2))
    speed0, accel = np.linalg.lstsq(basis, distance, rcond=None)[0]
    fit = TrackFit(t_obs, x, y, float(heading[0]), max(float(speed0), 0.0), float(accel))
    return RawSegment(scene_id, agent_token, *record_track(t_obs, x, y, heading), fit=fit)


# ---------------------------------------------------------------------------
# Synthetic fallback
# ---------------------------------------------------------------------------


def _rollout_reference_windows(
    x: np.ndarray,
    y: np.ndarray,
    heading: np.ndarray,
    speed: np.ndarray,
    scene_id: str,
    agent_token: str,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Roll out the reference controller per 6 s window, exactly like the
    simulated side (same path fitting, same horizon, no future knowledge)."""
    window_n = int(round(FS_HZ * WINDOW_S)) + 1
    step_n = int(round(FS_HZ * WINDOW_S * (1.0 - OVERLAP)))
    runs = []
    for i0 in range(0, max(1, x.size - window_n + 1), step_n):
        i1 = i0 + window_n
        config = SimConfig()
        config.dt = 0.1
        config.lookahead_gain = 0.9
        config.min_lookahead = 0.3
        config.wheelbase = 2.7
        config.max_steer = 0.6
        config.max_accel = 3.0
        config.max_decel = 5.0
        config.accel = 0.0
        config.pos_noise_std = 0.002
        config.heading_noise_std = 0.0003
        config.steer_noise_std = 0.0003
        config.latency_steps = 0
        config.steer_bias = 0.0

        from dsdbench.data.sim_generator import fit_reference_path

        path = fit_reference_path(x[i0:i1], y[i0:i1])
        seed = (
            int(hashlib.md5(f"{scene_id}:{agent_token}:{i0}".encode()).hexdigest()[:16], 16) % 2**32
        )
        trajectory = rollout(
            path,
            State(
                x=float(x[i0]),
                y=float(y[i0]),
                heading=float(heading[i0]),
                speed=float(speed[i0]),
            ),
            window_n - 1,
            config,
            seed,
        )
        runs.append(
            (
                np.asarray(trajectory[:, 0]),
                np.asarray(trajectory[:, 1]),
                np.asarray(trajectory[:, 2]),
                np.asarray(trajectory[:, 3]),
                np.asarray(trajectory[:, 4]),
                np.asarray(trajectory[:, 5]),
            )
        )
    return runs


def ingest_synthetic(
    n_scenes: int = 10,
    agents_per_scene: int = 8,
    duration_s: float = 24.0,
    seed: int = 0,
) -> tuple[list[RawSegment], dict[str, int]]:
    """Generate a deterministic stand-in dataset from map-free spline paths.

    Each agent's template defines a reference path (spline-integrated heading
    profile) and a constant reference speed. The "real" trajectory is a
    roll-out of the *same* controller used for simulation, with a benign
    reference config (small noise, no latency, no bias), so the real side has
    the same discrete-control texture as the simulated side. The simulator's
    realism knobs are then the only systematic difference the benchmark
    measures. Runs are cut into 6 s / 50 %-overlap windows exactly like the
    nuScenes path.
    """
    stats = {
        "n_scenes": 0,
        "n_instances": 0,
        "n_runs": 0,
        "n_segments": 0,
        "skipped_short_track": 0,
    }
    segments: list[RawSegment] = []
    master = np.random.default_rng(seed)
    scene_seeds = master.integers(0, 2**31, size=n_scenes)
    for si in range(n_scenes):
        scene_id = f"syn_{si:03d}"
        rng = np.random.default_rng(int(scene_seeds[si]))
        stats["n_scenes"] += 1
        for ai in range(agents_per_scene):
            agent_token = f"{scene_id}_agent_{ai:02d}"
            template = _SYNTHETIC_TEMPLATES[int(rng.integers(0, len(_SYNTHETIC_TEMPLATES)))]
            t, x, y, heading, speed, yaw_rate = _synthesize_run(rng, template, duration_s)
            stats["n_instances"] += 1
            stats["n_runs"] += 1
            agent_segments = 0
            for run in _rollout_reference_windows(x, y, heading, speed, scene_id, agent_token):
                run_segments = cut_windows(*run, scene_id=scene_id, agent_token=agent_token)
                segments.extend(run_segments)
                stats["n_segments"] += len(run_segments)
                agent_segments += len(run_segments)
            if agent_segments == 0:
                stats["skipped_short_track"] += 1

    logger.info(
        "synthetic ingest: %d scenes, %d agents, %d segments",
        stats["n_scenes"],
        stats["n_instances"],
        stats["n_segments"],
    )
    return segments, stats


def _synthesize_run(
    rng: np.random.Generator, template: str, duration_s: float, fs: float = FS_HZ
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build one 10 Hz (t, x, y, heading, speed, yaw_rate) run for a template."""
    n = int(round(duration_s * fs)) + 1
    t = np.arange(n) / fs
    speed = _speed_profile(rng, template, t)
    s = np.concatenate(([0.0], np.cumsum(0.5 * (speed[1:] + speed[:-1]) / fs)))
    s_max = float(s[-1])

    ds_fine = 0.05
    s_fine = np.arange(0.0, s_max + ds_fine, ds_fine)
    if s_fine.size < 3:
        s_fine = np.linspace(0.0, max(s_max, 1.0), 5)
    heading_fine = _heading_profile(rng, template, s_fine, s_max)
    dx = np.diff(s_fine)
    x_fine = np.concatenate(([0.0], np.cumsum(np.cos(heading_fine[:-1]) * dx)))
    y_fine = np.concatenate(([0.0], np.cumsum(np.sin(heading_fine[:-1]) * dx)))

    x = np.interp(s, s_fine, x_fine)
    y = np.interp(s, s_fine, y_fine)
    heading = np.interp(s, s_fine, heading_fine)
    curvature = np.interp(s, s_fine, np.gradient(heading_fine, s_fine))
    yaw_rate = speed * curvature
    return t, x, y, heading, speed, yaw_rate


def _speed_profile(rng: np.random.Generator, template: str, t: np.ndarray) -> np.ndarray:
    if template == "turn_left":
        base = rng.uniform(4.0, 7.0)
    elif template in ("cut_in", "merge"):
        base = rng.uniform(5.0, 9.0)
    else:
        base = rng.uniform(8.0, 12.0)
    # Constant speed per run: the simulator's longitudinal control is a
    # constant acceleration, so injecting speed variation here would create a
    # trivially detectable sim-real gap unrelated to the realism knobs.
    # Sensor noise is added later by the pipeline's recorder noise model.
    return np.full(t.shape, base)


def _heading_profile(
    rng: np.random.Generator, template: str, s: np.ndarray, s_max: float
) -> np.ndarray:
    """Smooth heading profile per arc length s (rad).

    Maneuvers use raised-cosine ramps with realistic durations (~20 m lane
    changes, ~35-45 % of the run for a quarter turn) so heading rates and
    lateral accelerations stay in physically plausible ranges.
    """
    if template == "cruise":
        return np.full(s.shape, rng.uniform(-0.03, 0.03))
    if template == "stop_go":
        return np.zeros(s.shape)
    if template == "turn_left":
        # Smooth quarter turn (CCW) over 35-45% of the run.
        s0 = rng.uniform(0.25, 0.3) * s_max
        s1 = s0 + rng.uniform(0.35, 0.45) * s_max
        total = np.pi / 2.0
        profile = np.zeros(s.shape)
        turning = (s > s0) & (s <= s1)
        profile[turning] = total * (1.0 - np.cos(np.pi * (s[turning] - s0) / (s1 - s0))) / 2.0
        profile[s > s1] = total
        return profile

    # Lateral-shift templates: a smooth raised-cosine heading bump with zero
    # net heading change. The lateral displacement is A * L / 2, so the
    # amplitude A = 4 / L yields a ~2 m lane change.
    if template == "merge":
        # Short bump anchored at the run start (peaks near the window edge).
        ramp_len = rng.uniform(9.0, 12.0)
        s0 = 0.0
    else:  # cut_in: a longer bump in the middle of the run
        ramp_len = rng.uniform(18.0, 26.0)
        s0 = rng.uniform(0.3, 0.5) * s_max
        s0 = min(s0, max(s_max - ramp_len - 1.0, 0.0))
    amplitude = 4.0 / ramp_len
    profile = np.zeros(s.shape)
    bump = (s > s0) & (s <= s0 + ramp_len)
    profile[bump] = amplitude * (1.0 - np.cos(2.0 * np.pi * (s[bump] - s0) / ramp_len)) / 2.0
    return profile


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m dsdbench.data.nuscenes_ingest",
        description="Ingest nuScenes (or synthetic fallback) trajectory segments.",
    )
    parser.add_argument(
        "--nuscenes-root",
        type=Path,
        default=None,
        help="Path to the nuScenes dataroot (e.g. .../v1.0-mini).",
    )
    parser.add_argument("--version", default="v1.0-mini", help="nuScenes dataset version.")
    parser.add_argument(
        "--synthetic-fallback",
        action="store_true",
        help="Generate a deterministic synthetic stand-in dataset instead of reading "
        "nuScenes (no dataset download required; used in CI).",
    )
    parser.add_argument("--n-scenes", type=int, default=10, help="Synthetic scene count.")
    parser.add_argument("--agents-per-scene", type=int, default=8, help="Synthetic agent count.")
    parser.add_argument("--duration-s", type=float, default=24.0, help="Synthetic run duration.")
    parser.add_argument("--seed", type=int, default=0, help="Synthetic dataset seed.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    if args.synthetic_fallback:
        segments, stats = ingest_synthetic(
            args.n_scenes, args.agents_per_scene, args.duration_s, args.seed
        )
    else:
        if args.nuscenes_root is None:
            parser.error("--nuscenes-root is required unless --synthetic-fallback is set")
        segments, stats = ingest_nuscenes(args.nuscenes_root, args.version)

    logger.info("ingest done: %d segments (stats: %s)", len(segments), stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

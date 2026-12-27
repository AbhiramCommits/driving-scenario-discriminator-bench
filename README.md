# driving-scenario-discriminator-bench

I test how realistic a driving simulator is by training models to tell its trajectories from real ones.
AUC 0.5 means the models can't tell them apart, and 1.0 means they always can.
The simulator is a C++ bicycle model with a steering controller. Its noise, delay and steering bias can be turned up.

Measured on 4-CPU GitHub Actions runners (the throughput run got an AMD EPYC 9V74), no GPU.

## Results on nuScenes

12,119 six-second pieces of real driving from the hand-drawn labels of all 850 nuScenes scenes. Each one is paired with a simulated copy. AUC on held-out scenes:

| Simulated side | LightGBM | CNN | Transformer |
|---|---|---|---|
| Best simulator setting, per model | 0.997 | 0.995 | 0.976 |
| All 18 settings, mean | 0.999 | 0.998 | 0.988 |
| Constant speed | 1.000 | 0.997 | 0.998 |

**Every version of my simulator is easy to spot.** It drives each piece with one constant acceleration, and real cars don't. The scores sit so close to 1.0 that they can't say which error matters most.

**The first run misled me.** I replayed the real speeds almost unchanged, which should be close to impossible to spot. The models still scored 0.969, 0.958 and 0.936. They were picking up jitter in the hand-drawn boxes, not bad driving. The table above comes from a second run, where the real side gets the same smoothing as that replay.

| Replay control | LightGBM | CNN | Transformer |
|---|---|---|---|
| Raw labels | 0.969 | 0.958 | 0.936 |
| Smoothed labels | 0.500 | 0.500 | 0.500 |

The smoothed 0.500 is there by design, since both sides are then the same. It only shows that the setup adds no difference of its own.

Every setting, with 95% intervals: [smoothed](results/nuscenes_smoothed/summary.md), [raw](results/nuscenes/summary.md).

## Simulator speed

256 rollouts of 60 steps: 8,733 rollouts/s on one thread and 16,751 on four (1.92x).

## Results on generated data

Here the "real" side comes from the same simulator with small errors, so this only checks that the method reacts to errors I add. It has 16 scenes, so the intervals are wide.

| Noise | LightGBM | CNN | Transformer |
|---|---|---|---|
| Low | 0.612 | 0.625 | 0.569 |
| Mid | 0.994 | 0.705 | 0.603 |
| High | 1.000 | 0.935 | 0.853 |

Longer delay also raises the scores. Steering bias barely changes them. [All settings](results/synthetic/summary.md).

## How it works

1. `dsdbench/data` cuts trajectories into pieces, simulates a copy of each and splits them by scene.
2. `dsdbench/models` trains LightGBM on 30 summary features, and a CNN and a transformer on the raw sequences.
3. `dsdbench/eval` scores them. Intervals resample whole scenes, because pieces of one scene are alike.
4. `dsdbench.evaluate` exits with an error when a score falls clearly below a saved baseline.

The formulas are in [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

## What is checked and what is not

Checked:
- The full sweep on all 850 labelled nuScenes scenes, twice, with a control.
- The simulator against closed-form cases, and fixed-seed runs against themselves.

Not checked:
- Raw sensor tracks. The nuScenes labels are 2 Hz boxes, so fast motion is missing.
- Any simulator other than mine.
- The maneuver names. They come from simple motion rules, not from the map or traffic lights.

## Run it

Python 3.11 and CMake 3.22.

```sh
pip install -e ".[dev,ml,eval]"
make reproduce    # the generated-data sweep
```

For nuScenes, accept its terms and get the trainval metadata. Only the JSON tables are needed, not the images.

```sh
python -m experiments.run_benchmark --nuscenes-root /path/to/nuscenes \
    --version v1.0-trainval --smooth-real --out-dir out --baseline-path out/baseline.json
```

`.github/workflows/sweep.yml` runs the same thing, one job per setting.

## Limitations

- The real sweep is at the ceiling. A speed profile that follows the real one would be needed before it can compare settings.
- Smoothing removes label jitter, and probably some real motion with it.
- One training run per setting, so small gaps between settings may be chance.
- nuScenes is CC BY-NC-SA 4.0 and its data is not included here.

## What I learned

- TODO
- TODO
- TODO

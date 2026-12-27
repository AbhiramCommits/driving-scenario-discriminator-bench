# Performance notes

Rollout throughput was measured on a 4-CPU GitHub Actions runner. The profile in
"Where the time goes" was taken earlier on an 8-core Apple laptop.

## batch_rollout throughput

```sh
python -m experiments.benchmark_throughput
pytest benchmarks --benchmark-only
```

| measurement | 1 thread | 4 threads | speedup |
| --- | --- | --- | --- |
| 256 rollouts of 60 steps, median of 3 | 8.7k rollouts/s | 16.8k rollouts/s | 1.92x |

The numbers are in `results/synthetic/throughput.json`.

## Where the time goes

`cProfile` attributes ~100% of the call to the C++ `batch_rollout` builtin
(~102 µs/rollout at 1 thread for a 61-step rollout), so Python-side overhead
outside the binding is negligible. The horizon scaling identifies the
bottleneck:

- horizon 1 rollouts run at ~116k rollouts/s (~8.6 µs each);
- horizon 60 rollouts run at ~8.1k rollouts/s (~102 µs each);

i.e. per-rollout cost scales with the number of control steps (the pure-pursuit
segment scan with `sqrt`/`atan2` per step), not with the trajectory buffer
size. The trajectory is ~2.9 KB per rollout (61 x 6 float64); at 10k
rollouts/s that is ~29 MB/s of write traffic, far below memory bandwidth.

## Struct-of-arrays evaluation (verdict: not adopted)

A SIMD-friendly struct-of-arrays (SoA) trajectory buffer — six contiguous
per-channel arrays instead of interleaved (t, x, y, heading, speed, yaw_rate)
rows — was evaluated because per-step channels would stream contiguously.
It is **not adopted**, because profiling does not justify it:

1. The write path is already sequential (48-byte contiguous rows) and totals
   <1% of achievable bandwidth at current throughput.
2. The bottleneck is per-step pursuit compute (see horizon scaling above), not
   buffer layout.
3. Consumers (NumPy bindings, features) want the AoS (T, 6) layout, so an SoA
   core would add an exact 6-way interleave (a full extra pass over every
   trajectory) at the boundary, costing more than it saves.

If per-step compute were ever optimized to the point that writes dominate
(~10x faster than today), the SoA change should be revisited with the
same benchmark before/after.

## GPU

I only have CPU numbers. The trainer uses CUDA when it is there. To time batch
inference on a GPU host:

```sh
python - << 'EOF'
import time, torch
from dsdbench.models.temporal import TemporalConfig, build_model, predict_probs
import numpy as np
x = np.random.default_rng(0).normal(size=(256, 61, 6)).astype("float32")
for device in ("cpu", "cuda"):
    model = build_model(TemporalConfig(arch="transformer")).to(device)
    for _ in range(3):
        predict_probs(model, x, device)
    t0 = time.perf_counter()
    for _ in range(20):
        predict_probs(model, x, device)
    print(device, f"{20 * 256 / (time.perf_counter() - t0):.0f} trajectories/s")
EOF
```

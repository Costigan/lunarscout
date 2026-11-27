# Regular sampling grids with hierarchy culling

The [shared handoff experiment](horizon-warp-handoff-experiment.md) found
that the warp-wide start improved first-access locality without improving
receiving-kernel time. This follow-up tests whether a regular grid lets
that locality persist while retaining the hierarchy's block skips.

## Design

Compare six policies on the same outer DEM, fitted rays, per-ray coverage
intervals, and incoming horizon slopes. Use the existing adaptive
traversal, a grid with one DEM pixel of range spacing, and a grid with
half a pixel of range spacing. Test each with a per-ray start and with
a shared start followed by backfill. The shared range is the latest
individual handoff in the warp.

With a regular grid, evaluate each ray's fitted position at regular values
of the fit's range parameter. The slope and hierarchy bound calculations
use the same functions as the adaptive traversal. A level-0 sample advances
to the next grid point. A hierarchy skip jumps to the first grid point at
or beyond the estimated block exit, always advancing at least one point. This
keeps all lanes on the same range grid in the shared case, though different
lanes can skip different numbers of points. The receiver still checks
each ray's exact handoff as the first attempted range of its per-ray or
backfill interval. Backfill uses the same grid phase as the long interval,
which owns the common range. Lanes whose valid intervals end before the
shared range scan their own entire intervals. The experiment retains the
existing iteration limit. The experimental grid applies only to the outer
pass in this fixture and leaves production's step rules in place.

Instrument separately from the timed launches. For the first 128 outer
loop iterations of the initial march, record each lane's range and the
32-byte sector of its first height-bound load. Include an iteration only
if all 32 lanes reached that lookup. Compare the sectors across those
lanes and track the range spread on the same iterations. This measures
address locality for one load per lane. Divergent control flow can issue
those loads separately, and later loads within an iteration are omitted,
so the result is a software estimate of coalescing, not a hardware
transaction count. The traced kernels also count all traversal iterations,
height-bound queries, culls and bilinear lookups, including backfill.
Trace and timing builds must return identical slopes.

Use the same two DEMs and selected adjacent-pixel groups as the handoff
experiment, with 24 azimuths at each position. Per-ray coverage and fits
are built on the host. Time the receiving kernel on the already resident
inputs, and compare on the original 3,072 rays with a dense reference on
the same fitted paths at 2.95 m spacing, checked against 5.9 m spacing.
In this test the coarse DEM's one- and half-pixel grids are 118 m and
59 m respectively. The benchmark measures horizon angles for the outer
pass experiment. Production subpatch interpolation, handoff generation,
the 40 m prefix, and lighting parity are outside the measurement.

## Results

The 32-ray smoke test passed on the RTX 5090 Laptop GPU. Each of two
real-terrain runs used 24,576 rays across 768 warps, 12 timing rounds
and four launches per policy per round. Median milliseconds are from
the first run. The timing ratio is the median of the paired round ratios
against adaptive per-ray starts, shown as a range across the two runs.
Absolute runtime varied in the second run, while the paired ratios and
accuracy rankings held. Halving the dense reference spacing changed
the reference by at most 0.01443° on the 3,072 reference rays.

| Sampling policy | GPU time (ms) | Paired time ratio | Bilinear lookups | Mean error | Worst error | Errors >0.05° |
|---|---:|---:|---:|---:|---:|---:|
| Adaptive, per-ray start | 3.465 | 1.000 | 665,165 | 0.00277° | 0.270° | 44 |
| Adaptive, shared start | 3.412 | 0.982–0.985 | 659,232 | 0.00303° | 0.357° | 49 |
| 118 m grid, per-ray start | 3.091 | 0.892 | 629,522 | 0.00382° | 0.377° | 60 |
| 118 m grid, shared start | 3.064 | 0.884 | 628,999 | 0.00345° | 0.284° | 51 |
| 59 m grid, per-ray start | 3.851 | 1.110–1.112 | 1,252,558 | 0.00133° | 0.092° | 12 |
| 59 m grid, shared start | 3.806 | 1.098 | 1,247,832 | 0.00124° | 0.124° | 15 |

With grid spacing held fixed, shared starts saved about 1% at 118 m and
1–2% at 59 m. The 118 m per-ray grid ran 11% faster and made 23% fewer
height-bound queries (24.0 million versus 31.1 million), but more horizons
missed the dense reference by over 0.05°. The 59 m per-ray grid almost
doubled bilinear lookups and ran 11% slower, while cutting the number of
errors over 0.05° from 44 to 12. The adaptive per-ray run culled blocks on
30.3 million of its 31.0 million iterations, about 98%. These results
measure the combined effect of grid density and how skips resume on the
grid. They do not isolate the cost of the level-0 step formula itself.

| First height-bound load | Adaptive per-ray | Adaptive shared | 118 m shared | 59 m shared |
|---|---:|---:|---:|---:|
| Iteration 1, mean sectors | 4.41 | 1.53 | 1.53 | 1.53 |
| Iterations 2–8, mean sectors | 4.95 | 2.20 | 2.01 | 2.48 |
| Iterations 9–32, mean sectors | 5.52 | 3.03 | 2.78 | 3.95 |
| Iterations 65–128, mean sectors | 6.31 | 4.64 | 4.53 | 6.69 |
| Iterations 65–128, median range spread | 1.84 km | 1.28 km | 1.30 km | 2.36 km |

Shared starts improved the first bound lookup and retained some address
locality through the next 127 iterations. Equal grid phase did not hold
the lanes at the same range. At iterations 65–128, even the 118 m shared
grid had only 13% of warps within one pixel of spread. The small runtime
effect of shared starts and the large effect of spacing favor keeping
per-ray starts. The 59 m grid merits validating for accuracy in the full
generator, including its lighting outputs.

[Raw timings, trace summaries and work counters](horizon-warp-sampling-grid-results.json)

The CUDA simulator smoke and the real-device production multi-DEM
regression both passed. The ordinary CPU suite passed with 3,632 tests
and 81 skips across six file shards.

## Reproduction

```sh
LUNARSCOUT_REQUIRE_NUMBA_CUDA=1 CUDA_VISIBLE_DEVICES=0 NUMBA_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python scripts/numba_horizon/benchmark_warp_sampling_grid.py \
  --stage measure --warp-rows 8 --output /tmp/lunarscout-warp-sampling-grid.json
```

Use `--stage smoke` for the 32-ray fixture and `--warp-rows 1` for the
smaller real-terrain workload.

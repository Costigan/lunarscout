# Per-ray DEM handoffs in production

Multi-DEM horizon generation now uses the preceding DEM's per-observer,
per-azimuth coverage exit to start the receiving pass. The kernels exchange
the distance on the GPU in a contiguous buffer. Fitted traversal handles
the main interval and direct bridges fill gaps at DEM boundaries, including
last-row and last-column posts. The production kernel is compiled without
the 40 m direct prefix. Single-DEM generation continues to use the original
kernel.

## Validation design

The paired workload uses 15 holdout tiles from the 20 m and 118 m LOLA DEMs.
None of the five pilot tiles repeats. The sample includes three tiles each
from the outermost-post, upper-right-edge, other-edge, rugged-interior,
and other-interior strata. The first three strata give nine edge tiles
and the last two give six interior tiles. Both variants use the normal
128 by 128 tile pipeline with 1,440 azimuths and two GPU worker slots. The
comparison overrides the CUDA session only for the previous generator.
It uses the production default for Option 1. Two rounds use opposite
variant order, with each variant warmed before its timed tiles.

Runtime is the elapsed time of the concurrently scheduled workload
divided by its 15 completed tiles. Warmed pipeline time includes fit
preparation, computation, angle conversion, compression and publication.
End-to-end time also includes initialization, pyramid construction and
the warmup tile.

Lighting validation uses the 2024–2031 two-hour Sun and Earth vectors from
the original audit. A grid of 25 points plus one audited point per tile
compares the production outputs with the previous generator. A separate
float64 projected-ray calculation applies the same edge-post rule and
checks accuracy independently at the 15 audited points. Both generators
are also compared over all decoded horizon values on the 15 tiles.

## Throughput in seconds per tile

All 60 timed tile generations completed on an NVIDIA RTX 5090 Laptop GPU.
The repeated tiles were byte-identical within each generator. Each row
below divides the measured concurrent wall time by the number of completed
tiles. Both workers ran as in normal production.

| Round | Previous warmed pipeline (s/tile) | Option 1 warmed pipeline (s/tile) | Previous end-to-end (s/tile) | Option 1 end-to-end (s/tile) |
|---|---:|---:|---:|---:|
| 1 | 4.99 | 5.30 | 5.68 | 6.52 |
| 2 | 5.10 | 5.34 | 5.51 | 5.76 |
| Both rounds | 5.05 | 5.32 | 5.60 | 6.14 |

The warmed pipeline increased by 5.4%. Option 1's first end-to-end run
also includes the first compilation of the handoff kernel in that process.

## Horizon and lighting accuracy

The independent reference covers 21,600 horizon bins and 525,960
observations per lighting signal. Halving its sample spacing changed the
reference angles by at most 0.0169°. The strata intentionally include
boundary cases, so these counts describe the selected pixels.

| Audited metric | Previous generator | Option 1 |
|---|---:|---:|
| Mean absolute horizon error | 2.09647° | 0.01462° |
| Worst absolute horizon error | 56.340° | 21.025° |
| Horizon bins with error above 0.05° | 3,048 | 1,585 |
| Sun fraction errors above five percentage points | 12,374 | 603 |
| Earth line-of-sight errors | 6,222 | 12 |

All reductions in the two lighting error counts came from the nine edge
audit pixels. At the six interior audit pixels, both generators had 186
Sun fraction errors and three Earth line-of-sight errors. Across all
353,894,400 tile-wide angles, 694,703 changed by more than 0.05° and
509,278 changed by more than 0.5°. All changes above 0.05° were on the
edge tiles. The largest difference on any interior tile was 0.014°.

Over the 389 grid and audit points on the tiles (13,639,896 observations
per signal), production differs from the previous generator by more than
five percentage points of Sun visibility 82,094 times. Earth line of
sight changed 72,677 times. These comparisons describe the change from
the previous generator. The 15 independently judged pixels are the
source of the accuracy counts in the table.

The 21.025° worst error occurs at row 20639, column 0, azimuth bin 439.
A targeted uncompressed run gave 3.97382°, versus 3.97407° from the
direct reference. The preceding bin was 73.144° and compressed to 50°.
The compatible `.cbin` encoder can store a drop of about 25° per bin,
which forced the next stored value to 24.999°. The table includes this
storage error because it uses the default compressed products.

[Raw stage timings, horizon deltas and lighting replay](horizon-option-1-production-results.json)

The public three-DEM test passed on the GPU. The ordinary CPU suite
finished with 3,635 passed and 82 skipped. After removing the optional
per-tile timing collector, the focused suite passed with 62 tests and
three skips.

## Reproduction

Run the explicitly gated public three-DEM smoke test before benchmarking.

```sh
LUNARSCOUT_REQUIRE_NUMBA_CUDA=1 CUDA_VISIBLE_DEVICES=0 NUMBA_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m pytest -q \
  tests/test_public_horizon.py::test_public_nested_horizons_pass_the_per_observer_boundary

LUNARSCOUT_REQUIRE_NUMBA_CUDA=1 CUDA_VISIBLE_DEVICES=0 NUMBA_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python scripts/numba_horizon/benchmark_dem_handoff.py \
  --stage production --output /tmp/dem-handoff-production.json

NUMBA_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python scripts/numba_horizon/benchmark_dem_handoff.py \
  --stage reference --evidence /tmp/dem-handoff-production --output /tmp/dem-handoff-reference.json
```

Use `--stage replay --evidence /tmp/dem-handoff-production` to replay the
same stored tiles without running CUDA again. Input DEM and SPICE metadata
are recorded in the [lighting accuracy audit](horizon-lighting-accuracy-audit.json).

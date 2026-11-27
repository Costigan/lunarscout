# Option 1. Per-ray handoffs between nested DEM passes

Option 1 passes each ray's exit range from one DEM kernel to the next.
It uses the same 32 adjacent observers per azimuth as the production
kernel. Each receiving lane starts at its own distance. This report covers
the private benchmark preceding the [production integration and holdout
validation](horizon-option-1-production.md).

## How the crossing and march work

The observer frame and DEM projection are prepared per tile. The active
kernel uses the exact projected ray model for finding coverage, independent
of the fitted polynomial used for the majority of terrain sampling. Four
quadratic intersections in the tangent-half-angle parameter locate the
first outward crossing of the active rectangle. The result is bounded by
that DEM's maximum ray range and stored as a float32 tangent range in
metres. It is not the chord length used in the angle calculation. A DEM
that lacks coverage at the incoming point forwards the incoming range.
The prototype assumes nested footprints along the ray. A skipped DEM
that is entered only later is outside this experiment's coverage model.

The predecessor's range starts the receiving DEM's owned interval. Each
pixel in the last row or column of the array uses the nearest DEM post
if it is valid when a four-post bilinear lookup is unavailable. Samples outside
the array are rejected. The active DEM owns its side of the transition.
The receiving DEM can still see a step in the elevation at that
transition, which reflects the input DEMs used by the model.

The fitted marcher operates on the intersection of its fitted interval
and the actual covered interval. The polynomial keeps its original
anchor. When its interval starts late or the fitted positions leave the
array early, a direct entry or exit bridge covers the remaining terrain
with a quarter-pixel step. The terminal bridge overlaps the fitted
range by up to one pixel. Long unsupported intervals switch to the
same hierarchy logic on the direct path. Each hierarchy march has an
iteration limit, and the status identifies the prefix, fitted, entry
bridge or exit bridge stage if it reaches that limit.

One experiment measures this handoff with the regular fitted near field.
A second one adds direct samples to 40 m using 0.025 times the active
DEM pixel spacing. Near-field samples follow the same ownership rule
across every DEM. Neither variant depends on a separate full-ray
perimeter kernel.

## Buffer and measurement

Adjacent GPU lanes access adjacent entries, indexed by azimuth then
pixel. A pass reads its predecessor's entry before writing the same
entry for the next pass. The slot and CUDA stream stay together across
passes. The first DEM does not read the buffer, the last does not write
it, and a single-DEM run has no distance payload. Padded observer lanes
return before touching the buffer. There is no transfer of the distance
buffer through host memory.

The 128 by 128 tile and 1,440 azimuths require 23,592,960 float32 entries,
or 90 MiB per resident slot. Two simultaneous production work slots
reserve 180 MiB. One boundary exchanges 180 MiB of logical writes and
reads per full tile. The streaming probe measures those coalesced
operations in isolation. Its reader reduces one warp into one output post
so the optimizer cannot eliminate the loads. The control reader performs
the same reduction on generated values. The timing of those probes is
separate from allocation, projection, marching and writer costs. Cache
interactions inside real terrain kernels are outside the isolated probe.

The end-to-end test uses the normal 128 by 128 compressed tile pipeline
with two worker slots and all 1,440 azimuths. There is one audited tile
from each of five strata, including boundary and interior tiles. Two
rounds reverse the order of the baseline, handoff and handoff plus 40 m
runs. Pass events time each DEM on the GPU, and the pipeline captures
tile compute, preparation, finalization and write costs. The benchmark
checks compressed tiles for repeatability, compares the decoded horizons
over all their pixels, and replays Sun fraction and Earth line of sight
at a 5 by 5 grid of pixels plus an audited pixel per tile on the original
two-hour 2024–2031 time grid. Accuracy against the independent direct
reference is assessed at the audited pixels. A separate CPU reference
replay applies the same last-row and last-column rule as Option 1.

## Full-tile and buffer results

The NVIDIA RTX 5090 Laptop GPU produced all five 128 by 128 tiles in
each timed run. Every variant produced byte-identical compressed tiles
across its two runs.

| Variant | Warmed pipeline, round 1 | Warmed pipeline, round 2 | End-to-end including setup, rounds 1 / 2 |
|---|---:|---:|---:|
| Current generator | 26.03 s | 26.06 s | 32.14 / 32.09 s |
| Option 1 | 27.31 s | 27.30 s | 46.32 / 33.40 s |
| Option 1 + 40 m direct prefix | 27.52 s | 27.53 s | 33.73 / 33.69 s |

The warmed pipeline includes fit preparation, GPU work, angle conversion,
compression and file writes. Option 1 added 4.7–5.0% in that pipeline,
from 5.21 to 5.46 seconds per tile of batch wall time. The prefix variant
added 5.6–5.8% versus current production, or under 1% versus Option 1
alone. The first Option 1 end-to-end time includes first compilation of
the experimental kernel. The other experimental runs reused it.

The seven-trial buffer probe had a median of 0.110 ms for the 90 MiB
coalesced write, 0.188 ms for the reader and its warp reduction, and
0.115 ms for the reader's generated-value control. The write plus the
incremental read is about 0.183 ms per boundary in the isolated probe.
The two operations including the reduction total about 0.298 ms. Real
slot allocations ranged from 0.18 to 2.02 ms per buffer and are amortized
over tiles. The measured streaming cost is much smaller than the roughly
0.25 s per tile added by the combined crossing and sampling changes.
The experiment does not measure the buffer's incremental cache effects
inside the full terrain kernel.

## Horizon and lighting results

Across 117,964,800 decoded horizon values, Option 1 changed 198,352 by
more than 0.05° and 95,959 by more than 0.5°. Both interior tiles were
identical to the current generator with the handoff alone. With the
40 m prefix, the counts were 7,304,048 and 188,714 respectively, and
changes extended to both interior tiles. Across 130 sampled tile pixels
and 4,558,320 two-hour lighting observations, Option 1 changed Sun
visibility by more than five percentage points 31,669 times and changed
Earth line of sight 33,137 times relative to the current generator.
With the prefix, the counts were 36,214 and 33,672. Those are changes
against the current generator. The following comparison uses the
independent reference to judge accuracy.

| Variant | Mean horizon error | Worst horizon error | Bins with error >0.05° | Sun fraction errors >5 percentage points | Earth line-of-sight errors |
|---|---:|---:|---:|---:|---:|
| Current generator | 0.01589° | 11.724° | 649 | 280 | 137 |
| Option 1 | 0.01206° | 0.252° | 647 | 201 | 13 |
| Option 1 + 40 m | 0.00664° | 0.263° | 277 | 39 | 3 |

These accuracy counts cover 7,200 azimuth bins and 175,320 observations
per signal at five audited pixels. The independent calculation uses
float64 spherical projection, direct sampling and the same DEM edge-post
rule as Option 1. Refining the reference spacing changed a horizon by
at most 0.01792° across those pixels. These sites include edge cases and
do not estimate a regional error rate.

The largest tile-wide change was at row 7200, column 0, bin 970. The
current horizon was −8.255° and both handoff variants reached 50°. The
independent reference also reached the 50° output cap. The ray starts
outside the primary DEM and samples the outer DEM at 1 m. The positive
height discontinuity between the two input DEMs causes the capped wall.
On another outermost ray the handoff raised the horizon from 5.007° to
16.387°, matching the reference peak at the final primary post at 22.1 m.

The optional prefix improved aggregate accuracy at the five audited
pixels, but it can change the phase of the later fitted march. For
example, at row 5888, column 24371, bin 27, the prefix produced 9.336°
versus 11.516° from the current generator and 11.787° from the direct
reference. The reference peak lies at 508.25 m. This ray is outside the
five-pixel accuracy table. It needs a regression check before using the
40 m variant for production. The handoff alone matched the production
angle on that ray. A single-ray device trace using the production fit
reproduced the loss. The original march looked up the terrain bound at
509.416 m. Restarting at 40 m moved the neighboring lookups to 500.000 m
and 519.842 m, with no lookup between them. The restarted trace gave the
same horizon with and without the direct prefix slope as its initial
maximum, identifying the change in sampled distances as the cause on
this ray.

[Raw timing samples, tile differences, lighting replay and spot checks](horizon-option-1-handoff-results.json)

The 32-ray smoke test passed in simulation and on the GPU. Its two
crossings matched the independent spherical projection within 1 mm.
The full ordinary CPU suite passed with 3,633 tests and 81 skips across
six file shards. The first full-tile attempt tripped a ray budget on a
boundary tile. The reported paired runs use hierarchy culling for long
bridges and completed all tiles. The postprocessing report
was regenerated from the existing tile files after a serialization error.

## Reproduce

```sh
LUNARSCOUT_REQUIRE_NUMBA_CUDA=1 CUDA_VISIBLE_DEVICES=0 NUMBA_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python scripts/numba_horizon/benchmark_dem_handoff.py \
  --stage smoke --output /tmp/dem-handoff-smoke.json

LUNARSCOUT_REQUIRE_NUMBA_CUDA=1 CUDA_VISIBLE_DEVICES=0 NUMBA_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python scripts/numba_horizon/benchmark_dem_handoff.py \
  --stage measure --output /tmp/dem-handoff-measure.json

NUMBA_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python scripts/numba_horizon/benchmark_dem_handoff.py \
  --stage reference --evidence /tmp/dem-handoff-measure --output /tmp/dem-handoff-reference.json
```

Use `--stage replay --evidence /tmp/dem-handoff-measure` to regenerate
the stored-tile and lighting comparisons from finished GPU trials.

The measurement uses the local DEM and SPICE inputs identified in
[horizon-lighting-accuracy-audit.json](horizon-lighting-accuracy-audit.json).

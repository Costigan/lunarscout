# Replacing near-field horizon samples

The experimental generator replaces fitted samples below 40 m with samples
along the direct projected ray. It keeps the original fitted march as the
control for stepping, culling, and DEM handoffs. This allows the output angle
to fall when the fitted near-field maximum was too high, while preserving
original samples at and beyond 40 m. The experiment follows the
[supplemental prefix pilot](horizon-supplemental-prefix.md).

Each ordinary pass contributed two values per ray to the experiment. One is
the maximum of actual samples at or beyond 40 m, including any samples in the
direct entry and exit bridges. The other is the largest hierarchy bound that
caused an interval at or beyond 40 m to be culled. After all passes, the
direct-prefix kernels contribute the maximum inside 40 m, passing the
crossing distance between DEMs and sampling as closely as 0.025 pixel
spacings, with a floor of 0.1 m. The output is the larger of the direct-prefix
maximum and the retained maximum. The two arrays require 180 MiB per stream
slot for a 128 x 128 tile with 1,440 azimuths. They are reused across tiles.

The recovery variant reruns the ordinary control march from the start for rays
whose largest rejected bound exceeds their corrected maximum. Each recovered
interval must overlap the range from 40 m onward and have a bound above the
current corrected maximum. It is sampled at quarter-pixel intervals, including
its clipped end, along the same fitted or direct geometry as the original
pass. Recovery updates only the corrected maximum. The ordinary schedule and
pruning decisions still use the original maximum. Recovery has a limit of
4,096 extra samples per ray per DEM and reports a distinct failure if it runs
out. It follows the original hierarchy's bounds and examines culled
intervals. Gaps caused by ordinary adaptive steps and errors in the fit can
still affect the horizon.

The real CUDA smoke test recovered a deliberately culled crest with ten
extra samples and reproduced the exact control slope of the ordinary march.
The session-level test processed 32 rays over two nested synthetic DEMs and
preserved the expected discontinuity at a crossing inside 40 m. The
traced CUDA smoke and simulator regression also compared all ten original
distances and their DEM addresses across the ordinary, instrumented, and
recovery runs. The traces matched exactly.

## Five-tile pilot

The five tiles are the same edge and interior tiles used for the
supplemental-prefix comparison. Each mode ran the five tiles twice with
reversed order, using the normal concurrent pipeline and writing compressed
tiles. Seconds per tile are the total processing wall time divided by
completed tiles, after warmup. Each mode wrote byte-identical tiles across
rounds. The baseline tiles also matched the earlier supplemental pilot
baseline byte for byte.

The independent direct reference used two sample spacings and the same
edge-post convention. The lighting accuracy counts come from one audited
pixel per tile over 35,064 two-hour timestamps per pixel.

| Metric | Production | Replacement | Replacement and recovery |
|---|---:|---:|---:|
| Seconds per tile, round 1 | 5.468 | 5.814 | 6.626 |
| Seconds per tile, round 2 | 5.652 | 5.993 | 6.688 |
| Seconds per tile, both rounds | 5.560 | 5.903 | 6.657 |
| Runtime increase over production | 0% | 6.2% | 19.7% |
| Mean absolute horizon error (deg) | 0.01206 | 0.00567 | 0.00567 |
| Worst horizon error (deg) | 0.252 | 0.252 | 0.252 |
| Sun errors above five percentage points | 201 | 45 | 45 |
| Earth line-of-sight errors | 13 | 13 | 13 |
| Stored angle at the 508 m crest (deg) | 11.51616 | 11.51616 | 11.51616 |

Replacement eliminated all 156 significant Sun errors at row 30287,
column 6521 by lowering the near-field horizon. Its 45 remaining Sun
errors and 10 of the 13 Earth errors all occur at row 10091, column 30143.
Earlier direct traces at that pixel placed representative peaks at
371.75 m and 60 m. The earlier 40 m restart changed samples at those
distances and reached 39 Sun errors and 3 Earth errors across the same
five pixels. It also moved the samples at the 508 m crest and reported
9.336 deg there. The direct reference for that crest is 11.78713 deg.

Replacement lowered 7,775,492 and raised 8,101,874 of the 117,964,800
stored bins. Recovery raised 28,825 bins relative to replacement alone,
without changing any of the five audited horizon profiles. At 130 sampled
pixels, replacement and recovery differed from production by more than five
Sun-fraction percentage points in 4,131 and 4,127 observations, respectively.
Both changed 381 Earth line-of-sight decisions relative to production. Those
broader counts measure changes from production. The direct reference covers
only the five audit pixels.

Replacement recovered most of the earlier restart's improvement in Sun
accuracy while preserving the crest. In this pilot, interval recovery added
0.754 seconds per tile above replacement alone and produced the same
reference accuracy. The holdout below tests replacement alone.

[Raw results](horizon-prefix-replacement-results.json)

## 15-tile holdout

The benchmark reused the existing holdout of three tiles in each of five
terrain and edge groups, with no tile overlap with the pilot. It ran the
32-ray CUDA smoke fixture with recovery disabled, then compared production
with replacement using the normal concurrent pipeline and compressed
output. Each of two rounds used all 15 tiles, with the order reversed.
Both modes wrote byte-identical tiles across rounds. The lighting accuracy
checks used a direct reference at one pixel per tile and 35,064 two-hour
timestamps per pixel, for 525,960 observations per lighting measure. The
observer height was 0 m above the DEM.

| Metric | Production | Replacement |
|---|---:|---:|
| Seconds per tile, round 1 | 5.192 | 5.583 |
| Seconds per tile, round 2 | 5.284 | 5.632 |
| Seconds per tile, both rounds | 5.238 | 5.607 |
| Mean absolute horizon error (deg) | 0.01300 | 0.00384 |
| Worst horizon error (deg) | 0.612 | 0.357 |
| Horizon bins with error above 0.05 deg | 1,582 | 319 |
| Sun errors above five percentage points | 603 | 216 |
| Absolute Sun error, equivalent full-Sun hours | 174.29 | 64.92 |
| Earth line-of-sight errors | 11 | 9 |

Replacement added 0.370 seconds per tile (7.1%) and reduced the Sun error
count by 64%. A paired replay of the lighting series confirmed 389 Sun
errors fixed at five pixels and two introduced at row 238, column 26781,
where the total rose from 78 to 80. The largest gains were at row 16805, column
111 (134 to 0), row 3277, column 26357 (112 to 0), and row 15567, column
30110 (100 to 0). Replacement fixed two Earth errors, both at row 2773,
column 1358, and introduced zero.
The improvement in mean horizon error also includes a rugged interior
pixel at row 13192, column 14611, where the peak error fell from 0.612 to
0.155 deg and both lighting series already matched the reference at the
reported thresholds.

Across the complete tiles, 17,591,529 of 353,894,400 horizon bins changed
by more than 0.05 deg. Across an additional grid of sampled pixels plus
the audit pixels (389 total), replacement differed from production by
more than five Sun-fraction percentage points in 11,535 observations and
changed 1,219 Earth line-of-sight decisions. Direct-reference accuracy
was checked only at the 15 audit pixels.

[Raw holdout results](horizon-prefix-replacement-holdout-results.json)

## Production verification

The default CUDA generator tracks one additional maximum per ray. It reuses
the nested DEM handoff buffer during the direct prefix and keeps the original
fitted control for both single and nested DEMs. The extra maximum occupies
90 MiB per stream slot for a 128 x 128 tile. Interval recovery is available
in the experimental benchmark.

At 0 m the production generator reproduced the exact compressed bytes of
all 20 archived replacement tiles, including the 508 m crest. In this
verification run the pilot averaged 5.293 seconds per tile and the holdout
averaged 5.069 seconds per tile.

Raised-observer checks used the first tile from each of the five holdout
strata. At each height the previous generator and production replacement
used the same concurrent pipeline. The direct spherical reference and
lighting replay covered one preselected audit pixel per tile and 35,064
timestamps at each pixel.

| Observer height | Seconds per tile, previous / replacement | Mean horizon error (deg), both | Sun errors above five percentage points, both | Earth line-of-sight errors, both |
|---|---:|---:|---:|---:|
| 1.5 m | 4.982 / 5.167 | 0.00441 | 152 | 4 |
| 10 m | 5.011 / 5.188 | 0.00469 | 18 | 4 |

A second check selected the largest angular difference on each raised-height
tile and compared that ray and pixel against the direct reference. Seven of
the ten tile and height combinations contained changes. The largest change
on each of those seven tiles moved toward the reference. At 1.5 m the
largest change was on row 10886, column 27875, azimuth bin 595. The previous
angle was 18.82992 deg, the replacement gave 23.05063 deg, and the reference
was 23.05124 deg.

At the five pixels selected by maximum change, Sun errors above five
percentage points fell from 778 to 197 at 1.5 m. Earth line-of-sight errors
fell from 242 to 41 at 10 m. These pixels were deliberately selected for
large differences. The counts describe those cases.

The public CUDA tests passed on single-DEM, near-pole, and three-DEM
fixtures.

[Raw production verification results](horizon-prefix-replacement-production-results.json)

## Reproduction

```sh
LUNARSCOUT_REQUIRE_NUMBA_CUDA=1 CUDA_VISIBLE_DEVICES=0 NUMBA_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python scripts/numba_horizon/benchmark_prefix_replacement.py \
  --stage smoke --output /tmp/prefix-replacement-smoke.json

LUNARSCOUT_REQUIRE_NUMBA_CUDA=1 CUDA_VISIBLE_DEVICES=0 NUMBA_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python scripts/numba_horizon/benchmark_prefix_replacement.py \
  --stage measure --output /tmp/prefix-replacement-measure.json

LUNARSCOUT_REQUIRE_NUMBA_CUDA=1 CUDA_VISIBLE_DEVICES=0 NUMBA_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python scripts/numba_horizon/benchmark_prefix_replacement.py \
  --stage holdout --output /tmp/prefix-replacement-holdout.json

LUNARSCOUT_REQUIRE_NUMBA_CUDA=1 CUDA_VISIBLE_DEVICES=0 NUMBA_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python scripts/numba_horizon/benchmark_prefix_replacement.py \
  --stage production --output /tmp/prefix-replacement-production.json
```

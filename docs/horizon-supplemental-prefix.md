# Supplemental near-field horizon sampling

The first 40 m candidate used a direct prefix and restarted the fitted
march at 40 m. On one interior ray, the restart moved the samples on
either side of a 508.25 m crest to 500.0 m and 519.8 m and lowered the
stored horizon from 11.516° to 9.336°. The issue was the change in sample
positions. Changing the incoming slope did not restore that crest.
[Earlier trace](horizon-option-1-handoff.md#horizon-and-lighting-results)

## Design

First run all the ordinary fitted DEM passes, including their established
entry and exit bridges. Then replay coverage within the first 40 m using
the direct projected ray and merge its maximum into the existing output.
The extra samples cannot change the fitted passes' starts, sample ranges,
or pruning decisions, since all the fitted passes finish before the
supplement enters the slope buffer. The final angle can rise if a new
near-field sample sets the horizon.

The prototype issues one supplemental launch per DEM in order on the
same CUDA stream. Once the fitted passes finish using the handoff buffer,
the supplemental passes reuse it to pass early coverage exits. They
therefore use the outer DEM inside 40 m only when the ray has left the
preceding coverage. They sample the same last-row and last-column posts
as Option 1. The spacing is 0.025 times the active pixel spacing, subject
to a 0.1 m floor, with at most 400 intervals per ray per DEM. The prototype
uses the existing production generator through an experimental benchmark
session.

## Measurement

The smoke fixture confirms that adding samples can pick up a height
change after a crossing at 21.145 m while preserving an existing larger
maximum. The real comparison uses the five original pilot tiles, which
include the specific 508 m regression. Run the current generator and
the supplemental kernel in two paired rounds with reversed order.
Report warmed wall seconds divided by completed tiles. Check the
determinism of each method across both rounds and compare every stored
horizon bin between methods.

At one audited pixel per tile, compare against a direct spherical
reference using the same edge-post rule and two sample spacings. Replay
Sun fraction and Earth line of sight at those pixels for 35,064 two-hour
timestamps. Also compare lighting between the two generators at the 5 by
5 tile grid and the audited pixel. The five audited points are a pilot
set, with both edges and interiors, and the counts describe those points.

## Pilot results

| Metric | Current generator | Supplemental sampling |
|---|---:|---:|
| Warmed wall time per tile, round 1 | 5.509 s | 5.664 s |
| Warmed wall time per tile, round 2 | 5.294 s | 5.531 s |
| Warmed wall time per tile, both rounds | 5.401 s | 5.598 s |
| Mean absolute horizon error at the five reference pixels | 0.01206° | 0.00995° |
| Worst horizon error at those pixels | 0.252° | 0.252° |
| Sun errors above five percentage points | 201 | 201 |
| Earth line-of-sight errors | 13 | 13 |

Every method wrote byte-identical tiles across its two rounds. The
supplement added 3.6% to warmed runtime. It raised 3,074,375 of 117,964,800
stored bins by more than 0.05° and lowered none. The regression ray was
11.51616° in both versions, versus 11.78713° in the direct reference.
This checks preservation of the fitted result. The remaining 0.271°
difference from the independent reference is already present in the
current generator.

Across the broader grid of 130 sampled pixels and 4,558,320 observations
per signal, the supplement changed Sun fraction by more than five
percentage points on 2,260 observations and changed Earth line of sight
on 276. This comparison has the current generator as its control. The
independent reference judges accuracy at the five audited pixels in
the table.

## Separate holdout replay

The CPU replay combines a direct 40 m maximum with stored production
horizons at the 15 separate audit pixels. The stored tiles use the
escape-aware codec, so these comparisons exclude legacy delta clipping.
The CPU replay uses independent spherical projection at the same nominal
sampling spacing and requantizes the result to the codec's 16-bit angles.
It evaluates accuracy at the sampled pixels. The GPU pilot supplies the
runtime measurement.

| Metric across 15 held-out pixels | Current generator | CPU supplemental model |
|---|---:|---:|
| Mean absolute horizon error | 0.01300° | 0.00903° |
| Worst horizon error | 0.612° | 0.505° |
| Sun errors above five percentage points | 603 | 579 |
| Earth line-of-sight errors | 11 | 11 |
| Sum of absolute Sun errors, equivalent full-Sun hours | 174.29 | 165.68 |

The Sun count improved by 30 observations at one pixel and increased by
six combined at two others, for a net reduction of 24 out of 525,960
observations. This is a modest lighting improvement in the holdout and
supports keeping the supplement experimental. The method can only
raise an underestimated horizon. Replacement of early fitted maxima
would require checking that a discarded high value has not already
pruned a later candidate or changed its sampling sequence.

[Raw pilot and holdout results](horizon-supplemental-prefix-results.json)

## Why replacing the prefix helped more than supplementing it

The stored Option 1 baselines matched exactly at all five audit pixels in
the restarted-prefix and supplemental runs. A lighting replay applied
only the decreases made by the restarted prefix, then only its increases.
At row 30287, column 6521, decreases alone removed all 156 significant Sun
errors. Increases alone left all 156 errors. This accounts for 156 of the
162 net Sun improvements in the restarted pilot. At row 10091, column
30143, increases alone removed the 10 Earth line-of-sight errors. A Sun
ray and an Earth ray there had their reference peaks at 371.75 m and
60 m, respectively. The CPU fit replay had low direct maxima inside
40 m on both rays, which points to changed sampling beyond 40 m as the
source of those improvements.

A targeted CPU replay kept the original march and separately reduced
its samples before and after 40 m. At row 30287, column 6521, bin 1285,
the fitted sample at 1 m was 7.67524°, the direct prefix gave 7.56339°,
and the later fitted maximum was 6.83155°. Selecting the direct prefix
and the later maximum removes the overestimate without moving the
fitted samples. On the 508 m regression ray, the two relevant candidates
were 2.21738° from the direct prefix and 11.51670° from the original
509.416 m fitted sample, so the latter still determines the result.

Keep the existing maximum for stepping and culling and use a separate
maximum to determine the output angle. If replacement lowers the angle,
some intervals previously culled may qualify under the lower maximum.
For example, audit bin 1249 at row 30287, column 6521 has a replacement
angle of 7.74040° and a previously rejected bound of 7.82928°. A prototype
should flag such intervals for additional samples while keeping the
original later sample positions. When all rejected bounds are below
the replacement angle, the existing samples suffice under the same
bound assumptions. A [separate GPU benchmark](horizon-prefix-replacement.md)
tests replacement with and without interval recovery.

## Reproduction

```sh
LUNARSCOUT_REQUIRE_NUMBA_CUDA=1 CUDA_VISIBLE_DEVICES=0 NUMBA_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python scripts/numba_horizon/benchmark_supplemental_prefix.py \
  --stage smoke --output /tmp/supplemental-prefix-smoke.json

LUNARSCOUT_REQUIRE_NUMBA_CUDA=1 CUDA_VISIBLE_DEVICES=0 NUMBA_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python scripts/numba_horizon/benchmark_supplemental_prefix.py \
  --stage measure --output /tmp/supplemental-prefix-measure.json

NUMBA_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python scripts/numba_horizon/benchmark_supplemental_prefix.py \
  --stage holdout --stored-baseline /tmp/lunarscout-cbin-v2-format-check \
  --output /tmp/supplemental-prefix-holdout.json
```

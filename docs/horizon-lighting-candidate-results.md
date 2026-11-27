# CPU horizon candidates for south-polar lighting

The lowest-read candidate with an explicit outermost-post fallback uses a direct ray over the first 40 m, fitted cell crossings out to 2 km, and a direct fallback on the outermost DEM posts. It passed **99.92% of all hours** at the 5% relative tolerance and **99.94% of sensitive hours** at the five-percentage-point tolerance. Estimated logical terrain reads were **1.030×** the current CPU replay.

The comparison uses all 360 weighted audit sites, all 1,440 horizon bins and the original 35,064 two-hour samples per site. The candidate choices used this same sample. Intervals describe sampling uncertainty on this comparison. Independent confirmation and actual end-to-end device timing remain separate.

## Why the saved tiles and current code differ

The sampled saved tiles carry UTC file dates from 2026-09-26 through 2026-10-02. The repository records fixes to the below-observer culling bound (2a5d8b2), curved slope (051ded8 and 9120a63) and pixel registration (43d570e) on October 9–10. Older slope, culling and corner registration reproduced 96 of 96 sampled saved failure rays within 0.01°. Their mean difference from the saved angles was 0.0004°, versus 0.0531° for the current CPU replay. The earlier lighting audit measures the saved products. The current-code replay is the baseline for new fixes.

For each baseline, 96 failing interior pixel-hours were drawn using the map weights. The 96 matching controls draw sensitive passing hours from the same strata. A single implicated bin was chosen per event by replacing each bin near the Sun in turn and retaining the largest change in the actual lighting calculation. Classifications describe those bins. Some events depend on more than one bin.

| Dominant residual in current-code ray | Failure events | Passing controls |
|---|---:|---:|
| Ordinary advance covered the dense fitted crest | 47 | 10 |
| Fitted geometry or pass coverage | 49 | 7 |
| Culled at the dense fitted crest | 0 | 0 |
| Small or unresolved | 0 | 79 |
| Traversal or numerical discrepancy unresolved | 0 | 0 |

In 47 of the 49 geometry or pass-coverage cases, the direct reference maximum was at 1 m. Disabling culling changed the current horizon upward by more than 0.01° in 3 of 96 failure events. The dense fitted control used 1.0 and 0.5 m sampling and retained the action covering the crest. The diagnostics support testing the first few metres and ordinary near-field steps first.

## Weighted lighting results

| Method | All-hours pass (95% interval) | Sensitive-hours pass (95% interval) | Failures on original sensitive hours | Read ratio |
|---|---:|---:|---:|---:|
| Saved production tiles | 98.95% (98.85%–99.05%) | 76.11% (73.09%–79.13%) | 23.89% | — |
| Current code, CPU replay | 99.58% (99.52%–99.64%) | 91.98% (90.41%–93.48%) | 7.81% | 1.000× |
| Terminal interval only | 99.58% (99.52%–99.64%) | 91.98% (90.41%–93.48%) | 7.81% | 1.000× |
| Fit at each pixel | 99.58% (99.52%–99.64%) | 91.99% (90.41%–93.49%) | 7.74% | 1.000× |
| 0.125-pixel step cap within 2 km | 99.73% (99.68%–99.77%) | 95.31% (94.02%–96.52%) | 4.54% | 1.108× |
| Cell crossings within 2 km | 99.77% (99.74%–99.81%) | 95.88% (94.62%–97.09%) | 3.98% | 1.012× |
| Crossings and quarter-pixel cap within 2 km | 99.79% (99.75%–99.82%) | 95.92% (94.66%–97.13%) | 3.94% | 1.054× |
| Cell crossings within 5 km | 99.79% (99.75%–99.83%) | 95.92% (94.66%–97.13%) | 3.95% | 1.024× |
| Cell crossings at all ranges | 99.80% (99.76%–99.84%) | 95.92% (94.67%–97.14%) | 3.94% | 1.156× |
| Direct first 40 m, then near crossings | 99.92% (99.91%–99.92%) | 99.94% (99.90%–99.97%) | 0.06% | 1.029× |
| Direct first 40 m, near crossings and outermost fallback | 99.92% (99.91%–99.92%) | 99.94% (99.90%–99.97%) | 0.06% | 1.030× |
| Direct first 100 m, near crossings and outermost fallback | 99.93% (99.92%–99.93%) | 99.95% (99.92%–99.98%) | 0.05% | 1.056× |
| Direct first 2 km and outermost fallback | 99.94% (99.93%–99.94%) | 99.95% (99.91%–99.97%) | 0.05% | 1.931× |

The combined 40 m candidate removed 7.75% of the original sensitive hours from the current-code failure count (paired improvement 6.27–9.27 percentage points). The sample had 13 material failures introduced outside that original cohort. The weighted share was 0.00000189% of all hours. The original cohort uses the saved production and reference profiles. The main sensitive-hours column recalculates sensitivity for each paired comparison.

On the separate 20-site pilot, the combined candidate had 0 material failures among 11,221 sensitive observations. These sites do not overlap the 360-site comparison. The small pilot corroborates the direction of the result. Its hours are correlated within each site.

On the 24 sampled outermost posts, the current CPU replay failed in 90.80% of sensitive hours, and the full direct fallback failed in 2.04%. The fallback walks the valid support of the primary and outer DEMs explicitly. Its near/far spacing is 0.1 and 0.5 pixels. This measures a fallback, with no repair of the fitted handoff assumed.

The short direct prefix is sampled at half the audit's nominal range spacing. It inherits the direct observer position and includes the 1 m sample. The fitted traversal starts at the cutoff with the direct maximum as its initial value. The prefix hands a ray to the next DEM only when the primary actually exits before the cutoff. Cell crossing uses a local tangent intersection and a forward nudge. The fitted surface, reference geometry, terminal-only controls and codec remain comparable across variants. A direct/fitted join compares two numerical parameterizations of the ray.

## Earth visibility and generated monthly products

The same CPU lighting and monthly reducers replayed the candidate profiles. Rates compare each profile with the independent reference. Hibernation values are compared using the existing byte encoding and the same eligibility mask.

| Error against reference | Saved tiles | Current CPU | 40 m combined candidate |
|---|---:|---:|---:|
| Earth visibility per hour | 0.0694% | 0.0234% | 0.0015% |
| Solar power threshold per hour | 0.0991% | 0.0341% | 0.0028% |
| Full-Sun threshold per hour | 0.0942% | 0.0351% | 0.0030% |
| Lander duration per pixel-month | 20.5217% | 9.3963% | 0.9152% |
| Lander change at least 24 h per pixel-month | 0.3443% | 0.0151% | 0.0025% |
| Hibernation byte per eligible pixel-month | 3.7758% | 1.5644% | 0.2066% |
| 48 h haven decision per eligible pixel-month | 0.0065% | 0.0017% | 0.0008% |
| 72 h haven decision per eligible pixel-month | 0.0065% | 0.0017% | 0.0008% |

## Performance interpretation and candidate for device benchmarking

Read ratios count four logical terrain posts per bilinear lookup plus the actual pyramid-bound reads. Direct sampling work is estimated from traversed ranges and spacing, then weighted by stratum. These counts omit compute, memory traffic, fit preparation, transfer, compression and output. They cannot establish the under-2× production wall-time target.

The 40 m combination is the leading candidate for an end-to-end GPU benchmark. Keep the prefix, near crossings and edge fallback independently switchable. Use a high-precision pixel origin and relative coordinates within the device prefix, check its agreement with the double-precision CPU prefix, and cap every experimental loop. Time complete generation of matched tiles across terrain strata, including the outermost-post fallback, geometry preparation and file output. Confirm lighting on a fresh probability sample before using the two accuracy thresholds for release. Terminal-only sampling and per-pixel fitting gave little improvement in the weighted result.

The [device benchmark](horizon-lighting-gpu-benchmark.md#paired-device-results)
completed two paired rounds. The candidate improved the five Sun visibility
spot checks taken together and exceeded the under-2× runtime target in
both rounds.

## Independent 120-pixel CPU confirmation

The new sample used seed `20261129` and shared zero pixels with the original
audit. The candidate was fixed before drawing the sample. The five strata
contributed 12 outermost posts, 13 upper/right edge pixels, 13 other edge
pixels, 16 rugged interior pixels and 66 other interior pixels. The frame
covered all 920,272,896 valid DEM pixels with both stored inputs present.
All 35,064 two-hour samples per pixel from January 2024 through December 2031
were evaluated for each method, for 4,207,680 pixel-time observations. The
stored lighting bit replay matched all three planes. Rates weight each stratum
by its map population. Intervals use 2,000 bootstrap draws of whole pixels
within strata, preserving correlations across hours at each pixel.

| Method | All-hours pass, 5% relative | Sensitive-hours pass, five percentage points | Sensitive observations, unweighted |
|---|---:|---:|---:|
| Saved production tiles | 99.039% (98.820%–99.238%) | 77.555% (71.173%–83.282%) | 140,888 |
| Current code, CPU replay | 99.561% (99.429%–99.675%) | 92.194% (89.117%–94.931%) | 128,124 |
| 40 m combined candidate | **99.912%** (99.888%–99.932%) | **99.988%** (99.968%–100.000%) | 81,128 |

Both candidate intervals clear the accuracy targets. Its estimated logical
reads were 1.032× current code. On the fixed cohort of originally sensitive
hours, the weighted material failure rate fell from 7.600% for current code
to 0.0118%. The candidate had 192 unweighted material failures in its own
sensitive cohort, including 44 outside the original cohort. The 12 sampled
outermost pixels accounted for 160 of the 192 failures. After accounting for
stratum sizes, the four failures on other interior pixels accounted for about
59% of the estimated map total. The upper interval shown as 100.000% is rounded.

| Weighted error against reference | Saved tiles | Current CPU | 40 m combined candidate |
|---|---:|---:|---:|
| Earth visibility per hour | 0.0641% | 0.0199% | 0.00185% |
| Solar power threshold per hour | 0.0938% | 0.0318% | 0.00272% |
| Lander duration per pixel-month | 19.35% | 8.29% | 0.749% |
| Lander change at least 24 h per pixel-month | 0.375% | 0.0477% | 0.0282% |
| Hibernation byte per eligible pixel-month | 5.44% | 2.43% | 0.249% |

The comparison included 11,520 sampled pixel-months, of which 8,352 were
eligible for hibernation. The candidate had zero sampled changes against the
reference at the 48 h and 72 h battery thresholds. Those rare decisions still
have unresolved sampling uncertainty. The per-site counts, weighted
intervals, input fingerprints and sampling manifest are in
[the confirmation evidence](horizon-lighting-confirmation-evidence.json.gz).
The results support advancing the fixed candidate to device timing. Product
regeneration still depends on the under-2× wall-time check and agreement of
the CUDA-generated horizons with the CPU evaluation.

Defer a general pyramid-bound refinement experiment. The earlier
[hidden-crest cases](numba-horizon-interval-refinement-experiment.md) still
demonstrate a traversal error worth investigating if it materially affects
other products or time grids. On this lighting grid, terminal-only sampling
gave little gain and the fixed 40 m combination clears both targets without
wider interval refinement.

## Reproduction

The commands use the same local SPICE kernels and saved audit evidence. Outputs below are the raw inputs to this report's weighted summaries.

```bash
NUMBA_NUM_THREADS=12 OPENBLAS_NUM_THREADS=1 .venv/bin/python \
  scripts/numba_horizon/experiment_lighting_candidates.py --output /tmp/lighting-candidates.json
NUMBA_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 .venv/bin/python \
  scripts/numba_horizon/experiment_lighting_candidates.py --group pilot --output /tmp/lighting-pilot.json
NUMBA_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 .venv/bin/python \
  scripts/numba_horizon/diagnose_lighting_failure_rays.py --baseline stored --output /tmp/lighting-stored-rays.json
NUMBA_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 .venv/bin/python \
  scripts/numba_horizon/diagnose_lighting_failure_rays.py --baseline current --output /tmp/lighting-current-rays.json
NUMBA_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 .venv/bin/python \
  scripts/numba_horizon/replay_lighting_candidate_products.py --output /tmp/lighting-candidate-products.json
```

To reproduce the independent confirmation, use the same audit SPICE meta
kernel and generate a new audit directory with the following commands. The
confirmation reports the fixed 40 m combination and its two baselines.

```bash
.venv/bin/python scripts/numba_horizon/audit_lighting_accuracy.py \
  --sample-size 120 --minimum-stratum 12 --pilot-per-stratum 1 --seed 20261128 \
  --output /tmp/lunarscout-lighting-confirmation-120
.venv/bin/python scripts/numba_horizon/audit_lighting_target_rays.py \
  /tmp/lunarscout-lighting-confirmation-120/pilot.json \
  --output /tmp/lunarscout-lighting-confirmation-120/fitted.json
.venv/bin/python scripts/numba_horizon/report_lighting_accuracy.py \
  /tmp/lunarscout-lighting-confirmation-120 \
  --output /tmp/lunarscout-lighting-confirmation-120/audit
.venv/bin/python scripts/numba_horizon/experiment_lighting_candidates.py \
  --audit /tmp/lunarscout-lighting-confirmation-120/audit --output /tmp/confirmation-sun.json
.venv/bin/python scripts/numba_horizon/replay_lighting_candidate_products.py \
  --audit /tmp/lunarscout-lighting-confirmation-120/audit --output /tmp/confirmation-products.json
```

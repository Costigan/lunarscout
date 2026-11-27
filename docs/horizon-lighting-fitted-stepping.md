# Fitted-ray stepping and south-polar lighting

Terminal sampling alone left the weighted sensitive-hour failure rate at
7.81%. Slope-adaptive stepping with backward and terminal refinement reduced
it to 3.69% at 1.111 times the baseline logical reads. The existing 40 m
direct-prefix candidate remains the candidate to benchmark. It had a lower
error rate and fewer estimated reads on the same independent sample.

The replay uses **120 stratified probability-sampled pixels**, all 1,440
horizon bins, and **35,064 two-hour observations per pixel** from January
2024 through December 2031. The outcomes cover 11,520 lander pixel-months and
8,352 slope-eligible hibernation pixel-months before weighting. The same
normalized 20 m primary and 118 m outer DEMs, production fitted subpatch rays,
horizon quantization, Sun and Earth vectors, and monthly reducers are used
for each policy. The running maximum carries across DEM passes. Weighted
intervals resample whole pixels within strata. Sensitive hours are determined
for each policy and the reference together.

| Policy | Sun relative failures, all times | Sun failures over 5 percentage points, sensitive times | Earth bit errors | Lander monthly duration errors | Hibernation byte errors | Logical reads |
|---|---:|---:|---:|---:|---:|---:|
| Current CPU hierarchy | 0.439% | 7.81% (95% interval 5.07–10.88%) | 0.0199% | 8.29% | 2.43% | 1.000× |
| Terminal sampling | 0.439% | 7.81% (5.07–10.88%) | 0.0199% | 8.29% | 2.43% | 1.0002× |
| Adaptive plus terminal | 0.220% | 3.69% (1.82–6.16%) | 0.0126% | 5.13% | 0.982% | 1.111× |
| Direct 40 m prefix, crossings to 2 km, outermost fallback¹ | 0.088% | 0.012% (0.000–0.032%) | 0.00185% | 0.749% | 0.249% | 1.032× |

¹ From the retained independent candidate confirmation. Its logical reads
include estimated work for direct sampling. Logical reads are CPU work
proxies. Device timings remain pending.

All three fitted stepping policies disagreed with the reference at 34
sampled pixel-months for each of the 48 h and 72 h battery cutoffs. Weighting
gives about 0.0022% disagreement for the baseline and terminal policies and
0.0187% for adaptive plus terminal, with broad overlapping intervals.
Adaptive sampling lowered ordinary Sun, Earth, and duration errors while
leaving uncertainty about rare cutoff decisions. The direct-prefix
confirmation observed zero sampled cutoff disagreements. Spatial seed,
flood, and chain products are outside this pixel-level replay.

The adaptive comparison reuses the 0.1° trigger and the distance-based cap
with a 0.5 m minimum, and samples backward only between consecutive
level-0 steps. The fitted terminal policy subdivides the remaining sampled
interval and includes its endpoint where the DEM has bilinear support.
It uses the existing fitted-replay terminal treatment, which does not add
exact grid-crossing samples. The 95% lower bound on sensitive-hour pass rate
for adaptive plus terminal is 93.84%, below the 95% target.

## Named fitted rays

| (Row, column) / bin | Current and terminal (deg) | Adaptive + terminal (deg) | Dense fitted (deg) | Direct reference (deg) | Adaptive limiting DEM and range |
|---|---:|---:|---:|---:|---|
| (125, 20429) / 1363 | 14.181 | 18.630 | 18.700 | 18.662 | Primary, 218.3 m |
| (1024, 30144) / 1254 | 17.126 | 20.365 | 20.419 | 20.394 | Primary, 217.3 m |
| (8174, 30309) / 1212 | 8.718 | 12.445 | 12.594 | 12.571 | Primary, 140.4 m |
| (9635, 30335) / 445 | −7.581 | −7.581 | −7.581 | 7.342 | Outer, 418.3 km |

The three steep primary crests were within ordinary sampled advances.
Adaptive stepping recovered most of each underestimate. The last-column
primary fit starts outside bilinear support and contributes no samples,
leaving the outer DEM as the only contributor. Fitted parameter intervals
had zero planned gap or overlap at all four handoffs. This does not certify
actual coverage. The third ray left primary bilinear support about 142 m
before the planned handoff, as measured by the last supported point on the
0.25 m grid. The per-ray evidence retains interval endpoints, dense results
through 0.0625 m on the three supported primary rays, per-pass reads,
signed errors and end status. The final halving changed the supported
primary maxima by up to 0.0151°, so these are sampled comparisons.

[Independent candidate confirmation](horizon-lighting-candidate-results.md#independent-120-pixel-cpu-confirmation) ·
[Per-site fitted stepping evidence](horizon-lighting-fitted-stepping-evidence.json.gz)

## Reproduce the replay

Use the SPICE meta kernel and the audit bundle recorded in the confirmation
run. The seed passed to the audit CLI is 20261128, which gives main sample
seed 20261129.

```bash
export LUNARSCOUT_SPICE_META_KERNEL=/path/to/audit.tm
.venv/bin/python scripts/numba_horizon/replay_lighting_candidate_products.py \
  --audit /tmp/lunarscout-lighting-confirmation-120/audit --stepping-only \
  --output /tmp/lunarscout-adaptive-comparison.json
.venv/bin/python scripts/numba_horizon/audit_lighting_target_rays.py \
  /tmp/lunarscout-lighting-confirmation-120/pilot.json --compare-stepping \
  --output /tmp/lunarscout-adaptive-target-rays.json
```

The focused CPU checks passed with 39 passed and 2 skipped. The ordinary
offscreen CPU suite passed with 3,623 passed and 81 skipped.

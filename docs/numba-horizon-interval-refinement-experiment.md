# CPU terminal-interval and bound-triggered refinement

Run: 2026-11-08. Follow-up to [distance caps and backward refinement](numba-horizon-step-cap-experiment.md). Production files and GPU kernels are unchanged. The earlier experiment and its artifacts are preserved.

## Experimental controls

- The same 288 rays: 24 directions from three observer pixels in each of two synthetic and two real terrain patches. Same ray extents, observer elevations, bilinear terrain, and spherical model as the preceding experiment.
- Real 20 m DEM windows: smoother column/row 19744/19744 and rugged 29824/7918, each 512 x 512. Declared scale 0.5 and offset 1737400 m are normalized through the existing Lunarscout loader helper before analysis. Synthetic grids are 257 x 257 at 30 m.
- Original baseline, distance cap k=0.005, and endpoint-triggered adaptive policy remain controls. New variants are additive refinements of those sample sets; they do not remove previous maxima.
- Terminal variants start at EACH policy's own last forward sample, sample the remaining interval at max(0.5 m, 0.005 * starting distance), include every crossed grid line and the exact terminal point, and update the horizon. Evaluation runs backward from the endpoint.
- Bound variants replay the frozen baseline schedule. Each interval first observes its far endpoint, then inspects and refines backward using only the maximum seen up to that interval (no look-ahead to later baseline samples). They include the terminal interval and endpoint.
- Each interval is enclosed by its straight-ray endpoint rectangle. For each covered bilinear cell, the height bound is the maximum interpolated height at the corners of the rectangle clipped to that cell. This tightens with subdivision, unlike a fixed maximum over nearby DEM nodes.
- The constant-height spherical slope maximum is evaluated at the interval ends and, for terrain below the observer, at the clamped stationary chord sqrt(2 * (R + observer) * (observer - height)). This is derived from the spherical slope formula rather than reusing the approximate production hierarchy bound.
- Refine if that slope bound exceeds the running maximum by the configured angular tolerance (0.005 or 0.05 degrees). Split at an interior grid crossing nearest the midpoint when available, otherwise at the midpoint. Stop at 5 cm or depth 24 and record any still-unresolved bound. Sample and bound-evaluation guards prevent unbounded work.
- Unresolved counts below are leaf bounds that remain above the FINAL horizon plus tolerance. Floor-limited visits before later horizon improvements are recorded separately in JSON.

## Accuracy and cost

Errors are absolute differences against an enriched, sampled float64 reference: 0.05 m spacing plus grid crossings and the exact endpoint. A 0.1 m run checks sensitivity. This is not a certified exact maximum: an oblique bilinear cell can have an interior angular maximum between reference samples. The largest observed halving change is 0.000003775 degrees.

Costs are relative to the original baseline for each patch. Ray samples include all extra terminal/refinement evaluations. Logical node reads count four nodes per ray sample PLUS all node reads for bounds. They are neither physical GPU memory transactions nor runtime estimates; no GPU run occurred. Bound-surface evaluations and bound calls are also retained in JSON.

| Terrain (72 rays each) | Policy | Mean error (deg) | Maximum error (deg) | Max underestimate (deg) | Ray samples | Logical node reads |
|---|---|---:|---:|---:|---:|---:|
| synthetic_smooth | baseline | 0.001336 | 0.010683 | 0.010683 | 1.000x | 1.000x |
| synthetic_smooth | terminal_baseline | 0.000012 | 0.000078 | 0.000078 | 1.018x | 1.018x |
| synthetic_smooth | cap_0.005 | 0.000154 | 0.001237 | 0.001237 | 8.251x | 8.251x |
| synthetic_smooth | terminal_cap_0.005 | 0.000004 | 0.000047 | 0.000022 | 8.261x | 8.261x |
| synthetic_smooth | adaptive_0.005 | 0.000154 | 0.001237 | 0.001237 | 8.091x | 8.091x |
| synthetic_smooth | terminal_adaptive_0.005 | 0.000004 | 0.000047 | 0.000022 | 8.103x | 8.103x |
| synthetic_smooth | interval_bound_0.005 | 0.000001 | 0.000047 | 0.000018 | 8.569x | 27.755x |
| synthetic_smooth | interval_bound_0.05 | 0.000011 | 0.000078 | 0.000078 | 1.752x | 5.873x |
| synthetic_rugged | baseline | 0.338864 | 4.355129 | 4.355129 | 1.000x | 1.000x |
| synthetic_rugged | terminal_baseline | 0.338243 | 4.355129 | 4.355129 | 1.018x | 1.018x |
| synthetic_rugged | cap_0.005 | 0.015566 | 0.145688 | 0.145688 | 8.251x | 8.251x |
| synthetic_rugged | terminal_cap_0.005 | 0.015566 | 0.145688 | 0.145688 | 8.261x | 8.261x |
| synthetic_rugged | adaptive_0.005 | 0.016339 | 0.145679 | 0.145679 | 2.028x | 2.028x |
| synthetic_rugged | terminal_adaptive_0.005 | 0.016339 | 0.145679 | 0.145679 | 2.044x | 2.044x |
| synthetic_rugged | interval_bound_0.005 | 0.000610 | 0.006775 | 0.006775 | 3.720x | 11.792x |
| synthetic_rugged | interval_bound_0.05 | 0.001583 | 0.034042 | 0.034042 | 2.825x | 9.048x |
| real_smooth | baseline | 0.018821 | 0.346354 | 0.346354 | 1.000x | 1.000x |
| real_smooth | terminal_baseline | 0.018758 | 0.346354 | 0.346354 | 1.006x | 1.006x |
| real_smooth | cap_0.005 | 0.002201 | 0.030729 | 0.030729 | 4.210x | 4.210x |
| real_smooth | terminal_cap_0.005 | 0.002171 | 0.030729 | 0.030729 | 4.217x | 4.217x |
| real_smooth | adaptive_0.005 | 0.002334 | 0.030729 | 0.030729 | 2.190x | 2.190x |
| real_smooth | terminal_adaptive_0.005 | 0.002234 | 0.030729 | 0.030729 | 2.196x | 2.196x |
| real_smooth | interval_bound_0.005 | 0.000336 | 0.015777 | 0.001918 | 3.435x | 11.078x |
| real_smooth | interval_bound_0.05 | 0.000852 | 0.015777 | 0.008198 | 2.117x | 7.011x |
| real_rugged | baseline | 0.037527 | 0.171807 | 0.171807 | 1.000x | 1.000x |
| real_rugged | terminal_baseline | 0.018571 | 0.171807 | 0.171807 | 1.006x | 1.006x |
| real_rugged | cap_0.005 | 0.024173 | 0.162752 | 0.162752 | 4.210x | 4.210x |
| real_rugged | terminal_cap_0.005 | 0.001923 | 0.011981 | 0.010286 | 4.217x | 4.217x |
| real_rugged | adaptive_0.005 | 0.021856 | 0.167313 | 0.167313 | 1.814x | 1.814x |
| real_rugged | terminal_adaptive_0.005 | 0.001559 | 0.011981 | 0.009375 | 1.820x | 1.820x |
| real_rugged | interval_bound_0.005 | 0.000476 | 0.011981 | 0.001212 | 6.003x | 19.156x |
| real_rugged | interval_bound_0.05 | 0.000499 | 0.011981 | 0.001212 | 3.614x | 11.694x |

## Limits of the bound targets

| Terrain | Target (deg) | Rays with unresolved bounds | Unresolved leaf intervals | Largest remaining bound gap (deg) |
|---|---:|---:|---:|---:|
| synthetic_smooth | 0.005 | 6 | 666 | 0.033302 |
| synthetic_smooth | 0.05 | 0 | 0 | 0.000000 |
| synthetic_rugged | 0.005 | 35 | 4867 | 0.814249 |
| synthetic_rugged | 0.05 | 26 | 1780 | 0.814249 |
| real_smooth | 0.005 | 7 | 3503 | 0.552361 |
| real_smooth | 0.05 | 7 | 1325 | 0.552361 |
| real_rugged | 0.005 | 28 | 4479 | 0.896385 |
| real_rugged | 0.05 | 17 | 2392 | 0.896385 |

Good measured agreement does not imply that the requested bound tolerance was achieved. Near-field intervals can hit the 5 cm floor while the rectangle/height/range bound remains loose. The 0.005-degree target also has an observed synthetic-rugged underestimate of about 0.0068 degrees. These are experimental controls, not guaranteed error limits.

Coarse samples retain the original float32 arithmetic; new samples and bounds use float64. The remaining worst real errors for the tight bound policy are inherited coarse-sample overestimates (about 0.01578 degrees on the smoother patch and 0.01198 degrees on the rugged patch). A maximum-only refinement cannot undo an earlier overestimate. A float32 production port would need its own validation. The one-ULP bound nudge does not constitute an outward-rounded floating-point proof.

Invalid bilinear cells are skipped under the existing any-invalid-corner rule, with diagnostics. `coverage_gap_checks` counts invalid samples or cells inspected in an enclosing rectangle, including possible off-ray cells. It does not certify terrain coverage. No invalid cells occurred in the measured patches.

## Hidden peaks and terminal stress cases

The original distant hidden-peak case has a known peak angle of 0.484190465 degrees. Endpoint-triggered adaptive stepping and terminal-only additions still miss it. Both interval-bound targets recover it: they inspect terrain within the preceding coarse intervals, not only promising endpoint slopes.

| Hidden-peak policy | Angle (deg) | Ray samples | Logical node reads |
|---|---:|---:|---:|
| baseline | -0.000016489 | 1776 | 7104 |
| terminal_baseline | -0.000016489 | 1780 | 7120 |
| cap_0.005 | -0.000016489 | 2504 | 10016 |
| terminal_cap_0.005 | -0.000016489 | 2506 | 10024 |
| adaptive_0.005 | -0.000016489 | 2504 | 10016 |
| terminal_adaptive_0.005 | -0.000016489 | 2506 | 10024 |
| interval_bound_0.005 | 0.484190465 | 1780 | 28280 |
| interval_bound_0.05 | 0.484190465 | 1780 | 28280 |

Focused tests additionally place a peak exactly at a terminal endpoint and a different peak inside the final unsampled interval, where the endpoint is lower. They check negative-horizon stationary bounds, diagonal bilinear interior peaks, invalid/all-invalid terrain, node-read accounting, and input restrictions.

## Decision guidance

1. Terminal-interval handling is the strongest inexpensive improvement. On the rugged real patch, adding it to adaptive stepping reduces mean error from 0.021856 to 0.001559 degrees and maximum error from 0.167313 to 0.011981 degrees. It adds 105 samples across 72 rays: about 0.35% relative to the adaptive policy. The smoother patch changes little, as expected from its few endpoint-limited rays.
2. Full interval inspection addresses the hidden-peak failure, but bound overhead matters. The tight bound policy needs about 6.00x baseline ray samples and 19.16x logical node reads on rugged real terrain, versus 1.82x for adaptive plus terminal sampling. Counting only ray samples would hide most of that work.
3. The 0.05-degree bound target gives nearly the same measured real-terrain accuracy at lower cost (rugged node reads about 11.69x). It permits larger errors in the synthetic rugged case (maximum about 0.034 degrees versus 0.0068 degrees for the tighter target). Neither target is certified because some floor-limited bounds remain unresolved.
4. Keep the production kernel unchanged. The next useful integration experiment is terminal handling in the CPU hierarchy oracle, followed by reuse of the maximum-height pyramid to avoid rescanning every interval rectangle. Before advertising an accuracy mode, address near-field bound tightness/minimum spacing and float32 coarse-sample overestimates. Actual GPU timing is still needed to price any eventual production change.

## Reproduction

```bash
.venv/bin/python scripts/numba_horizon/experiment_interval_refinement.py \
  --real-path /d/viper/maps/lola/ldem_80s_20m.clipped.tif
.venv/bin/python -m pytest tests/test_numba_horizon_interval_refinement.py -q
```

Omit `--real-path` for synthetic-only work. The real path is local and must identify the same 30336 x 30336 DEM for the hard-coded crop coordinates to be meaningful. JSON stores all per-ray outputs, counts, reference sensitivity and both experiment-script SHA-256 values. Output is staged before replacement.

## Verification

Final focused verification: 24 passed in 4.00 seconds (10 new interval tests, 7 preceding-experiment tests, and 7 hierarchy tests). The complete existing ordinary suite, started before the new tests were collected, passed with `QT_QPA_PLATFORM=offscreen`: 3581 passed, 81 skipped, 826 warnings in 725.96 seconds. The new tests are covered by the final focused run. Both script hashes match the JSON, and all 864 preceding-experiment control angles and sample counts match. `git diff --check` and new-file whitespace checks pass. No GPU work was performed.

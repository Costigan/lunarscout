# CPU hierarchy integration of terminal sampling

Run: 2026-11-08. Follow-up to [interval refinement](numba-horizon-interval-refinement-experiment.md). Production code, GPU kernels and earlier experiment artifacts remain unchanged.

## Scope and method

- The same 288 straight projected rays, terrain arrays and observer positions as the previous experiments: 72 rays each on synthetic smooth/rugged 30 m terrain and real smoother/rugged 20 m windows. Real DEM scale/offset normalization is reused unchanged.
- This experiment executes the actual diagnostic CPU hierarchy oracle, including its maximum-height pyramid, descent, block culling, nodata skips and current bound formulas. An asserted in-memory hook changes only experimental stepping and terminal treatment. The baseline trace is tested for exact array equality against the unmodified oracle.
- Controls: baseline; baseline plus exact endpoint; baseline plus terminal interval; distance cap k=0.005; cap plus terminal; endpoint-triggered adaptive stepping; adaptive plus terminal. The adaptive near-horizon threshold remains 0.1 degree and the distance cap retains its 0.5 m floor.
- The final traversal ADVANCE determines the terminal suffix. After a level-0 sample would step past the end, sample its remaining interval at the distance cap, every crossed grid line and the exact endpoint. After a cull or nodata skip would cross the end, perform only the endpoint guard. A cull occurring exactly at the end also receives that guard. Do not restart a long suffix from the last terrain sample across intervening skipped blocks.
- Adaptive backward sampling is permitted only between consecutive level-0 sample advances. Any intervening cull, nodata or out-of-bounds action clears that history. Refinement raises the running maximum immediately, so later hierarchy decisions use the updated value; this is not frozen-schedule replay.
- The terminal treatment retains existing culling decisions. It does not claim to validate the old hierarchy bound formulas or recover obstacles skipped in earlier sampling intervals. The rectangle-bound refinement policy from the preceding experiment is NOT integrated here.
- All benchmark ray endpoints lie inside valid bilinear coverage. Unsupported curved/fitted rays and out-of-coverage endpoints are rejected. Full fitted/subpatch geometry and multi-DEM transitions remain untested.
- Main hierarchy calculations retain their float32 arithmetic. Added backward and terminal samples use float64 as in the preceding prototype; precision is therefore another consideration for any later GPU port.

## Accuracy and logical work

Errors below are sampled-reference comparisons, not certified error bounds. The independent reference uses float64 bilinear/spherical calculations at 0.05 m plus grid crossings/endpoints, with a 0.1 m sensitivity check. Maximum halving difference: 0.000003775 degrees.

Ratios in this report use the HIERARCHY baseline for each patch. They cannot be compared directly with ratios from the earlier level-0-only reports. Samples count every bilinear lookup, including invalid and auxiliary samples. Logical reads count four nodes per sample plus each actual pyramid-bound cell access, including descent and cull visits. An instrumented test checks the trace-derived read totals against actual `_cell` calls. Common pyramid construction is excluded. These are neither GPU runtime nor physical memory-traffic measurements.

| Terrain | Policy | Mean error (deg) | Maximum error (deg) | Samples / hierarchy baseline | Logical reads / hierarchy baseline |
|---|---|---:|---:|---:|---:|
| synthetic_smooth | baseline | 0.001336 | 0.010683 | 1.000x | 1.000x |
| synthetic_smooth | endpoint | 0.000012 | 0.000078 | 1.011x | 1.005x |
| synthetic_smooth | terminal | 0.000012 | 0.000078 | 1.016x | 1.007x |
| synthetic_smooth | cap | 0.000154 | 0.001237 | 9.132x | 8.423x |
| synthetic_smooth | cap_terminal | 0.000004 | 0.000047 | 9.143x | 8.428x |
| synthetic_smooth | adaptive | 0.000154 | 0.001237 | 9.132x | 8.423x |
| synthetic_smooth | adaptive_terminal | 0.000004 | 0.000047 | 9.143x | 8.428x |
| synthetic_rugged | baseline | 0.322104 | 4.355129 | 1.000x | 1.000x |
| synthetic_rugged | endpoint | 0.321154 | 4.355129 | 1.061x | 1.007x |
| synthetic_rugged | terminal | 0.320752 | 4.355129 | 1.064x | 1.008x |
| synthetic_rugged | cap | 0.014747 | 0.145688 | 17.730x | 5.135x |
| synthetic_rugged | cap_terminal | 0.014747 | 0.145688 | 17.790x | 5.142x |
| synthetic_rugged | adaptive | 0.014917 | 0.145679 | 7.524x | 2.394x |
| synthetic_rugged | adaptive_terminal | 0.014917 | 0.145679 | 7.585x | 2.401x |
| real_smooth | baseline | 0.019624 | 0.346354 | 1.000x | 1.000x |
| real_smooth | endpoint | 0.019556 | 0.346354 | 1.030x | 1.003x |
| real_smooth | terminal | 0.019556 | 0.346354 | 1.030x | 1.003x |
| real_smooth | cap | 0.002083 | 0.030729 | 12.198x | 3.621x |
| real_smooth | cap_terminal | 0.002014 | 0.030729 | 12.227x | 3.624x |
| real_smooth | adaptive | 0.002268 | 0.030729 | 8.863x | 2.779x |
| real_smooth | adaptive_terminal | 0.002199 | 0.030729 | 8.893x | 2.783x |
| real_rugged | baseline | 0.039330 | 0.171807 | 1.000x | 1.000x |
| real_rugged | endpoint | 0.019695 | 0.171807 | 1.015x | 1.003x |
| real_rugged | terminal | 0.019695 | 0.171807 | 1.018x | 1.004x |
| real_rugged | cap | 0.019670 | 0.139305 | 7.521x | 3.729x |
| real_rugged | cap_terminal | 0.001921 | 0.011981 | 7.540x | 3.733x |
| real_rugged | adaptive | 0.018530 | 0.143595 | 3.810x | 2.133x |
| real_rugged | adaptive_terminal | 0.001638 | 0.011981 | 3.828x | 2.137x |

## Terminal work with culling

| Terrain | Policy | Extra terminal samples | Terminal after sample advance | Terminal after cull |
|---|---|---:|---:|---:|
| synthetic_smooth | terminal | 106 | 40 | 32 |
| synthetic_smooth | adaptive_terminal | 74 | 40 | 32 |
| synthetic_rugged | terminal | 76 | 2 | 70 |
| synthetic_rugged | adaptive_terminal | 73 | 2 | 70 |
| real_smooth | terminal | 72 | 1 | 71 |
| real_smooth | adaptive_terminal | 72 | 1 | 71 |
| real_rugged | terminal | 87 | 27 | 45 |
| real_rugged | adaptive_terminal | 84 | 27 | 45 |

## Targeted stress cases

| Case | Sampled reference (deg) | Hierarchy baseline (deg) | Endpoint guard (deg) | Terminal interval (deg) |
|---|---:|---:|---:|---:|
| hidden_peak | 0.484190465 | -0.000016489 | -0.000016489 | 0.484190465 |
| midrange_hidden_peak | 0.919350689 | -0.000016489 | -0.000016489 | -0.000016489 |
| terminal_interior_peak | 0.481000283 | -0.000016489 | 0.072550723 | 0.481000283 |
| flat_culled | -0.000016489 | -0.000016489 | -0.000016489 | -0.000016489 |

The earlier 69.92 km hidden peak falls into the final unsampled interval under the hierarchy's changed traversal phase, so terminal sampling now recovers it. That is not a general solution: the same shape moved to 59.98 km remains completely missed (reference about 0.91935 degrees). The terminal-interior case at 70 km is also decisive: the endpoint alone reports about 0.07255 degrees, while interval sampling recovers about 0.48100 degrees.

The flat long-ray test ends in a culled block. Its terminal policy performs one endpoint sample rather than restarting from the last level-0 sample tens of kilometres earlier. All-invalid/nodata tests terminate with invalid horizons and explicit diagnostics; invalid terrain is not interpreted as known clear sky.

## Findings

1. Terminal treatment remains inexpensive with hierarchy skipping active. On rugged real terrain, adding it to adaptive stepping lowers mean error from 0.018530 to 0.001638 degrees and maximum error from 0.143595 to 0.011981 degrees. It adds 84 bilinear samples across 72 rays: 0.47% more samples and 0.17% more logical reads than adaptive alone.
2. Adaptive plus terminal remains more economical than the distance cap plus terminal on these real windows. Rugged logical-read ratios are 2.137x and 3.733x respectively, with similar mean error (0.001638 versus 0.001921 degrees). On smoother real terrain the ratios are 2.783x and 3.624x, with means 0.002199 and 0.002014 degrees.
3. Endpoint-only and full terminal sampling happen to give the same real-patch horizon results for the baseline in this sample set. The synthetic interior-tail crest demonstrates why endpoint-only is not sufficient in general.
4. Hierarchy skipping changes both sampling phase and the cost baseline. It reduces rugged-real baseline bilinear lookups from 16320 in the level-0-only control to 4719 here, while incurring pyramid-bound reads. Consequently the larger sample ratios here do not imply proportionally larger runtime.
5. Terminal sampling alone does not solve nearby crests or midrange hidden peaks. Synthetic rugged maximum error remains 4.355 degrees without finer stepping, and about 0.146 degrees with the tested adaptive/cap policies. The new terminal work is not an accuracy guarantee.
6. No production change is justified solely by these straight-ray tests. The next validation should use actual fitted/subpatch rays, the previously identified failing real-terrain rays, and outer-DEM transitions. Any GPU timing should follow that CPU validation. Interval-bound refinement still needs more efficient pyramid-based queries before it is an economical general replacement.

## Reproduction

```bash
.venv/bin/python scripts/numba_horizon/experiment_hierarchy_terminal.py \
  --real-path /d/viper/maps/lola/ldem_80s_20m.clipped.tif
.venv/bin/python -m pytest tests/test_numba_horizon_hierarchy_terminal.py -q
```

Omit `--real-path` for synthetic-only runs. The local real input must identify the same 30336 x 30336 DEM for the retained crop coordinates to be meaningful. JSON records per-ray results, action/read counters, the level-0 controls, stress cases, input metadata and SHA-256 values for all three experiment scripts plus the hierarchy oracle. Output uses a staging file.

## Verification

Final focused verification: 35 passed in 4.44 seconds, including all 11 new hierarchy-terminal tests. The complete existing ordinary CPU suite, collected before the new tests were created, passed with `QT_QPA_PLATFORM=offscreen`: 3591 passed, 81 skipped, 826 warnings in 734.51 seconds. The new tests are covered by the final focused run. All four source hashes and all 288 earlier level-0 control angles/counts match. `git diff --check` and new-file whitespace checks are clean. No GPU work occurred.

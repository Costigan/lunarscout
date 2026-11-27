# CPU horizon stepping prototype

Run: 2026-11-08. Production code and CUDA kernels are unchanged.

## Method

- 288 rays: 24 directions from three observer pixels on each of four terrain patches.
- Synthetic smooth and rugged 257 x 257 grids at 30 m; two real 512 x 512 windows from the local 20 m DEM. Deterministic synthetic seed: 20261108.
- Real smoother window: column/row 19744/19744; rugged window: 29824/7918. Adjacent-pixel gradient p95: 0.15 and 0.525 respectively. These labels describe relative roughness, not guaranteed horizon complexity.
- Real windows use the declared band scale (0.5) and offset (1737400 m), followed by radius-from-centre removal through Lunarscout's existing normalization routine. Raw integer samples are not treated as metres.
- Straight projected rays with the same spherical slope calculation, bilinear terrain and observer position for every variant. Observer height is zero above the chosen DEM node.
- The baseline executes the existing CPU adaptive level-0 oracle. An asserted in-memory hook changes only the step and optional backward samples. Baseline parity is tested exactly.
- Distance cap: min(existing step, max(0.5 m, k * distance)), with k = 0.002, 0.005, 0.01. This caps the final step, overriding the existing floor.
- Adaptive: k = 0.005; use the cap when the sampled slope is within 0.1 degree of the previous running maximum or exceeds it. Refine the preceding interval backward at the nearer endpoint's cap spacing, then resume forward. Otherwise use the existing step. Every extra lookup is counted. No certified interval bound is used.
- Reference: independent vectorized float64 bilinear and spherical calculations at 0.1 m and 0.05 m, enriched with every grid crossing and the exact ray endpoint. Grid crossings avoid false convergence when both uniform grids miss a narrow crest. Errors below use the finer reference.
- Cost is total bilinear lookups / baseline lookups, including backward samples. This is NOT a production runtime ratio: hierarchy skipping, fitted/subpatch geometry, GPU divergence, transfers and output are absent.
- Each ray stops at the same fixed range inside its crop. Interior-only results exclude rays whose reference maximum is within one source pixel of that endpoint. Full results retain those rays.

## All rays

| Terrain (72 rays each) | Policy | Mean absolute error (deg) | P95 (deg) | Maximum (deg) | Lookups / baseline |
|---|---|---:|---:|---:|---:|
| synthetic_smooth | baseline | 0.001336 | 0.009724 | 0.010683 | 1.00x |
| synthetic_smooth | cap_0.002 | 0.000302 | 0.001982 | 0.002170 | 16.30x |
| synthetic_smooth | cap_0.005 | 0.000154 | 0.001135 | 0.001237 | 8.25x |
| synthetic_smooth | cap_0.01 | 0.000667 | 0.003922 | 0.005882 | 4.78x |
| synthetic_smooth | adaptive_0.005 | 0.000154 | 0.001135 | 0.001237 | 8.09x |
| synthetic_rugged | baseline | 0.338864 | 1.735409 | 4.355129 | 1.00x |
| synthetic_rugged | cap_0.002 | 0.009110 | 0.038482 | 0.145688 | 16.30x |
| synthetic_rugged | cap_0.005 | 0.015566 | 0.063986 | 0.145688 | 8.25x |
| synthetic_rugged | cap_0.01 | 0.019708 | 0.083974 | 0.150388 | 4.78x |
| synthetic_rugged | adaptive_0.005 | 0.016339 | 0.076437 | 0.145679 | 2.03x |
| real_smooth | baseline | 0.018821 | 0.064023 | 0.346354 | 1.00x |
| real_smooth | cap_0.002 | 0.001590 | 0.005235 | 0.030729 | 8.49x |
| real_smooth | cap_0.005 | 0.002201 | 0.006563 | 0.030729 | 4.21x |
| real_smooth | cap_0.01 | 0.003358 | 0.014437 | 0.030729 | 2.58x |
| real_smooth | adaptive_0.005 | 0.002334 | 0.007459 | 0.030729 | 2.19x |
| real_rugged | baseline | 0.037527 | 0.117023 | 0.171807 | 1.00x |
| real_rugged | cap_0.002 | 0.010811 | 0.035821 | 0.052104 | 8.49x |
| real_rugged | cap_0.005 | 0.024173 | 0.144161 | 0.162752 | 4.21x |
| real_rugged | cap_0.01 | 0.029667 | 0.164357 | 0.186546 | 2.58x |
| real_rugged | adaptive_0.005 | 0.021856 | 0.123048 | 0.167313 | 1.81x |

## Interior maxima only

| Terrain | Rays | Policy | Mean absolute error (deg) | Maximum (deg) |
|---|---:|---|---:|---:|
| synthetic_smooth | 41 | baseline | 0.000021 | 0.000078 |
| synthetic_smooth | 41 | cap_0.002 | 0.000004 | 0.000047 |
| synthetic_smooth | 41 | cap_0.005 | 0.000007 | 0.000047 |
| synthetic_smooth | 41 | cap_0.01 | 0.000012 | 0.000051 |
| synthetic_smooth | 41 | adaptive_0.005 | 0.000007 | 0.000047 |
| synthetic_rugged | 71 | baseline | 0.342990 | 4.355129 |
| synthetic_rugged | 71 | cap_0.002 | 0.009238 | 0.145688 |
| synthetic_rugged | 71 | cap_0.005 | 0.015784 | 0.145688 |
| synthetic_rugged | 71 | cap_0.01 | 0.019686 | 0.150388 |
| synthetic_rugged | 71 | adaptive_0.005 | 0.016544 | 0.145679 |
| real_smooth | 71 | baseline | 0.019022 | 0.346354 |
| real_smooth | 71 | cap_0.002 | 0.001585 | 0.030729 |
| real_smooth | 71 | cap_0.005 | 0.002202 | 0.030729 |
| real_smooth | 71 | cap_0.01 | 0.003363 | 0.030729 |
| real_smooth | 71 | adaptive_0.005 | 0.002266 | 0.030729 |
| real_rugged | 46 | baseline | 0.029068 | 0.171807 |
| real_rugged | 46 | cap_0.002 | 0.002331 | 0.011981 |
| real_rugged | 46 | cap_0.005 | 0.003011 | 0.011981 |
| real_rugged | 46 | cap_0.01 | 0.004270 | 0.030789 |
| real_rugged | 46 | adaptive_0.005 | 0.002441 | 0.011981 |

## Reference convergence

| Terrain | Maximum change when reference spacing is halved (deg) |
|---|---:|
| synthetic_smooth | 0.000000000 |
| synthetic_rugged | 0.000003775 |
| real_smooth | 0.000000212 |
| real_rugged | 0.000000655 |

Convergence is relative to the selected bilinear surface and shared ray geometry. It does not establish accuracy against actual lunar terrain. Single-precision production sampling also contributes to differences from this float64 reference.

## Interpretation

1. Both policies reduce mean error. Adaptive refinement is cheaper than the same k=0.005 cap on both real windows and the synthetic rugged patch, with broadly similar mean accuracy. It has no substantial cost advantage on smooth synthetic terrain because much of that terrain stays near the running maximum.
2. A moderate cap is not monotonically better for every ray. On the real rugged crop its worst error improves only from about 0.172 to 0.163 degrees; the corresponding worst interior-only error improves from 0.172 to 0.012 degrees. The aggregate maximum is dominated by rays rising toward the range endpoint, where changed step phase changes the last sampled point. An explicit terminal-interval treatment should be evaluated separately before production integration.
3. Tightening k from 0.005 to 0.002 improves the real rugged all-ray maximum to about 0.052 degrees, but costs 8.49x baseline level-0 lookups. It does not eliminate the common 0.5 m floor: the rugged synthetic maximum remains about 0.146 degrees. A tighter near-field target needs a smaller floor or crest-aware evaluation.
4. The adaptive heuristic is not reliable for completely hidden peaks. The separate 69.92 km, one-node stress case gives a known peak angle about 0.484 degrees while the adaptive policy reports approximately zero. Neither endpoint becomes promising. The tested k=0.005 distance cap also misses it despite extra samples earlier along the ray; at the peak distance its cap is larger than the existing step. This is a deliberate far-field failure case, not part of the 288-ray near-field statistics.
5. No universal distance cutoff is established by this experiment. These patches are limited in range and site diversity. The three previously documented failing real-terrain rays were not reproduced here; these are stratified crop experiments, not a rerun of the full fitted production pipeline.

Using a 0.005 degree change threshold, adaptive refinement improves 33 and worsens 1 of the 72 smoother real rays; it improves 35 and worsens 11 of the 72 rugged real rays. Remaining rays change by at most that threshold. These counts include endpoint-limited rays: lower mean error is not a per-ray guarantee.

## Recommendation

Keep the production kernel unchanged. The adaptive policy merits a second CPU experiment with an interval upper bound or a mandatory interior check, plus explicit terminal-interval sampling. Compare it against the simple distance cap after integrating the hierarchy in the CPU oracle. Measure the 0.5 m floor sensitivity on near-field crests. Only then use bounded production-path GPU comparisons to determine runtime cost.

## Reproduction

```bash
.venv/bin/python scripts/numba_horizon/experiment_step_caps.py \
  --real-path /d/viper/maps/lola/ldem_80s_20m.clipped.tif
.venv/bin/python -m pytest tests/test_numba_horizon_step_experiment.py -q
```

Omit `--real-path` for a portable synthetic-only run (144 rays). The real path is local and must point to the same 30336 x 30336, 20 m DEM for these window coordinates to be meaningful. The JSON records crop provenance, per-ray results, lookup counts, reference convergence, and the experiment-script SHA-256.

Focused verification covers exact baseline parity, actual backward positions and lookup accounting, the final distance cap, reference endpoints, invalid controls/nodata termination, and the endpoint-trigger blind spot. The final focused experiment/hierarchy checks pass (14 tests). The complete ordinary suite run with `QT_QPA_PLATFORM=offscreen` passed: 3580 passed, 81 skipped, 826 warnings in 722.83 seconds. The normalization regression was added after full-suite collection and is included in the final focused run. The initial default-platform run aborted during GUI initialization; the offscreen run resolved that environment issue. `git diff --check` and checks of the new files are clean.

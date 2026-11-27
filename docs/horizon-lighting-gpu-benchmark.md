# GPU benchmark for the 40 m horizon candidate

The CPU replay advanced a direct-vector prefix from 1 to 40 m, fitted
cell-crossing samples within 2 km, and a full direct-vector walk at the
outermost DEM posts. On the 360-site development sample, this combination
passed 99.92% of all pixel-hours at the 5% relative tolerance and 99.94% of
sensitive pixel-hours at the five-percentage-point tolerance. It used an
estimated 1.030× the baseline logical reads. The CPU replay and remaining
lighting errors are in [the candidate results](horizon-lighting-candidate-results.md).

The CUDA candidate is available through the benchmark. The local-precision
candidate improved all five device lighting spot checks taken together,
but ran **2.58× slower** than the current generator by median paired wall
time. Both rounds exceeded the 2× target.

## Paired device results

The November 25, 2026 run used an NVIDIA GeForce RTX 5090 Laptop GPU and
driver 595.104.02. Both methods generated the same five 128 × 128 tiles in
two rounds with reversed order. Each method produced byte-identical tiles
across its two rounds. The 64-ray smoke test passed with a maximum horizon
difference of 0.00000060° against the CPU oracle.

| Round | Current generator (s) | Candidate (s) | Total wall ratio | Steady tile-pipeline ratio |
|---|---:|---:|---:|---:|
| 1 | 28.08 | 73.77 | 2.63× | 2.86× |
| 2 | 28.20 | 71.56 | 2.54× | 2.82× |

At one pixel in each tile, the benchmark decoded the generated horizons
and compared Sun visibility with the independent direct reference at the
original 35,064 times. Each round covered 175,320 observations.

| Generated horizons | All-hours failures at 5% relative tolerance | Sensitive failures over five percentage points |
|---|---:|---:|
| Current generator | 764 / 175,320 | 498 / 2,497 |
| Candidate | 112 / 175,320 | 0 / 2,298 |

The sensitive cohort is recomputed for each method and the reference.
These five development-sample pixels establish the spot-check result.
Probability-sampled CUDA validation and Earth and monthly product replay
remain pending. The measured slowdown occurs in the tile compute stage.
The benchmark aggregates direct and fitted work, so the separate costs of
the prefix, perimeter fallback and fitted traversal still need measurement.

An earlier attempt stopped on 162 fitted-budget failures in the first
perimeter tile. CPU replay of the first rejected ray at row 8, column
27831, bin 1281 showed its shallow column component rounding to the same
grid coordinate while the marcher repeated 0.1 m advances. The candidate
now accounts for coordinate rounding at a zero-distance crossing, checks
the other axis, and caps the affected advance at one quarter pixel. The
reproduced ray finished in 24 iterations with its original 1,126-iteration
budget. The measured run used this correction and the same guard limits.

[Device evidence, smoke report, and output hashes](horizon-lighting-gpu-benchmark-results.json)

## Fitted edge sampling follow-up

The fitted marcher now samples the nearest DEM post in the last row or
column and continues until it leaves the array. On a production CUDA
tile this recovered +7.3397° at row 9635, column 30335, bin 445,
compared with the old fitted result of −7.581° and direct reference
of +7.3418°.

The change alone did not match the full direct trace on the 24 outermost
audit sites. The updated fitted CPU replay had 103,535 material
Sun-visibility errors across 841,536 observations. The earlier fitted
baseline had 99,428. The respective failure rates among sensitive
observations were 91.70% and 90.80%, with sensitivity recalculated for
each policy. The full direct fallback's failure rate was 2.04% in its
own sensitive cohort. None of the 17,280 nominally inward fitted rays
on those sites began outside the updated array bounds. This starting
check does not establish where the remaining discrepancies enter the
traversal or DEM handoff. The full direct fallback remains in the benchmark candidate
pending a fitted alternative that also addresses the other edge errors.

## Rebasing the direct prefix

The benchmark defaults to `--precision local`. The CPU computes each
observer's projection origin and direction coefficients in double precision
once per tile and DEM. Each anchor consists of an integer DEM cell plus
fractional offsets. The primary DEM anchor is the known observer post. The
second pass projects the same observer into the outer DEM.

For the stereographic projection, let `p0` be the unshifted projected
observer position, `D0` its projection denominator, and `q` the sample
range divided by the observer's radius. The kernel evaluates the change of
denominator `delta_D` from `q` and the local direction. It obtains the
projected displacement as `(q * b - p0 * delta_D) / (D0 + delta_D)`, with
the affine DEM transform already folded into `p0` and `b`. The spherical
term in `delta_D` uses the rationalized expression for `sqrt(1 + q*q) - 1`.
The kernel looks up the cell using integer indices and interpolates height
differences from the observer post. The short trace and handoff state use
`float32`. The full-distance perimeter walk uses the double-precision
kernel in a separate launch on tiles that touch the perimeter. Select
`--precision double` to time the original direct trace with the same
fitted suffix and tile selection.

Offline `sm_120` compilation found no double-precision instructions in the
local prefix kernel. The CUDA assembler reported 64 registers for the local
kernel and 80 for the original double kernel, with zero spills for both.
CPU setup, the separate perimeter launch, and the fitted walk all contribute
to total device benchmark time.

On the 120-pixel confirmation sample, both versions used the same sample
spacing, fitted suffix and horizon codec. The largest difference in the
clipped seed angle was 0.000062°. The precision change affected 48 of
172,800 encoded azimuth bins and 17 of 4,207,680 Sun-visible fractions. The
largest fraction change was 0.166 percentage points. One additional
observation missed the 5% relative all-hours tolerance. The number of
sensitive observations missing the five-percentage-point tolerance stayed
at 192. The weighted local pass rates were 99.912% for all hours and 99.988%
for sensitive hours.

On the separate 360-pixel development sample, 151 of 12,623,040 Sun-visible
fractions changed, by at most 0.167 percentage points. The weighted local
pass rates were 99.917% for all hours and 99.941% for sensitive hours. The
[precision replay evidence](horizon-lighting-prefix-precision-evidence.json.gz)
includes per-site counts, weighted intervals, and the handoff diagnostics.

Four additional pixels one post inside the primary DEM boundary exercised
1,931 exits within 40 m, across all four sides. The two precisions agreed
on which rays handed off. The largest change in exit range was 0.000009 m,
and the largest change in the clipped seed angle was 0.000168°. These four
pixels are separate from the weighted estimates.

Run the real-terrain comparison from the existing confirmation audit and
its SPICE meta kernel. The script compiles the same bounded ray body for CPU
execution and replays the resulting horizons through the lighting calculation.
Use `--audit docs/horizon-lighting-accuracy-audit` for the development sample.

```bash
LUNARSCOUT_SPICE_META_KERNEL=/path/to/audit.tm NUMBA_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python scripts/numba_horizon/validate_lighting_prefix_precision.py \
  --audit /tmp/lunarscout-lighting-confirmation-120/audit \
  --output /tmp/lunarscout-local-prefix-validation.json
```

## Offline validation

Both precision variants ran in a CPU simulation at 64 pixel-azimuth pairs
over two DEM passes. The fixture exercises interior subpatch fitting,
per-pixel fits, direct prefix sampling, the full direct perimeter walk, and a
mid-prefix handoff checked against the independent CPU reference. Offline
compilation also covered the candidate and baseline fitted walks. With the
production 80-register limit, the candidate fitted walk emitted 28 bytes of
spill stores and 32 bytes of spill loads, compared with 8 bytes of each for
the baseline. These compiler counts do not measure runtime cost.
The lighting spot-check path also reproduced the saved audit counts at all
five default sites from the existing tiles and original Sun geometry.

```bash
.venv/bin/python scripts/numba_horizon/benchmark_lighting_candidate_gpu.py
NUMBA_ENABLE_CUDASIM=1 .venv/bin/python \
  scripts/numba_horizon/benchmark_lighting_candidate_gpu.py \
  --stage simulate --output /tmp/lunarscout-candidate-sim.json
```

## Bounded device experiment

After approval and with a visible NVIDIA device, run the 64-ray fixture first.
It launches only one 32-thread block per kernel, per DEM pass, per fixture
tile. It checks the direct seed and fitted suffix separately against the CPU
oracles. The local variant adds a separate double-precision launch for the
perimeter lanes on the boundary fixture tile. Full tiles require a passing
smoke report for the same precision, GPU UUID, and hashes of the benchmark
and CUDA source.

The prototype is limited to DEMs of at least 20 m resolution and a 1,000 km
ray range. Each direct pass has a budget of 128 prefix or 131,072 perimeter
samples, plus up to 32 bisection steps to locate a support exit. The fitted
walk uses the production iteration cap and checks that every step advances.
For the 20 m DEM, the current fitted cap is approximately 801,000 iterations
per ray and pass. Candidate guard failures report the rejected ray count
and examples with the specific check, DEM pass, global row and column,
and azimuth bin. The benchmark records GPU utilization, power, P-state and compute
owners before and after each run. It stops on missing telemetry, a different
compute owner, or utilization without a listed compute or graphics owner.

The default benchmark generates five matched 128 × 128 tiles with all 1,440
bins, from one audited site in each stratum. The same tile order and inputs
are used for both algorithms. Two paired rounds alternate the order from
baseline–candidate to candidate–baseline. This caps the full run at 20
timed tiles plus four production warmup tiles. `--tiles-per-stratum 2` raises
the cap to 44 tiles including warmup. Both methods reuse their compiled
kernels in the second round. Edge tiles include the separate perimeter
launch in the local variant, so the observed cost includes that work.
The generator loads the full 20 m primary and 118 m outer DEMs through the
production elevation conversion. The benchmark checks both file identities
against the audit's recorded sizes and modification times.

```bash
LUNARSCOUT_REQUIRE_NUMBA_CUDA=1 CUDA_VISIBLE_DEVICES=0 .venv/bin/python \
  scripts/numba_horizon/benchmark_lighting_candidate_gpu.py \
  --stage device-smoke --output /tmp/lunarscout-candidate-device-smoke.json

LUNARSCOUT_REQUIRE_NUMBA_CUDA=1 CUDA_VISIBLE_DEVICES=0 \
LUNARSCOUT_SPICE_META_KERNEL=/path/to/audit.tm .venv/bin/python \
  scripts/numba_horizon/benchmark_lighting_candidate_gpu.py \
  --stage benchmark --device-smoke-result /tmp/lunarscout-candidate-device-smoke.json \
  --output /tmp/lunarscout-candidate-device-benchmark
```

The complete timing includes pyramid setup, warmup, subpatch fitting, device
transfers, all DEM passes, angle conversion, compression and tile writes.
The summary also records the steady tile-pipeline ratio and the one-time DEM
load separately. Real release workloads amortize setup and may have a
different mix of terrain and edge tiles. Use both paired ratios against the
under-2× target and inspect the steady ratio before inferring full-map cost.

After each arm, the script decodes the saved tiles. It compares all azimuths
at the selected site in each tile with the retained direct reference and
recomputes the Sun-visible fraction at all 35,064 times on the 2024–2031
two-hour audit grid. The spot checks report separate counts for all-hours
relative failures and sensitive-hours material failures. They support device
parity diagnosis and come from the development sample. The
[independent CPU confirmation](horizon-lighting-candidate-results.md#independent-120-pixel-cpu-confirmation)
covers weighted Sun accuracy, Earth visibility and monthly products. CUDA
parity on a probability sample remains to be established before regeneration.

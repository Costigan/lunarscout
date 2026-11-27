# Shared starting ranges for nested-DEM horizon traversal

A warp in the production layout traces one azimuth from 32 adjacent
observers. Separate DEM passes preserve that layout, but each ray's actual
exit from the inner DEM occurs at its own distance. If the next march
starts immediately at each exit, lanes can begin over different rows and
columns of the outer DEM. The important quantity is the within-warp
spread in range, in units of outer DEM pixels. A shared range can improve
locality after the boundary. It cannot keep rays aligned after they take
different culling or sampling steps.

## Coverage and traversal order

Each ray has its own start and stop in the receiving DEM. Use the maximum
start among the valid lanes as the warp's common range. Keep the fit's
parameter origin separate from the start and stop for any particular
march. Extrapolating the old outer polynomial before its fit anchor would
confound this experiment with a geometry change.

Compare these schedules on identical rays, terrain, fits, and input
horizons:

- **Per-ray handoff:** one fitted march from the individual start to the
  individual stop.
- **Far first:** march from the common range to the individual stop,
  then backfill from the individual start to the common range.
- **Near first:** fill from the individual start to the common range,
  then begin the long march at the common range.

Each split is clamped to the ray's valid interval. A ray that ends before
the common range only has a near interval. Both halves run forward
internally. The accumulated slope carries through both intervals. The
maximum over a fixed sample set is order independent. The production
adaptive marcher changes its sampling phase and culling decisions when
an interval is split or reordered, so compare results independently.
Near first may establish a high slope early and make more culling possible.
Far first lets lanes begin the long interval together before doing irregular
work, at the cost of carrying a weaker horizon into that interval.

In a full implementation, use the fitted-ray parameter for handoff
distances. It differs from the chord distance used to calculate elevation
angle. Store handoffs with adjacent pixels contiguous at a fixed azimuth.
The receiving kernel can reduce valid starts with a warp maximum or read a
conservatively precomputed group value. The prototype precomputes the
maximum on the host to isolate the effect of the traversal schedule.

## Bounded measurement

Start with a receiving-DEM experiment. Use real 32-pixel contiguous groups.
Project each ray from its observer and bracket the first observed exit
using a 250 m probe and bounded bisection. A path that exits and reenters
within one probe interval can escape detection. Build fits over
the supported intervals and use the production hierarchy device function
for all three schedules. Use identical per-ray handoffs for every schedule.
The host fixture stands in for the handoff buffer an upstream DEM kernel
would populate. It does not measure the cost of generating those handoffs
in the production pipeline or claim a production geometry fix.

Use one GPU thread per ray, with pixels contiguous within each warp.
Enforce the original in-kernel iteration guard on each march. First run
a small fixture that exercises unequal starts and short rays. Then time
the same real groups for each policy with CUDA events and alternating
order. Record the handoff spread, horizon changes, warp-start address
locality, and elapsed kernel times. The address-locality calculation is a
software proxy for the first terrain access at each range. It does not
measure hardware load transactions or the remainder of the march. Compare
the sampled horizon against a denser reference on the same fitted
intervals before drawing an accuracy conclusion.

If a strategy looks promising, validate in the full pipeline with subpatch
fits, per-DEM handoff state on the device, direct bridging where a fitted
interval lacks support, and the 40 m direct prefix. Measure hardware load
sectors and overall tile wall time in that configuration.

## Device results

The 32-ray device smoke test passed. The RTX 5090 Laptop GPU then ran
96 and 768 complete warps on the same 20 m and 118 m DEMs used by the
lighting audit. The groups span a top-edge site, a right-edge site, a west
edge site, and an interior site. Each tested row uses 24 evenly spaced
azimuth bins. Both workloads retained every group. Each schedule was timed
in 12 rounds, averaging four launches per timing and rotating through all
six launch orders. These are CUDA receiving-kernel times, with DEM transfer,
CPU fit construction and the primary pass outside the timed interval.

| Workload | Per-ray start | Far first | Near first |
|---|---:|---:|---:|
| 96 warps, median GPU time | 3.616 ms | 3.274 ms | 3.516 ms |
| 768 warps, median GPU time | 3.473 ms | 3.480 ms | 3.993 ms |
| 768 warps, median of paired time ratios | 1.000× | 1.000× | 1.095× |

The smaller run used only 24 CUDA blocks and was sensitive to timing
variation. Its median paired ratios were 0.971× far first and 1.016× near
first. The larger run used 192 blocks. Far first won six of 12 paired
rounds there, and near first won two. The experiment does not establish a
repeatable wall-time gain for either schedule.

On the larger workload the median, 95th-percentile and largest warp start
spreads were 524 m, 2.74 km and 6.80 km. The estimated number of 32-byte
sectors for a single containing-post access at the long march start
dropped from **5.19 to 2.54 per warp**. It dropped in 275 warps, increased
in 190, and stayed the same in 303. The CPU mirror counted 127.20 million
logical terrain and pyramid reads for per-ray starts, 127.25 million for
far first and 127.30 million for near first. These two measurements describe
starting locality and total work. They leave the actual memory transaction
count and locality after the first step unmeasured.

| Accuracy and changed rays | Per-ray start | Far first | Near first |
|---|---:|---:|---:|
| Mean absolute error vs dense fitted reference | 0.00277° | 0.00303° | 0.00303° |
| Maximum absolute error vs dense fitted reference | 0.27005° | 0.35716° | 0.35716° |
| Rays with >0.05° error vs dense reference, out of 3,072 | 44 | 49 | 49 |
| Rays changing >0.05° from per-ray start, out of 24,576 | 0 | 39 | 33 |
| Largest change from per-ray start | — | 0.34971° | 0.34971° |

The dense reference used the original 96 groups and the same fitted paths
and incoming maxima as the benchmark. Halving the spacing from 5.9 m to
2.95 m changed its maximum by up to 0.01443° across those rays. The largest
change between schedules occurred at row 9635, column 30312, azimuth bin 0.
For that ray the actual handoff was 507 m and the shared start was 676 m.
The CPU trace found the per-ray maximum near 7,059 m at 9.716°. Restarting
at the shared range shifted the far sample positions. Its best sample
was near 7,111 m at 9.366°, and backfilling the first 169 m did not
recover the missed far crest.
This test measures sensitivity of sampled horizons to the receiving-pass
schedule. It does not determine error against the physical lunar surface.

The common range improved locality at the start, but the gain did not
persist as a measurable runtime improvement. The changed sampling phase
also increased some horizon errors. Keep individual starts in the first
handoff implementation. A shared start warrants another look if a
production profile identifies many high-spread warps with costly
receiving-pass memory traffic, or if a split policy can preserve the
original sampling accuracy.

[Raw GPU timing, CPU work, coverage spread, and accuracy results](horizon-warp-handoff-results.json)

The ordinary CPU suite passed with 3,632 tests and 81 skips across six
file shards. Focused CUDA simulator checks also passed.

The [regular-grid follow-up](horizon-warp-sampling-grid.md) measures how
long the shared start keeps terrain accesses aligned with hierarchy
culling active.

## Reproduction

```bash
LUNARSCOUT_REQUIRE_NUMBA_CUDA=1 CUDA_VISIBLE_DEVICES=0 NUMBA_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python scripts/numba_horizon/benchmark_warp_handoff.py \
  --stage measure --warp-rows 8 --output /tmp/lunarscout-warp-handoff-expanded.json
```

Use `--warp-rows 1` for the smaller workload and `--stage smoke` for the
synthetic fixture alone. Each device invocation records utilization,
power, P-state and process ownership before and after.

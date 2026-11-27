# Statistical assessment of horizon-driven lighting accuracy

## Questions and measurements

Audit the existing 20 m south-polar production horizons, light store and
monthly lander and safe-haven rasters on their original UTC grid. Estimate
how often horizon errors matter when the Sun grazes terrain, how many hours
of lighting they change, and which saved product values change. Use the
same solar disk calculation, azimuth interpolation, vectors and thresholds
for each horizon. The reference defines accuracy relative to the available
bilinear DEMs and production lighting model.

For each pixel and time, compute the unquantized production and reference
solar fractions. A time is horizon-sensitive when either fraction is
strictly between zero and one (allowing the existing full-Sun numerical
tolerance), or the two fractions are at opposite endpoints. This symmetric
definition includes missed and spurious sunlight. Report weighted exposure
hours per pixel and both error rules over both denominators. Relative errors
near zero can be large even when the absolute fraction change is small.

| Acceptance measure | Population | Pass rule | Target |
|---|---|---|---:|
| All-hours accuracy | All valid pixel-hours | Relative Sun-fraction error at most 5%. A zero reference requires a zero prediction. | At least 99% |
| Sensitive-hours accuracy | Horizon-sensitive pixel-hours | Absolute Sun-fraction error at most five percentage points | At least 95% |

For a candidate, report its own sensitive-hours rate and a paired comparison
on the original production/reference sensitive hours. Also count materially
wrong hours introduced outside that original set. This makes changes in the
sensitive-hours denominator visible.

For each pixel with sensitive hours, report the share of those hours
affected and the map-weighted distribution of that share. Report how many
pixels have any material change, signed and absolute integrated solar
fraction error in sun-equivalent hours, longest power-negative interval,
false-dark and false-lit hours, and threshold flips. Provide monthly
estimates for seasonal variation. Report Earth visibility, hours lost or
gained, longest outage and monthly hibernation alongside the solar results.

## Sampling and uncertainty

Build a frame of valid DEM nodes in the intersection of inventoried horizon
and light-store patches. Check DEM identity against the light-store manifest.
Account for missing coverage and invalid nodes. Treat a corrupt sampled
input as an explicit failure of the audit at that site. Keep a product's
slope mask and no-event codes distinct when defining its denominator.

Assign pixels in precedence order to one stratum: outermost DEM posts,
upper/right 256-pixel edge strip, other 256-pixel edge strip, rugged interior
(at least one cardinal elevation difference equivalent to a 20-degree grade)
and remaining interior. Count the strata across the entire frame. Draw simple
random samples without replacement within strata, with a minimum allocation
to the small edge strata. Save the random seeds, allocations, pixel
coordinates and inclusion probabilities. DEM handoffs are ray diagnostics
because they vary by azimuth. Keep known failure sites outside prevalence
calculations unless they are independently selected by the probability
sample.

Use a small pilot to exercise reference and saved product replay and measure
throughput. Freeze the main draw and sample size before evaluating its
outcomes. Weight pixel estimates by the stratum populations. For the
conditional time rate, divide the estimated total affected steps by the
estimated total sensitive steps. Resample pixels independently within each
stratum for descriptive intervals for time-based estimates. Report exact
stratum intervals based on sampling without replacement and simultaneous
conservative weighted bounds
for binary pixel outcomes. Use an informative nonzero upper limit for
failure probabilities even if the sample finds none. Show the denominator
and interval next to every headline rate. Flag any interval that straddles
its own target.

## Paired calculation and reference checks

1. Inventory the local inputs, record their identities, and verify the two
   monthly rasters' grids and band dates. Precompute SPICE vectors on the
   store grid. Cross-check the CPU production lighting calculation against
   all three saved planes at each sampled site.
2. Trace all 1,440 direct Moon-centered rays per site using the original
   full DEM extents, observer height and ray limits. Trace each DEM to its
   geometric bilinear support exit or range limit and start the next pass
   at that distance. Record gaps, overlaps, limiting pass and range.
   Sample densely (0.05 pixel out to 5 km and 0.25 pixel farther out) and
   repeat at half spacing across the sample. Compare angular differences
   and changes to paired fractions and product decisions. Use a finer
   third pass for rays with consequential convergence discrepancies and
   record remaining sensitivity. Check the direct implementation against
   the existing independent vectorized audit on targeted rays. Ray
   convergence is empirical and carries uncertainty near thresholds.
3. Replay the stored lander and monthly hibernation reducers on the packed
   planes, preserving full-Sun threshold, patch-center flat Earth
   geometry, outage/merge rules, 15-degree slope filtering, no-event
   representation and run censoring at the product stop. Compare against
   the saved GeoTIFF bands before evaluating the reference variants.
   Report differing pixel-months, signed changes in hours, changes of
   validity or availability, and crossings of the applicable 48 h and
   72 h battery limits. For hibernation compare production, Sun changed,
   Earth changed and both changed to identify interactions.
4. Run the named failure rays and the last-column case as diagnostics. Compare
   their stored elevations, direct reference, CPU hierarchy traversal of the
   production subpatch fits, and dense sampling along the same fits. Record
   the limiting DEM and range, spacing sensitivity, logical reads and
   traversal action enclosing the crest. Use these comparisons to attribute
   measured errors to stepping, culling, geometry or handoffs.
5. Capture per-site summaries, horizontal coordinates by row and column,
   weighted results and intervals, stored replay discrepancies and reference
   convergence. Save paired horizon vectors and monthly values so later
   candidate evaluations can reuse the same sample. Report only the
   products audited at pixel scale. Seed selection and rover chains depend
   on neighbors and require a separate spatial replay to estimate their
   accuracy.

This is a CPU audit of the current products. A later generation benchmark
compares complete current and candidate horizon generation on matched inputs
and hardware against the existing under-2x wall time requirement.

## Reproduction

Use the repository environment and local SPICE kernel set. If an alternate
meta-kernel is needed, set `LUNARSCOUT_SPICE_META_KERNEL` to its path.
The defaults select the existing 70south products and the 20 m and 118 m
DEMs. The commands retain per-site checkpoints. Reuse the output directory
with the same inputs, settings and code to resume the main run. Choose a fresh
directory for a new audit.

```bash
NUMBA_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1 .venv/bin/python \
  scripts/numba_horizon/audit_lighting_accuracy.py \
  --output /tmp/lunarscout-lighting-accuracy-audit
.venv/bin/python scripts/numba_horizon/audit_lighting_target_rays.py \
  /tmp/lunarscout-lighting-accuracy-audit/pilot.json \
  --output /tmp/lunarscout-lighting-accuracy-audit/fitted.json
.venv/bin/python scripts/numba_horizon/report_lighting_accuracy.py \
  /tmp/lunarscout-lighting-accuracy-audit \
  --output docs/horizon-lighting-accuracy-audit
```

The completed run is documented in the [statistical audit report](horizon-lighting-accuracy-audit.md).

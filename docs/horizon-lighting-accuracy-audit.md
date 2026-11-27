# South-polar lighting accuracy audit

This report measures the saved tiles, whose sampled file dates span September 26 to October 2, 2026. The follow-up replay uses the later repository fixes and the same probability sample. [Current-code baseline and candidate comparison](horizon-lighting-candidate-results.md)

An estimated **23.9% of horizon-sensitive hours** changed by more than five percentage points of Sun visibility (95% interval 20.9% to 26.9%). Horizon-sensitive hours accounted for 2.26% of all hours. The all-hours material error rate was 0.539%, equivalent to an estimated 378.2 hours per pixel over eight years.

A stratified probability sample of 360 pixels represents 920,272,896 raster nodes. Each site used 35,064 2-hour steps from 2024-01-01T00:00 to 2031-12-31T22:00 UTC, inclusive. The raw sample contains 12,623,040 pixel-times, including 378,015 sensitive observations. The estimates weight pixels by the inverse of their inclusion probabilities. The 20 pilot and 4 targeted sites are diagnostic.

## Sun and Earth

Sensitive hours include partial Sun under either horizon and opposite fully lit and dark predictions. Partial Sun uses the same numerical tolerance for full Sun as the production store. Relative errors are measured against the reference, with any positive production fraction counted as a relative failure when the reference is zero.

| Measurement | Estimate | 95% interval |
|---|---:|---:|
| Horizon-sensitive hours / all hours | 2.26% | 2.11% to 2.41% |
| Change >5 percentage points / sensitive hours | 23.9% | 20.9% to 26.9% |
| Change >5 percentage points / all hours | 0.539% | 0.461% to 0.621% |
| Relative error >5% / sensitive hours | 46.4% | 43.5% to 49.2% |
| Relative error >5% / all hours | 1.05% | 0.951% to 1.15% |
| Power threshold (0.2) changes / all hours | 0.0991% | 0.0847% to 0.115% |
| Full-Sun threshold changes / all hours | 0.0942% | 0.0801% to 0.11% |
| Earth visibility (2°) changes / all hours | 0.0694% | 0.0502% to 0.0925% |

The estimated pixel averaged 1,583.3 sensitive hours. Production minus reference integrated Sun was -36.81 sun-equivalent hours per pixel. Integrating absolute errors gave 67.75 sun-equivalent hours. Production predicted light in 16.4 hours when the reference gave zero, and darkness in 54.3 hours when the reference gave positive Sun, per pixel.

Substituting the reference horizon gained 38.2 hours of Earth visibility and lost 10.5 hours per pixel over the record.

| Pixel diagnostic | Estimated map share | 95% interval |
|---|---:|---:|
| At least one change >5 percentage points | 82.4% | 73.9% to 89.1% |
| At least one relative failure >5% | 93.1% | 86.5% to 97.1% |
| At least one changed lander month | 90.4% | 83.1% to 95.2% |
| At least one changed hibernation month across the full frame | 31.5% | 24% to 40.6% |

Across pixels with sensitive hours, the weighted 50th, 90th, 95th and 99th percentiles of their material error rates were 17.4%, 48.9%, 65.1%, 81.2%.

Time and pixel-month intervals use a stratified bootstrap of pixels. Binary pixel intervals invert sampling without replacement within each stratum and combine simultaneous stratum bounds. The binary criterion of any error measures how widespread errors are over eight years. The conditional rate measures how often they occur when illumination is sensitive.

| Accuracy target | Production pass rate | Evidence |
|---|---:|---|
| 99% of all hours within 5% relative error | 98.95% | 95% interval 98.85% to 99.05% straddles the target |
| 95% of sensitive hours within 5 percentage points | 76.11% | 95% interval 73.09% to 79.13% falls below the target |

For comparison, the absolute five-percentage-point pass rate is 99.46% over all hours. The relative pass rate is 53.61% over sensitive hours.

## Saved product replay and impact

The replay uses saved packed planes, the production monthly reducers and the same 15° Horn slope mask, 24-hour merge interval and 24-hour degenerate-outage window for hibernation. The reference uses a 0.2 solar power threshold and 2° Earth clearance. The lander duration uses the full-Sun threshold. Run lengths reaching the analysis stop reflect the available record.

Across 360 main sites, the lighting calculation reproduced the three saved planes with [0, 0, 1] mismatching bits (partial Sun, full Sun, Earth). Replaying saved planes produced 0 lander and 0 hibernation mismatches against 34,560 saved pixel-month values per raster.

The Earth replay difference at (13983, 508) and 2025-06-27T02:00 UTC had a recomputed value of `1.9999995232`. Its saved bit was `1` and its recomputed bit was `0`.

| Change after substituting reference horizons | Sample changes / sample denominator | Map estimate | 95% interval |
|---|---:|---:|---:|
| Lander duration | 8,398 / 34,560 | 20.5% | 18.4% to 22.7% |
| Hibernation value or no-event status in eligible pixels | 3,828 / 26,688 | 9.71% | 7.17% to 12.5% |
| Loss of 48 h haven eligibility | 130 / 26,688 | 0.00167% | 0.000486% to 0.00355% |
| Gain of 48 h haven eligibility | 1 / 26,688 | 0.00479% | 0% to 0.0148% |
| Loss of 72 h haven eligibility | 131 / 26,688 | 0.00168% | 0.000498% to 0.00356% |
| Gain of 72 h haven eligibility | 1 / 26,688 | 0.00479% | 0% to 0.0148% |

| Hibernation input replaced | Changed hours at comparable months | Changed availability |
|---|---:|---:|
| Sun | 3,595 | 0 |
| Earth | 237 | 867 |
| Sun and Earth | 2,961 | 867 |

Hibernation effects above use unencoded durations. The estimated share of eligible saved byte values that would change is 3.78% (95% interval 2.65% to 5.01%).

- Lander duration changed by at least 24 hours in 0.344% of eligible pixel-months (95% interval 0.203% to 0.503%).
- Comparable hibernation duration changed by at least 24 hours in 0.686% of eligible pixel-months (95% interval 0.264% to 1.23%).

The largest observed lander change was 286 hours. The largest hibernation change in comparable months was 70,128 hours. At two outermost pixels the reference gave a merged shadow spanning the record. The audit retains unencoded hibernation hours when comparing paired reductions. Saved byte rasters saturate at 510 hours and use the same code for no event as for saturation.

## Where errors occur

| Stratum | Map pixels | Sampled pixels | Sensitive hours with >5 pp error | Pixels with any >5 pp error |
|---|---:|---:|---:|---:|
| outermost posts | 121,340 | 24 | 94.7% | 24 / 24 |
| upper right edge | 15,405,315 | 28 | 32.2% | 24 / 28 |
| other edges | 15,275,265 | 28 | 40.7% | 26 / 28 |
| rugged interior | 66,145,720 | 41 | 14.2% | 24 / 41 |
| other interior | 823,325,256 | 239 | 24% | 201 / 239 |

The edge strata account for 4.48% of weighted material failures. If every failure at those pixels were fixed, 22.8% of the original sensitive hours would still fail. This counterfactual uses the original sensitive-hours denominator.

The frame excludes DEM nodata and patches missing horizons or light-store files. Counts for this run were 0 invalid DEM nodes and 0 valid nodes with missing coverage. The hibernation denominator excludes slope-masked pixels.

## Named rays

| Pixel (row, column) / bin | Stored | CPU hierarchy | Dense on fitted ray | Direct ray | Sun steps >5 pp | Earth bit changes |
|---|---:|---:|---:|---:|---:|---:|
| (125, 20429) / 1363 | 14.185° | 14.181° | 18.669° | 18.662° | 0 | 73 |
| (1024, 30144) / 1254 | 17.130° | 17.126° | 20.395° | 20.394° | 0 | 0 |
| (8174, 30309) / 1212 | 8.760° | 8.718° | 12.584° | 12.571° | 0 | 0 |
| (9635, 30335) / 445 | -7.591° | -7.581° | -7.581° | 7.342° | 65 | 0 |

The dense maxima of the first three rays fall within ordinary level-0 advances on the fitted primary pass. At the last-column pixel, the fitted ray starts outside the primary's bilinear support and contributes no primary samples. The independent direct ray has primary support for that bin. The stored and CPU hierarchy angles differ by up to 0.043° on these targeted rays. The step and bit counts use a counterfactual that replaces only the listed bin and spans the full product time grid at that pixel.

## Numerical scope

- Halving spacing changed [130, 102, 60] bits on the three planes and 54 Sun fractions by more than five percentage points. The corresponding changes affected 90 lander and 19 encoded hibernation pixel-months.
- Quarter-spacing refinements changed [6, 4, 4] bits on the three planes and 0 Sun fractions by more than five percentage points. The corresponding changes affected 3 lander and 0 encoded hibernation pixel-months.
- All bins were traced at two spacings. The third spacing covered 33,513 of 518,400 main rays, including every bin at 18 main sites. Results use the largest sampled elevation across refinements. Confidence intervals measure sample uncertainty. The convergence counts characterize numerical sensitivity at the available DEM resolution.
- The paired calculation uses the existing lighting model and original two-hour sampling. The estimates apply to the saved lander and hibernation products at sampled pixels. Rover flood, seed selection and chain products require a spatial replay.

Main site processing took 7.5 minutes in total, excluding input loading, inventory and summary generation.

The JSON records the sampling manifest, input identities, per-site diagnostics, inference and month-by-month statistics. The NPZ contains the actual horizon profiles and monthly results keyed by group and site index. Its ray columns are horizon angle, limiting range, limiting DEM (zero based), invalid sample count, then start range, end range and coverage flag for each DEM.

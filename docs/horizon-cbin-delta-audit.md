# Adjacent-bin compression and lighting audit

## What set the large angle

At row 20639, column 0, azimuth bin 438, the ray already starts outside
the 20 m primary DEM at its first range of 1 m. The observer height is
−3403.000 m. The interpolated elevation on the 118 m DEM at that location
is −3399.699 m. The 3.301 m difference at 1 m produces the 73.144° angle.
The surrounding posts show a slope in both rasters. The immediate
mechanism is a step at the DEM boundary. A source geolocation error
could contribute to that step. The gridded DEM values alone do not
identify which input or processing step caused it. LOLA orbital
geolocation errors and their effect on terrain and illumination are
documented in [Barker et al.](https://ntrs.nasa.gov/citations/20205009660).

The next azimuth points into the primary DEM and has an uncompressed
horizon of 3.974°. The current codec first caps the preceding bin at
50°, then clips the downward delta to about 25°, leaving the second
bin at 24.999°. This audit separates that adjacent-bin clipping from
the common ±50° cap.

## How often it changes lighting

The test uses the current production generator's 15 holdout tiles.
The existing compressed tiles re-encoded byte-for-byte from freshly
generated raw tiles. Both comparisons use the same signed 16-bit angle
quantizer and ±50° cap. The escape variant round-trips those quantized
angles exactly. This leaves adjacent-bin clipping as the difference
between the decoded inputs. The lighting replay uses the production
formulas for every changed pixel at all 35,064 two-hour timestamps
from 2024 through 2031. Equal profiles have equal lighting and Earth
line of sight under the same geometry.

| Metric | Result |
|---|---:|
| Horizon bins altered by the delta limit | 617 of 353,894,400 |
| Horizon bins altered by more than 0.05° | 616 |
| Worst angle change | 23.522° |
| Pixels with any altered bin | 311 of 245,760 |
| Pixels with a Sun fraction change above five percentage points | 96 |
| Sun observations above that threshold | 2,632 |
| Pixels with an Earth line-of-sight flip | 53 |
| Earth observations with a flip | 4,843 |
| Pixels with either lighting effect | 149 of 245,760 |
| Largest accumulated absolute Sun fraction difference at one pixel | 46.7 equivalent full-Sun hours |
| Most Earth line-of-sight flips at one pixel | 163 two-hour observations |

All 311 changed horizon profiles and all 149 materially changed lighting
profiles are on the primary DEM's outermost row or column. There were 768
such posts on the tested tiles, making the corresponding lighting rate
19.4% of those posts. Five of the six tiles containing outermost posts
had effects. The other tiles, including all six interior tiles and three
near-edge tiles without an outermost post, had zero clipped angles.
The five affected tiles span different boundary locations. This is an
edge-enriched holdout sample on one DEM pair. It measures occurrence in
the tested workload and does not estimate a regional or lunar-wide rate.

## Compression cost of an escape code

The prototype reserves one unused single-byte code and follows it with a
signed 16-bit absolute angle. Normal one- and two-byte deltas are
unchanged. An escape stores the new angle exactly at the current
quantizer's precision so the following deltas start from the right value.
The prototype counted the existing per-profile length fields and a four-byte
version header per tile.

| Encoding | Bytes across all 15 tiles |
|---|---:|
| Current .cbin | 367,143,998 |
| Escape prototype | 367,144,088 |

The difference is 90 bytes, of which 60 bytes are the version headers.
The 617 escapes remove all 617 altered bins at the tested precision.
The measured encoding retains the existing ±50° cap and leaves input DEM
seams in place. The production implementation uses an eight-byte header.
Re-encoding the same tiles with the production writer confirmed a total
of 367,144,148 bytes, 150 bytes above the original compressed size. Every
decoded angle was within one half quantization step of its capped input.

The audit code measures the bit-exact escape round trip and replays
production lighting on each altered profile. Run it with the compressed
holdout directory and the same tiles regenerated with `compress=False`.

```sh
.venv/bin/python scripts/numba_horizon/audit_cbin_delta.py \
  --raw /tmp/lunarscout-cbin-audit-raw \
  --legacy /tmp/lunarscout-handoff-production-validation/1-handoff \
  --output /tmp/cbin-delta-audit.json
```

[Raw evidence by tile](horizon-cbin-delta-audit.json)

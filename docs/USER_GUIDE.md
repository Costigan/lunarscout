# Lunarscout User Guide

This guide is the first place to read when learning what Lunarscout is, how to
install it, how to use its current Python API, and which parts of the
implementation are mature. Some sections are intentionally short because the
public package surface is still settling.

## What Lunarscout Is

Lunarscout is a Python library for lunar terrain, raster, temporal, and
lighting analysis. It is designed for notebook and script
workflows where raster values are ordinary NumPy arrays and geospatial metadata
is carried explicitly.

The current package includes:

- single-band GeoTIFF input and output;
- georeferencing and coordinate conversion;
- GDAL-compatible slope, aspect, and hillshade operations;
- explicit grid comparison and raster alignment;
- connected-region labeling and filtering;
- filesystem-safe scenario paths;
- UTC-aware temporal arrays;
- file-backed timestamped GeoTIFF series;
- SPICE-backed Sun and Earth local-frame histories;
- CUDA-accelerated horizon generation; and
- patch-streamed lightmap, permanent-shadow, safe-haven, and landed
  mission-duration product implementations with CPU fallbacks; and
- static and dynamic rover path planning on projected raster grids.

Lunarscout was split from Lunar Analyst so the calculation library can mature
independently of the agent, web UI, FastAPI service, application job framework,
scenario database, and notebook-runner code.

Dependency direction is intentionally one-way:

```text
lunar_analyst -> lunarscout
```

Lunarscout must not import Lunar Analyst application modules.

## Examples

Runnable example scripts are provided in the repository under `examples/`.
They demonstrate every public API capability in increasing order of scope:

| Domain | Scripts |
|--------|---------|
| GeoTIFF I/O, coordinates, terrain, regions, alignment | `01`–`04` |
| Temporal cubes, file-backed series, streaming reducers | `05`–`08` |
| QGIS VRT inspection, landing-site screening | `09`–`10` |
| SPICE vectors, azimuth/elevation | `11` |
| Body/horizon plots, synthetic lightmap | `12`–`13` |
| PSR, horizon generation, downstream products | `15`–`17` |
| Static and dynamic trajectory planning | `32`–`33` |

Most examples work on synthetic data without a GPU or real scenario.
A synthetic 256×256 DEM with pregenerated horizon tiles is downloaded
automatically on first use for examples that need horizons.  See
[`examples/README.md`](../examples/README.md) for complete setup instructions,
a data-requirements table, and detailed guidance for each script.

## Function Overview

The package root is the normal user-facing API:

```python
import lunarscout as ls
```

### Common Root Functions

| Function                                                                   | Summary                                                                             |
| -------------------------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| `ls.read_geotiff(path, band=1)`                                            | Read one GeoTIFF band and return `(array, georef)`.                                 |
| `ls.write_geotiff(path, array, georef, overwrite=False)`                   | Write a single-band tiled GeoTIFF from a NumPy array and `GeoReference`.            |
| `ls.slope(elevation, georef)`                                              | Compute terrain slope from an elevation raster.                                     |
| `ls.aspect(elevation, georef)`                                             | Compute terrain aspect from an elevation raster.                                    |
| `ls.hillshade(elevation, georef, ...)`                                     | Compute a hillshade raster from elevation and lighting angles.                      |
| `ls.same_grid(left, right, ...)`                                           | Return whether two `GeoReference` grids are compatible.                             |
| `ls.require_same_grid(left, right, ...)`                                   | Raise a structured error unless two grids are compatible.                           |
| `ls.available_resampling_algorithms()`                                     | List supported raster resampling algorithm names.                                   |
| `ls.align(array, source_georef, target_georef, ...)`                       | Resample a raster from one grid onto another.                                       |
| `ls.label_regions(mask, georef=None, ...)`                                 | Label connected boolean regions.                                                    |
| `ls.region_sizes(mask, georef=None, ...)`                                 | Return each true cell's connected-region size.                                      |
| `ls.filter_regions_by_size(mask, georef=None, ...)`                        | Keep or remove connected regions by size.                                           |
| `ls.find_borders(mask, georef=None, ...)`                                  | Return border pixels for connected regions.                                         |
| `ls.utc_datetime(...)`                                                     | Construct a timezone-aware UTC `datetime`.                                          |
| `ls.times(start, stop, step_hours=...)`                                    | Construct an inclusive UTC `TimeRange`.                                             |
| `ls.temporal_mean(cube, ...)`                                              | Reduce a temporal cube to a per-pixel mean raster.                                  |
| `ls.temporal_min(cube, ...)`                                               | Reduce a temporal cube to a per-pixel minimum raster.                               |
| `ls.temporal_max(cube, ...)`                                               | Reduce a temporal cube to a per-pixel maximum raster.                               |
| `ls.temporal_std(cube, ...)`                                               | Reduce a temporal cube to a per-pixel standard-deviation raster.                    |
| `ls.write_temporal_cube(path, cube, ...)`                                  | Write a temporal cube as a timestamped GeoTIFF series.                              |
| `ls.open_temporal_cube(path)`                                              | Open a file-backed temporal GeoTIFF series.                                         |
| `ls.iter_times(start, stop, step)`                                         | Iterate UTC datetimes between start and stop using a `timedelta`.                   |
| `ls.body_vectors_ned(point, body, times, ...)`                             | Return Sun or Earth vectors in local north/east/down coordinates.                   |
| `ls.body_vectors_ned_dataframe(point, body, times, ...)`                   | Return local body vectors as a pandas DataFrame.                                    |
| `ls.body_azimuth_elevation(point, body, times, ...)`                       | Return a NumPy array of body azimuth and elevation.                                 |
| `ls.body_azimuth_elevation_dataframe(point, body, times, ...)`             | Return body azimuth/elevation as a pandas DataFrame.                                |
| `ls.body_azimuth_elevation_over_horizon(point, body, times, horizon, ...)` | Return body azimuth and elevation above an interpolated horizon.                    |
| `ls.plot_body_elevation(point, body, times, ...)`                          | Plot one body's elevation over time.                                                |
| `ls.plot_body_elevations(point, bodies, times, horizon=None, ...)`         | Plot one or more body elevations, optionally over a provided horizon.               |
| `ls.load_map_product_catalog(path)`                                        | Load a map-product catalog JSON file.                                               |
| `ls.search_map_products(catalog, ...)`                                     | Search products in a loaded catalog.                                                |
| `ls.map_product_scenario_name(product)`                                    | Build a scenario name from map-product metadata.                                    |
| `ls.filesystem_safe_scenario_name(name)`                                   | Sanitize a scenario name for filesystem use.                                        |
| `ls.map_product_download_directory(root, product)`                         | Return the expected download directory for a map product.                           |
| `ls.download_map_product(product, output_root, ...)`                       | Download a map product into a local scenario-style directory.                       |
| `ls.open_scenario(path)`                                                   | Open a filesystem-backed `Scenario`.                                                |
| `ls.generate_lightmap(dem, horizons, output, ...)`                         | Generate timestamped uint8 visible-solar-fraction bands.                            |
| `ls.generate_psr(dem, horizons, output, ...)`                              | Generate a permanent-shadow classification and validity mask.                       |
| `ls.generate_sun_elevation(dem, horizons, output, ...)`                    | Generate Sun-center terrain-relative elevation bands.                               |
| `ls.generate_earth_elevation(dem, horizons, output, ...)`                  | Generate Earth-center terrain-relative elevation bands.                             |
| `ls.generate_safe_haven_products(dem, horizons, output_dir, ...)`          | Generate monthly hibernation and joint-operating screening maps (three GeoTIFFs).  |
| `ls.generate_seed_haven_areas(chains, dem, output_dir, ...)`               | Write, per month, the havens near each chain's current start (GeoTIFFs and a pixel list).     |
| `ls.read_seed_areas(path)`                                                 | Read the seed haven areas' pixel list.                                              |
| `ls.mission_duration_from_sunlight(...)`                                   | Generate landed-duration bands from a sunlight-fraction threshold.                  |
| `ls.mission_duration_from_sun_elevation(...)`                              | Generate landed-duration bands from a Sun-elevation threshold.                      |
| `ls.mission_duration_from_sunlight_and_earth_elevation(...)`               | Generate durations satisfying sunlight and Earth-elevation thresholds.              |
| `ls.mission_duration_from_sun_and_earth_elevation(...)`                    | Generate durations satisfying Sun- and Earth-elevation thresholds.                  |

### Scenario Methods

| Method                                                                  | Summary                                                                                  |
| ----------------------------------------------------------------------- | ---------------------------------------------------------------------------------------- |
| `scenario.root_path()`                                                  | Return the resolved scenario root directory.                                             |
| `scenario.path(relative_path)`                                          | Resolve a scenario-relative path, allowing the root itself.                              |
| `scenario.output_path(relative_path)`                                   | Resolve a non-empty scenario-relative output path.                                       |
| `scenario.dem_path()`                                                   | Return the canonical primary DEM path, `dem.tif`.                                        |
| `scenario.horizons_path()`                                              | Return the canonical horizons directory, `horizons/`.                                    |
| `scenario.generate_horizons(...)`                                      | Generate resumable CUDA horizon tiles from the primary and surrounding DEMs.             |
| `scenario.hillshade_path()`                                             | Return `hillshade.tif` in the scenario root.                                             |
| `scenario.slope_path()`                                                 | Return `slope.tif` in the scenario root.                                                 |
| `scenario.aspect_path()`                                                | Return `aspect.tif` in the scenario root.                                                |
| `scenario.roughness_path()`                                             | Return `roughness.tif` in the scenario root.                                             |
| `scenario.horizon_patch_pixel(x, y)`                                    | Convert DEM pixel coordinates to pixel coordinates inside a 128x128 horizon patch.       |
| `scenario.horizon_patch_row_col(x, y)`                                  | Return the horizon patch row and column containing a DEM pixel.                          |
| `scenario.horizon_file_path(x, y, observer_height_decimeters)`          | Return the matching `.cbin` or `.bin` horizon file path, preferring `.cbin`, or `None`.  |
| `scenario.horizon_from_open_file(file_handle, patch_x, patch_y)`        | Read one horizon from an open horizon file as a 1440-sample `float32` array.             |
| `scenario.horizon_for_pixel(x, y, observer_height_decimeters)`          | Fetch one DEM pixel horizon, caching one open file handle.                               |
| `scenario.close_horizon_file()`                                         | Close the cached open horizon file handle.                                               |
| `scenario.lightmap(output, ...)`                                        | Generate a Python lightmap using canonical DEM and horizon paths.                        |
| `scenario.psr(output, ...)`                                             | Generate a Python permanent-shadow product.                                               |
| `scenario.sun_elevation(output, ...)`                                   | Generate Sun-center terrain-relative elevation bands.                                    |
| `scenario.earth_elevation(output, ...)`                                 | Generate Earth-center terrain-relative elevation bands.                                  |
| `scenario.safe_haven_products(output_dir, ...)`                         | Generate the three monthly safe-haven screening maps.                                     |
| `scenario.lonlat_to_dem_pixel(point)`                                   | Convert a `LonLat` to DEM pixel coordinates.                                             |
| `scenario.plot_azimuth_elevation_axes(...)`                             | Create an empty azimuth/elevation Matplotlib axis.                                       |
| `scenario.plot_horizon(point, ...)`                                     | Plot the stored horizon for a lon/lat point.                                             |
| `scenario.body_azimuth_elevation_over_horizon(point, body, times, ...)` | Fetch the scenario horizon and return body elevation over that horizon.                  |
| `scenario.plot_body_elevations(point, bodies, times, ...)`              | Plot body elevations, optionally fetching the scenario horizon with `over_horizon=True`. |
| `scenario.plot_body_position(ax, point, body, time, ...)`               | Overlay a body center point or apparent limb on an azimuth/elevation axis.               |
| `scenario.plot_body_path(ax, point, body, times, ...)`                  | Overlay a body center path and/or translucent limb band.                                 |
| `scenario.plot_zoomed_body_path(point, bodies, times, ...)`             | Plot one or more body limb paths against the horizon in an equal-scale zoomed view.      |

### File-Backed Temporal Objects

| Method                                                 | Summary                                                     |
| ------------------------------------------------------ | ----------------------------------------------------------- |
| `TemporalGeoTiffSeriesWriter.write_layer(time, array)` | Write one timestamped GeoTIFF layer.                        |
| `TemporalGeoTiffSeriesWriter.finalize()`               | Commit a temporal GeoTIFF series and return an open reader. |
| `TemporalGeoTiffSeriesWriter.abort()`                  | Remove an in-progress temporal series staging directory.    |
| `TemporalGeoTiffSeries.time_for_layer(index)`          | Return the timestamp for a layer index.                     |
| `TemporalGeoTiffSeries.layer_for_time(time, ...)`      | Find the layer index nearest or matching a time.            |
| `TemporalGeoTiffSeries.read_layer(index)`              | Read one layer as `(array, georef)`.                        |
| `TemporalGeoTiffSeries.read_time(time, ...)`           | Read one layer selected by time.                            |
| `TemporalGeoTiffSeries.close()`                        | Close cached datasets held by the series.                   |

SPICE kernel management helpers are available under `ls.spice`.

### Trajectory Namespace

Static trajectory planning is available under `ls.trajectory`; its functions
are not duplicated at the package root.

| Name | Summary |
| ---- | ------- |
| `ls.trajectory.SlipFunction(...)` | Define piecewise-linear signed-slope travel-time factors. |
| `ls.trajectory.StaticTravelModel(...)` | Configure nominal speed, connectivity, and optional slip. |
| `ls.trajectory.static_travel_time(...)` | Compute a Dijkstra minimum-time field from one origin. |
| `ls.trajectory.static_path(...)` | Compute an A* minimum-time raster-cell path. |
| `ls.trajectory.TravelTimeResult` | Travel-time field, reached mask, grid, and normalized start. |
| `ls.trajectory.PathResult` | Reachability, travel time, and `[x, y]` path cells. |
| `ls.trajectory.dynamic_path(...)` | Compute an exact earliest-arrival path under interval occupancy. |
| `ls.trajectory.DynamicPathResult` | Dynamic cells, UTC arrivals/departures, elapsed time, and waits. |
| `ls.trajectory.SolarPowerModel` | Orientation-independent rated solar generation. |
| `ls.trajectory.BatteryModel` | Capacity, initial energy, minimum energy, and explicit ideal efficiencies. |
| `ls.trajectory.RoverPowerModel` | Separate constant drive and idle electrical loads. |
| `ls.trajectory.soc_path(...)` | Plan a replay-validated battery-aware path with exact or greedy SOC search. |
| `ls.trajectory.SocPathResult` | Dynamic path, energy timeline, algorithm/backend identity, and guarantees. |
| `ls.trajectory.SunVectorProvider` | Structural protocol for Moon-ME Sun vectors. |
| `ls.trajectory.SunlightProvider` | Structural protocol for byte-valued sunlight windows. |
| `ls.trajectory.EarthElevationProvider` | Structural protocol for Earth-elevation windows. |
| `ls.trajectory.ConfigurationSpaceProvider` | Structural protocol for Boolean occupancy windows. |

## Installation

Lunarscout requires Python 3.11 or newer.

From this repository, install the package in editable mode:

```bash
.venv/bin/python -m pip install -e .
```

The base installation supports CPU execution. On a supported NVIDIA system,
install the CUDA execution profile:

```bash
python -m pip install "lunarscout[cuda]"
```

Both profiles are imported as `import lunarscout as ls`. The `cuda` extra
installs the validated Numba-CUDA CUDA 12 user-space runtime; it does not
install an NVIDIA driver.

The `analysis` extra (pandas) enables `ls.body_vectors_ned_dataframe` and
`ls.body_azimuth_elevation_dataframe`; the `plot` extra (matplotlib) enables
`ls.plot_body_elevation(s)` and the `Scenario` plotting helpers. Without them,
those functions raise `ls.OptionalDependencyError` (code
`optional_dependency_missing`, also an `ImportError`) naming the extra to
install.

For development tools:

```bash
.venv/bin/python -m pip install -e '.[dev]'
```

### Compute Backends

Importing `lunarscout` does not import Numba, initialize CUDA, or load SPICE
kernels. Those components are loaded only when a function needs them. This
keeps ordinary scripts, notebooks, documentation builds, and CPU-only
environments lightweight.

Production horizon generation requires a supported NVIDIA GPU and the `cuda`
installation profile. Reading stored horizons and running horizon-derived
calculations do not: lightmaps,
permanent-shadow maps, safe-haven maps, and landed mission-duration maps have
CPU implementations, with CUDA acceleration selected when requested and
available. `ls.cuda.is_available()` explicitly probes whether the supported
runtime and a usable device are available. `ls.cuda.status()` additionally
reports the Numba, Numba-CUDA, CUDA toolkit, CUDA driver API, device, compute
capability, and free/total device-memory values available to that process.
Missing runtimes and devices use stable `CudaError` codes, while driver, PTX,
JIT, and kernel-execution failures are reported as structured CUDA execution
errors and never trigger a silent CPU retry.

Lunarscout uses CUDA device 0 and has no device argument. To run on another
GPU, select it with `CUDA_VISIBLE_DEVICES` before Python starts, for example
`CUDA_VISIBLE_DEVICES=1 python run.py`; that GPU then appears as device 0 to
every thread.

## Quick Start

```python
import lunarscout as ls

scenario = ls.open_scenario("/data/mons_mouton")
dem, georef = ls.read_geotiff(scenario.dem_path())

if georef is None:
    raise ValueError("The DEM is not georeferenced.")

slope_deg, slope_georef = ls.slope(
    dem,
    georef,
    output_nodata=-9999.0,
)

ls.write_geotiff("analysis/slope.tif", slope_deg, slope_georef)
```

`Scenario` provides filesystem-safe access to standard paths below an existing
scenario root. Its standard paths are `dem.tif`, `horizons`, `hillshade.tif`,
`slope.tif`, `aspect.tif`, and `roughness.tif`. It does not read
`scenario.db`, register products, publish layers, create directories, or own
application state.

```python
scenario.dem_path()
scenario.root_path()
scenario.horizons_path()
scenario.hillshade_path()
scenario.slope_path()
scenario.aspect_path()
scenario.roughness_path()
scenario.output_path("analysis/result.tif")
```

Scenario-relative path methods reject absolute paths, parent traversal, and
symlink escapes.

## Core Concepts

### GeoTIFFs and GeoReference

GeoTIFF reads return a NumPy array plus optional `GeoReference` metadata:

```python
array, georef = ls.read_geotiff("dem.tif")
```

Use the `GeoReference` when converting between raster coordinates and map
coordinates, comparing grids, or writing derived products.

TODO: Add a complete georeferencing example with coordinate conversion.

### Terrain Products

Lunarscout provides slope, aspect, and hillshade-style operations for
georeferenced rasters:

```python
slope_deg, slope_georef = ls.slope(dem, georef)
aspect_deg, aspect_georef = ls.aspect(dem, georef)
shade, shade_georef = ls.hillshade(dem, georef)
```

TODO: Document nodata handling and units for each terrain operation.

### Grid Alignment

Grid compatibility is never inferred from array shape alone. Verify compatible
rasters before combining them:

```python
ls.require_same_grid(left_georef, right_georef)
```

Align explicitly when grids differ:

```python
aligned, aligned_georef = ls.align(
    source,
    source_georef,
    to=right_georef,
    resampling="bilinear",
)
```

### Region Analysis

Connected-region helpers can label, measure, filter, and outline raster masks:

```python
labels, labels_georef = ls.label_regions(candidate_mask, georef)
sizes, sizes_georef = ls.region_sizes(candidate_mask, georef)
large_regions, large_regions_georef = ls.filter_regions_by_size(
    candidate_mask,
    georef,
    threshold=100,
)
borders, borders_georef = ls.find_borders(large_regions, large_regions_georef)
```

These established array-oriented functions treat nonzero numeric cells as
true, preserve masked/nodata cells, and use eight-neighbor connectivity by
default. Pass `connectivity=4` for cardinal neighbors only; `4` and `8` are the
only accepted values. Cleanup erosion/opening uses the selected connectivity.

Map algebra provides eager Boolean-`Raster` adapters with canonical validity:

```python
labels = ls.map_algebra.label_regions(candidate, connectivity=8)
sizes = ls.map_algebra.region_sizes(candidate, connectivity=8)
large = ls.map_algebra.filter_regions_by_size(
    candidate, threshold=100, comparator=">=", connectivity=8,
)
borders = ls.map_algebra.find_borders(large, connectivity=8)
```

The adapters require a Boolean `Raster`; numeric nonzero truthiness is not
implicit in map algebra. Labels and sizes are `int32`, filtered regions and
borders are Boolean, units are cleared, and the input grid and validity mask
are preserved. They are eager-only. File-backed connected-component labeling
and cross-window reconciliation remain deferred.

## Temporal Data

Time domains use UTC coordinates and include an aligned stop value:

```python
time_range = ls.times(
    "2027-01-01T00:00:00Z",
    "2027-01-02T00:00:00Z",
    step_hours=2,
)
```

`TemporalCube` stores an in-memory `(time, y, x)` NumPy array with UTC time
coordinates and a spatial `GeoReference`:

```python
cube = ls.TemporalCube(values, time_range, georef)
mean, mean_georef = ls.temporal_mean(cube)
```

Large or persistent time series can be stored as one tiled, compressed,
single-band GeoTIFF per timestamp, plus a manifest and optional VRT:

```python
series = ls.write_temporal_cube(
    "sun_fraction.temporal",
    cube,
    signal_name="sun_fraction",
    units="fraction",
)

layer, layer_georef = series.read_time(
    "2027-01-01T12:00:00Z",
    method="nearest",
)

streamed_mean, mean_georef = ls.temporal_mean(series)
```

With `overwrite=True`, `write_temporal_cube` replaces only an empty directory
or an existing Lunarscout temporal series (a `manifest.json` declaring the
series format). Any other directory raises `TemporalSeriesWriteError` with code
`temporal_series_destination_not_series` before any layer is written, and is
left untouched.

`TemporalGeoTiffSeries` has no `.values` property. Direct reads use bounded
caches, and temporal reducers stream layers without constructing a full
three-dimensional cube.

Incremental producers can write a file-backed series without first creating a
`TemporalCube`:

```python
with ls.TemporalGeoTiffSeriesWriter(
    "sun_fraction.temporal",
    georef=georef,
    dtype=np.float32,
    progress_callback=on_progress,
    cancellation_requested=is_cancelled,
) as writer:
    for time, layer in generated_layers:
        writer.write_layer(time, layer)

series = writer.result
```

The writer validates each layer, writes into a staging directory, and publishes
the completed series only after the manifest, VRT, and completion digest are
ready.

## SPICE Local-Frame Histories

Lunarscout can calculate Sun and Earth position histories at a lunar surface
point using SpiceyPy and NAIF kernels. The notebook-facing API uses
planetocentric lunar longitude/latitude in degrees:

```python
from datetime import timedelta

point = ls.LonLat(longitude=0.0, latitude=-89.0)
sample_times = list(
    ls.iter_times(
        "2027-01-01T00:00:00Z",
        "2027-01-02T00:00:00Z",
        timedelta(hours=1),
    )
)
```

`iter_times` returns timezone-aware UTC `datetime` values and includes the stop
time when it is aligned to the step.

### Kernel Loading

SPICE kernels are not loaded at package import time. By default, SPICE-backed
functions call `ls.spice.ensure_default_kernels()`, which downloads any missing
default NAIF kernels, verifies their SHA-256 checksums from the checked-in
manifest, generates a temporary meta-kernel, and furnishes it through
SpiceyPy.

Default kernels are cached under:

```text
$LUNARSCOUT_SPICE_KERNEL_DIR
```

or, when that is unset:

```text
$XDG_DATA_HOME/lunarscout/spice/kernels
```

with fallback:

```text
~/.local/share/lunarscout/spice/kernels
```

Download explicitly when desired:

```python
downloaded = ls.spice.download_default_kernels()
```

Use `overwrite=True` to refresh cached files:

```python
ls.spice.download_default_kernels(overwrite=True)
```

If you manage kernels yourself, furnish a path or list of paths. By default,
this disables default autoloading for the current Python process:

```python
ls.spice.furnish("/data/spice/my_project.tm")
ls.spice.furnish(["/data/spice/a.bsp", "/data/spice/b.tpc"])
```

You can also set `LUNARSCOUT_SPICE_META_KERNEL` before Python starts to use a
specific meta-kernel as Lunarscout's default. Kernel state helpers are available
under `ls.spice`, including:

```python
ls.spice.ensure_default_kernels()
ls.spice.reload_default_kernels()
ls.spice.unload_default_kernels()
ls.spice.clear_kernels()
ls.spice.default_kernels_loaded()
ls.spice.autoload_enabled()
ls.spice.set_autoload_enabled(True)
```

### Vectors and Angles

The local Cartesian frame is lunar NED:

- `x`: north, tangent to increasing planetocentric latitude;
- `y`: east, tangent to increasing longitude; and
- `z`: down, toward the Moon center and opposite local up.

Returned vectors are position/range vectors in kilometers, not unit vectors.
Supported body names are currently `"sun"` and `"earth"`.

```python
vectors = ls.body_vectors_ned(point, "sun", sample_times)
```

`vectors` is a `float64` NumPy array shaped `(time, 3)` with columns `x`, `y`,
and `z`.

DataFrame output is also available:

```python
df = ls.body_vectors_ned_dataframe(point, "earth", sample_times)
```

The azimuth/elevation convention is:

- azimuth `0 deg` is north;
- azimuth `90 deg` is east; and
- elevation increases upward, with `+90 deg` straight up.

```python
angles = ls.body_azimuth_elevation(point, "sun", sample_times)
angle_df = ls.body_azimuth_elevation_dataframe(point, "sun", sample_times)
```

`angles` is a `float64` NumPy array shaped `(time, 2)` with columns `azimuth`
and `elevation`, in degrees. DataFrame columns are `time`, `azimuth`, and
`elevation`.

Pass `ensure_kernels=False` to SPICE-backed functions when you have already
furnished kernels and do not want Lunarscout to check defaults:

```python
vectors = ls.body_vectors_ned(
    point,
    "sun",
    sample_times,
    ensure_kernels=False,
)
```

### Plotting

Matplotlib helpers return `(fig, ax)` for notebook customization:

```python
fig, ax = ls.plot_body_elevation(point, "sun", sample_times, grid=True)
```

Overlay multiple bodies:

```python
fig, ax = ls.plot_body_elevations(
    point,
    ["sun", "earth"],
    sample_times,
    grid=True,
)
```

## Horizons and Lighting Products

### Current API Status

Scenario helpers for generating, locating, reading, and plotting horizon tiles
are public. Python-only public functions also generate lightmaps, PSR,
Sun/Earth terrain-relative elevation, safe havens, and all four landed
mission-duration products.

The exact candidate signatures, defaults, shared behavior, open cleanup
recommendations, and approval checklist are collected in
[`PUBLIC_API_REVIEW.md`](PUBLIC_API_REVIEW.md).

Do not import `_numba_horizon` modules in user code. Use the root functions or
the corresponding `Scenario` conveniences. All downstream functions default
to `backend="auto"`; use `"cpu"` to avoid touching CUDA or `"cuda"` to require
CUDA without fallback. They return the completed `Path`.

```python
output = scenario.lightmap(
    "analysis/lightmap.tif",
    times=ls.times(
        "2029-01-01T00:00:00Z",
        "2029-01-02T00:00:00Z",
        step_hours=6,
    ),
    backend="auto",
    verbose=True,
)
```

Supplying `sun_vectors_m=` or `earth_vectors_m=` with a matching `TimeRange`
avoids SPICE import and kernel loading. Generate those exact product-ready
Moon-ME meter vectors explicitly with `ls.body_vectors_moon_me("sun", times)`
or `ls.body_vectors_moon_me("earth", times)`. `verbose=False` is the default. Applications
can instead use `progress_callback` for a monotonic durable fraction and
`progress_event_callback` for immutable stage, backend, patch, and path detail.
Cancellation uses `cancellation_requested`. Compatible staged jobs resume by
default; `start_fresh=True` discards staged state, while `overwrite=True`
protects an existing completed output until replacement publication.

### Generating Horizons

Horizon generation is CUDA-only and therefore has no `backend` argument. The
first DEM supplies the output grid; later DEMs extend the terrain coverage in
the order supplied. In a multi-DEM run, each ray continues at its own
coverage boundary through successive DEMs. The marcher uses the last row or
column's nearest post when a complete bilinear neighborhood is unavailable.
DEMs may differ in extent, resolution and projection, but all
must share one reference sphere radius; otherwise the call raises
`ls.GridError` with code `horizon_dem_radius_mismatch`. Lunarscout cannot
check that the DEMs' elevations use the same vertical datum beyond that
radius. Every DEM value, horizon and product pixel describes its cell centre
(pixel-is-area), as `GeoReference.pixel_to_projected` does by default; GDAL
converts point-registered rasters to this convention when they are read.
The root function returns the resolved output directory:

```python
horizons = ls.generate_horizons(
    "/data/site/horizons",
    [
        "/data/site/dem.tif",
        "/data/regional-dem.tif",
    ],
    observer_height_m=0.0,
    compress=True,
    verbose=True,
)
```

The Scenario convenience automatically places the canonical primary DEM first:

```python
horizons = scenario.generate_horizons(
    surrounding_dems=["surrounding/regional.tif"],
    compress=True,
)
```

By default, generation skips tiles found in the existing file inventory.
`overwrite=True` regenerates all tiles, including legacy compressed tiles
whose horizons need to be regenerated to recover clipped jumps.
`skip_failed_patches=True` records a
patch whose own calculation fails, finishes the remaining patches, and then
raises `ls.HorizonGenerationError` with code `horizon_patches_failed` listing
the failed patches; CUDA faults, cancellation and storage errors still stop
the run at once. Explicit cancellation and both progress
callback forms use the same contracts as downstream products. If a compatible
NVIDIA CUDA device cannot be initialized, the call raises `ls.CudaError` and
does not fall back to a CPU generator.

### Reading Stored Horizons

Scenario helpers locate and read existing horizon tiles. DEM pixel
coordinates are zero-based, with `x` as column and `y` as row. Horizon patches
are 128 by 128 pixels.

```python
patch_x, patch_y = scenario.horizon_patch_pixel(x=257, y=130)
patch_row, patch_col = scenario.horizon_patch_row_col(x=257, y=130)

horizon_file = scenario.horizon_file_path(
    x=257,
    y=130,
    observer_height_decimeters=0,
)

horizon = scenario.horizon_for_pixel(
    x=257,
    y=130,
    observer_height_decimeters=0,
)
if horizon is not None:
    assert horizon.shape == (1440,)
    assert str(horizon.dtype) == "float32"

scenario.close_horizon_file()
```

`horizon_file_path()` and `horizon_for_pixel()` prefer compressed `.cbin`
tiles, fall back to `.bin`, and return `None` when neither file exists. The
single-pixel horizon reader supports both formats and caches one open tile file
handle for repeated calls.

The same data can be accessed from lunar longitude/latitude points:

```python
point = ls.LonLat(longitude=-45.0, latitude=-85.0)
x, y = scenario.lonlat_to_dem_pixel(point)

fig, ax = scenario.plot_horizon(
    point,
    observer_height_decimeters=0,
    center_azimuth=0.0,
)
```

Horizon plots use 1440 azimuth samples. Sample 0 is north, sample 360 is east,
and `center_azimuth` selects the center of the displayed
`[center - 180, center + 180)` azimuth window.

Sun and Earth positions can be overlaid on a horizon plot. Overlay helpers use
the existing Matplotlib axis azimuth window by default, so they can be layered
onto a horizon plot or onto an empty azimuth/elevation background. Sun overlays
default to gold and Earth overlays default to blue.

```python
sample_times = ls.times(
    "2027-01-01T00:00:00Z",
    "2027-01-02T00:00:00Z",
    step_hours=2,
)
```

Use `body_azimuth_elevation()` when you need numeric body positions. It returns
a NumPy array with shape `(time_count, 2)`: column `0` is azimuth in degrees,
and column `1` is elevation in degrees. Azimuth `0` is north and azimuth `90`
is east.

```python
angles = ls.body_azimuth_elevation(point, body="sun", times=sample_times)
```

Use `body_azimuth_elevation_over_horizon()` to subtract a local 1440-sample
horizon from the body elevation. The horizon is sampled at `0.25` degree
azimuth spacing, with sample `0` north and sample `360` east. The function
linearly interpolates between the two horizon samples surrounding the body's
true azimuth, then returns `(azimuth, elevation_over_horizon)`:

```python
dem_x, dem_y = scenario.lonlat_to_dem_pixel(point)
horizon = scenario.horizon_for_pixel(
    round(dem_x),
    round(dem_y),
    observer_height_decimeters=0,
)
angles_over_horizon = ls.body_azimuth_elevation_over_horizon(
    point,
    body="sun",
    times=sample_times,
    horizon=horizon,
)
```

For scenario-backed lookups, use the Scenario convenience method. It converts
the lon/lat point to the nearest DEM pixel, fetches the matching horizon file,
and returns the same `(azimuth, elevation_over_horizon)` array:

```python
angles_over_horizon = scenario.body_azimuth_elevation_over_horizon(
    point,
    body="sun",
    times=sample_times,
    observer_height_decimeters=0,
)
```

```python
fig, ax = scenario.plot_horizon(point, center_azimuth=90.0)

scenario.plot_body_position(
    ax,
    point,
    body="sun",
    time="2027-01-01T12:00:00Z",
    style="center",
)

scenario.plot_body_position(
    ax,
    point,
    body="earth",
    time="2027-01-01T12:00:00Z",
    style="limb",
)
```

Use `plot_azimuth_elevation_axes()` when you want the same plotting coordinate
system without drawing a horizon line:

```python
fig, ax = scenario.plot_azimuth_elevation_axes(
    center_azimuth=180.0,
    elevation_limits=(-10.0, 20.0),
)
```

Use `plot_body_path()` to overlay a body path across a sequence of datetimes.
The `style` argument controls what is drawn:

- `style="center"` draws one line through the body center.
- `style="limbs"` draws a filled band between the apparent lower and upper
  limbs. The band uses the body color with `alpha=0.5` by default.
- `style="center_and_limbs"` draws both the center line and the filled limb
  band.

The Sun apparent diameter is modeled as `0.536` degrees, and the Earth apparent
diameter is modeled as `2.0` degrees. `times` may be any iterable of datetimes
or the `TimeRange` returned by `ls.times()`.

```python
scenario.plot_body_path(
    ax,
    point,
    body="sun",
    times=sample_times,
    style="center_and_limbs",
    label="Sun",
)

scenario.plot_body_path(
    ax,
    point,
    body="earth",
    times=sample_times,
    style="limbs",
    label="Earth",
)
```

`plot_body_path()` returns the Matplotlib artist it created. For
`style="center_and_limbs"`, it returns `(center_line, limb_band)`. Plot keyword
arguments are passed through to Matplotlib; for example, `alpha=0.25` changes
the limb band opacity and `color="black"` overrides the default body color.

Use `plot_zoomed_body_path()` when you want a focused horizon view around one
or more Sun/Earth paths. It fetches the scenario horizon for the lon/lat point,
frames all body centers sampled by the `TimeRange`, keeps horizontal and
vertical degrees at the same scale, and leaves the horizon visible across the
bottom of the plot. Each body is drawn as a full-opacity limb at the first time
sample and as a translucent filled band between its lower and upper limbs over
the full time range:

```python
fig, ax = scenario.plot_zoomed_body_path(
    point,
    bodies=["sun", "earth"],
    times=sample_times,
    observer_height_decimeters=0,
)
```

The standalone `plot_body_elevations()` helper plots body elevation over time.
Pass `horizon=` to plot elevation over that horizon instead of absolute
elevation:

```python
fig, ax = ls.plot_body_elevations(
    point,
    bodies=["sun", "earth"],
    times=sample_times,
    horizon=horizon,
)
```

The Scenario method accepts the same plotting arguments and can fetch the
horizon for the lon/lat point when `over_horizon=True`:

```python
fig, ax = scenario.plot_body_elevations(
    point,
    bodies=["sun", "earth"],
    times=sample_times,
    over_horizon=True,
    observer_height_decimeters=0,
)
```

If `horizon=` is provided, that explicit horizon is used and no scenario
horizon is fetched, even when `over_horizon=True`.

### Horizon Generation Contract

Horizon generation enumerates the DEM in row-major 128 by 128 patches,
including partial patches along the right and bottom edges. Every horizon file
still has the fixed 128 by 128 shape. Pixels outside the valid DEM extent in an
edge file are filled with `-50` degrees; downstream raster products also mark
those pixels invalid so the padding cannot be mistaken for measured terrain.

Each valid pixel has 1,440 `float32` elevation-angle samples at 0.25-degree
azimuth spacing. Sample 0 is north and sample 360 is east. Files use a
pixel-major layout with azimuth samples contiguous within each pixel:

```text
horizon[pixel_y, pixel_x, azimuth_index]
```

The generator uses direct terrain samples in the first 40 metres of each
ray and retains the fitted march's existing samples from 40 metres onward.
For nested DEMs, the direct samples follow each ray's coverage boundaries.
Use `overwrite=True` to regenerate existing tiles with this sampling.

**Horizon and lighting accuracy.** At one reference pixel per tile on 15
held-out tiles at 0 m observer height, mean absolute horizon error fell
from 0.01300 to 0.00384 degrees against direct spherical ray tracing.
Across 525,960 pixel-time observations per lighting measure, Sun-fraction
errors above five percentage points fell from 603 to 216, and Earth
line-of-sight errors fell from 11 to 9. See the
[holdout accuracy report](horizon-prefix-replacement.md#15-tile-holdout).

The production generator reproduced all 20 pilot and holdout tiles byte for
byte against the tested replacement, including the horizon set by a crest
508 m away. At 1.5 and 10 m observer heights, horizon and lighting accuracy
matched the previous generator at the preselected audit pixels. On each of
the seven raised-height tiles with changed horizons, the largest angular
change moved closer to the direct reference. See the
[production verification report](horizon-prefix-replacement.md#production-verification).

**Directory layout and file naming.**  Horizon tiles are organised in
row-major directories below the scenario ``horizons/`` root.  The directory
hiearchy mirrors the DEM grid: a tile at pixel origin
``(tile_x, tile_y)`` lives under ``horizons/{tile_y:05d}/``.  Each tile is
identified by an observer height in decimetres:

```text
horizons/
  00000/horizon_00000_00000_000.cbin
  00000/horizon_00000_00128_000.cbin
  00128/horizon_00128_00000_000.cbin
  ...
```

The file stem is ``horizon_{tile_y:05d}_{tile_x:05d}_{height_dm:03d}`` where
``height_dm`` is the observer height rounded toward zero to three zero-padded
decimal digits.  The maximum nameable observer height is 99.9 metres (999 dm).

**File format selection.**  Readers prefer compressed ``.cbin`` tiles.  When
only a ``.bin`` file exists it is read in preference to an absent ``.cbin``.
For each tile, lookup checks the ``{tile_y:05d}`` subdirectory first, then
the horizon root; within a directory, ``.cbin`` is preferred.  Files without
``.bin`` or ``.cbin`` extensions are ignored.

**Uncompressed ``.bin`` format.**  Each ``.bin`` file contains the logical
horizon array ``(128, 128, 1440)`` written pixel-major (outermost axis is y)
in little-endian ``float32`` with no header.  Total size: exactly
``128 × 128 × 1,440 × 4 = 94,371,840`` bytes.

**Compressed ``.cbin`` format.**  Each pixel's 1,440-sample horizon is encoded
independently as a variable-length byte block. New files start with the
four ASCII bytes ``LCBN``, the unsigned 16-bit little-endian version ``3``,
and the unsigned 16-bit little-endian header length ``520``. The remaining
512 header bytes hold 128 unsigned 32-bit little-endian offsets from the
start of the file, one per tile row. Each offset points to the length prefix
of that row's first pixel. Every block has an unsigned 16-bit little-endian
length followed by its encoded bytes.

LunarScout also reads v2 files, which have an eight-byte header and no row
index. It recognizes headerless v1 files by the standard tile filename and
an in-range first block length. Both formats use sequential lookup for
single-pixel reads.

The compression scheme quantises ``float32`` degrees to a signed 16-bit
integer: ``quantised = round(saturate(horizon, -50.0, 50.0) × 32767 / 50.0)``.
The first sample is stored as a signed 16-bit big-endian value.  Subsequent
samples use a variable-length signed delta:

- Deltas from −64 to +62 use one byte.
- Other deltas from −16,384 to +16,383 use two bytes in big-endian with
  the high bit of the first byte set.
- Larger jumps use the byte ``0x3F`` followed by the new absolute angle as
  a signed 16-bit big-endian value. The next delta is relative to that angle.

The maximum block length in versions 2 and 3 is ``2 + 3 × 1,439 = 4,319`` bytes.

A valid tile contains exactly ``128 × 128`` length-prefixed blocks after
the header. Tile validation checks every block for exactly 1,440 samples
and rejects incorrect row offsets, truncated values, unsupported versions
and trailing bytes.

The generator combines an ordered list of DEMs cumulatively: the horizon from
an earlier DEM participates in hierarchy culling for later DEMs.
Maximum-elevation pyramids remain resident on the GPU across patches. CPU
preparation, CUDA work, compression, and file writing stream the region instead
of retaining a regional horizon cube. The current scheduler uses a one-item
prepared-patch queue, a one-item writer queue, one CUDA stream, and a reusable
pool of segment and output device buffers. Multiple streams were measured but
did not materially improve throughput on the evaluation workload.

The one-patch queue bounds keep preparation and compression/writing hidden in
steady state. Neighboring-patch segment caching is intentionally disabled:
segment generation is already hidden by CUDA execution, so a row-sized cache
would currently add memory and eviction complexity without measured benefit.
This decision must be revisited if a future workload leaves the CUDA consumer
waiting for prepared work; parallel CPU preparation should be measured at the
same time.

Completed files are skipped by default. New files are staged and atomically
published so a failed calculation cannot look complete or destroy an existing
completed file.

There is intentionally no production CPU fallback for horizon generation; the
CPU implementation is too slow for operational use. CUDA kernels cannot be
interrupted while running, so cancellation is checked between bounded patch
units. Kernel compilation is lazy. The CPU and CUDA functions request Numba
disk caching so compatible compiled artifacts can be reused by a later Python
process; requiring a long-lived worker would not suit notebooks or short
scripts. In the measured fresh-process case, cache reuse reduced the first CPU
segment generation plus first CUDA execution from 13.85 to 7.31 seconds. CUDA
context creation and the real first kernel execution still have startup cost.

On the representative 16-patch sustained benchmark, the selected pipeline
processed 0.179 patches per second, used about 9.02 GB of host memory, and
peaked at 4,458 MiB of GPU memory. These figures include compression and
staged file writes, but are hardware- and terrain-specific; see the
[Phase 6 pipeline evaluation](numba-horizon-phase-6-production-pipeline.md)
for scope and detailed timings.

Ray segments are normally computed exactly every 8 pixels and translated to
the pixels between. Near a geographic pole, true north turns quickly from
pixel to pixel, so translated rays point the wrong way (mean errors of 6 deg
at the pole on a 20 m DEM). Every 128 x 128 patch with a pixel within 160
pixels of a pole projected into the primary DEM therefore computes exact
rays for every pixel. Such a patch needs about 1.6 GiB of segment memory per
DEM (64 times the normal amount) and about 10 seconds of extra CPU time, and
the pipeline may hold up to five prepared patches at once, so a polar run can
temporarily need up to about 8 GiB more host memory and 3.3 GiB more GPU
memory per DEM. Patches farther from a pole are unaffected.

Beyond about 1.5 milliradians of range per pixel (about 13 km on a 20 m
grid), level-0 ray steps grow longer than a pixel. The step length is chosen
so that it cannot jump over terrain rising more slowly than about 30 degrees
relative to the ray; steeper distant terrain can be missed, which biases
horizons low.

Other known sampling limits:

- Each pixel's horizon is sampled along 1,440 rays, 0.25 degrees apart. Rays
  are 87 m apart at 20 km and 436 m apart at 100 km, so a narrow ridge or
  peak can fall between rays.
- When a fitted ray samples the last row or column of a DEM, it reads the
  elevation at the nearest post directly. This lets inward rays continue
  from an edge post. The pass stops when the ray leaves the array. To cover
  terrain beyond the primary DEM, supply an outer DEM.
- Compressed `.cbin` tiles store horizons as 16-bit integers spanning -50 to
  +50 degrees, so a horizon steeper than +50 degrees is stored as +50 and an
  unobstructed direction as -50. Near the poles the Sun never rises high
  enough for this to change a product; at lower latitudes, use
  `compress=False` (`.bin`, 32-bit floats) if horizons above 50 degrees
  matter.

#### Near-field terrain-model uncertainty

A DEM gives one elevation per pixel. Between pixels, horizon generation
assumes a bilinear surface, which never rises above its highest corner. The
real surface is unknown below the DEM's resolution, and a different but
equally defensible assumption gives noticeably different horizons when the
horizon is set by nearby terrain.

On one 20 m LOLA polar tile (2026-10-09), re-tracing rays through a smooth
curvature-minimizing (interpolating cubic) surface instead of bilinear
changed horizons by these mean amounts, grouped by distance to the terrain
that sets the horizon, for horizons between -2 and 5 degrees:

| Distance to the limiting terrain | Mean change, cubic vs bilinear |
|---|---|
| 0 to 100 m | 0.35 to 0.37 deg |
| 100 to 500 m | 0.08 deg |
| 500 m to 2 km | 0.03 deg |
| beyond 2 km | 0.002 deg |

About half of those rays were limited within 500 m. Treat these figures as
the terrain-model uncertainty of horizons set by terrain within a few hundred
metres: it is larger than the code's numerical error (about 0.015 deg mean
against an exact calculation on the same bilinear surface) and comparable to
the Sun's apparent diameter (about 0.53 deg). Sunlight fractions, lit/unlit
decisions and durations near the Sun's rising and setting inherit it. The
figures come from one tile; other terrain, resolutions and latitudes may
differ, and neither surface has been checked against observed illumination.
The evidence and options are in `docs/numba-horizon-terrain-interpolation.md`.

### Scientific Algorithm Identifiers

Every downstream product records the algorithm that produced it in
staged-job manifests and durable restart metadata.  These identifiers are
public compatibility promises for ``0.1.0rc1``:

| Algorithm identifier                          | Product family       | Description |
| --------------------------------------------- | -------------------- | ----------- |
| ``lightmap-builder-sun-fraction``             | lightmap             | 16-slice solar disk, 0.27° half-angle, truncating uint8 encoding |
| ``psr-upper-solar-limb``                      | PSR                  | Five-viewpoint vector reduction, upper-solar-limb semantics |
| ``sun-center-local-horizon-elevation``        | Sun elevation        | Sun-center terrain-relative elevation at interpolated horizon azimuth |
| ``earth-center-local-horizon-elevation``      | Earth elevation      | Earth-center terrain-relative elevation at interpolated horizon azimuth |
| ``safe-haven-hibernation-by-outage-start``    | safe havens          | Best power-negative time per hibernation starting in each calendar month, one-pass state machine |
| ``safe-haven-joint-operating-total``          | safe havens          | Hours per month with Earth available and the Sun at least the operating fraction |
| ``safe-haven-joint-operating-longest-run``    | safe havens          | Longest joint-operating run, credited to the month it starts in |
| ``landed-mission-sunlight-duration``          | mission duration     | Longest sunlight-fraction run per candidate interval |
| ``landed-mission-sun-elevation-duration``     | mission duration     | Longest Sun terrain-relative elevation run per candidate interval |
| ``landed-mission-sunlight-earth-elevation-duration`` | mission duration | Longest combined sunlight + Earth elevation run per candidate interval |
| ``landed-mission-sun-earth-elevation-duration`` | mission duration   | Longest combined Sun + Earth elevation run per candidate interval |

The shared algorithm version is ``phase6b-v1``.  These identifiers and the
version appear in ``.manifest.json`` sidecars, the ``algorithm`` and
``algorithm_version`` fields of restart metadata, and may appear in future
GeoTIFF metadata tags.  Callers should not parse these fields for control
flow, but they may use them to verify that a staged or completed product was
computed with the expected algorithm.

### Shared Tiled-Product Pipeline

For safe-haven products, `backend="cuda"` calculates Sun visibility, Earth
elevation, and the monthly reduction on the GPU. Lighting batches and the
per-pixel state machine's state remain in device memory. Only the completed
monthly patches of the three products are copied to the CPU for optional output
conversion, compression, and writing. This avoids transferring and reducing each
timestamp's lighting raster on the CPU. Memory is bounded by patch size,
time-batch size, and the number of monthly bands, without a full time cube.
`backend="auto"` selects a complete CUDA calculation path or a complete CPU
fallback; the Sun and Earth calculations do not select different backends.
Cancellation is checked between CUDA time batches, and each patch remains
one resumable work unit across all its monthly bands.

Horizon-derived products are computed patch-major because reading a horizon
tile is often more expensive than applying all requested times or reductions
to that tile. The shared pipeline follows this pattern:

1. load one horizon file;
2. calculate every requested result for that 128 by 128 patch; and
3. write the corresponding compressed GeoTIFF tile or tiles.

Outputs cover the full DEM grid and use compressed 128 by 128 tiles by default;
`compress=True` is the default on every downstream operation. Pixels with no
horizon tile, and out-of-DEM pixels, are marked invalid with the dataset mask;
the final progress event reports the number of invalid patches. A horizon tile
that exists but cannot be read (truncated, undecodable, or containing NaN)
raises `HorizonFormatError` with code `horizon_tile_unreadable`, naming the
tile, instead of becoming an invalid patch. Byte products physically store zero at invalid pixels by default (or the
caller's explicit `invalid_value`), but that payload remains a potentially
valid science value and is not a nodata sentinel. Float products physically
store and declare `nodata=np.nan` by default. Consumers should use the dataset
mask as the authoritative validity representation for both families.

Pixels whose DEM node is invalid (NaN, the DEM's declared nodata value, or at
or below -20000 m) have no terrain to stand on, so their horizons are
meaningless; every downstream operation marks them invalid in the same way.
Each patch's DEM window is checked just before the patch is written, so a DEM
without holes costs one small check per patch. Pass
`skip_dem_nodata_check=True` to skip the check for a DEM known to contain no
invalid nodes. Staged work resumes only with the same setting.

Multi-time products are BigTIFF files with one band per UTC time. Each band is
made of 128 by 128 tiles, compressed by default. Pass `compress=False` for
tiled but uncompressed output. The band stores its ISO-8601 UTC timestamp
and the dataset stores the complete ordered timestamp list. This layout is
intended for mission-scale histories, such as two years sampled every six
hours, and stays within TIFF's 65,535-band limit. A 74-year Metonic history is
reduced while calculating a PSR map rather than stored as a time-series TIFF.

Downstream operations can transform each valid calculated patch just before it
is written by supplying `output_transform`, `output_dtype`, and optionally
`output_transform_id`. NumPy dtype forms such as `np.uint16`,
`np.dtype("uint16")`, and `"uint16"` are equivalent. A supplied transform must
preserve the patch shape and return exactly the requested dtype. An omitted
transform ID matches another omitted ID on restart; callers may supply a
stable ID when they want restart metadata to guard against inadvertently
changing transform behavior. Integer conversion of a float product also
requires an explicitly representable integer `nodata` value because NaN cannot
be stored in an integer dtype.

Product backends use `backend="auto"`, `"cpu"`, or `"cuda"`. `auto` selects
CUDA when it is usable and otherwise runs the CPU implementation. CPU support
is an operational fallback for every horizon-derived product described below,
not merely a diagnostic reference. Small CPU/CUDA floating-point differences
are acceptable; values close to a hard threshold can amplify a tiny numerical
difference into a larger duration difference.

### Sun and Earth Vectors

Product-level functions accept explicit Moon-ME Cartesian vectors as
`float64` arrays shaped `(time, 3)`, paired with UTC timestamps. Supplying
vectors overrides time-driven vector generation, which makes controlled tests
and externally generated ephemerides possible.

At the higher level, Lunarscout generates realistic vectors with SpiceyPy.
Exact per-timestamp UTC-to-ephemeris-time conversion is the default. A faster
anchored conversion may be selected only for a calculation and time range
where its equivalence to exact conversion has been demonstrated. In
particular, mission pointing requires subsecond accuracy; a coarse historical
PSR sampling can tolerate a different error budget, but still needs explicit
product-level justification.

### Time-Series Lightmaps

A lightmap is a `uint8` BigTIFF with one band per requested time. Each pixel is
the modeled visible fraction of the solar disk, encoded by truncating
`255 * fraction`. The current model samples 16 solar-disk slices and uses a
0.27-degree apparent solar half-angle.

The calculation loads one horizon tile, loops over all time batches, and writes
one 128 by 128 output tile to each time band before moving to the next horizon
file. Time batching bounds working memory without changing the file's
band-per-time organization.

### Body-Elevation Products

The shared vector and horizon-sampling primitives also calculate Sun- or
Earth-center elevation relative to the interpolated local terrain horizon at
the body's azimuth. The public `generate_sun_elevation()` and
`generate_earth_elevation()` functions stream these values into `float32`
BigTIFF bands through the same patch-major writer; the calculation also feeds
mission-duration products. Geometric elevation above a smooth local horizontal
plane is available from the SPICE angle APIs, but is not substituted for
terrain-relative elevation in lighting products.

### Permanent Shadow

The permanent-shadow-region product is a single-band `uint8` GeoTIFF. Value
255 means the upper solar limb never clears the interpolated local horizon
under the defined sampling and apparent-diameter model; value 0 means that it
does. Invalid pixels have the configurable invalid payload plus an invalid
dataset mask.

In QGIS, render PSR as a paletted or unique-values layer with both 0 and 255
enabled. Value 0 is valid non-PSR science data, not nodata. Use the dataset mask
for transparency; do not configure zero itself as transparent or nodata.

The calculation does not create a Metonic lightmap cube. It chooses the
highest Sun vector in each horizon azimuth bin as seen from the four DEM
corners and center, unions those candidates, and reduces them directly into
one output tile per horizon patch.

PSR status is a statement about the DEM's terrain model, not about the real
surface below its resolution. Near the poles the Sun stays within a few
degrees of the horizon, so whether a pixel is ever lit often depends on
terrain within a few hundred metres, where the terrain-model uncertainty is
largest (see "Near-field terrain-model uncertainty"). The PSR status of very
small regions, a few pixels across, is probably dominated by terrain below
the resolution of orbital DEMs, such as small craters and boulders, and
should be treated as unreliable.

### Safe-Haven Maps

`ls.generate_safe_haven_products` writes three monthly screening maps from one
pass over the Sun and Earth. They help choose where to study a landing site in
more detail for a small solar-powered rover that is operated over a
line-of-sight link from Earth. They do not model a particular rover, battery or
route.

When Earth is lower than 2 degrees above a pixel's own horizon there is no
reliable link, and the rover hibernates until the link returns. A
*hibernation* is one such interval. While hibernating the rover is
power-negative whenever less than 20 percent of the solar disk is visible
(*shadow*). Two shadow runs separated by a sunlit gap shorter than
`merge_gap_hours` (default 24) count as one run, because a rover cannot recharge
in a short gap.

* **Hibernation map.** The score of a hibernation is the length of the longest
  shadow run that touches it, including the parts before and after the outage.
  A hibernation with no shadow on it scores 0, the best possible. A hibernation
  is credited to the calendar month in which it starts, and to no other, so
  none is counted twice. If two start in one month, the band holds the
  better (smaller) score. A band is NaN where no hibernation starts in the
  month, which includes months where Earth is always below the threshold, and
  where the month begins inside a hibernation that started earlier.
* **Earth-side pixels.** Near the Earth-facing edge of the map Earth may stay
  above the threshold through a whole 27-day Earth cycle, so there is no outage.
  Such a cycle gets a *degenerate outage*: one sample at the minimum of Earth's
  elevation above a flat horizon, when Earth stays above the threshold for
  `degenerate_outage_window_hours` (default 24, or 15 steps for steps shorter than
  1.6 hours) either side. It is a one-sample hibernation scored like any other, and
  Earth counts as unavailable at that sample in the joint-operating maps. Where the
  Sun is up at that moment the score is 0, so these pixels can be havens even though
  communications are almost continuous; the second-stage window analysis is what
  tells whether the Sun is also up when Earth is high. Set the window to 0 to turn
  the rule off. Pixels where Earth never rises above the threshold stay NaN.
* **Joint-operating maps.** Hours with Earth available and the Sun at least
  `operating_sunlight_fraction` (default 1.0, the whole disk) visible: the total
  in each month, and the longest uninterrupted stretch, credited to the month it
  starts in.
* **NODATA.** All three maps are NaN where the Horn slope exceeds
  `max_slope_deg` (default 20), where the slope cannot be computed, and where
  the DEM node is invalid. A hibernation already under way at the first sample
  has an unknown start and is not credited.

Durations are `float32` hours by default, sampled at the step of `times`. Runs
touching the first or last sample are limited to the samples available. With
six-hour sampling a sunlit gap of three samples is between 12 and 24 hours long,
so the merge threshold is accurate to about one sample. Horizons computed for a
surface observer are never lower than for a raised solar array, so products made
from surface horizons err toward more shadow and less operating time; for a
specific rover and route, generate horizons at the array height. The
terrain-model uncertainty described above applies to surface horizons.

The definitions are specified exactly, together with the one-pass state machine
that computes them on the CPU and the GPU and the checks that verify it, in
[`safe-haven-state-machine.md`](safe-haven-state-machine.md).

### Landed Mission-Duration Maps

Landed mission-duration products are sunlight calculations. A landing-slope
mask can be combined with their output separately. The public API provides four
separate operations rather than one function with a mode argument:

- longest continuous sunlight fraction greater than or equal to a threshold;
- longest continuous Sun-center elevation greater than or equal to a
  threshold;
- longest continuous sunlight fraction and Earth-center elevation, each
  greater than or equal to its threshold; and
- longest continuous Sun-center and Earth-center elevation, each greater than
  or equal to its threshold.

Sun and Earth elevation here always means body-center elevation relative to
the local terrain horizon at the body's azimuth, not elevation above a smooth
local horizontal plane. Every threshold comparison is inclusive.

The caller supplies one overall evaluation interval, a `datetime.timedelta`
sampling step, and a list of smaller candidate-start intervals. The result is a multi-band `float32` GeoTIFF with
one band per candidate-start interval and durations in hours or days. Helpers
construct common monthly, weekly, and fixed-width interval lists.

The condition sampled at time `t[i]` applies over `[t[i], t[i+1])`, clipped to
the overall evaluation stop. A qualifying run may begin at the first sample
inside a candidate-start interval even if the condition was already true, and
may continue beyond that smaller interval. A run still true at the overall
stop receives credit only through that stop; the result does not claim the run
ended there.

The patch reducer streams time and carries compact state rather than retaining
a full time cube. The same stateful-reducer design can later support bounded
outages, battery state-of-charge models, and user-supplied output quantizers,
but those extensions are not implemented.

The `0.1.0` scientific products do not silently apply slope suitability,
battery or power simulation, thermal modeling, traverse planning, or other
application policy. Callers may combine independent masks and models with the
generated products explicitly.

### Resume, Overwrite, and Failure Behavior

Long-running products resume by default. The writer keeps a hidden staged
BigTIFF, a manifest describing the immutable job inputs, and a durable
per-patch completion journal. For a multi-band product, one horizon patch is
the recovery unit: if any result for that patch is missing, all of its bands
are recomputed from the one loaded horizon file. A start-fresh option discards
compatible staging state and begins again.

Final output publication is atomic. A failed overwrite preserves the prior
completed product. Cancellation and exceptions leave resumable staging state
but never publish an incomplete file. Progress events are emitted and flushed
at patch boundaries with completed, skipped, and total counts.

The completion journal is authoritative for restart. Lunarscout does not infer
completion from physical TIFF blocks when journal records are missing; such
blocks are safely recomputed. Physical block recovery is deferred beyond
`0.1.0`.

Lightmap, elevation, safe-haven, and mission-duration products durably journal
each completed horizon patch, so restart recomputes at most the patch that was
in progress. The accepted CUDA PSR path checkpoints at most 16 patches and may
recompute only the unjournaled tail of that bounded batch. It does not reopen
the staged TIFF for every patch.

To discard resumable state safely, rerun the same operation with
`start_fresh=True`; Lunarscout removes the exact staged TIFF, manifest, journal,
and mask sidecar before creating a replacement. Do this only when no process is
still writing the product. The hidden files are named from the requested
output, for example `.result.tif.lunarscout-partial.tif` and its
`.manifest.json`, `.journal.json`, and optional `.tif.msk` companions. Prefer
`start_fresh=True` over manual deletion so partial sidecars cannot be left
behind. `overwrite=True` is separate: it permits replacement of a completed
output while preserving that output until the replacement is published.

### Product Troubleshooting

- A base installation intentionally reports CUDA unavailable. Install
  `lunarscout[cuda]`, then inspect `ls.cuda.status()` for the runtime versions,
  selected device, compute capability, driver API, reason, and GPU memory.
- `backend="cpu"` never probes CUDA. `backend="auto"` falls back only when a
  CUDA session cannot be initialized. `backend="cuda"` and CUDA execution,
  driver, PTX, JIT, or kernel failures raise structured `ls.CudaError` values
  and never silently retry on CPU.
- A GPU hidden by a container or sandbox is reported as unavailable to that
  process; this is not proof that the host lacks a GPU. Probe from the intended
  runtime environment.

Expected CUDA failure behavior is consistent across downstream products:

| Condition | `ls.cuda.status()` | `backend="auto"` | `backend="cuda"` |
| --- | --- | --- | --- |
| Base install without CUDA runtime | unavailable, with the `lunarscout[cuda]` install hint | CPU | structured product-specific unavailable error |
| No GPU or GPU hidden from the process | unavailable, with the runtime reason | CPU | structured product-specific unavailable error |
| Missing/incompatible driver or CUDA initialization failure | unavailable, with the probe or initialization reason | CPU if no CUDA session was created | structured product-specific unavailable error |
| PTX/JIT/kernel failure after CUDA execution starts | the earlier probe may have succeeded | structured execution error; no retry | structured execution error; no retry |

Horizon generation is CUDA-only, so every unavailable or execution-failure
row raises a structured horizon CUDA error instead of selecting CPU.

- Generated Sun/Earth vectors require configured SPICE kernels. Supplying
  explicit Moon-ME vectors avoids SPICE import and kernel loading. Kernel and
  geometry failures use `ls.SpiceKernelError` or `ls.SpiceGeometryError`.
- DEMs and output rasters require a Rasterio/GDAL installation compatible with
  the Python environment. Lunarscout rejects missing georeferencing and grid
  mismatches rather than combining arrays based on shape alone.
- Missing, corrupt, truncated, or incompatible horizon files are format or
  product errors. Invalid or absent patches remain invalid in the dataset mask;
  they are not silently interpreted as illuminated terrain.

## Examples

Executable examples live in `examples/`. They are ordinary Python programs and
are indexed in `examples/README.md`.

Start with:

```bash
.venv/bin/python examples/01_geotiff_and_coordinates.py
```

Then continue through terrain, regions, alignment, temporal cubes,
file-backed series, streaming reductions, and lighting examples as needed.

## Implementation Maturity

Lunarscout currently uses Semantic Versioning and is pre-`1.0.0`.

Before `1.0.0`, public APIs are provisional and breaking changes may occur in
minor releases. Intentional breaking changes should be recorded in
`CHANGELOG.md`. Patch releases should not intentionally break documented
behavior.

More mature areas:

- pure-Python GeoTIFF I/O;
- `GeoReference` metadata handling;
- terrain products;
- grid alignment;
- region operations;
- UTC temporal ranges and `TemporalCube`;
- file-backed temporal GeoTIFF series;
- SPICE-backed local Sun/Earth histories;
- horizon `.bin` and `.cbin` readers;
- validated horizon-generation mathematics and CUDA traversal;
- patch-streamed, resumable tiled-product storage;
- CPU and CUDA lightmap and landed mission-duration calculations;
- permanent-shadow and safe-haven product calculations; and
- source boundary separation from Lunar Analyst application code.

Less mature or explicitly provisional areas:

- the new static trajectory models, CPU reference planners, and optimized
  static travel-time field engine;
- default SPICE kernel selection and descriptions;
- compute-backend packaging and cached first-use behavior;
- safe-haven performance validation;
- CI and release automation;
- platform-specific installation documentation.

### Tested `0.1.0rc1` Candidate Matrix

The initial candidate is intentionally narrow. CPU installation and ordinary
tests have been exercised on Linux x86-64 with CPython 3.11 and 3.12. The
validated NVIDIA profile is Linux x86-64 with CPython 3.12, Numba 0.66.0,
Numba-CUDA 0.30.4, the CUDA 12.9.2 user-space toolkit installed by
`lunarscout[cuda]`, and an NVIDIA GeForce RTX 5090 Laptop GPU with compute
capability 12.0. The observed host driver was 580.159.03 and exposed CUDA
driver API 13.0.

This evidence does not claim support for Windows, macOS, Linux architectures
other than x86-64, Python versions outside 3.11 and 3.12, CUDA 13 user-space
toolkits, other NVIDIA GPU generations, AMD/Intel GPUs, or multi-GPU execution.
Users may test additional environments, but should report the exact wheel
version and `ls.cuda.status()` result.

Known candidate limitations:

- Horizon generation is NVIDIA-CUDA-only and requires `lunarscout[cuda]`.
- CPU implementations of every downstream lighting product are supported, but
  mission-scale CPU processing can be substantially slower than CUDA.
- Representative correctness and short installed-wheel smoke timings exist
  for safe havens and mission duration; comprehensive regional performance
  characterization is deferred until limited-user feedback shows which
  workloads matter.
- The restart journal is authoritative. Physical TIFF blocks are not recovered
  independently when journal records are missing.
- Multi-time GeoTIFF products cannot exceed TIFF's 65,535-band limit.
- HDF5 is not a public product format or installed dependency.
- Only the documented CUDA 12 installation profile is accepted for the first
  candidate; CUDA 13 support requires separate driver/toolchain validation.
- Map algebra, distance fields, path planning, battery/power simulation,
  thermal modeling, and traverse policy are outside `0.1.0rc1`.

Public API includes:

- names exported from `lunarscout.__init__`;
- documented functions and classes in public modules;
- documented file formats and manifests written by the package;
- documented exception classes and error codes.

Not public API:

- names beginning with `_`;
- tests;
- examples; and
- prototype implementations until promoted through documented public
  facades.

## Static Trajectory Planning

Static planning consumes a Boolean/integer traversability array and its
`GeoReference`. Physical distances come from the full affine transform and the
projected CRS linear units, so rotated, skewed, anisotropic, and non-metre
projected grids are handled explicitly. Geographic/angular grids are rejected.

```python
import lunarscout as ls
import numpy as np

elevation_m, georef = ls.read_geotiff("dem.tif")
if georef is None:
    raise ValueError("The DEM must be georeferenced.")
traversable = np.ones(elevation_m.shape, dtype=bool)
start = (2, 2)
goal = (georef.width - 3, georef.height - 3)

result = ls.trajectory.static_path(
    traversable,
    georef,
    start=start,
    goal=goal,
)

if result.reachable:
    print(result.travel_time_hours)
    print(result.path)  # shape (N, 2), with [x, y] cells
```

The default `StaticTravelModel` uses `36.0 m/h` and eight-neighbor movement.
Diagonals may not cross either unavailable adjacent cardinal cell. Supply a
same-grid elevation array in metres when using signed-slope slip:

```python
slip = ls.trajectory.SlipFunction(
    signed_slopes=(-0.5, 0.0, 0.5),
    factors=(0.8, 1.0, 2.0),
    extrapolation="infeasible",
)
model = ls.trajectory.StaticTravelModel(slip=slip)
field = ls.trajectory.static_travel_time(
    traversable,
    georef,
    start=start,
    elevation=elevation_m,
    model=model,
)
```

`valid` is a separate Boolean mask. Invalid and non-traversable cells are
unavailable, while a mobility model may independently make an edge infeasible.
Unreachable field cells contain `np.inf`. A valid but unreachable point-to-point
goal returns `PathResult(reachable=False, travel_time_hours=None, path=None)`.
Invalid inputs raise structured trajectory exceptions.

The implementation may lazily use the private Numba CPU block engine for large
travel-time fields. This does not change the public algorithm semantics, and
small calls and namespace imports do not initialize Numba.

`LonLat` start and goal values select the containing raster cell on half-open
bounds. See the [static contract record](trajectory-static-contract.md) for the
exact boundary, unit, diagonal, slip, and result contracts. See the
[trajectory API design](trajectory-api-design.md) for rationale and planned
dynamic, power-aware, science, and robustness APIs; those APIs are not yet
public.

The fully synthetic CPU example is `examples/32_static_trajectory.py`.

### Dynamic Environment Providers

Reusable dynamic-environment interfaces are available under `ls.trajectory`.
They keep physical sunlight and Earth-elevation signals separate from the hard
occupancy rules of a particular planning problem. The initial adapters support
explicit Moon-ME Sun vectors, lazy SPICE-backed Sun vectors, in-memory
half-open interval cubes, sunlight evaluation from existing horizons, static
occupancy, threshold policies, and logical-AND composition.

```python
sunlight = ls.trajectory.ArraySunlightProvider(
    boundaries,
    sunlight_bytes,  # uint8[interval, y, x]
    georef,
)
sun_required = ls.trajectory.SunlightThresholdProvider(
    sunlight,
    minimum_fraction=0.2,
)
configuration = ls.trajectory.AllOfConfigurationSpaceProvider(
    (static_configuration, sun_required),
)
allowed = configuration.read(x0, y0, width, height, utc_time)
```

Provider times are timezone-aware datetimes, signal intervals are half-open,
and requested windows must lie inside one shared grid. Horizon-backed reads
require a precomputed horizon store and never generate horizons. See the
[provider contract record](trajectory-provider-contract.md) for the exact API,
dtype, caching, error, and lifecycle rules.

### Dynamic Path Planning

The dynamic planners combine a static movement model with a configuration
provider whose Boolean values vary over half-open UTC intervals. Both current
algorithms are exact CPU implementations: `gridrunner` uses exhaustive block
relaxation, while `safe_interval` searches maximal contiguous allowed periods.

```python
result = ls.trajectory.dynamic_path(
    traversable,
    georef,
    start,
    goal,
    boundaries,
    configuration,
    departure_time,
    model=ls.trajectory.StaticTravelModel(speed_m_per_h=20.0),
    algorithm="gridrunner",
    backend="cpu",
)
```

Select `algorithm="safe_interval"` for the alternate safe-interval planner.

Reachable results provide raster cells plus UTC arrival and leg-departure times.
`result.wait_intervals` identifies waits, while `result.travel_time_hours`
includes both waiting and driving. A valid but unreachable goal returns an
ordinary result with no trajectory arrays. `backend="auto"` currently selects
CPU for the requested algorithm without probing CUDA; explicit CUDA is
unavailable and never silently falls back or changes the algorithm.

The planner currently materializes the requested occupancy timeline and is
bounded to five million cell-interval states. See the
[public dynamic contract](trajectory-dynamic-public-contract.md) for exact
semantics and `examples/33_dynamic_trajectory.py` for a runnable synthetic
example. `examples/trajectory_real_terrain.py` is a manual comparison workflow
for a local georeferenced DEM and precomputed sunlight archive; its `--help`
output documents the required inputs.

### Initial Power Models

The first SOC foundation tracks stored battery energy in Wh. Solar generation
is orientation-independent because operations are assumed to optimize array
orientation:

```python
solar = ls.trajectory.SolarPowerModel(rated_power_w=120.0)
battery = ls.trajectory.BatteryModel(
    capacity_wh=500.0,
    initial_energy_wh=400.0,
    minimum_energy_wh=100.0,
    charge_efficiency=1.0,
    discharge_efficiency=1.0,
)
loads = ls.trajectory.RoverPowerModel(
    drive_power_w=200.0,
    idle_power_w=40.0,
)
```

Both efficiency arguments are required and currently must equal `1.0`. Stored
energy is clipped at capacity and excess generation is discarded. Energy
accounting splits movement and waits at environmental step boundaries. A move
uses its source cell's sunlight through arrival; a wait uses its occupied cell.
The immutable `EnergySegment` and `EnergyTimelineResult` records expose UTC
segment timing and Wh accounting without mutable array state. These models and
records are public. See the
[initial power contract](trajectory-power-contract.md) for the precise scope.

Battery-aware path planning is available on CPU:

```python
result = ls.trajectory.soc_path(
    traversable,
    georef,
    start,
    goal,
    boundaries,
    configuration_provider,
    sunlight_provider,
    departure_time,
    solar=solar,
    battery=battery,
    rover=loads,
    algorithm="greedy",  # or "exact" for bounded reference problems
    backend="cpu",
)
```

`algorithm="exact"` is complete and minimum-arrival within the documented
event-time contract unless its label bound is exceeded. The default
`algorithm="greedy"` keeps one earliest-arrival label per cell and environmental
interval; it always replays and validates a returned route but may miss a route
or return a later one. `result.complete` and `result.optimal` report these
algorithm guarantees. See the
[public SOC contract](trajectory-soc-public-contract.md) and the runnable
`examples/34_soc_trajectory.py` comparison.

## Map Algebra (0.2.0rc1)

The `map_algebra` module provides an array-oriented analysis surface for
registered raster data. It is imported as a subpackage:

```python
import lunarscout as ls

ma = ls.map_algebra
```

Map algebra treats rasters as spatially registered fields and combines them
with a small number of operation families: local (cell-by-cell), focal
(neighborhood), zonal (grouped by zone), global (whole-raster), and distance
fields. It preserves explicit grids, validity masks, dtypes, and units
through every operation rather than treating map algebra as unqualified
NumPy arithmetic.

The runnable introduction is split into four small, notebook-friendly scripts:
`examples/18_map_algebra_basics.py`, `19_map_algebra_validity.py`,
`20_map_algebra_grids.py`, and `21_map_algebra_numerics.py`. They progress from
eager local operations through canonical validity, explicit alignment, units,
dtypes, overflow, casting, and non-finite policy without requiring external
data, SPICE, or a GPU.

### Value Types

Two value types carry the spatial and scientific metadata needed to combine
rasters safely:

- **`Raster`** is an eager, already-materialized value. It stores a 2-D
  NumPy array together with a `GeoReference`, a boolean validity mask,
  optional units, and an optional name.
- **`RasterExpression`** is an immutable description of a calculation that has
  not yet run. It carries an inferred grid, dtype, units, and halo, but no
  computed arrays or open datasets.

`eq=False` on `Raster` is deliberate: `==` returns a cell-by-cell Boolean
`Raster`, not a whole-raster truth value. Implicit truth testing is
unavailable by design. Use comparing helpers `Raster.array_equal()`,
`Raster.allclose()`, `Raster.same_grid()`, and `Raster.same_metadata()`.

```python
raster = ma.raster(values, georef, units="metres", name="elevation")
raster.valid      # boolean mask, True means scientifically valid
raster.units      # optional trimmed string
raster.all_valid  # True if every pixel is valid
raster.shape      # (height, width)
raster.dtype      # NumPy dtype
```

### Eager and File-Backed Workflows

The API has two modes with visibly different entry points:

1. **Eager mode** accepts `Raster`, explicit NumPy arrays through adapters,
   or scalars, and returns `Raster`. All values are in memory.
2. **File-backed mode** starts with `ma.source(path)` or
   `ma.temporal_source(series)` and constructs a lazy expression.
   `ma.compute()` explicitly materializes a result. For supported local,
   coordinate, terrain, and resampling expressions, `ma.write()` reads and
   writes bounded windows; unsupported general focal/global/zonal/distance/
   temporal nodes fail during planning rather than silently materializing the
   complete raster.

Further large-raster execution coverage is deferred by project decision. Its
completed foundations and remaining tiled, streaming, reconciliation, temporal,
and resource-scaling work are tracked in
`docs/map-algebra-large-raster-plan.md`.

Never pass a file path to an eager operation. Use `ma.read()` to read a
GeoTIFF as an in-memory `Raster`, or `ma.source()` to defer reading.

```python
slope = ma.read("slope.tif", units="degrees")
sun = ma.source("mean_sun.tif", units="fraction")

candidate = (slope <= 8.0) & (sun >= 0.60)
```

Both modes use the same operation specifications, dtype inference, unit
rules, and validity rules. A `Raster` used inside a lazy expression is
automatically wrapped as an in-memory constant node.

### Constructors and Adapters

| Function | Description |
|---|---|
| `ma.raster(values, georef, *, valid, nodata, units, name)` | Construct a `Raster` from explicit arrays. |
| `ma.from_masked_array(masked, georef, *, units, name)` | Construct from a NumPy masked array. |
| `ma.from_existing(values, georef, *, units, name)` | Wrap bare `(values, georef)` results. |
| `ma.to_existing(raster, *, nodata)` | Convert back to `(values, georef)`, filling invalid cells. |
| `ma.read(path, *, band, units, name)` | Read a single-band GeoTIFF as a `Raster`. |
| `ma.source(path, *, band, units, identity)` | Read metadata only; returns `RasterExpression`. |
| `ma.compute(expression)` | Materialize a `RasterExpression` as a `Raster`. |
| `ma.write(path, expression, *, overwrite, start_fresh, dtype, invalid_value, window_width, window_height, progress_callback, cancellation_requested, checkpoint_interval)` | Evaluate a supported local, coordinate, terrain, or resampling expression in bounded windows and write a staged GeoTIFF with a GDAL mask. Supports progress reporting, cancellation, and durable checkpoint journaling for resume. |

### Grids and Grid Validation

Every non-scalar operand in an operation must share the same grid. Shape
equality alone is never accepted as grid compatibility. Use
`ls.require_same_grid()` or `Raster.same_grid()` before combining
georeferenced rasters.

Scalars broadcast over any raster. A length-one or one-dimensional array is
not a scalar and is rejected. The existing array API `ls.align()` remains
available.  Map-algebra `ma.align()` and `ma.resample_to()` are explicit
cross-grid operations that are never inserted implicitly by other
map-algebra operations.

### Validity and Mask Rules

Raster validity is a boolean mask stored alongside the values. A nodata
payload is an encoding detail of the source GeoTIFF, not a value that every
operation repeatedly compares. In-memory validity is always derived once at
ingestion from the GDAL band mask, dataset mask, alpha, and declared nodata.

Default validity rules:
- **Unary operations** preserve input validity, then invalidate newly
  undefined results (e.g. sqrt of a negative number).
- **Multi-raster operations** use the intersection of operand validity masks.
- **Comparisons** at invalid pixels are invalid, not false.
- **Boolean AND/OR/XOR** use strict validity intersection.
- **`where(condition, x, y)`** is valid where the condition is valid and the
  selected branch is valid. Invalidity in the unselected branch does not
  invalidate the result.
- **`coalesce(a, b, ...)`** selects the first valid value per pixel.
- **`fill_invalid(raster, value)`** fills invalid cells and marks them valid.
- **`set_invalid(raster, mask)`** invalidates via a Boolean condition.

Nodata and invalid-fill values use one exact encoding rule. A finite value
must round-trip through the raster or requested output dtype without changing;
out-of-range integers, fractional integer fills, Boolean-as-integer fills, and
positive or negative infinity are rejected. Floating dtypes additionally
allow NaN. Because GDAL may expose integer nodata metadata as a Python float,
finite integral metadata is normalized to the corresponding integer; Boolean
metadata accepts only Boolean or exact 0/1 encodings. Use an explicit
`np.float32` value when its already-rounded FP32 bit pattern is the intended
encoding--an arbitrary Python float such as `0.1` is not exactly representable
as `float32`.

This contract is shared by `Raster.filled()`, `ma.fill_invalid()`,
`ma.to_existing()`, raster ingestion, GeoTIFF metadata validation, and
`ma.write()`. These conversions return new arrays and do not mutate the source.

Validity provenance is recorded in `Raster.validity_provenance`, which
distinguishes GDAL-band-mask, dataset-mask, alpha, nodata-derived, caller-
supplied, and all-valid sources.

### Dtype Rules

Supported dtypes are `bool`, signed and unsigned integers at standard
widths, `float32`, and `float64`. Object, string, datetime, and complex
dtypes are rejected.

- Ordinary arithmetic uses NumPy 2.x promotion (`np.result_type`).
- Selection operations (`where` and `coalesce`) use the shared dtype engine
  with an exact-integer refinement: a Python integer branch/fallback is
  widened to its smallest exact supported dtype rather than weak-scalar
  wrapping. Incompatible `int64`/`uint64` domains raise
  `map_algebra_no_exact_promotion` instead of passing through FP64.
- Comparisons and Boolean operations return `bool` in memory.
- True division returns at least `float32`; `float64` if an operand is
  `float64` or safe scalar inference requires it.
- Integer overflow uses `overflow="raise"` by default; `"promote"` widens to
  a safe exact integer dtype, and `"wrap"` follows NumPy. This includes
  integer power.
- `ma.cast()` supports NumPy's type-level `casting="safe"`, `"same_kind"`,
  and `"unsafe"` rules. Independently, `overflow="raise"` (the default)
  rejects valid values outside the destination range. Integer-to-integer
  casts may request `overflow="wrap"`; wrapping floating values is rejected.

`ma.power(base, exponent, *, output_units=...)` treats units explicitly. A
unit-bearing raster base requires a scalar exponent. Exponent one preserves
the base units; every other exponent requires a non-empty `output_units`
declaration, for example `ma.power(distance, 2, output_units="square metres")`.
A raster exponent is allowed only when it and the raster base carry no unit
metadata; this is not an assertion that either is physically dimensionless.
Because its exponent varies per cell, it cannot declare one fixed output unit.
These checks run during eager or expression construction, before any kernel
executes, and `output_units` participates in scientific identity.

`float32` calculations remain in FP32; Lunarscout does not introduce FP64
intermediates merely to check overflow or numeric domains. FP64 is used only
when an input or the documented result/accumulator contract requires it. This
matters on the consumer-grade GPUs expected for Lunarscout, where FP64
throughput is commonly much lower than FP32 throughput.

Likewise, exact `int64`/`uint64` behavior is a CPU correctness and interchange
capability, not a planned CUDA hot path: consumer NVIDIA GPUs software-emulate
general 64-bit integer ALU work. Future accelerator planning will use FP32 and
at-most-32-bit integer kernels normally, and will reject or explicitly route
required 64-bit work to CPU unless a separately benchmarked kernel justifies
otherwise.

Checked integer addition, subtraction, multiplication, floor division,
remainder, power, negation, absolute value, and squaring perform exact
integer-domain boundary checks. Integer power uses bounded repeated squaring;
it does not use a floating-point intermediate. In particular, `int64` and
`uint64` values beyond `2**53` are not converted to floating point.
`overflow="promote"` chooses an exact wider integer dtype when one exists and
otherwise raises a structured error. A negative exponent with an integer
result is a numeric-domain error; under `numeric_errors="invalid"` its payload
is unspecified and its validity is false.

Pointwise arithmetic and math operations that can produce non-finite or
domain-error results expose `numeric_errors="invalid"|"keep"|"raise"`. This
includes arithmetic and power, minimum/maximum, roots and exponentials,
logarithms, trigonometry and angle conversion, hypot, rounding, and
floor/ceil/truncation. `"invalid"` (the default) invalidates affected pixels,
`"keep"` preserves their input validity, and `"raise"` raises
`MapAlgebraOperationError` with code `map_algebra_numeric_error`. Existing
invalid pixels do not cause `"raise"`. Comparisons, Boolean/selection
operations, classification, and normalization reducers keep their dedicated
validity contracts rather than accepting this option.

### Unit Rules

Units are conservative metadata. Add, subtract, and comparison operations
require exact unit equality when both raster operands have units. A numeric
scalar threshold is interpreted in the raster operand's units. If two raster
operands are used and only one has units, an error is raised unless
`allow_unknown_units=True`. Multiplication and division of two unit-bearing
rasters require explicit `output_units`. Trigonometric operations require
`"degrees"` or `"radians"`. No operation infers metres merely because a
coordinate number is large.

`where` raster branches and all `coalesce` raster operands must also have
matching units. Their result preserves those units; scalar branches and
fallbacks are interpreted in the raster units. The eager, expression,
`compute()`, and supported windowed-write paths use the same rule.

### Progress and Cancellation for Windowed Writes

``ma.write()`` accepts optional progress and cancellation callbacks for
long-running expressions:

```python
def on_progress(completed: int, total: int, window_idx: int) -> None:
    print(f"Window {completed}/{total} done (idx {window_idx})")

def is_cancelled() -> bool:
    return stop_requested

ma.write(
    "result.tif", expr,
    progress_callback=on_progress,
    cancellation_requested=is_cancelled,
)
```

Progress is reported after each output window whose data and validity mask
have been successfully written. Values are monotonic. The
final completed window is reported exactly once with ``completed == total``
and its zero-based ``window_idx``. A resume with every window already
checkpointed reports ``window_idx == -1`` because no window is recomputed. If the
callback raises, the exception propagates, resources close, and no partial
output is published. The matching staged TIFF and journal are retained so a
later call can resume safely.

Cancellation is checked before execution begins and between windows. If the
``cancellation_requested`` callback returns ``True``, a structured
``OperationCancelledError`` (code ``map_algebra_cancelled``) is raised with
the completed-window count and total in its ``details``. Cancellation never
publishes an incomplete output and cleans up dataset handles and caches
deterministically. A failed overwrite preserves the previously completed
destination.

### Restart and Resumable Writes

Before creating or modifying staging artifacts, `ma.write()` validates that
its invalid fill is exactly representable by the requested output dtype.
Failure raises `MapAlgebraStorageError` with code
`map_algebra_unrepresentable_invalid_value`; an existing destination and its
restart state remain untouched. A destination that is also a file read by the
expression is rejected the same way, with code `map_algebra_output_is_source`,
whatever `overwrite` and `start_fresh` say.

Windowed writes are resumable by default. The writer keeps a hidden staged
GeoTIFF (``.{name}.lunarscout-partial.tif``) and a durable checkpoint
completion journal (``.{name}.lunarscout-partial.journal.json``) alongside
the output. The journal stores a compact count representing the contiguous
row-major prefix of completed windows. Its identity binds the expression
scientific identity, complete destination grid, output dtype, invalid fill
value, window layout, checkpoint interval, validity encoding, and enforced
GeoTIFF write options.
The staged TIFF carries the same identity and its dtype, CRS, transform,
nodata, block layout, and dimensions are validated before any window is
skipped.

On restart, the completed prefix in a matching journal is skipped.
Uncommitted or ambiguous windows are recomputed. A journal from a different
expression, dtype, nodata, grid, or window layout is never reused.
Truncated, malformed, stale, or out-of-range journal state is safely ignored
and all windows are recomputed in a newly staged TIFF.

The journal is atomically updated at checkpoint boundaries (default every 16
windows). At each checkpoint, the staged TIFF is closed to flush data to
disk, the journal is written atomically to a temporary file and renamed,
and the parent directory is synchronized. This provides crash-safe updates:
an interruption never leaves the journal syntactically corrupt, and only
windows recorded after the last checkpoint need recomputation.

After all windows complete, the staged TIFF and staged manifest are published
with paired exception rollback, then the journal and staging files are
removed. With
``overwrite=True``, the previous complete output is preserved until the
replacement is ready. A publication exception restores both the previous
output and its previous manifest while retaining the completed stage for
retry. With
``start_fresh=True``, the staged TIFF, journal, and staged manifest are
discarded and the result is recomputed; an interrupted publication is first
rolled back so its backup restores the previous output. ``start_fresh`` never
deletes a completed output or its manifest: replacing one still requires
``overwrite=True``, and the previous output stays in place until the
replacement is published.

The finished output is accompanied by a ``{name}.manifest.json`` sidecar
recording the expression scientific identity, output dtype, invalid fill
value, and grid dimensions for future restart identity checks.

### Local Operations

Local operations calculate each output pixel from the corresponding input
pixel or pixels. Both function calls and Python operators are supported.

**Arithmetic:** `ma.add`, `ma.subtract`, `ma.multiply`, `ma.divide`,
`ma.floor_divide`, `ma.remainder`, `ma.power`, `ma.negative`, `ma.positive`,
`ma.absolute`, `ma.square`.

**Layer stacks:** `ma.sum_layers(*layers)`, `ma.mean_layers(*layers)`,
`ma.min_layers(*layers)`, and `ma.max_layers(*layers)` combine one or more
rasters using strict validity intersection and matching grids/units. They are
compositional helpers over ordinary local operations, so their dtype,
`overflow`, and `numeric_errors` behavior is identical to the corresponding
left-associated arithmetic. They accept mixed eager/expression operands and
do not allocate a three-dimensional stack.

**Comparisons:** `ma.equal`, `ma.not_equal`, `ma.less`, `ma.less_equal`,
`ma.greater`, `ma.greater_equal`, `ma.isclose`.

**Boolean:** `ma.logical_not`, `ma.logical_and`, `ma.logical_or`,
`ma.logical_xor`. Require Boolean operands; nonzero-integer truthiness is
not supported. Python `and`/`or`/chained comparisons raise actionable errors
explaining use of `&`/`|` and parentheses.

**Conditional and validity:** `ma.where`, `ma.coalesce`, `ma.is_valid`,
`ma.is_invalid`, `ma.set_invalid`, `ma.fill_invalid`. The sentinel
`ma.invalid` may appear in `where` branches to mark that side as invalid.
`where` and `coalesce` preserve exact integer values without an FP64
intermediate, including `uint64` values beyond `2**53`; they raise when no
supported common integer dtype can represent every possible selected value.

**Range and conversion:** `ma.clip`, `ma.cast`, `ma.round`, `ma.floor`,
`ma.ceil`, `ma.trunc`.

**Math:** `ma.sqrt`, `ma.exp`, `ma.log`, `ma.log10`, `ma.sin`, `ma.cos`,
`ma.tan`, `ma.arcsin`, `ma.arccos`, `ma.arctan`, `ma.arctan2`, `ma.degrees`,
`ma.radians`, `ma.hypot`.

**Classification:** `ma.reclassify_values` maps exact values,
`ma.reclassify_ranges` maps half-open `[lower, upper)` ranges, `ma.digitize`
assigns ordered bin numbers, and `ma.one_hot` returns one Boolean raster per
caller-supplied class. Reclassification's `default` may be a value,
`"preserve"`, or `"invalidate"` (the default). Input validity is always
preserved; unmatched valid cells follow the selected default behavior.
Reclassification output values use the same exact dtype engine as selection:
Python integers choose the smallest supported common dtype, exactly
FP32-representable Python floats and typed `float32` class values remain FP32,
and incompatible signed/unsigned 64-bit outputs raise instead of using FP64.
A Python float that cannot be represented exactly in FP32 remains FP64. With
`default="preserve"`, inference includes the complete source dtype domain, not
merely values present in the current raster. The eager, expression, and
supported windowed-write paths use the same rule.

**Normalization:** `ma.normalize_minmax` and `ma.standardize` use only valid
cells when statistics are omitted. Supplying the minimum/maximum or mean/
standard deviation makes the statistics explicit. Results are dimensionless.
FP32 and Boolean/8/16-bit inputs calculate and return FP32 unless a supplied
NumPy FP64 statistic or an out-of-FP32-range Python statistic requires FP64.
FP64 and 32/64-bit integer inputs use the CPU/interchange FP64 path. Int32 is
not demoted because large adjacent integers can collapse when converted to
FP32 before centering. This rule is identical for eager, expression, and
supported windowed execution; Lunarscout does not promote ordinary FP32
normalization merely for implementation convenience. A zero normalization
range or zero standard deviation produces an all-invalid result rather than
assigning an arbitrary scientific value.

```python
candidate = (slope <= 8.0) & (sun >= 0.60)
score = ma.where(candidate, 0.4 * sun + 0.6 * (1.0 - slope / 8.0), ma.invalid)
```

Every classification and normalization function accepts either an eager
`Raster` or a `RasterExpression`. `one_hot` returns a tuple in the same order
as its `classes` argument; each tuple member has the same eager or expression
mode as its input.

### Terrain Operations (slope, aspect, hillshade)

Terrain operations compute gradient-derived rasters from an elevation source.
They accept a ``Raster`` to compute eagerly or a ``RasterExpression`` to return
a lazy expression node.  Expression nodes carry a one-pixel halo so that
bounded window execution produces seamless results across internal tile
boundaries.

```python
dem = ma.read("dem.tif", units="metres")

slope_deg = ma.slope(dem)
aspect_deg = ma.aspect(dem, compute_edges=True)
shade = ma.hillshade(dem, azimuth=315.0, altitude=45.0)
```

Eager results are in-memory ``Raster`` values.  For large rasters, construct
an expression and use ``ma.write()`` (or ``ma.compute()``):

```python
dem_expr = ma.source("dem.tif", units="metres")
slope_expr = ma.slope(dem_expr, units="degrees")
ma.write("slope.tif", slope_expr)
```

Gradients use Horn's 3x3 kernel, as `gdaldem` does; slope, aspect and
hillshade match `gdaldem` on north-up grids, including the `compute_edges`
border (missing neighbours are linearly extrapolated; in the four corner
windows columns are replicated). Signed pixel sizes keep aspect correct on
south-up grids. Rotated grids are rejected
(`terrain_rotated_grid_unsupported`), and so are geographic (degree) grids
unless `scale` gives the ratio of horizontal to elevation units, as
`gdaldem -s` does (`terrain_geographic_grid_requires_scale`).

All terrain operations require a one-pixel source halo.  ``ma.write()`` reads
each output window with a one-pixel expansion, evaluates the terrain kernel,
and crops back to the exact output window.  This produces identical results to
``ma.compute()`` across internal window seams.

**``ma.slope(raster, *, output_nodata=np.nan, units="degrees",
compute_edges=False, scale=1.0)``**

Returns ``float32`` slope.  ``units`` may be ``"degrees"`` (default) or
``"percent"``. ``scale`` is the positive horizontal-to-vertical unit ratio
used by the established terrain kernel; elevation is divided by this value
before its gradient is calculated.

**``ma.aspect(raster, *, output_nodata=np.nan, compute_edges=False)``**

Returns ``float32`` azimuth in degrees.  Flat cells (zero gradient in both
directions) are invalid independent of the ``output_nodata`` value.

**``ma.hillshade(raster, *, output_nodata=0, azimuth=315.0, altitude=45.0,
compute_edges=False, scale=1.0, z_factor=1.0)``**

Returns ``uint8`` shaded relief.  ``azimuth`` is degrees clockwise from north;
``altitude`` is degrees above the horizon.  ``z_factor`` exaggerates vertical
relief.  As with `gdaldem`, valid values run from 1 (shaded or grazing) to
255, so a value of 0 never occurs for a valid pixel.

Canonical validity for all terrain products is computed from the source
elevation and neighbourhood gradient, independent of the ``output_nodata``
sentinel value.  For example, a valid aspect of 270 degrees may equal
an ``output_nodata`` of 270, and that does not make the pixel invalid.

When ``compute_edges=False`` (the default), the one-pixel border is marked
invalid because the gradient kernel cannot be applied at the raster edge.
Set ``compute_edges=True`` to calculate boundary gradients where source and
neighbourhood validity otherwise permit it.

### Resampling and Alignment

``ma.resample_to()`` is an explicit cross-grid resampling node.  It is never
inserted implicitly by other map-algebra operations.  ``ma.align()`` is the
eager ``Raster`` adapter.

```python
aligned = ma.align(dem, to=target_grid, resampling="bilinear")
resampled = ma.resample_to(dem_expr, target_grid, resampling="nearest")
```

**``ma.resample_to(raster, grid, *, resampling="nearest",
output_dtype=None, validity_coverage_threshold=None,
categorical=None, allow_unsafe=False)``**

Accepts a ``Raster`` (returns materialised ``Raster``) or a
``RasterExpression`` (returns an ``alignment.resample_to`` expression node).
Supported resampling names include ``nearest``, ``bilinear``, ``cubic``,
``cubicspline``, ``lanczos``, ``average``, ``mode``, and the full set listed
by ``ls.available_resampling_algorithms()``.

**Categorical vs. continuous safety.**  By default, integer and Boolean
source dtypes are treated as categorical: only ``nearest`` and ``mode`` are
allowed.  Interpolating or aggregating a categorical source raises
``AlignmentError`` unless ``allow_unsafe=True``.  ``mode`` on explicitly
continuous data also requires ``allow_unsafe=True``.  Boolean interpolation
always requires ``allow_unsafe=True`` because the resulting fractional values
are rarely meaningful. Override with ``categorical=False`` or
``categorical=True``. Categorical inference always uses the source dtype, not
``output_dtype``. Continuous interpolation into an integer output is rejected
unless ``allow_unsafe=True`` because it can round or truncate results. Other
unsafe dtype conversions likewise require the explicit override.

**Validity resampling.**  By default, validity is resampled with nearest-
neighbour semantics (categorical validity).  When
``validity_coverage_threshold`` is supplied as a float between 0 and 1, each
output pixel must have at least that fraction of valid source coverage to be
considered valid, using the ``average`` resampling algorithm on the source
validity mask.

**Exact 64-bit nearest sampling.**  ``nearest`` resampling uses a custom
implementation that preserves exact ``int64`` and ``uint64`` payloads beyond
the 53-bit mantissa precision of ``float64``.  GDAL's built-in nearest
resampling casts large integers through ``float64`` and can round them.

**``ma.align(raster, *, to, resampling="nearest",
output_nodata="auto", output_dtype=None, validity_coverage_threshold=None,
categorical=None, allow_unsafe=False)``**

Eagerly resample a ``Raster`` onto a destination grid.  Accepts a ``Raster``
only; ``RasterExpression`` operands must use ``ma.resample_to()``.  This is
the map-algebra adapter corresponding to the root-level ``ls.align()``.
``output_nodata="auto"`` preserves the source grid's nodata metadata; a
numeric value sets destination nodata and ``None`` disables it. Canonical
validity is always carried separately from this encoding metadata.

**No implicit resampling.**  Binary or local operations on rasters with
mismatched grids raise ``GridMismatchError`` during expression construction.
Callers must explicitly insert a ``resample_to`` node before combining
rasters from different grids.

### Coordinate Expressions

Coordinate constructors return lazy `RasterExpression` source nodes. Use
`ma.compute()` when an in-memory coordinate raster is required:

```python
rows = ma.compute(ma.row_indices(georef))
x = ma.compute(ma.projected_x(georef, anchor="center"))
lon = ma.compute(ma.longitude(georef))
```

`row_indices` and `column_indices` are zero-based pixel coordinates.
`projected_x` and `projected_y` use the affine transform and report the axis
unit declared by the grid CRS; they do not assume metres. `longitude` and
`latitude` transform through the grid's own geodetic CRS with traditional
longitude/latitude axis order and degree units. They never introduce WGS84
implicitly. `anchor` may be `"center"` or `"corner"`.

### Expression Inspection and Operation Discovery

`expression.describe()` gives a concise human-readable summary.
`expression.to_canonical_json()` returns the complete versioned, typed JSON
representation used for deterministic scientific identity. Integers are
stored as exact decimal text and finite floats use hexadecimal encoding;
unsupported parameter types are rejected rather than serialized with `repr`.

The sealed built-in operation catalog is available without executing kernels:

```python
ma.describe_operation("local.normalize_minmax")
ma.list_operations(category="coordinate")
ma.list_operations(execution_mode="file_backed")
```

The catalog cannot be extended by user callbacks in `0.2`.

Each catalog record is JSON-serializable and includes the public parameter
types, required/default values, enumerated choices where applicable, scientific
dtype/unit/validity rules, and distinct eager, expression-compute, direct
windowed-write, composed-windowed-write, and temporal-streaming claims. The
claims intentionally distinguish an operation that has its own window kernel
from one that is supported only as part of a composed expression.

Use the review helpers before committing storage or computation:

```python
candidate = ma.where(ma.source("illumination.tif", units="fraction") >= 0.6,
                     1.0, ma.invalid)
print(ma.explain(candidate))
dry_run = ma.plan(candidate, output="candidate.tif")
print(dry_run["scientific_identity"])
print(dry_run["output_contract"])
print(dry_run["output_preflight"])
```

`ma.explain()` derives its ordered nodes, semantic operation versions,
parameters, source identities, units, validity rules, halos, and write encoding
from the expression and operation registry. It is an audit aid, not scientific
approval of the selected thresholds or weights.

`ma.plan(expression, output=...)` returns JSON-serializable normalized graph,
source, grid, output-contract, backend, pass, halo, window, peak-memory,
temporary-storage, and journal information. The output preflight resolves and
inspects the destination but does not create its parent or touch an existing
file. Unsupported windowed operations raise a structured
`MapAlgebraExpressionError` before any output is staged. Planning is read-only:
it does not execute kernels or create restart artifacts.

### Focal Operations

Focal operations use a neighborhood around each output pixel. Size is odd
and positive. Edge modes: `"invalid"` (default), `"constant"`, `"nearest"`,
`"reflect"`, `"wrap"`. Valid-neighbor policies: `"require_all"`,
`"ignore_invalid"` (with `min_valid_count`), `"propagate_center"`.

With `valid_neighbor="ignore_invalid"`, `min_valid_count` may be an integer
from 1 through the number of active footprint cells. The output is invalid
where fewer cells are valid. It is rejected with the other validity policies
so a silently ignored threshold cannot enter a calculation. When omitted,
existing behavior is preserved: statistics require at least one valid
neighbor, while `focal_count` and convolution retain a meaningful valid zero.

**Statistics:** `ma.focal_sum`, `ma.focal_mean`, `ma.focal_min`,
`ma.focal_max`, `ma.focal_range`, `ma.focal_std` (with `ddof`),
`ma.focal_count`, `ma.focal_median`.

Eager statistics process the raster in horizontal strips, so working memory
beyond the input and output stays near 32 MiB whatever the footprint (an
800 x 800 float32 `focal_mean` with a 9 x 9 footprint peaks below 96 MiB).
Integer mean, standard deviation and median use an exact per-pixel path that
is slow on large rasters; prefer `ma.write()` windows for those.

Eager focal sum, mean, standard deviation, count, minimum, and maximum use the
same source-sensitive reduction dtype rule during eager execution, expression
construction, and explicit whole-raster `compute()`. FP32 sum/mean/std work and
return in FP32; FP64 remains FP64. Signed, unsigned, and Boolean sums use
fixed-width `int64`, `uint64`, and `int64` CPU accumulators respectively, so
integer payloads are never routed through FP64 and `uint64` values beyond
`2**53` remain exact until the documented fixed-width accumulator wraps.
Integer and Boolean mean/std use exact-integer CPU totals and second moments
with a `float64` result, preventing large adjacent integer samples from
collapsing before centering. Count uses a bounded native-width neighborhood
counter and exposes the established `int64` result; that encoding is not a
future CUDA arithmetic requirement. Minimum and maximum preserve source dtype
and exact integer values.

`focal_std` requires a non-negative integer `ddof`; a neighborhood is invalid
when its valid count is less than or equal to `ddof`. Fixed-width integer sum
overflow follows NumPy wrap semantics rather than saturating or silently
promoting. Units are preserved by value reductions and cleared by
`focal_count`. Constant edge padding retains the existing validity contract:
padded cells are invalid and `cval` is not reduced as a valid neighbor.

The eager numeric contracts for `focal_range`, `focal_median`, and
`convolve` remain scheduled for a later numeric-consistency sprint. Median and
convolution still use SciPy paths with double-precision working values; range
retains its existing focal-specific result rule. No claim of FP32 working
precision or exact large-integer behavior is made for those three operations.

**Convolution:** `ma.convolve(kernel, *, normalize=False)` with finite 2-D
numeric kernels.

**Morphology (Boolean input only):** `ma.dilate`, `ma.erode`, `ma.opening`,
`ma.closing`, `ma.majority`.

```python
smoothed = ma.focal_mean(raster, size=5, edge="nearest")
opened = ma.opening(mask, size=3)
```

Focal kernels are eager-only in `0.2`. Expression construction records focal
parameters, inferred dtype, and semantic version for inspection and identity;
`compute()` may explicitly materialize the complete expression. Bounded focal
execution, arbitrary halo scheduling, and GPU focal kernels remain deferred.

### Zonal Operations

Zonal operations group pixels by an explicitly supplied integer zone raster:

```python
stats = ma.zonal_stats(values, zones, statistics=["mean", "sum", "count"])
stats.to_dict()     # {zone_id: {"mean": ..., "count": ...}, ...}
stats.to_json()     # JSON string
stats.write_csv("zonal_summary.csv")
```

Supported statistics: `count`, `valid_count`, `invalid_count`, `sum`,
`mean`, `min`, `max`, `range`, `std`, `variance`, `median`, `p25`, `p75`,
`p90`. Zone IDs must be integer or Boolean. Invalid value cells are excluded
from statistics; invalid zone cells are not assigned to any zone.

`ma.zonal_raster(values, zones, statistic="mean")` broadcasts one statistic
back to valid zone cells.

Count columns are dimensionless `int64` values. Integer sums, extrema, and
ranges remain integer-valued, including `uint64` inputs beyond the exact FP64
range; means, variances, standard deviations, medians, and interpolated
percentiles are `float64`. Broadcasting preserves the selected statistic's
dtype and units.

### Global Reductions

Global reductions collapse a complete raster to statistics or summaries:

```python
stats = ma.statistics(raster)
hist = ma.histogram(raster, bins=20)
pct = ma.percentile(raster, [5, 50, 95], method="exact")
counts = ma.unique_counts(raster, max_unique=1_000)
```

`ma.statistics()` returns count, invalid count, sum, mean, min, max, range,
variance, and standard deviation. `ma.unique_counts()` fails predictably when
a safety bound is exceeded. `ma.percentile()` supports `"exact"` (linear)
and `"approximate"` (nearest) methods. Integer statistics calculate sums,
extrema, ranges, and centered moments before floating conversion. An integer
percentile that selects an observed sample preserves its integer dtype;
interpolated results are `float64`. Histograms of integers beyond `2**53`
require explicit integer bin edges so distinct values cannot collapse into
the same floating edge.

### Distance Fields

Distance fields measure proximity to Boolean seed pixels:

```python
dist = ma.distance_to(seeds, metric="euclidean", units="physical", max_distance=500.0)
signed = ma.signed_distance(mask, metric="euclidean", units="pixels")
```

Supported metrics: `"euclidean"`, `"taxicab"`, `"chessboard"`. Units: `"pixels"`
or `"physical"`. Physical Euclidean distance honours anisotropic and rotated
affine basis vectors. Physical taxicab and chessboard distances are
unsupported. Geographic (angular) CRS grids raise a structured error for
physical distance. Distance fields are eager-only in `0.2`.

### Temporal Map Algebra

Temporal adapters extend map algebra to time-series rasters. Time is a named
axis with UTC coordinates, not an extra spatial band.

**TemporalRaster** is the eager, in-memory temporal value. It stores a 3-D
array shaped `(time, y, x)`, a 1-D `datetime64` time array, a `GeoReference`,
a boolean validity mask of the same shape, optional units, signal name, and
name. Times must be non-empty, strictly increasing, and free of NaT.

An adapter creates one from a `TemporalCube`:

```python
tr = ma.from_temporal_cube(cube, units="fraction")
```

Or equivalently at root level:

```python
tr = ls.from_temporal_cube_to_raster(cube, units="fraction")
```

**TemporalRasterExpression** is the lazy counterpart. Use
`ma.temporal_source()` to create one from an in-memory `TemporalRaster`, a
`TemporalCube`, or a file-backed `TemporalGeoTiffSeries`:

```python
temporal_expr = ma.temporal_source(series)
```

Layer-wise local operations combine temporal expressions with static spatial
rasters or scalars. A spatial `Raster` or `RasterExpression` broadcasts
across every time layer. All operands must share the same spatial grid; two
temporal operands must have matching UTC time coordinates. Each layer follows
exactly the spatial rules for dtypes, units, integer overflow (`overflow=`,
default `"raise"`), and numeric domain errors (`numeric_errors=`, default
`"invalid"`); both keywords are accepted on temporal operands.

```python
sun_expr = ma.temporal_source(sun_series)
candidate = (sun_expr >= 0.60)  # TemporalRasterExpression
```

**Temporal reductions** collapse the time axis into a composable spatial
`RasterExpression`:

```python
mean_sun = ma.temporal_mean(sun_expr)    # RasterExpression (spatial)
valid = (mean_sun >= 0.40) & (slope <= 8.0)
valid_raster = ma.compute(valid)         # explicit whole-raster materialization
ma.write("candidate.tif", valid_raster.expression(), dtype="uint8", invalid_value=0)
```

Reductions are evaluated eagerly when applied directly to a `TemporalRaster`
(returning `Raster`), or deferred when applied to a `TemporalRasterExpression`
(returning `RasterExpression`). Supported reductions: `ma.temporal_mean`,
`ma.temporal_min`, `ma.temporal_max`, `ma.temporal_std` (with `ddof`),
`ma.temporal_sum`, `ma.temporal_count`. Reducer accumulator and output dtypes
are source-sensitive. A `float32` mean, standard deviation, or sum stays in
FP32; a `float64` source stays in FP64. Signed and unsigned integer sums use
`int64` and `uint64`, respectively, so integer payloads are not routed through
FP64 (Boolean sums use `int64`). Integer mean and standard deviation use the
CPU/interchange FP64 correctness path because their fractional results can
otherwise collapse adjacent large integers. Count uses `int64`; min and max
preserve the source dtype. Fixed-width integer sums retain normal NumPy
overflow behavior if the mathematical total exceeds the accumulator range.
These dtype choices do not imply CUDA execution: 64-bit integer and FP64
reducers are CPU correctness paths under Lunarscout's consumer-GPU policy.
`temporal_count` has no units.
The bounded spatial writer does not yet execute temporal reduction nodes;
materialize them explicitly with `ma.compute()` before writing.

Use `ma.compute_temporal()` to materialize a `TemporalRasterExpression` as
an in-memory `TemporalRaster`. Eager computation is suitable for small-to-
medium datasets; file-backed temporal expressions that would produce full
cubes are only materialized when the caller explicitly requests it.

### Lunar Constraints

The map-algebra implementation is planetary-neutral. It does not:

- assume WGS84, mean sea level, north-up grids, or square pixels;
- download or consult Earth basemaps, SRTM, or weather datasets;
- infer metres from large coordinate numbers;
- substitute Earth geodesics for lunar distance measurements; or
- fold mission policy (thresholds, weights, suitability rules) into
  operations; these must be caller inputs.

Operations that require a specific lunar datum, radius, or body model live in
the terrain or lunar-science API with explicit parameters, not in the generic
algebra.

### Error Handling

Map-algebra errors use structured subclasses of `MapAlgebraError` with stable
`code=` values and repair-oriented `details=` dictionaries. Principal error
classes include `RasterValidationError`, `MapAlgebraGridError`,
`MapAlgebraDTypeError`, `MapAlgebraUnitError`, `MapAlgebraExpressionError`,
`MapAlgebraOperationError`, `MapAlgebraStorageError`, and `DistanceFieldError`.

## Architecture Overview

The public Python package lives under `src/lunarscout`. The normative design is
described in [ARCHITECTURE.md](ARCHITECTURE.md). Public modules validate user
inputs and present notebook-friendly APIs; private engines handle bounded
patch scheduling, CPU/CUDA sessions, horizon storage, and resumable GeoTIFF
products. Heavy dependencies remain lazy so `import lunarscout` is lightweight.

Core modules:

- `georeference.py`: CRS, affine transform, and raster grid metadata.
- `geotiff.py`: GeoTIFF read and write helpers.
- `terrain.py`: slope, aspect, and hillshade-style array operations.
- `alignment.py`: grid compatibility and resampling.
- `regions.py`: connected-region analysis.
- `temporal.py`: UTC time ranges and in-memory temporal cubes.
- `temporal_store.py`: file-backed temporal GeoTIFF series.
- `spice.py`: SPICE kernel download, cache, and furnishing helpers.
- `spice_geometry.py`: local-frame Sun/Earth vector and angle histories.
- `scenario.py`: filesystem-safe scenario path helpers only.
- `_numba_horizon/`: private horizon generation, CPU/CUDA lighting kernels,
  product reducers, vector resolution, and resumable tiled-product machinery.

The package must not contain FastAPI routes, web UI code, assistant/RAG logic,
Lunar Analyst job handlers, scenario database mutation, or notebook-runner
helpers.

## Testing

Python tests live in `tests/`. Ordinary tests must run without a GPU. CUDA
integration tests are explicitly enabled and distinguish GPU visibility,
backend selection, and actual kernel execution.

Representative commands:

```bash
.venv/bin/python -m pytest -q

LUNARSCOUT_REQUIRE_NUMBA_CUDA=1 \
PYTHONPATH=src \
.venv/bin/python -m pytest tests/numba_horizon -q -p no:cacheprovider
```

Release artifacts must not be built directly in a checkout that may contain a
stale `build/lib` directory. Install the development extra, require a clean
working tree, and build into a new or empty directory outside the repository:

```bash
python -m pip install -e '.[dev]'
python scripts/build_release_artifacts.py \
    /tmp/lunarscout-0.1.0rc1 \
    --upload-target testpypi
```

The script copies only Git-visible source into a temporary directory, builds a
wheel and sdist in isolation, runs Twine, enforces the distribution-content
policy, and writes `release-artifacts.json` with the source commit, environment,
target index, filenames, sizes, hashes, and entry counts. It never uploads.
Release mode refuses a dirty tree or a nonempty output directory. The
`--allow-dirty` and `--skip-twine` switches are diagnostic conveniences and
always produce a report with `candidate_artifacts: false`. A true value means
only that artifact construction passed; it does not supersede the other release
gates in `docs/PLAN1.md`.

The repository CI definition runs the ordinary CPU suite on Python 3.11 and
3.12. Its separate packaging job uses the same release-artifact script, rebuilds
a wheel from the sdist, installs the wheel into a fresh environment, runs
`pip check`, verifies lightweight import outside the checkout, and executes the
installed public smoke tests. CI has no .NET or managed-runtime step. Real CUDA
acceptance remains explicitly gated and must run on the documented NVIDIA host.

## Roadmap

Current open work:

- complete safe-haven performance measurements and longer end-to-end horizon
  benchmarks with identical compression and write scope;
- complete the CPU/CUDA scientific and operational failure matrices;
- validate clean Python 3.11, Python 3.12, and NVIDIA installations;
- finalize cache behavior and package metadata;
- add CI; and
- expand the user guide with complete installation, data, and product
  reference sections.

## Generated API Reference

The [API Reference](API_REFERENCE.md) collects public function and class
signatures, source docstrings, public methods, properties, and dataclass fields
from the package root and the `cuda`, `spice`, `trajectory`, and `map_algebra`
namespaces. Some source docstrings are incomplete; the generated reference
flags parameters without explicit documentation entries instead of inventing
descriptions. It preserves docstrings as text, including their source markup.

Update documentation in the source code, then regenerate from the repository
root using the project environment:

```bash
.venv/bin/python scripts/generate_api_reference.py
.venv/bin/python scripts/generate_api_reference.py --check
```

Generation imports the package but does not call scientific functions, probe
CUDA, or load SPICE kernels. `--check` writes nothing and exits nonzero when
the reference is missing or differs from the current source. `--output PATH`
selects another destination; source and guide links assume the usual `docs/`
destination. Namespaces with `__all__` use that export list; others include
public functions and classes owned by Lunarscout. Constants, typing aliases,
private members, and third-party helpers are omitted.

## Reference Stubs

The following sections are expected but not ready to fill in:

- complete per-argument source documentation for the generated API reference;
- supported raster formats;
- supported coordinate reference systems;
- nodata and mask conventions;
- performance guidance;
- memory and disk sizing guidance;
- CPU and CUDA backend troubleshooting;
- release and compatibility policy;
- contribution guide; and
- security and data provenance notes.

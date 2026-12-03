# Changelog

## Versioning policy

Lunarscout uses Semantic Versioning. Before 1.0, public APIs are provisional and breaking changes may occur in minor releases. Intentional breaking changes must be recorded here. Patch releases should not intentionally break documented behavior. The 1.0.0 milestone is reserved for a documented stable API surface and standalone native runtime story.

## Unreleased

- **Horizon worker startup.** The CUDA worker can import LunarScout without the optional Zstandard light-store dependency.
- **Direct near-field horizon samples.** Horizon generation replaces fitted samples inside 40 m with direct projected samples and retains the fitted march's sample positions from 40 m onward. On the 15-tile holdout, significant Sun-fraction errors at the audited pixels fell from 603 to 216. Use `overwrite=True` to apply the change to existing tiles. See the [prefix replacement validation](docs/horizon-prefix-replacement.md).
- **Per-ray DEM handoffs for horizons.** Multi-DEM generation now carries each ray's coverage exit to the next CUDA pass and samples across gaps left by the fitted intervals. The last DEM row and column use direct post sampling when bilinear interpolation is unavailable. On 15 holdout tiles, warmed runtime rose from 5.05 to 5.32 seconds per tile, while audited edge lighting agreed more closely with direct ray tracing. See [production validation](docs/horizon-option-1-production.md).
- **Versioned compressed horizon tiles.** New `.cbin` files use v3 with absolute-angle escapes for large jumps and a 128-entry row index for faster Scenario pixel reads. The tile reader, pixel reader, and validator share the codec. LunarScout reads v2 and recognizes headerless v1 by the standard tile filename and a valid first block length. External readers need v3 support to open new tiles. Regenerate existing tiles with `overwrite=True` to recover jumps already clipped in older files. See the [format documentation](docs/USER_GUIDE.md#horizon-generation-contract).

- **Export the viewer's pictures as GeoTIFFs.** New `scripts/export_safe_haven_images.py` (private module `safe_haven_export.py`: `export_background`, `export_monthly_chains`, `chain_image_name`, `ExportReport`) writes, on the DEM's grid, `hillshade_psr_rgb.tif` (the viewer's full-resolution background, the hillshade with the permanent shadow at 30%, 3-band RGB) and one 4-band RGBA `chains_monthly_<psr>_hop_<metres>m_<YYYY-MM>.tif` per month for the "Chains (monthly)" chains that pass the viewer's two filters (`PSR_CLASS`, default 2 medium or larger; `HOP_M`, default 500 m), without the background (alpha 255 where drawn, 0 elsewhere). Files are tiled 512 pixels, DEFLATE with a horizontal predictor, BigTIFF, sparse for empty tiles, written through staging and renamed; a month with no chain passing gets no file unless `WRITE_EMPTY`. The pixels are the viewer's finest-zoom tiles (`ViewerData.monthly_chain_pixels` and `paint_chain_tile` were split out of `monthly_chain_tile`, which is unchanged). It reads the viewer's lists, the cache's background pyramid and the monthly chain file, and refuses a PSR class without PSR counts (`export_psr_unknown`), a hop filter without the chain table (`export_filters_unavailable`), a missing PSR raster or background pyramid, and invalid filter values. Real run: 66 months of Medium-or-larger, 500 m chains in 5 s (45 to 170 KB each); the RGB background in 46 s (558 MB). The background's compression is an option, `--background-compression deflate|webp|jpeg` (`BACKGROUND_COMPRESSION`, `compression=` of `export_background`; default `deflate`, lossless and readable everywhere; `webp` is lossless, 17% of the raw size against 24% for DEFLATE on a real 4096-pixel crop but about 5 times slower and needs a WebP-enabled reader; `jpeg` is lossy YCbCr at `--background-quality`, default 95, 3% of the raw size); the chain images stay lossless DEFLATE. Tests: the background and every month against the viewer's tiles pixel for pixel, the 512-pixel tiles, the filters, empty months, names, refusals, the three compressions (WebP identical to DEFLATE, JPEG close) and their checks, and the script's function and options.
- **A scale bar in the viewer.** The pole viewer draws a scale bar in its upper left corner: a round length (1, 2 or 5 times a power of ten) between about 70 and 140 screen pixels wide at the current zoom, labelled in metres below a kilometre and in kilometres from one up, from the DEM's pixel size (`ViewerData.pixel_metres`). Tests: the round lengths and labels, the bar at several zooms, and a bright bar drawn in the corner of the window.
- **Chains (monthly): one layer with two filters, kept chain by chain.** The monthly chain pixel file now keeps each chain's pixels apart: every record (row, column, colour class) names the chain that owns it (a haven pixel has one per owning chain), with a chain table (`chain_root`, `chain_psr_class`, `chain_hop_m`, `chain_start_month`, the chains drawn in each month, and `psr_classes_known`). The PSR class is the largest PSR size class of the whole chain (0 none to 3 large, from `chain_psr_*`); the longest hop is the greatest straight-line distance between successive seeds in metres. The viewer's "Chains (monthly)" layer gets two drop-downs that filter the chains together, at once and with no new files: touching a PSR (any chain, small, medium or large) and the longest hop (any, 50, 100, 200, 500, 1,000 or 2,000 m); the PSR one is offered only when the table had its counts. This replaces the three `safe_haven_stage_4_monthly_chain_pixels_psr_<size>.npz` files, the `PSR_SIZES` option, `monthly_path(psr_size=)`, `MonthlyChainMapsReport.psr_files` and the layer "Chains (monthly, touch PSR)" of the entry below. `run_monthly_chain_maps` builds the pixels of each chain from its routes directly (a `_bresenham` line without routes) instead of drawing 30,336 by 30,336 images, and the picture with no filter is the same as before. The seed haven areas file records the chains that own each pixel (`owner_count`, `owner_root`; `ls.read_seed_areas` returns `owner_offsets` and `owner_root`, None in an older file) and `generate_seed_haven_areas` and `area_havens` take and return them; the monthly step raises `InputError` `chain_maps_seed_areas_outdated` for an areas file without them, so both steps must be run again once. The viewer product is `safe-haven-viewer-v8`. Tests: the chain table (class, hop, start month, the owner of every record), the filters on a fixture (class and hop together, a shared haven, a chain passing in every month it is drawn, both filters failing by different chains), the missing PSR counts and the outdated areas file, the viewer data and window (the two drop-downs, their visibility, the caption, drawn pixels) and the driver's end-to-end table.
- **Chains (monthly, touch PSR), and the permanent shadow behind every viewer layer.** (The touch-PSR files and layer are superseded by the entry above; the permanent shadow stands.) `run_monthly_chain_maps(..., psr_sizes=("small", "medium", "large"))` also writes `safe_haven_stage_4_monthly_chain_pixels_psr_<size>.npz` for each size: the Chains (monthly) picture of only the chains whose routes pass next to a PSR of at least that size (small: any; medium: medium or large; large: large), by the whole chain's `chain_psr_*` counts, so a chain qualifies in every month it is drawn; the havens are those of the areas file whose new per-pixel `psr_level` (0 none to 3 large, `ls.read_seed_areas(...)["psr_level"]`, the largest class of the chains whose current start or lone seed the pixel is or is near) is at least the size. It raises `InputError` `chain_maps_psr_counts_missing` when the table's counts are blank and `chain_maps_setting_invalid` for an unknown size; `monthly_path(..., psr_size=)` names the files, `MonthlyChainMapsReport.psr_files` lists them, the script has `PSR_SIZES` (default all three) and the driver's `monthly-chain-maps` step makes all three (each size adds about the time of the main picture; the routes are reconstructed once). The seed haven areas file must be made again once for `psr_level` (an older file reads as level 0). The viewer gains the layer "Chains (monthly, touch PSR)" with a second drop-down for the size (medium to start with; only sizes that have a file), and every layer is drawn over the permanent shadow: `psr.tif` (`--psr-path`, `PSR_PATH`) is composited onto the hillshade at full resolution in light blue `#8ecbff` at 30% opacity and the background pyramid is the mean of 2 x 2 blocks of that picture (RGB, about 3.7 GB in the cache, made once and again when the file changes), so a coarse pixel shows the fraction of its block that is shadow, with a legend entry; the viewer product is `safe-haven-viewer-v7`. The rules are in `docs/safe-haven-monthly-products.md`. Tests: the three sizes on a fixture of two chains with counts, whole-chain qualification over several months with a haven shared by two chains, the refusals and overwrite rules, `psr_level` in the areas file (and zeros for an older file), the viewer data for the files by size and the composited background (full-resolution blend, level means, rebuilt when the raster changes, and a raster off the DEM grid), the window's drop-down, legend and light-blue pixels, a whole launch with and without the PSR file, and the driver's step outputs and end-to-end subsets.
- **Chains (monthly) draws the seed haven areas, and a chain's start moves with it.** The rules of every monthly layer are written down in `docs/safe-haven-monthly-products.md`. A chain is drawn each month as the part still ahead (a seed is passed once its own month is over), so its **current start** is its first seed not yet passed: the root in the month the chain starts, the continuation in each later month, and the chain is drawn while 2 or more seeds are left. The seed haven areas (`ls.generate_seed_haven_areas`) are now the current start of each chain drawn in the month, every haven of the month within the radius of one, and the lone last seed of a chain as its pixel alone (new `alone` list and `SAFE_HAVEN_AREA_LONE_SEEDS` tag, `SeedHavenAreasReport.lone_seeds`; the start counts of the old root-only rule do not apply). `run_monthly_chain_maps` draws exactly those havens instead of every seed from its chain's start to its own month, with the magenta mark on the current start of every chain drawn each month, not only on the roots; it reads the areas file (new `seed_areas_path`, default beside the chain table, `SEED_AREAS_PATH` in the script) and raises `InputError` `chain_maps_seed_areas_missing` or `chain_maps_seed_areas_mismatch` without a file for the same months. The driver now runs `haven-months`, `seed-haven-areas`, then `monthly-chain-maps` (the monthly pixels are stale when the areas file is rebuilt). The shared `current_chain_starts` defines the starts for both products. The routes, colours by remaining length, yearly images and cluster boxes are unchanged. Regenerate with `--force seed-haven-areas monthly-chain-maps` (about 4 minutes and a few minutes more). Tests: the A, B, C continuation over months with the start marks and the colour of the remaining length, a lone last seed, the monthly havens equal to the areas file (with a haven image and the radius), the missing and mismatched areas file, the shadow colours by month, a brute-force count of starts and lone seeds in the driver's end-to-end run, and the driver order.
- **Seed haven areas: a public function, a driver step, and a viewer layer that replaces the seed havens.** New public `ls.generate_seed_haven_areas(chains_path, dem_path, output_directory, *, haven_months_directory=None, radius_meters=200.0, hours_per_count=2.0, overwrite=False, progress=None)`, `ls.read_seed_areas(path)` and `ls.SeedHavenAreasReport` (module `lunarscout.safe_haven_areas`; structured `InputError`/`ProductStorageError`, staged writes). For each month the area is the first seed of each chain of 2 or more seeds that starts in it (the pixels marked as chain starts in the monthly chain layer) and every haven of the month, a seed or not, within `radius_meters` of one of them, read from the monthly haven images (a month without an image has its chain starts alone). It writes `safe_haven_stage_4_seed_haven_areas/safe_haven_stage_4_seed_haven_areas_<YYYY-MM>.tif` (a GeoTIFF per month: uint8 hibernation counts, 255 NODATA, a shadow-period palette, minimum overviews) and `safe_haven_stage_4_seed_haven_areas.npz` (the pixels as lists, for the viewer). `scripts/make_seed_haven_areas.py` wraps it with the script conventions and the driver gains the last step `seed-haven-areas` (option `AREA_RADIUS_METERS = 200.0`; it reruns when the chain table, the DEM, the monthly haven images or the radius change). In the viewer the "Havens (monthly)" layer is now "Seed haven areas (monthly)" and the cluster-box layer draws the same havens over its boxes; they read the step's pixel file, or show the chain starts alone without it. Isolated seeds, which were 96 % of the seeds drawn, and later seeds of a chain are no longer drawn there; (Superseded by the entry above: "Chains (monthly)" now draws the same havens, and the chain start is the first seed not yet passed.) The viewer product is now `safe-haven-viewer-v6` (the chain starts shown without an areas file follow the new rule) (lists rebuilt on the next start, and when the areas file changes). 15-degree run at 200 m: 10,461 chain starts and 163,830 haven pixels over 96 months, in about 4 minutes (150 MB of GeoTIFFs); the viewer's lists then build in about 10 s.
- **Every haven pixel, month by month: the `haven-months` step and an "All havens (monthly)" viewer layer.** `scripts/threshold_safe_havens.py` now follows the script conventions (options, `default_options()`, `main(argv)`, logging) and is the last step of `scripts/run_safe_haven.py` (`make_haven_month_images`, option `HAVEN_MONTH_WORKERS`). Its threshold is derived from `SURVIVAL_LIMIT_HOURS` instead of a raw count (the old default, 25, was 50 h); it reads only the stage-1 hibernation product, writes `safe_haven_stage_1_haven_months/safe_haven_stage_1_haven_months_<YYYY-MM>.tif` (kept hibernation counts, minimum overviews, tags with the limit and the pixel count), and so reruns on a change of limit without rerunning the light store or stage 1. The viewer offers the layer when those files are beside the chain table (they are listed in `viewer.json`, so the lists are rebuilt when they appear) and reads its tiles from each file's own overviews, coloured by shadow period: white for none, yellow up to 12 h, cyan 12 to 24 h, violet 24 h to the limit. Every layer that draws havens now uses those colours (the seed layers, the monthly and yearly chain layers; a chain's start keeps its magenta mark), each with a legend in the lower left. The colours are baked into the products: the chain images, the yearly images and the monthly chain pixel file draw each haven in its shadow-period class (`chain_map_styles.HAVEN_SHADOW_CLASSES`, `haven_shadow_classes`; the brightest class on top where havens overlap; the lookup table has four haven classes), and the route colours of the shortest and fourth chain intervals changed so that they no longer match the haven classes (the 2-seed violet `#6a5cff` is now dark green `#297d0f`, the yellow `#ffcc00` is now pink `#fb9df8`; the brightness order is kept; in the checks the nearest other colour was 3 and 7 apart, now 25 and 20, OKLab x 100), and the `isolated_seeds` GeoPackage layer gains a `hibernation_hours` column with a rule-based style (a table made before this change has white havens: rerun `chain-maps`, `yearly-chain-maps` and `monthly-chain-maps` with `--force`). `havens.npz` now holds each seed's hibernation (viewer product `safe-haven-viewer-v3`, so the lists are rebuilt on the next start). The seed layers show at most five havens per cell and month; this one shows all of them. At 48 h the 96 files hold 1,001,373,799 haven pixel-months, equal to the count in the stage-2 report. `convert` gained `filename_template` and `extra_tags`; the command line changed from two positional paths to `--input-path` and `--output-directory`. The shared option helper now escapes `%` in help text (a default such as `%Y-%m` broke `--help`).
- **A check of the havens against a ray-cast horizon.** `scripts/check_safe_haven_lighting.py` (procedure `check_safe_haven_lighting`; private module `safe_haven_check.py`, no CUDA) traces the horizon of sampled pixels with exact spherical rays (vectorised `direct_reference_trace`, through the DEMs in the horizon generator's order: a later DEM from where the ray left the one before; the last row and column strip, where `DemGrid.elevation` is 0, is not sampled; 1 m steps out to 5 km, then 5 m), lights them from it, from the production tile and from the stage-0 light store, and runs the stage-2 evaluator on the reference and stored lighting, for 40 seeds stratified by outage kind, score, year and chain length and 8 non-havens beside them (`--region upper_right_edges --edge-band-pixels 256` limits both to the upper-right quadrant within 256 pixels of the top or right edge). It reports per plane the differences of stored against tile (stage 0), tile against reference and stored against reference, explains a stored bit by a horizon shifted by a tolerance (default 0.3 degrees) and gives the smallest shift that explains a failing pixel, and compares score, outage and kind with the table (`lighting_check.json`, `.csv`, `.md`; exit code 1 when a pixel fails). Real run, whole DEM: stage 0 reproduces its tiles exactly; the tiles differ from the reference near the Sun and Earth by a median 0.21 degrees (at most 2.3), 41 of 48 pixels have their lighting reproduced within 0.3 degrees, 34 of 40 seeds keep their score and outage (15 exactly), and the others include two havens made by Earth's margin grazing 2 degrees for a few hours. 95.7 % of the table's seeds have score 0 and 33 % an outage of at most 6 hours. Upper-right edge strips: 31 of 48 pixels reproduced, 25 of 40 seeds keep their score, median 0.41 and at most 8.6 degrees. The production CPU oracles (`traverse_hierarchy`) reproduce the tiles at the worst rim rays and the fixed-step oracle on the same fitted ray recovers the reference, so the loss is the traversal's 10 to 16 m steps missing crests 150 to 250 m away, not the ray fit. Tests: the trace against `direct_reference_trace`, DEM order, ray limits and the last-node strip, the thresholds, explained and unexplained bits, the score verdicts, the stratified sample, the region filter, and whole checks on a synthetic scene (passing, a tile 4 degrees and 0.8 degrees too high, a table the store does not reproduce, a region).
- **Viewer: havens and cluster boxes together, chain starts marked, one month rule.** The boxes-only layer is replaced by "Havens and cluster boxes (monthly)", the monthly havens drawn over the boxes (the havens-only layer stays). The monthly chain pixel file marks the root of each chain that starts in a month with one extra pixel in bright magenta (`#ff00ff`, in the widest gap of the chain colours; `chain_map_styles.ROOT_COLOUR`), drawn by the viewer as a 3 x 3 square, so the start of a traverse can be told from its end. Every layer that draws havens now uses one rule, `safe_haven_chain_maps.seed_month_spans`: a seed is shown from the month its chain starts in to its own month (never before the start). Before, the havens layer used the seed's own month and the chains layer the chain rule, so about 10 % of the seed-months differed (isolated white dots in one layer and not the other); on the real run the havens layer now equals the chains layer's white dots in all 96 months. `viewer.json` is version 2 (older lists are made again). The real monthly file has 1,237,107 pixels (10,503 of them chain starts). Tests: the shared rule, the start markers (one per chain, only in the start month), the combined tile, the 3 x 3 marker at every level, and the window's layers.
- **Chains by month in the viewer.** `scripts/run_safe_haven_monthly_chain_maps.py` (`run_monthly_chain_maps`; driver step `monthly-chain-maps` after `yearly-chain-maps`) draws the yearly chain image month by month and keeps only the pixels drawn, with their colour class, in `safe_haven_stage_4_monthly_chain_pixels.npz` (1.23 million pixels, 3.1 MB for the 96 months; 225 s on the real run). A chain is drawn from the month its root starts in until the month of its last seed, each month as the part still ahead (its seeds from that month on) in the colour of its remaining length, so a chain that goes on into later months gets shorter instead of disappearing; the havens drawn are the seeds from the chain's start month to their own month. The viewer gains a "Chains (monthly)" layer, offered when that file is beside the chain table (its lists are made again when the file appears), with a caption of the chains drawn and those starting in the month. `render` takes an `out` buffer and `month_range` moved to `safe_haven_chain_maps`. Tests: the start month is the yearly image (PSR marks included), a chain shortening over three months with the colour of its remaining length, a chain with one seed left, months running to the last seed, class order, refusals and staging, the tiles and the window's layer, and the driver and script-option tables.
- **A pole viewer for the safe-haven products.** `scripts/view_safe_haven.py` (PySide6, new `viewer` extra) shows the dark hillshade of the pole as a pannable, zoomable bitmap (drag, wheel about the pointer, no scroll bars, a Reset view button) with a monthly slider and a drop-down of three layers: cluster boxes by the month their chain starts, one pixel per haven by month, and the yearly chain images (the image changes when the slider crosses into a new year). `scripts/prepare_safe_haven_viewer.py` and the viewer itself make the pregenerated data: `viewer/viewer.json` (the boxes of every month) and `viewer/havens.npz` next to the products, and 512-pixel image pyramids of the hillshade and of each yearly chain image in a cache (default `/tmp/lunarscout_viewer`, about 11 GB), built once. New private module `safe_haven_viewer_data.py` has the lists, the pyramids and the tile rasterisers; `safe_haven_overview.raw_shade` is the hillshade's illumination split out of `hillshade_gray` (unchanged output). Real run: about 100 s to prepare, then under a second to open. Tests: pyramid sizes and reductions, the lists and their staleness, the hillshade and chain pyramids, the tiles of every layer including edges and tile seams, the window's zoom, pan, reset, levels and cache, and a launch from the command line offscreen.
- **Cell-quality maps and cluster boxes, the last steps of the safe-haven sequence.** `scripts/run_safe_haven_quality_maps.py` (`run_quality_maps`; driver step `quality-maps`) writes, per year, a float32 GeoTIFF on the 5.12 km cell grid (the longest stage-4 `mission_hours` among the seeds of the cell, nan where there is none) and a PNG of the pole in eight orange classes of days, plus a contact sheet. `scripts/run_safe_haven_cluster_maps.py` (`run_cluster_maps`; driver step `cluster-maps`) drops the havens that no chain joins to another, clusters the rest by connection (`CONNECT = "chains"`: one root's tree in stage 4's label forest, 10,503 clusters of 42,379 havens at 15 degrees; `"edges"`: every stage-3 edge, 9,162 clusters of 62,258 havens) and draws each cluster's bounding box, coloured by its number of havens in eight aqua classes, as an RGBA GeoTIFF on the DEM grid (outlines just outside the boxes, written in strips), a PNG per year and a contact sheet, with a table of the clusters and their bounds. A cluster belongs to the year its root starts in. The persistence renderer was generalised (a `Legend`, text and decoration arguments) and its table reading and run set-up shared; its output is unchanged. Real runs: about 25 s and 100 s. Tests: classes, colours, quality and clusters from hand-made tables (trees, an edge stage 4 did not keep, an edge between years), outline drawing and clipping, small end-to-end runs, and the driver and script-option tables.
- **Persistence overview maps, the next step of the safe-haven sequence.** `scripts/run_safe_haven_overview_maps.py` (`run_overview_maps`; driver step `overview-maps`) writes, per year, a one-band GeoTIFF on the 5.12 km cell grid (the number of months of the year, 0 to 12, in which the cell has a valid stage-2 seed) and a PNG of the pole (dark hillshade, PSRs, polar graticule, one blue square per cell, brighter for more months), plus a contact sheet of all years on one colour scale. It needs only the stage-2 table, the DEM and the PSR raster (about 25 s for 8 years) and matplotlib. Tests: persistence from hand-made tables, ramp, backdrop, composition, graticule against the DEM's corner coordinates, a small end-to-end run, and the driver and script-option tables.
- **Route reconstruction fails instead of hanging when a worker dies.** A trial run of the yearly maps lost one worker to a segmentation fault inside the Python interpreter (kernel log; not reproduced, and a rerun with numba bounds checking found no out-of-bounds index); `multiprocessing.Pool` then waited forever for the lost task. `pool_guard.guarded_results` polls for results and raises `ProductCalculationError` (`worker_died`) naming the signal; `reconstruct_paths` uses it. Stage 2, stage 3 and the light-store blocks use the same pool pattern and do not have the guard yet.
- **Yearly chain maps, the next step of the safe-haven sequence.** `scripts/run_safe_haven_yearly_chain_maps.py` (`run_yearly_chain_maps`; driver step `yearly-chain-maps` after `chain-maps`) writes `safe_haven_stage_4_longest_chain_per_root_<year>.tif`, one non-dilated colour image per UTC year. A chain is in the year its root starts, the havens drawn are that year's seeds, and the colours are the same length intervals in every year. Tests: the years are disjoint and equal the whole image together; empty and chosen years; refusals; the driver runs and tracks the step. `run_chain_maps` shares its route and PSR helpers with it.
- **Chain-map images no longer leave a stale `.aux.xml`.** Replacing an image removes the sidecar of the old file; its band names and statistics (from the earlier 3-band format) made QGIS stretch the new colour channels to 0-7 and show the image black and white.
- **Command-line options for the safe-haven scripts and a driver.** Every constant of `generate_psr_regions.py`,
  `run_light_store.py` and `run_safe_haven_stage1.py` to `_stage4.py` and `run_safe_haven_chain_maps.py` is now also a
  command-line option (`--constant-name`, the constant as the default; the flood settings and stage 2's seed rules one
  flag per field), and each defines a procedure with those options as keyword arguments (`run_light_store`,
  `run_stage1` to `run_stage4`, `make_chain_maps`, `run_psr_regions`) and `default_options()` (new private module
  `_script_cli.py`). New `scripts/run_safe_haven.py` runs the whole sequence by loading those scripts and calling
  the procedures with one set of shared parameters (the rover's `MAX_SLOPE_DEG = 15` in stage 1's NODATA limit and in
  stages 3 and 4 and the chain maps, the time grid, thresholds, PSR classes, seed rules, workers) and, like make,
  skips steps that are up to date: the parameters that change a result are fingerprinted in a state file and the files'
  times are compared with their inputs'. Outputs it never ran are not replaced without `--adopt-existing` or `--force`;
  `--dry-run` reports. Stage 1's default slope limit is now 15 (was 20), and its progress is logged instead of printed.

- **Rover chain maps: colour images and GeoPackages.** New `scripts/run_safe_haven_chain_maps.py` (private modules
  `safe_haven_chain_maps.py`, `chain_map_styles.py`, `safe_haven_paths.py`) draws the stage-4 chains for two sets, the
  predecessor edges (coloured by the longest chain through each edge) and the longest chain of each root, as RGBA
  GeoTIFF images with a transparent background (thin and dilated) and a GeoPackage each, six files
  `safe_haven_stage_4_<set>*`. Chain lengths fall in intervals (2 seeds, then the quartiles of the longer chains), each
  a distinct bright hue that gets brighter with length; every haven is white and route pixels next to a PSR are aqua.
  In the images each segment is the rover's route: the predecessor's flood is run again with its frontiers kept and
  traced back from the seed's pixel at its before boundary, giving one feasible, time-respecting route (at most 4
  one-pixel moves per step through passable, lit pixels); `RASTER_ROUTES = False` draws straight lines instead. The
  GeoPackages (written without GDAL or shapely) hold straight segments and carry QGIS default styles in the same
  colours, the isolated seeds listed first so QGIS draws them under the lines.

- **PSR counts per chain and a 400 m2 small class.** The stage-4 table gains `chain_psr_small`, `chain_psr_medium` and
  `chain_psr_large`, the number of distinct PSRs of each size class that the routes from a chain's root to a seed pass
  next to (stage 4 now reconstructs the routes, needing the light store, the passable mask and the PSR products).
  The PSR small class is now up to and including 400 m2 (one pixel at 20 m; it was under 40 m2, which no region
  reached), so one-pixel regions are small; stage 3's `touch_small_*` columns need a stage-3 rerun to follow it.
  The rover's slope limit (the Horn slope of a pixel it may enter or stay on, from the passable mask) is now 15 degrees
  instead of 20 in stage 3, stage 4 and the chain maps; stage 1's NODATA limit for steep pixels is unchanged (20).
  The cached passable mask is remade for the new limit by the next stage-3 run, and stages 3, 4 and the chain maps
  need rerunning.
  The stage 3, stage 4 and chain-map scripts now default to `OVERWRITE = True`, so a rerun replaces the tables and
  images (the lander script already did); set it to False to refuse to replace existing files.

- **Pixel-centre coordinates in the seed tables.** The stage-2 seed table and the stage-4 final table gain `x_m` and
  `y_m`, the seed pixel's centre in the DEM's CRS (after `column`). Stage 2 writes them from the DEM it plans on;
  stage 4 makes them from the DEM's transform (`DEM_PATH`, header only), so it works on a stage-2 table made before.
  The seed-table reader accepts both headers. New `scripts/add_pixel_coordinates.py` adds the columns to an existing
  table with `row` and `column` columns (the stage-2 or stage-4 table), overwriting them where present, through a
  staging file (new private module `pixel_coordinates.py`).

- **Rover chain stage 4: the chains.** New `scripts/run_safe_haven_stage4.py` (private module
  `safe_haven_chains.py`) chains the plan seeds over the stage-3 edges. Every seed takes the label of the incoming
  edge whose root has the earliest operations start (ties: lowest root id; then the longer chain, then the lowest
  predecessor id), made in time order in one pass, so the result does not depend on the order of the tables. It
  writes the final per-seed table (the stage-2 and stage-3 columns plus `root_id`, `root_start_utc`,
  `predecessor_id`, `chain_length`, `mission_hours`, `previous_seeds`, `next_seeds`) and a JSON report. It lights
  and floods nothing (about 10 s on the real tables). Outputs of stages 1 to 4 are named
  `safe_haven_stage_<n>_<description>`.

- **Rover chain stage 3: forward floods from the plan seeds.** `scripts/run_safe_haven_stage3.py` is now the flood
  stage (new private module `safe_haven_floods.py`), replacing the earlier block/pipeline stage 3 script and
  `plan_safe_haven_windows.py` and `list_safe_haven_cells.py`, which are removed with their script tests. For every
  stage-2 seed it floods forward up to 28 days from the after boundary (4 one-pixel moves per 2-hour step), reading
  lit bits from the light store a day of one patch at a time, and writes a per-seed table (lit endurance in hours,
  the 48-hour reach in pixels, the first touch of a small, medium and large PSR with the PSR id) and an edge table
  (the next-cycle seeds each flood arrives at, at their before boundary). The passable mask (valid height, slope at
  most 20 degrees, patch present) is made once and cached. The run is resumable and gives the same tables for any
  number of workers. The earlier stage-3 internals (`safe_haven_blocks`, `safe_haven_stage3`,
  `safe_haven_litstore`, the flood oracle) are still in the tree, used by the GPU lighting tests and stage 0, and
  can be removed in a separate change.

- **Rover chain stage 2: the plan seeds.** `scripts/run_safe_haven_stage2.py` is now the seed planner (new private
  module `safe_haven_plan.py`; the cell-list scan it replaces is gone from the script and its tests, and
  `safe_haven_cells.py` stays only for the earlier stage 3 until that is replaced). It reads the stage-1
  hibernation product and the light store and writes one CSV row per seed (up to five per 5.12 km cell and
  month): the pixel, the hibernation, the kind of its outage (`earth_never_sets`, `outage_sun_lit`,
  `outage_in_shadow`), its Earth cycle (minima of Earth's elevation at the raster centre, refused unless one per
  cycle), the outage's start and end, and the flood steps of the first lit step after the outage (required) and
  the last lit step before it (kept for chains, blank when there is none). There is no Earth gate. New
  `WindowParameters.forward_only` selects this; the earlier pass-1 behaviour is the default and unchanged.
  Planning runs in forked worker processes and gives the same table for any number. On two real 36-cell blocks
  it took about 10 s each; on real data the outage midpoints are spread over the whole Earth cycle (see
  `docs/safe-haven-light-store.md`, section 8).

- **Safe-haven stage 0: the thresholded-lighting store.** New private modules
  `safe_haven_lightstore.py` and `safe_haven_stage0.py`, and `scripts/run_light_store.py`, light every
  128 x 128 patch once for the whole time range (2-hour steps, 2024 to 2031) and store three packed
  bit-planes per step in one compressed file per patch: Sun fraction at least 0.2, at least 1.0 (with the
  stage-1 fuzz), and Earth above 2 degrees over the pixel's own horizon. Files hold independently
  compressed 8-day chunks behind an offset table in the header, so a reader fetches only the days it needs;
  they are written to a staging name and renamed. On eight real patches zstd level 3 stored a patch in 3.6 MB
  on average against 215 MB raw (about 0.2 to 0.45 TB for all 56,169 patches); storing each step as the
  exclusive-or of the one before made zstd files about 10% larger, so it is not used. The CUDA route is a new
  `LitCudaSession.light_patch_planes` that reuses the production lightmap kernel and the fixed-trip-count
  packing kernel unchanged (the general lighting paths are not touched). The run is restartable, bounded in
  memory, refuses a directory made with other settings, time range or DEM, and writes a report. New optional
  extra `lunarscout[lightstore]` (zstandard).

- **Lander sites: the longest continuous Sun from a landing in each pixel-month.** New
  `scripts/run_lander_continuous_sun.py` (module `lander_sun_duration.py`) reads only the light store and
  writes a resumable 96-band uint16 GeoTIFF, one band per UTC calendar month: the duration, in 2-hour steps, of the
  longest run of consecutive steps with Sun fraction at least a threshold that a landing in the month leaves (land
  at the best moment of the month: a run that starts in it counts in full, one already under way at the month's
  first step counts from there, so a long run decays by a month per band; one step out of Sun ends a run; a month
  with no step in Sun is 0). The threshold must be one the store holds (1.0 or 0.2). A run under way at the first
  step counts from it, and one still under way at the last step is credited with the length seen, a lower bound. Pixels
  without valid terrain are 65535. Measured: 0.4 to 0.8 s of one core per patch, about 33 GB of output. It is
  independent of the rover chain (stages 1 to 4); a clustering stage follows it.

- **PSR ids and sizes as reusable products.** `scripts/generate_psr_regions.py` (module
  `safe_haven_psr.py`) gives every connected permanently shadowed region of a PSR map its own id and writes an
  int32 id GeoTIFF on the map's grid (ids 1, 2, ... in raster-scan order on the region's pixels, 0 elsewhere)
  and a CSV with one row per id: pixels, area in square metres, bounding box and centroid. Only the PSR pixels
  are labelled (the map must hold only 0 and the PSR value, under half of it marked, or the script stops),
  and regions are connected through eight neighbours, as the flood moves. On the 70 degree south map: 1,375,303
  regions from 60.4 million PSR pixels, the largest 1,077 km2; 59% of the regions are a single pixel.

- **Safe-haven stage 3 floods on a 2-hour step with 4 moves, from the light store (changes results).** The
  rover speed parameter is replaced by `flood_step_minutes` (default 120) and `moves_per_step` (default 4):
  lighting is constant over a step, the rover makes up to 4 one-pixel moves in it, each into a pixel lit in
  that step, so the reach is 96 pixels in 48 hours (0.0111 m/s at 20 m) and a side counts at most
  193 x 193 pixels. The reference and packed floods take `moves_per_step`. `run_pass_two` and
  `iter_cell_months` take `light_store=` (a stage-0 `LightStoreDirectory`) in place of `horizon_store=`:
  pass 1 follows pixels through their stored bits (`StoreSignals`), the lit units are slices of the store's
  operating plane, and the pipeline reads units instead of lighting them (about 6,000 a second per thread
  against about 390), so no horizon is read. The checkpoint records the lighting source. The horizon route
  stays as the reference and the tests require the same table from both. `scripts/run_safe_haven_stage3.py`
  and `scripts/plan_safe_haven_windows.py` read the store at 2-hour steps by default.

- **Safe-haven stage 1 reads the light store (changes results when used).** `ls.generate_safe_haven_products`
  takes `light_store_path` in place of `horizons_path`: each patch is reduced from its stored planes with the
  same per-pixel state machine, on the device (`backend="auto"`/`"cuda"`, a new bounded expander kernel in
  front of the unchanged reducer kernel) or the CPU, with no horizon read and no Sun vectors. The time samples
  must be the store's grid and the thresholds the store's, or the call raises `InputError`
  (`safe_haven_store_thresholds`, `_step_mismatch`, `_time_misaligned`, `_time_range`). The default horizon
  route is unchanged. `scripts/run_safe_haven_stage1.py` now reads the store at 2-hour steps and writes
  products named `safe_haven_2h_*` (now `safe_haven_stage_1_*`; every safe-haven stage names its outputs `safe_haven_stage_<n>_<description>`); its windows (24 h) are 12 samples at that step, so its results differ
  from the 6-hour runs, and the stage-2 and stage-3 scripts' `STAGE1_PREFIX` follows it.

- **Safe-haven products: degenerate outage (changes results).** An Earth cycle in
  which Earth stays above `earth_elevation_threshold_deg` used to have no
  hibernation. `ls.generate_safe_haven_products` and `scenario.safe_haven_products`
  now give such a cycle a one-sample outage at the minimum of Earth's elevation above
  a flat horizon, if Earth stays above the threshold for
  `degenerate_outage_window_hours` (new; default 24 hours, or 15 steps for steps under
  1.6 hours; 0 turns the rule off) either side. It matters on the Earth side of the
  map: on the 20 m south-pole DEM, in cell row 0 about a third of Earth cycles lack an
  outage, and the share of pixel-months that are havens at or below 72 hours rose
  from about 8 to 20-29 percent in the top two cell rows (sampled, 60 pixels per
  cell). The machine runs the window's worth of samples behind the data to decide
  each minimum, in the same single-source code for CPU and CUDA; the Earth launch of
  the lightmap kernels also reports the elevation above a flat horizon. Products and
  staged jobs made before this change are not compatible (the job configuration now
  records the window), so rerun stage 1.

- **Progress ETA for product functions.** With `verbose=True`, `generate_lightmap`,
  `generate_psr`, `generate_safe_haven_products` and the other product functions
  now print the recent patch rate and an estimated completion time on every
  progress line, for example
  `safe_havens: valid 1010/2000 | 2.00 s/patch | ETA 2026-01-01 12:33:20 (33m left)`.
  The rate counts only the patches the current run finished, so it is right after
  a resume, and it follows the most recent 1,000 patches, so a slow start drops out
  of the estimate. It reads `ETA pending` for the first few patches.
- **The stage-3 table is named for what it scores.** The output is now
  `safe_haven_operating_opportunity_scores.csv` and its columns say what they hold:
  `operating_opportunity_score` (the sum of `lit_reachable_pixels_before` and
  `lit_reachable_pixels_after`, the lit pixels that can reach the safe haven in the 48 hours before the
  non-operations period and that it can reach in the 48 hours after), `non_operations_start_utc`,
  `non_operations_end_utc`, `before_window_end_utc` and `after_window_start_utc` (they were
  `score`, `count_before`, `count_after`, `outage_start_utc`, `outage_end_utc`, `boundary_before_utc`
  and `boundary_after_utc`). `rename_table_columns` converts a table made under the old names, and a
  checkpoint written under them is refused. `run_pass_two(report_path=...)` writes a JSON report next
  to the table (`...scores.report.json`): what a row is, the columns, the settings and stage-1 files, the
  lighting of the last run and the counts of the whole run. `scripts/run_safe_haven_stage3.py` writes
  both.
- **Safe-haven stage 3 can light on the GPU (`LIGHTING = "auto" | "cuda" | "cpu"`).**
  `safe_haven_lit_cuda.LitCudaSession` runs the production CUDA lightmap and a new packing kernel
  (fixed 64-iteration loop, bounds-checked, one thread per output word) so that only packed lit bits
  return to the host; the result matches the CPU route bit for bit in the tests (real GPU, with
  `LUNARSCOUT_REQUIRE_NUMBA_CUDA=1`) except at pixel-steps within a few float32 steps of the lit threshold,
  where GPU and CPU rounding can differ (3 bits in 106 million pixel-steps in one traced cell window).
  On 10 dense blocks of the real pole the CPU pipeline took 536 s and the GPU pipeline 52 s (10x), and
  12 of 4,181 table rows differ, each by one pixel. `PipelineSettings` gained `lighting`, `gpu_device_id`,
  `gpu_light_workers` and `gpu_chunks_per_batch`; `"auto"` falls back to the CPU with a warning,
  `"cuda"` never falls back and `"cpu"` never probes CUDA. - **Safe-haven stage 3 is a pipeline with bounded queues.** `run_pass_two(pipeline=PipelineSettings(...))`
  plans cells in processes (pass 1), lights the (patch, chunk) units they need in threads (the CPU
  lightmap with threshold and packing fused into one compiled pass, which releases the GIL; the
  lightmap kernel is now compiled `nogil`), decodes horizons into a small cache on demand, and floods
  each cell-month as soon as its units are lit. Units are reference counted and freed after use, so
  memory is the units in flight (bounded by `cells_in_flight` and `store_budget_bytes`), not a block
  of horizons per worker. The table is byte-identical to the block loop for any worker counts and
  bounds. On 10 dense blocks of the real pole the block loop took 1,179 s and the pipeline 498 s
  (2.4x, 16 GB against 65 GB for five block workers), limited by CPU lighting at about 390 units/s.
  `scripts/run_safe_haven_stage3.py` now uses it (`PLAN_WORKERS`, `LIGHT_WORKERS`, ...) and
  `status_seconds` logs where work waits. `Stage1Rasters.read_valid_window` and `LitStore.discard`
  were added.
- **Safe-haven stage 3 can run blocks in parallel worker processes (`WORKERS`).** `run_pass_two`
  takes `workers` and `numba_threads_per_worker`: blocks run in forked workers with their own
  resident horizons, only the parent writes the checkpoint (as blocks finish, in any order), and the
  table is identical for any number of workers, any block size and after a resume with a different
  worker count (checked on real data: 10 dense blocks, sequential, 2, 5 and 12 workers). Measured on
  those blocks the CPU lighting kernel is about 70 percent of the time and one process already runs
  it near the machine's limit, so workers only overlap the serial Python part: 1 worker 1179 s,
  2 workers 919 s (1.28x, 31 GB), 5 workers 847 s (1.39x, 65 GB). The pipeline above supersedes it
  in the script.
  Each worker re-opens the SPICE kernels: forked workers shared the parent's open kernel files and
  read each other's offsets, giving silently wrong Sun vectors and `SPICE(INVALIDRADIUS)` errors
  (reproduced: 25 wrong results and 39 errors in 3,000 calls; none after the fix). The first Ctrl-C
  now stops handing out blocks and waits for the running ones, in the sequential path too (before, an
  interrupt inside a compiled call surfaced as a `SystemError`); a second stops at once; an interrupt
  during the last block still writes the table.
- **Safe-haven pass 1: a candidate whose shadow run begins before the examined span no longer stops
  the run.** The span is extended back in 30-day steps until the winning hibernation's runs are
  closed (the examined span used to raise `PlanConsistencyError`, which would have ended a stage-3
  run at block (1, 7)). A month whose stage-1 value disagrees with the recomputed one is skipped and
  counted as before; one such pixel (row 1582, column 8081, month 19) is a near-tie in Earth's
  flat-horizon elevation (1.2e-6 degrees between two consecutive samples) that lands on a month
  boundary and puts a degenerate outage in different months on the GPU and the CPU.
- **Script logging, optionally colored (`lunarscout[console]`).** `scripts/run_safe_haven_stage2.py`,
  `run_safe_haven_stage3.py` and `plan_safe_haven_windows.py` now report events through `logging`
  instead of `print`. Messages go to the console and to a plain-text log file next to the output
  (`<output>.log`, or `LOG_PATH`), which replaces `| tee`. The console is colored with `rich` when
  standard output is a terminal, `rich` is installed (new optional extra `lunarscout[console]`)
  and `NO_COLOR` is not set; into a pipe or without `rich` it is plain one-line messages. Set
  `COLOR = "always"` to force color into a pipe, and `LOG_LEVEL` to change the level. The library
  still only calls `logging.getLogger(__name__)` and configures no handlers; the helper is
  private (`lunarscout._script_logging`). Result tables and JSON reports are still printed.
- **Safe-haven stage 3 (`scripts/run_safe_haven_stage3.py`, was `run_safe_haven_windows.py`).**
  The flood-through-lit-terrain run now reads the stage-2 cell list instead of scanning stage 1
  itself, and refuses a list whose stage-1 files, survival limit or cell size have changed. `CELLS`
  still selects cells for a trial without a list. The default scan inside `run_pass_two` now uses
  the strip-wise scan, which gives the same cells. The work is named in three stages: stage 1
  products, stage 2 the cell scan, stage 3 pass 1 (seeds) and pass 2 (floods and table).
- **Safe-haven stage 2: the scan for cells with havens (`scripts/run_safe_haven_stage2.py`).**
  The stage-1 hibernation product is scanned once, by strips of cell rows, and the cells with a
  haven pixel (at most `SURVIVAL_LIMIT_HOURS`) are written to a JSON list with their months and
  haven-pixel counts, tied to the stage-1 files by size and modification time. On the real pole
  the strip scan took 222 to 230 seconds against 1,458 seconds for the per-cell scan, and found
  the same 8,093 cells and 264,044 cell-months. Stage 3 reads this list (next change).
- **`scripts/monitor_temperatures.py`.** Prints and logs (CSV) GPU temperature, power, clocks and
  thermal-slowdown flags (from `nvidia-smi`), CPU package and hottest-core temperature and load,
  each NVMe drive's temperature (drives holding the horizon and output paths are marked) and fan
  speeds, every 10 seconds, and prints min/mean/max on Ctrl-C. It flags readings within 10 degrees
  of the limits the sensors themselves report, or a GPU thermal slowdown. Meant to be watched in a
  second terminal at the start of a long run.
- **Safe-haven windows, pass 2: a resume no longer rescans stage 1.** With no explicit cell
  list, `run_pass_two` takes the cells from the checkpoint it resumes instead of scanning the
  whole stage-1 raster again (about 24 minutes at the pole). The checkpoint fingerprint now
  includes each stage-1 file's size and modification time, so a rewritten product is refused.
- **Safe-haven windows, pass 1: a seed that disagrees with stage 1 is skipped.** Pass 1
  recomputes each seed's hibernation and compares it with the stage-1 raster. A sample within
  rounding of a threshold (Earth margin of exactly 2 degrees, for example) can fall either way
  between the GPU and the CPU, so an isolated disagreement no longer stops the run: it is logged
  (`logging`, warning level), counted as `invalid_stage1_mismatch` and the pixel is skipped.
  The run still stops with `PlanConsistencyError` once at least 10 timelines disagree and they
  exceed `stage1_mismatch_limit` (1 percent) of those evaluated, which means the settings
  differ from the stage-1 run's.
- **Safe-haven windows, pass 1 (internal, in progress).** `scripts/plan_safe_haven_windows.py`
  reads the stage-1 products and writes a plan for the 5 km window analysis specified in
  `docs/safe-haven-windows-spec.md`: for each cell and month with a haven, up to five
  seeds (nearby-haven filter, separation and timing rules), each seed's hibernation
  recomputed from the horizons and checked against the stage-1 raster, its two flood
  boundaries, and the lighting ranges, with a report that sizes the later GPU work.
  A seed must have Earth available (at least `earth_elevation_threshold_deg` above its
  own horizon) for the whole `operational_hours` before and after its hibernation, so
  a flood never counts lit pixels when there is no Earth contact; rejections are
  counted as `invalid_earth_window`.
  It runs no flood and writes no table yet. A plain-Python reference for the flood
  (`safe_haven_flood.py`, spec section 6) exists as the oracle, and
  `safe_haven_flood_packed.py` is the packed-bit CPU flood tested against it, and
  `safe_haven_litstore.py` is the per-month packed lit-bit store with its CPU lighting route
  (the reference for the GPU kernels), and `safe_haven_blocks.py` runs the block
  schedule on the CPU (snake order, resident horizons, checkpoint and resume) and writes
  the pass-2 table as CSV (`run_pass_two`, run by `scripts/run_safe_haven_stage3.py`; internal). It caches
  the Sun and Earth vectors it asks for, so each chunk's vectors are computed once. The CPU lightmap kernel gained a
  single-pixel entry point that shares the patch kernel's arithmetic.
- **Safe-haven products (breaking).** `ls.generate_safe_havens` and
  `scenario.safe_havens` are replaced by `ls.generate_safe_haven_products` and
  `scenario.safe_haven_products`, which write three monthly GeoTIFFs from one pass:
  hibernation, joint-operating total, and joint-operating longest run. A
  hibernation (a no-communications interval) is scored once, in the month it
  starts, by the longest shadow run that touches it, with shadow runs separated
  by less than `merge_gap_hours` (default 24) merged; when two start in a month
  the better score is reported. Pixels steeper than `max_slope_deg` (default 20)
  are NODATA. New arguments `operating_sunlight_fraction` (default 1.0),
  `merge_gap_hours`, `max_slope_deg` and `name_prefix`; the function returns a
  `SafeHavenProducts` with the three paths. The old function credited a shadow
  run to every month in which it overlapped an outage, so one hibernation could
  be counted in two months. The per-pixel one-pass state machine, on CPU and CUDA
  from one definition, is specified in `docs/safe-haven-state-machine.md` and
  checked against an independent offline implementation on random timelines.
  The pipeline reads horizon tiles ahead and writes the products behind the
  calculation on helper threads, one writer per product (a progress callback
  may now be called from a helper thread, never concurrently), and the CPU reducer takes batches of time
  steps: 2.5x faster on CUDA and 1.5x on the CPU on a 384 x 384, 2,922-sample
  test scene (measured with a single writer thread). Also fixed: a safe-haven run aborted with a calculation error if the DEM had one
  invalid (NaN) node; those pixels are now skipped and written as nodata. Products
  and staged jobs made with the old function are not compatible.
- **0.1.0rc5 review fixes.** Corrections from `docs/code_review_0.1.0rc5.md`;
  each is recorded there with its evidence and commit.
  - *Horizon results change.* The far-field slope now treats the segment
    chord as a ground chord, not slant range (H-A: errors up to 2 deg at
    10 deg+ horizons; mean |d| against a float64 brute force on a 512 px LOLA
    tile 0.300 -> 0.015 deg). The hierarchy cull bound is conservative for
    blocks below the observer (H-B). NaN or declared-nodata DEM nodes no
    longer corrupt neighbouring horizons (H-C: one NaN node gave 89 deg
    horizons). Patches within 160 px of a geographic pole compute exact rays
    for every pixel instead of translating rays computed every 8 px (M-C:
    mean errors of 6 deg at the pole and 1.5 deg at 20-60 m on a 20 m LOLA
    tile fall to 0.02 deg; such patches need about 1.6 GiB of segments per
    DEM). Horizons generated before these fixes should be regenerated.
  - *DEM loading.* The DEM's declared nodata value is masked to NaN, radius
    encoding is detected from valid samples only, and the caller's array is
    no longer modified (H-C).
  - *Products.* Raw horizon tiles read unobstructed (`-inf`) bins as the
    -50 deg floor, so such pixels are lit, not dark (H-D). Pixels whose DEM
    node is invalid are written as nodata in every product; the new
    `skip_dem_nodata_check=True` option skips the per-patch check (M-I).
  - *Unreadable horizon tiles (behaviour change).* A product run no longer
    masks an existing horizon tile it cannot read: a truncated, undecodable,
    or NaN-bearing tile raises `HorizonFormatError` with code
    `horizon_tile_unreadable` (H-H). Only a missing tile becomes an invalid
    patch, and the final progress event reports the invalid-patch count.
  - *Robustness.* Interleaving two CUDA lightmap iterators on one session no
    longer deadlocks; Ctrl-C stops the horizon pipeline's threads instead of
    leaving them running; `is_complete` rejects tiles the decoder rejects;
    the Phase 1 fixture script verifies its download before publishing it.
    The user guide documents the sampling limits (0.25 deg azimuth spacing,
    the DEM's outermost cell, the -50..+50 deg `.cbin` range) and device 0
    (Part 2 low findings).
  - *Batch workers.* `generate_horizons(skip_failed_patches=True)` finishes
    the remaining patches after one patch fails, then raises
    `horizon_patches_failed`. The NRP worker uses it, stops between patches
    on SIGTERM (exit 143), removes orphaned staging files, rejects an index
    outside `POD_COUNT`, and reports whole-grid coverage. The Job manifest
    retries per index and ignores preemption; it needs Kubernetes 1.29+
    (M-L).
  - *Near-field horizon slope.* Terrain within 0.5 km now uses the same
    curved-Moon slope as farther terrain; the flat slope was too high by up
    to 0.008 deg and jumped at 0.5 km (M-B).
  - *Pixel registration (behaviour change).* Horizon generation and the
    horizon-derived products place each DEM value at its cell centre
    (pixel-is-area), matching `GeoReference.pixel_to_projected`; they used
    the cell corner. Mixed-resolution DEM sets were misregistered by the
    difference of their half-pixels (M-D). Horizons and products made before
    this change should be regenerated.
  - *CUDA setup failures.* An out-of-memory or driver error while a
    lightmap, PSR or safe-haven CUDA session is set up now counts as CUDA
    being unavailable: `backend="auto"` falls back to the CPU and
    `backend="cuda"` raises `CudaError` with the product's `..._unavailable`
    code. When several pipeline threads fail, the first error is raised with
    the others attached as notes (M-H, part).
  - *Horizon DEMs.* `generate_horizons` rejects DEMs whose reference
    sphere radii differ, with `GridError` code `horizon_dem_radius_mismatch`
    (M-J).
  - *Horizon tiles.* Rewriting a tile with the other `compress` setting
    removes the old `.bin` or `.cbin` copy once the new file is published;
    before, a stale `.cbin` shadowed a fresh `.bin` on read (M-K).
  - *Safety.* Each production horizon ray is capped at 16 steps per pixel of
    range; a capped ray raises `HorizonGenerationError` with code
    `horizon_step_limit_exceeded` instead of keeping the GPU busy (M-G). A PSR
    writer failure raises instead of hanging the bounded pipeline (H-E).
  - *Map algebra.* Signed integer `multiply`, `square` and `power` detect
    every overflow; 366 int8 products such as 3 x -43 were missed (B1).
    Temporal local operations follow the spatial numeric policy layer by
    layer: checked integer overflow, exact scalar dtypes, invalid domain
    errors, the spatial unit rules, and the `overflow=` / `numeric_errors=`
    keywords (H4; previously uint8 `250 + 10` gave 4). `hypot` and `arctan2`
    accept scalar operands instead of raising `AttributeError`.
  - *Terrain (results change).* `slope`, `aspect` and `hillshade` use the
    Horn 3x3 kernel and match `gdaldem`, including `compute_edges` borders
    and the hillshade value scale (1-255); they previously used two-point
    central differences (H2). Aspect is correct on south-up grids; rotated
    grids, and geographic grids without `scale`, are rejected.
  - *Resampling.* Windowed `write()` of a downsampling `resample_to` with
    bilinear, cubic, cubic spline or Lanczos kernels now matches `compute()`;
    source windows were padded by a fixed 1-3 pixels although GDAL widens
    these kernels by the downsampling ratio, leaving seams at window edges
    (H3).
  - *Durability.* `ma.write` flushes the staged GeoTIFF before each journal
    checkpoint and the output directory after publishing; temporal series
    flush every layer, the manifest and the layer directory before writing
    `COMPLETE`. A durable journal or marker no longer outlives its data after
    power loss (H7).
  - *Optional dependencies.* New `analysis` (pandas) and `plot`
    (matplotlib) extras. The DataFrame and plotting helpers raise
    `OptionalDependencyError` (also an `ImportError`) naming the extra,
    instead of a bare `ModuleNotFoundError` (H9).
  - *Focal memory.* Focal statistics reduce over bounded horizontal strips
    instead of materializing (height, width, footprint) temporaries: an
    800 x 800 float32 `focal_mean` with a 9 x 9 footprint peaked at 263 MiB
    and `focal_std` at 472 MiB; both now stay below 96 MiB, with identical
    results (H10).
  - *Alignment.* `align()` across coordinate systems no longer overwrites
    covered pixels with nodata: the coverage mask now transforms destination
    coordinates into the source CRS (H1).
  - *Data loss (behaviour change).* `ma.write(start_fresh=True)` discards
    restart state only: it no longer deletes the published output, and
    replacing one now requires `overwrite=True` (H5). An output that is also
    an input of the expression is rejected. `write_temporal_cube(overwrite=True)`
    replaces only an empty directory or an existing Lunarscout series (H6).
  - *Tests.* Horizon results are no longer compared with C#
    QuadTreeHorizonGenerator captures, which share the corrected errors.

- **Horizon pyramid cache removed.** `generate_horizons` builds each DEM's
  maximum-elevation pyramid on the GPU for every run and no longer reads or
  writes sibling `.pyr.bin` files. The cache was validated only by element
  count, so a DEM re-exported at the same size silently reused stale maxima
  (review finding H-G), DEMs sharing a stem collided, and caches built before
  DEM nodata masking held maxima of undeclared nodata values. Building the
  pyramid for a 30,400 x 30,400 DEM takes 0.28 s on an RTX 5090 Laptop GPU,
  0.24 s of it the host-to-device copy, so the cache saved at most about
  0.25 s per run. Existing `.pyr.bin` files are no longer used and can be
  deleted. The private `load_max_pyramid_cache`, `write_max_pyramid_cache`
  and `pyramid_cache_path` helpers are removed.

- **Dynamic trajectory temporal oracle.** Froze the initial half-open UTC
  occupancy, arbitrary-duration movement, conservative edge occupancy, waiting,
  exact-boundary, and timeline-exhaustion contracts. Added a private bounded
  earliest-arrival CPU oracle with one label per cell/interval, independent
  brute-force checks, adversarial temporal tests, and a fresh-process proof that
  oracle execution requires no SPICE, horizons, Numba, or CUDA. Dynamic mobility
  providers and public dynamic result types remain deferred. Verification: 14
  focused dynamic/import tests pass; the ordinary suite reports 1907 passed and
  18 skipped plus the pre-existing package-version assertion described below.

- **Static trajectory-planning API.** Added the curated `ls.trajectory`
  namespace with affine- and CRS-unit-aware Dijkstra travel-time fields and A*
  raster-cell paths, immutable piecewise-linear signed-slope slip models,
  structured trajectory errors, explicit validity/traversability/infeasible-edge
  semantics, read-only result arrays, a frozen static contract record, and a
  synthetic CPU example. Large travel-time fields lazily select a private Numba
  block-relaxation engine validated against Dijkstra; small fields and A* paths
  retain the reference implementations. Imports remain free of CUDA probes, SPICE
  initialization, raster access, and network activity. Verification: 64 focused
  trajectory and example tests pass; the ordinary suite reports 1894 passed and
  18 skipped, plus the pre-existing release-version assertion that expects
  `0.1.0rc3` while package metadata declares `0.1.0rc5`.

- **CUDA horizon generation performance.** Removed the level-0 cell-exit cap
  from the production adaptive ray traversal so distant outer-DEM samples use
  the C# angular-error step budget. Public horizon generation now loads or
  CUDA-builds C#-compatible sibling ``.pyr.bin`` maximum-elevation caches and
  atomically publishes missing caches, eliminating the prior single-core
  Python pyramid build. Verbose horizon progress reports fixed-width rolling
  seconds-per-patch and estimated-completion fields. Added cache round-trip,
  CUDA-gated pyramid-equivalence, and progress-format coverage. On the VIPER
  three-DEM workflow, generated horizons and the resulting PSR map match the
  equivalent C# output exactly.

- **Interactive notebook curriculum.** Added six curated Jupyter notebooks in
  ``examples/notebooks/`` consolidating the command-line example scripts into
  coherent analytical stories with inline plots, prose, validity side-by-side
  rendering, and ``Try this`` exercises. The notebooks are committed without
  outputs and kept clean by ``nbstripout`` git filter, CI verification, and
  the generator script. Added notebook route references to all Part headers in
  ``docs/TUTORIAL.md`` alongside the existing command-line route.

  | Notebook                              | Draws from examples | Purpose                                    |
  | ------------------------------------- | ------------------- | ------------------------------------------ |
  | ``01_raster_foundations.ipynb``       | 01--04              | GeoTIFFs, terrain, regions, grids, alignment |
  | ``02_temporal_workflows.ipynb``       | 05--10              | Cubes, file-backed series, streaming reducers, screening |
  | ``03_celestial_geometry.ipynb``       | 11--13              | Sun/Earth geometry, horizons, plots, synthetic lightmap |
  | ``04_map_algebra_foundations.ipynb``  | 18--21              | Raster values, validity, alignment, units, numerical policy |
  | ``05_suitability_and_neighborhoods.ipynb`` | 22, 25         | Weighted suitability, focal cleanup, morphology, distance |
  | ``06_lazy_and_temporal_algebra.ipynb`` | 27, 31             | Expressions, explain/plan, bounded writes, temporal reduction |

  All six notebooks execute error-free in a fresh kernel via ``nbclient``;
  five CPU notebooks are re-executable cell-by-cell with ``overwrite=True``
  on every file-producing call. Added ``nbstripout`` git filter to
  ``.gitattributes``, a CI ``nbstripout --verify`` gate, and developer
  setup instructions in ``CONTRIBUTING.md`` and ``examples/notebooks/README.md``.
  Verification: all six notebooks pass ``nbclient`` execution; 1833 passed,
  17 skipped in the ordinary CPU suite.

- **Synthetic DEM overhaul and notebook 03 refinement.** Replaced the
  sinusoidal roughness and broad ridge in the synthetic horizon DEM with 200
  randomly placed small craters (radius 2--10 px, depth 1--3 m) using new
  ``_add_crater()`` and ``_add_cone()`` helpers in
  ``scripts/generate_synthetic_horizon_data.py``.  The baseline is now 0 m
  (was 100 m) and the centre cone was narrowed.  Regenerated the DEM and
  four horizon tiles, refreshed the local cache, and updated
  ``synthetic_horizon_manifest.json`` hashes.

  Updated notebook ``03_celestial_geometry.ipynb``: display all four
  lightmap bands in a 2×2 subplot grid; added a 5-m contour map with proper
  nodata masking and Y-axis correction (``ax.invert_yaxis()``); added a 3D
  surface plot of the DEM; azimuth now increments by 10° per time step; and
  documented the sign convention for Sun elevation at the south pole in the
  Moon-ME Z-up frame.  Generator script kept in sync.

- **Stable introductory map-algebra surface and examples.** Added focused
  fresh-process public tests for valid zero versus invalid GeoTIFF pixels,
  QGIS-compatible Boolean encoding and dataset masks, grid/unit mismatches,
  exact ``uint64`` boundaries, non-finite and all-invalid behavior,
  eager/expression parity, read-only explanation/planning, and rejection of
  unsupported file-backed operations before output creation. The audit found
  and fixed eager scalar comparisons and ``isclose`` incorrectly retaining
  source units; Boolean comparison results are now dimensionless in both eager
  and expression modes. Added runnable introductory examples 18--21 for local
  algebra, canonical validity and selection, explicit grid alignment, and
  numerical policies. Renumbered the existing suitability, focal, terrain, and
  temporal examples to 22, 25, 27, and 31 to match the example portfolio.
  Verification: 1833 passed, 17 skipped in the ordinary CPU suite; 114 focused
  public, local-operation, and numeric-policy tests passed; introductory and
  renumbered map-algebra examples ran successfully; `git diff --check` passed.

- **Map-algebra registry and review surface.** Audited the operation registry
  against the public example-facing API. Catalog records now derive parameter
  types, required/default values, and enumerated scientific choices from public
  signatures; expose distinct eager, expression-compute, direct windowed,
  composed-windowed, and temporal-streaming modes; and use concrete dtype,
  unit, and validity rules instead of placeholder claims. `ma.explain()` now
  gives a deterministic registry-backed review of source identities, scalar
  thresholds, parameters, semantic operation versions, units, validity, halos,
  and output mask/storage encoding. `ma.plan(expression, output=...)` now
  returns a JSON-serializable read-only report containing canonical identity,
  reviewed nodes, output grid and contract, destination preflight, window/pass
  resources, backend availability, temporary-storage estimate, and journal
  details. Source construction now rejects invalid identity modes, bands, and
  blank units with structured errors before raster access. Updated the user
  guide, implementation status, and fresh-process public tests. Verification:
  1823 passed, 17 skipped in the ordinary CPU suite; 582 focused registry,
  expression, operation, temporal, and planner tests passed; `git diff
  --check` passed.

- **Map-algebra numeric consistency, part 10: example-facing focal and
  summary precision.** Reconciled the active implementation plan with the
  supported API and existing examples, removing already-completed
  unit-bearing power, morphology, region-adapter, zonal-record, and weighted-
  scoring work from the remaining inventory. Focal range now subtracts
  integer extrema without source-dtype overflow or premature FP64 conversion;
  focal median orders integer samples before conversion and selects FP64 for
  32/64-bit integer inputs; convolution preserves its inferred FP32 path.
  Global and zonal integer summaries calculate sums, extrema, ranges, and
  centered moments without first converting values to FP64, preserving
  distinctions between adjacent `uint64` values beyond `2**53`. Zonal result
  dtypes, units, immutable records, and raster broadcasts now agree, count
  units are dimensionless, observed integer percentiles remain exact, and
  large-integer histograms require explicit integer edges instead of silently
  collapsing floating edges. Updated operation semantic versions, registry
  result rules, user guidance, and boundary tests. Verification: 1802 passed,
  17 skipped in the ordinary CPU suite; 153 focused focal/global/zonal tests
  passed; examples 18--21 ran successfully; `git diff --check` passed.

- **Map-algebra numeric consistency, part 9: eager focal accumulators.** Made
  the shared accumulator-dtype rule authoritative for eager focal sum, mean,
  standard deviation, count, minimum, and maximum across public calls,
  expression inference, and explicit whole-raster `compute()`. FP32
  sum/mean/std now use FP32 working arrays and return FP32; FP64 remains FP64.
  Signed, unsigned, and Boolean sums use fixed-width `int64`, `uint64`, and
  `int64` CPU accumulators without an FP64 intermediary, preserving exact
  `uint64` values beyond `2**53`; overflow follows documented NumPy wrap
  behavior. Integer/Boolean mean and standard deviation use exact-integer CPU
  totals and second moments before returning FP64, so large adjacent values do
  not collapse before centering. Count uses bounded `uint32` neighborhood
  state with the existing public `int64` encoding, and min/max preserve exact
  source-dtype values. Added focal expression dispatch to `compute()`, strict
  non-negative-integer `ddof` validation and boundary invalidity, registry
  dtype metadata, fresh-process public coverage, and semantic version 3 for
  sum/mean/std/min/max/range. Focal range, median, convolution, general
  windowed halos, and GPU focal execution remain deferred; median/convolution
  still use double-precision SciPy paths. Verification: 1787 passed, 17 skipped
  in the ordinary CPU suite; 1325 map-algebra tests passed; 441 focused focal
  and numeric-policy tests passed; fresh-process public API and import-side-
  effect audits passed.

- **Map-algebra numeric consistency, part 8: temporal accumulators.** Made the
  shared accumulator-dtype policy authoritative for eager and layer-streamed
  temporal reductions. FP32 mean, standard deviation, and sum now execute and
  return FP32 instead of being unconditionally promoted to FP64; FP64 sources
  remain FP64. Signed, unsigned, and Boolean sums use `int64`, `uint64`, and
  `int64` CPU accumulators respectively, preserving exact `uint64` values
  beyond `2**53` instead of routing integer payloads through FP64. Integer
  mean/std retain the documented CPU/interchange FP64 correctness path, count
  remains `int64`, and min/max preserve source dtype. Eager, in-memory
  expression, and file-backed expression behavior now share the contract.
  Bumped `temporal.mean`, `temporal.std`, and `temporal.sum` to semantic
  version 2 and aligned registry metadata, user guidance, architecture, and
  the implementation plan. Verification: 1739 passed, 17 skipped in the
  ordinary CPU suite; 1277 map-algebra tests passed; 141 focused temporal
  tests passed; fresh-process public API and import-side-effect audit passed.

- **Map-algebra numeric consistency, part 7: unit-bearing power.** Added the
  public `output_units` contract to `ma.power`. A unit-bearing raster base now
  requires a scalar exponent; exponent one preserves source units, while every
  other exponent requires an explicit non-empty derived-unit declaration.
  Raster exponents must carry no units, are rejected for unit-bearing bases,
  and cannot claim one fixed output unit. The shared helper runs before eager
  kernels and during expression construction; compute and windowed execution
  replay the declaration, and it participates in scientific/restart identity.
  Equivalent whitespace and explicit-`None` declarations are canonicalized.
  Bumped `local.power` to semantic version 3 and aligned its signature,
  docstring, registry parameters, user guidance, architecture, and plan.
  Verification: 1730 passed, 17 skipped in the ordinary CPU suite; 1268
  map-algebra tests passed; 518 focused numeric, unit, identity, and window
  tests passed; fresh-process public API and import-side-effect audit passed.

- **Map-algebra numeric consistency, part 6: FP32 normalization.** Routed
  `normalize_minmax` and `standardize` through the shared result-dtype policy
  for both eager and expression construction. FP32 and Boolean/8/16-bit
  sources now calculate data-derived statistics and normalized arrays in FP32
  instead of unconditionally converting all work to FP64. Explicit NumPy FP64
  statistics, Python statistics outside the finite FP32 range, FP64 sources,
  and 32/64-bit integer sources retain the documented CPU/interchange FP64
  correctness path; int32 is not demoted because large adjacent integers can
  collapse before centering.
  Eager, expression, compute, all-invalid, and supported multi-window execution
  now agree on output dtype. Bumped both normalization semantic versions to 2
  and aligned registry metadata, docstrings, user guidance, architecture, and
  the implementation plan. Verification: 1714 passed, 17 skipped in the
  ordinary CPU suite; 1252 map-algebra tests passed; 502 focused numeric,
  normalization, classification, and window tests passed; fresh-process public
  API and import-side-effect audit passed.

- **Map-algebra numeric consistency, part 5: exact reclassification.** Routed
  eager and expression `reclassify_values`/`reclassify_ranges` output inference
  through the shared exact dtype engine. Small Python integer classes now use
  the smallest supported common dtype instead of forcing `int64`; typed FP32
  classes and exactly FP32-representable Python floats remain FP32; exact
  Python `uint64` values beyond `2**53` remain integers; and incompatible
  signed/unsigned 64-bit output sets raise
  `map_algebra_no_exact_promotion` rather than passing through FP64.
  `default="preserve"` now includes the complete source dtype in inference
  instead of sampling one payload value. Eager, expression, compute, and
  multi-window GeoTIFF execution share the contract. Bumped both
  reclassification semantic versions to 2 and aligned registry metadata,
  docstrings, user guidance, architecture, and the implementation plan.
  Verification: 1697 passed, 17 skipped in the ordinary CPU suite; 1235
  map-algebra tests passed; 483 focused numeric/classification/window tests
  passed; fresh-process public API and import-side-effect audit passed.

- **Map-algebra numeric consistency, part 4: exact nodata and invalid-fill
  encoding.** Centralized exact encoding validation across raster ingestion,
  `Raster.filled()`, eager `fill_invalid`, `to_existing`, GeoTIFF metadata, and
  windowed output. Finite fills must round-trip through the target dtype;
  out-of-range or fractional integers, Boolean-as-integer fills, infinities,
  and lossy Python-float-to-FP32 encodings now raise structured errors instead
  of wrapping or rounding. Explicit already-rounded `np.float32` encodings,
  NaN floating nodata, GDAL-style integral floating integer metadata, and exact
  0/1 Boolean metadata remain supported. Windowed writes preflight the encoding
  before changing staging state, preserve an existing destination on failure,
  and use the same non-mutating fill helper per window. Added exact `uint64`
  coverage beyond `2**53`, masked-ingestion, eager/expression parity, stable
  boundary errors, and multi-window storage round trips. Bumped
  `local.fill_invalid` semantic version to 2. Verification: 1684 passed, 17
  skipped in the ordinary CPU suite; 1222 map-algebra tests passed; fresh-
  process public API/import and exact-output audit passed.

- **Map-algebra numeric consistency, part 3: exact selection.** Routed eager
  and expression ``where``/``coalesce`` dtype inference through the shared
  numeric-policy helper. Python integer branches and fallbacks now use their
  smallest exact supported dtype instead of NumPy weak-scalar wrapping;
  incompatible signed ``int64``/``uint64`` domains raise structured
  ``map_algebra_no_exact_promotion`` rather than passing through FP64.
  ``coalesce`` now copies only first-valid values directly into the inferred
  dtype, removing its unconditional FP64 intermediate and preserving exact
  ``uint64`` values beyond ``2**53`` through eager, expression, and windowed
  GeoTIFF execution. Selection preserves FP32 for representable Python
  floating scalars, promotes out-of-range scalars to FP64, and consistently
  validates/preserves raster units. Bumped ``local.where`` and
  ``local.coalesce`` semantic versions to 2 and aligned registry metadata,
  public docstrings, user guidance, architecture, and the implementation plan.
  Recorded the project owner's criticality-first preference for all remaining
  core-plan work. Verification: 1654 passed, 17 skipped in the ordinary CPU
  suite; 1196 map-algebra tests passed; fresh-process public API/import audit
  and ``git diff --check`` passed.

- **Map-algebra eager connected-region adapters.** Added eager Boolean-Raster
  adapters for connected-region labeling, per-cell region sizes, size
  filtering, and internal borders. Adapters preserve the complete grid and
  canonical validity mask, clear units, return deterministic ``int32`` labels/
  sizes or Boolean filters/borders, reject numeric truthiness and expressions,
  and delegate to the established array algorithms. Both the existing
  ``ls.*`` array APIs and new map-algebra adapters accept explicit four- or
  eight-neighbor connectivity; existing calls retain the eight-neighbor
  default. Cleanup morphology follows the selected connectivity. Registry
  metadata declares these operations eager-only/global-cost. Cross-window
  connected-component reconciliation remains deferred. Verification: 1641
  passed, 17 skipped in the ordinary CPU suite; 1183 map-algebra tests passed.

- **Map-algebra eager API completion: layer stacks and focal validity
  thresholds.** Added public ``sum_layers``, ``mean_layers``, ``min_layers``,
  and ``max_layers`` helpers with strict validity intersection, grid/unit
  validation, checked overflow and numeric-error policies, mixed
  eager/expression dispatch, deterministic identity, and bounded windowed
  writes through composition of existing local nodes. The helpers do not
  allocate a three-dimensional layer stack. Added ``min_valid_count`` to eager
  focal statistics and convolution for ``valid_neighbor="ignore_invalid"``,
  with footprint-aware bounds, structured validation, expression identity,
  and preservation of the existing default zero-count contract. Focal
  registry metadata and expression-time parameter validation now match the
  public signatures. General bounded focal execution remains deferred.
  Verification: 1621 passed, 17 skipped in the ordinary CPU suite; 1163
  map-algebra tests passed.

- **Map-algebra numeric consistency, part 2.** Completed exact checked integer
  power using bounded repeated squaring, with ``raise``, exact ``promote``, and
  explicit ``wrap`` overflow policies and numeric-domain handling for negative
  integer exponents. Extended value-level cast safety with
  ``overflow="raise"`` by default and integer-to-integer ``"wrap"``; checks
  handle mixed signed/unsigned 64-bit boundaries and floating-to-integer limits
  without FP64 conversion of integer payloads. Extended
  ``numeric_errors="invalid"|"keep"|"raise"`` consistently across applicable
  pointwise arithmetic, math, angle, hypot, and rounding kernels. Policies are
  carried through eager, expression, windowed, registry, and canonical
  identity paths. Added complete supported-dtype pair matrices for ordinary
  addition inference and representable unsafe casts, plus exact ``uint64``,
  FP32 overflow, scalar-left power, cast-boundary, registry, and multi-window
  parity coverage. CPU/reference support for FP64 and 64-bit integers remains
  intentionally separate from future GPU hot paths. Verification: 1584
  passed, 17 skipped in the ordinary CPU suite; 1126 map-algebra tests passed.

- **Map-algebra numeric consistency, part 1.** Recorded consumer-grade GPU
  precision policy: inferred FP32 calculations remain FP32, and FP64 is used
  only when an input or documented result/accumulator contract requires it.
  Replaced FP64-based checked-integer intermediates for add, subtract,
  multiply, floor divide, remainder, negate, absolute, and square with exact
  native-integer boundary checks. Exact ``int64``/``uint64`` values beyond
  ``2**53`` are preserved; ``overflow="promote"`` selects an exact supported
  integer dtype or raises a structured error when none exists, while explicit
  ``"wrap"`` retains NumPy behavior. Centralized arithmetic and unary
  expression dtype inference through the shared dtype helper, including
  correct Boolean results for integer comparisons and preservation of explicit
  NumPy scalar precision. Added public ``numeric_errors="invalid"|"keep"|"raise"``
  handling to division, floor division, remainder, square root, exponential,
  logarithm, arcsine/arccosine, and square operations, with structured
  ``map_algebra_numeric_error`` failures and eager/expression/window parity.
  Numeric policies are recorded in expression identity and operation-registry
  metadata. Integer power, cast overflow, and broader dtype matrices were left
  for part 2.
  The accelerator contract also records that FP64 and software-emulated
  ``int64``/``uint64`` are CPU correctness/interchange capabilities rather
  than CUDA hot-path dependencies; future GPU planning must reject or
  explicitly route such work unless separately benchmarked.

- **Map-algebra planning split.** Further work whose primary purpose is
  processing maps too large for memory is deferred by project decision and
  moved from the core implementation plan into
  ``docs/map-algebra-large-raster-plan.md``. The new plan records the completed
  planner, bounded local/coordinate/terrain/resampling execution, durable writer
  lifecycle, and read-only diagnostics, plus the deferred halo/focal,
  cross-window region, streaming global/zonal, bounded distance, temporal
  batching, concurrency, and empirical resource-scaling work. Existing bounded
  capabilities remain supported. The active core plan now focuses on numeric
  and validity consistency, eager API gaps, identity/registry completeness,
  structured errors, documentation, and adversarial tests.

- **Map-algebra 0.3 critical-path slice 3: writer lifecycle control.**
  ``ma.write()`` now accepts optional ``progress_callback`` (reports completed
  windows, total windows, and current window index after each successfully
  written window; completion is reported exactly once) and
  ``cancellation_requested`` (checked before execution and between windows;
  raises ``OperationCancelledError`` with code ``map_algebra_cancelled`` and
  never publishes a partial output).  Progress callbacks that raise propagate
  the exception after resource cleanup; progress does not affect scientific
  results.
  Implemented durable checkpoint journaling (format 2): a hidden staged
  GeoTIFF (``.{name}.lunarscout-partial.tif``) and journal
  (``.{name}.lunarscout-partial.journal.json``) enable resumable writes.
  Journal identity binds the expression scientific identity, output dtype,
  invalid fill, complete destination grid, window layout, checkpoint interval,
  validity encoding, and enforced GeoTIFF write options through a deterministic
  SHA-256 hash.
  The journal stores a compact contiguous completed-window prefix rather than
  an area-sized set. Windows are journaled at checkpoint boundaries (default 16
  windows) after the staged TIFF is closed to flush data.  On resume,
  journaled windows are skipped; uncommitted or ambiguous windows are
  recomputed.  Incompatible, malformed, truncated, stale, or out-of-range
  journal state is safely ignored. A staged TIFF is reused only when its
  identity, dtype, CRS, transform, nodata, dimensions, and block layout match.
  Journal updates are atomic (complete write + fsync + rename + directory
  sync). TIFF and manifest publication uses paired exception rollback, and
  journal/staging artifacts are cleaned up only after success. Failed
  overwrites preserve the previous complete output and manifest, and
  deterministic backups left by an interrupted rename sequence are recovered
  on the next call. Cancellation and resume work correctly with retained
  restart state and with ``start_fresh=True``. Dataset handles and caches close
  deterministically
  after success, failure, and cancellation.
  ``ExecutionPlan`` now exposes enforced journal identity inputs, journal,
  progress, and cancellation capability flags, and the actually resumable
  ``windowed_execution`` stage; public ``ma.plan()`` reports the same enforced
  default-write diagnostics without executing kernels.
  Added 55 lifecycle-focused tests across the writer suites covering progress
  monotonicity and completion, callback failure cleanup, cancellation before
  execution,
  cancellation after several windows, cancellation with an existing
  destination, resource cleanup, journal creation and incremental updates,
  successful resume with proof that completed kernels are skipped, incompatible
  expression/dtype/grid/window/checkpoint/nodata/write-option state,
  malformed/truncated/stale/out-of-range journal handling, injected
  value-before-mask and journal-update failures, paired publication rollback,
  interrupted-publication recovery, non-divisible edge windows, terrain halos
  and resampling under cancellation/resume, integer nodata metadata, and no
  regression in ordinary non-restart writes.
  Verification: 1278 passed, 17 skipped (ordinary CPU suite); 820 map-algebra
  tests passed.

- **Map-algebra 0.3 critical-path slice 1: bounded spatial window execution.**
  ``ma.write()`` no longer materializes the complete spatial expression; it
  evaluates the expression graph per output window, reading bounded source
  windows with an LRU source-window cache and writing results block-by-block.
  Peak working memory depends on active sources, graph complexity, window
  size, and synchronous window output---not total raster area. Coordinate
  rasters are generated only for the requested window. Repeated source windows within a
  task are reused from the cache. Dataset handles and caches have explicit
  bounds and close after success and failure. Existing atomic overwrite
  guarantees remain intact. ``ma.compute()`` remains the explicit
  whole-raster materialization path.
  New private modules:
  - ``_planner.py``: topological validation, node/depth/source limits,
    unsupported-operation rejection (focal, global, zonal, distance, temporal),
    window size selection, and planner metadata reporting.
  - ``_windows.py``: output window enumeration, bounded source-window reading
    with LRU caching, coordinate window generation, and explicit cache bounds.
  - ``_windowed.py``: per-window expression evaluation through the shared eager
    semantic dispatcher for local binary, unary, classification, conditional,
    and supplied-statistic normalization operations.
  Updated ``plan()`` to report window layout, source count, estimated
  per-window memory, and planner metadata. Registry now advertises
  ``file_backed`` support for classification/normalization operations
  exercised through the windowed executor. Measured min/max or mean/standard
  deviation normalization is rejected in file-backed mode until a bounded
  multi-pass reducer is implemented. Focal/global/zonal/distance/temporal nodes
  are rejected before staging; callers must use explicit ``compute()`` where
  whole-raster materialization is intended. The temporal example now makes
  that boundary explicit.
  Verification: 1088 passed, 17 skipped (ordinary CPU suite).
- **Map-algebra 0.3 critical-path slice 2: halo-aware terrain execution and
  explicit cross-grid resampling.**  ``ma.slope()``, ``ma.aspect()``, and
  ``ma.hillshade()`` accept ``Raster`` or ``RasterExpression`` operands.
  Expression nodes carry a one-pixel halo; ``ma.write()`` expands each output
  window by one pixel per terrain node, evaluates through the existing
  scientific terrain kernels, and crops back to the exact output window.
  Cumulative halo propagation, destination-window-to-source-window mapping, and
  exact nearest-neighbour sampling for ``int64``/``uint64`` payloads are
  implemented.  ``ma.resample_to()`` creates explicit cross-grid nodes with
  categorical-vs-continuous safety rules (interpolation rejected for
  categorical data; ``mode`` rejected for continuous data; Boolean
  interpolation requires ``allow_unsafe=True``), safe output-dtype checks,
  rejection of continuous interpolation into integer output unless explicitly
  overridden, default nearest-neighbour categorical validity, optional
  validity-coverage thresholds, and GDAL-free nearest resampling that preserves
  64-bit integers beyond float precision. Categorical inference uses the source
  dtype, independent of the requested output dtype. ``ma.align()`` is the eager
  ``Raster`` adapter and supports source-preserving, explicit, or disabled
  output-nodata metadata. Implicit resampling is never inserted by other
  operations. Registry metadata for all four new
  operation IDs is enriched with parameter descriptions, dtype/unit/validity
  rules, cost classes, and examples.  Public functions, tests, documentation,
  and registry claims are verified end-to-end.
  New private module:
  - ``_spatial.py``: terrain/resample expression construction, conservative
    destination-to-source window mapping, exact
    nearest-neighbour resampling, and eager evaluators.
  Added 110 public terrain and resampling tests covering eager/expression
  parity, windowed write parity, slope degrees/percent/scale, aspect flat-cell
  invalidity, hillshade azimuth/altitude/scale/z-factor, compute-edges, invalid
  cells across window boundaries, numeric nodata collisions, dtypes/units,
  structured parameter errors, canonical identity changes, resampling onto
  finer/coarser/shifted/rotated/differing-CRS grids, partial/no coverage,
  explicit validity masks, default nearest validity, coverage-threshold
  stability, exact int64/uint64 nearest payloads, categorical safety
  rejection, explicit overrides, no implicit resampling in binary operations,
  registry filtering, file-backed claim audits, Boolean categorical mode,
  zero-threshold coverage, output-nodata handling, and dtype-safety rules.
  Key limitations still deferred: general focal kernel window execution,
  footprint-derived asymmetric halos, local fusion, completed-window
  journal/resume, cancellation/progress hooks, global/zonal/distance bounded
  execution, region adapters, temporal spatial-window/time-batch mapping, and
  an exact extreme-``int64``/``uint64`` declared GeoTIFF nodata contract beyond
  Rasterio/GDAL representability. Verification: 1223 passed, 17 skipped
  (ordinary CPU suite); 765 map-algebra tests passed.
- Completed the remaining small and medium Phase I map-algebra inventory:
  exact-value and half-open-range reclassification, digitization, one-hot
  class rasters, min/max normalization, standardization, and lazy row,
  column, projected-coordinate, longitude, and latitude expression sources.
  Coordinate units now come from the grid CRS rather than assuming metres,
  longitude/latitude use the grid's own geodetic CRS, and classification
  preserves exact ``uint64`` payloads. Added explicit eager/expression operand
  adapters and expression evaluation for the new operations. Added a sealed
  static operation registry with public ``describe_operation()`` and
  ``list_operations()`` discovery, concise expression descriptions, and a
  versioned canonical JSON schema with typed arbitrary-size integers,
  hexadecimal floats, normalized CRS/affine/dtype/structured parameters,
  semantic operation versions, stable node ordering, and rejection of
  unsupported parameter types. Updated map-algebra documentation and the
  proposed example portfolio, and added regression coverage for eager and
  expression behavior, exact integer boundaries, validity and units,
  non-metre grids, registry sealing, and spatial/temporal serialization.
  Verification: 991 passed, 17 skipped (CPU suite).
- Implemented Phase I of the broad map-algebra plan: added a comprehensive
  Map Algebra chapter to ``docs/USER_GUIDE.md`` covering value types, eager
  vs file-backed workflows, constructors/adapters, grid/validity/dtype/unit
  rules, and all five operation families (local, focal, zonal, global,
  distance) plus temporal map algebra.  Added map-algebra architecture
  documentation to ``docs/ARCHITECTURE.md`` (section 20) describing the
  value model, operation registry, execution architecture, temporal
  execution flow, storage flow, dispatch rules, and module inventory.
  Added three runnable examples: ``18_map_algebra_screening.py`` (terrain-
  lighting screening with weighted scoring), ``19_map_algebra_focal.py``
  (focal smoothing, morphology opening, distance fields), and
  ``20_map_algebra_temporal.py`` (temporal source, temporal reduction
  composed with spatial algebra).  Updated ``examples/README.md`` with the
  new scripts.  Exported ``TemporalRaster`` from the package root with
  the alias ``from_temporal_cube_to_raster``.  Built clean wheel and sdist,
  verified ``pip check``, and confirmed smoke import from installed wheel.
  Verification: 931 passed, 17 skipped (CPU suite).
- Implemented Phase H of the broad map-algebra plan: eager
  ``TemporalRaster`` values with canonical three-dimensional validity and
  strict UTC-coordinate validation; explicit ``TemporalCube`` adapters;
  sealed ``TemporalRasterExpression`` graphs; scalar, temporal, and static
  spatial layer-wise algebra with exact grid and ordered-time validation; and
  descriptor-based ``TemporalGeoTiffSeries`` sources that do not retain live
  dataset handles. Added explicit temporal materialization plus composable
  spatial mean, minimum, maximum, standard-deviation, sum, and count
  reductions. File-backed reductions evaluate one temporal layer at a time,
  preserve masks, grids, signal metadata, units, and documented output dtypes,
  and keep all-invalid count cells as valid zero. Added 132 temporal
  map-algebra tests, including scalar-left operators, closed-series execution,
  reduction composition, grid rejection, reducer semantics, and a 3,000-layer
  bounded-time execution check. Also updated stale renumbered example paths and
  the relocated historical HDF5 benchmark smoke test.
- Implemented Phase A of the broad map-algebra API plan
  (``docs/map-algebra-implementation-plan.md``): the public ``Raster`` frozen
  dataclass with explicit spatial and validity metadata, custom cell-by-cell
  ``==``/``!=`` operators, and whole-raster comparison helpers
  (``array_equal``, ``allclose``, ``same_grid``, ``same_metadata``); a
  ``map_algebra`` namespace (``ls.map_algebra``) with eager constructors
  (``raster()``, ``from_masked_array()``, ``from_existing()``,
  ``to_existing()``) and a provenance-aware GeoTIFF ``read()``; nine
  structured error classes under ``MapAlgebraError``; mandatory
  representability validation for integer and floating nodata; preservation
  of masked-array masks through the ``raster()`` constructor; an explicit
  ``validity_provenance`` field distinguishing explicit-caller, nodata,
  all-valid, masked-array, and geotiff:... sources; and ``__bool__`` raising
  ``TypeError`` so implicit truth testing is unavailable by design.
  Added ``tests/map_algebra/`` with 104 tests and fixtures for north-up,
  anisotropic, rotated, shifted, differing-CRS, masked-raster, and
  partial-coverage grids.  Verification: 559 passed, 17 skipped (CPU suite).
- Implemented Phase B of the map-algebra plan: eager local algebra with
  arithmetic (``add``, ``subtract``, ``multiply``, ``divide``, ``negative``,
  ``absolute``), pairwise (``minimum``, ``maximum``), comparisons (``less``,
  ``less_equal``, ``greater``, ``greater_equal``, ``equal``, ``not_equal``),
  strict Boolean operations (``logical_and``, ``logical_or``, ``logical_xor``,
  ``logical_not`` requiring boolean dtypes), conditional/validity helpers
  (``where`` with ``ma.invalid`` sentinel, ``coalesce``, ``is_valid``,
  ``is_invalid``, ``set_invalid``, ``fill_invalid``), value operations (``clip``,
  ``cast``), and math functions (``sqrt``, ``square``, ``exp``, ``log``,
  ``log10``, ``sin``, ``cos``, ``tan``, ``arcsin``, ``arccos``, ``arctan``,
  ``arctan2``, ``hypot``, ``degrees``, ``radians``, ``floor``, ``ceil``,
  ``trunc``, ``round``).  Added operator overloads to ``Raster`` for ``+``,
  ``-``, ``*``, ``/``, ``//``, ``%``, ``**``, ``-`` (neg), ``+`` (pos),
  ``abs()``, ``<``, ``<=``, ``>``, ``>=``, ``&``, ``|``, ``^``, ``~``,
  ``round()``, ``math.floor``, ``math.ceil``, ``math.trunc`` with unit-aware
  dispatch, grid validation, and validity-intersection semantics.  Internal
  modules: ``_dtypes.py`` (promotion, overflow, casting), ``_units.py``
  (conservative unit equality), ``_validity.py`` (mask combination, numeric
  domain), ``_validation.py`` (operand/grid normalization), ``_kernels.py``
  (eager NumPy kernels), ``_eager.py`` (raster/raster, raster/scalar dispatch).
  Added 99 tests covering arithmetic, comparisons, booleans, ``where``/
  ``coalesce``, validity helpers, clip/cast, math, operator overloads, and
  compound expression examples.  Verification: 658 passed, 17 skipped (CPU
  suite).
- Corrected six Phase B P1 defects found during review: (1) wired integer
  overflow detection into eager dispatch so ``uint8(255) + 1`` raises
  ``MapAlgebraDTypeError`` instead of returning valid zero; (2) added angle-unit
  validation to ``sin``/``cos``/``tan`` (require "degrees" or "radians"), set
  proper output units on inverse trig (``radians``), and required explicit
  ``output_units`` for multiplication/division of two unit-bearing rasters; (3)
  fixed ``coalesce()`` to preserve original argument order instead of evaluating
  all rasters before all scalars; (4) corrected scalar-left ``less``/
  ``less_equal``/``greater``/``greater_equal`` to use the semantically correct
  swapped kernel; (5) made ``set_invalid()`` intersect ``mask.valid`` with
  ``mask.values`` so invalid mask cells cannot alter validity; (6) fixed
  ``where()`` to accept scalar-only branches (``where(cond, 1, 2)``,
  ``where(cond, 1, ma.invalid)``).  Also added missing public functions
  (``floor_divide``, ``remainder``, ``power``, ``positive``, ``isclose``), made
  ``Raster.__eq__``/``__ne__`` handle scalar operands, fixed reverse floor-div/
  mod/power operators to avoid dtype-truncating ``np.full_like``, made
  ``fill_invalid()`` validate fill value representability, and fixed
  ``round(raster, ndigits)`` to pass through the ndigits argument.
  Verification: 658 passed, 17 skipped (CPU suite).
- Implemented Phase C of the map-algebra plan (revised after review): a
  ``RasterExpression`` immutable DAG with sealed constructor (``_sealed``
  sentinel), Kahn-algorithm topological sort for shared-dependency DAGs,
  operator overloads for all Phase B arithmetic, comparison, Boolean, and
  unary operations, metadata-only ``ma.source()`` (reads GeoTIFF profile
  without loading band data, ``identity="stat"|"sha256"`` option, structured
  ``GeoTiffOpenError``), ``ma.compute()`` delegating to Phase B eager
  functions so all unit/dtype/overflow/boolean policies are preserved,
  ``ma.explain()`` for human-readable node tree, ``ma.plan()`` for dry-run
  validation, deterministic sequential node IDs with ``sha256:``-prefixed
  scientific identity hashes that distinguish distinct values, and canonical
  JSON serialization with full CRS, affine, and nodata metadata.  Wrapped 19
  unary functions (``sqrt``, ``sin``, etc.) with expression dispatch so
  ``ma.sqrt(expr)`` returns a ``RasterExpression`` node.  ``Raster``
  operators promote to ``RasterExpression`` when mixed with expression
  operands.  Internal modules: ``_model.py`` (topological sort, sealed
  construction, identity), ``_sources.py`` (metadata-only reads, identity
  modes), ``expression.py`` (compute via Phase B delegation, explain, plan).
  Added 26 tests.  Verification: 684 passed, 17 skipped (CPU suite).
- Implemented Phase D of the map-algebra plan (revised after review):
  ``ma.write(path, expression)`` with GDAL mask writing via ``write_mask()``
  at dataset creation, two-phase atomic publication (TIFF + manifest written
  to staging directory, atomically moved together), preflight validation
  (dtype, grid, fill) before ``compute()``, safe widening-only dtype
  conversion (bool→uint8, float→wider float, int→wider int, int→float),
  multi-field restart identity (scientific identity, output dtype, fill,
  grid dimensions), and ``Raster.expression()`` for creating constant
  expression nodes from eager rasters.  All 10 review findings addressed.
  Verification: 700 passed, 17 skipped (CPU suite).
- Implemented Phase E of the map-algebra plan (revised after review): an eager
  SciPy-based focal and morphology API with 14 operations — ``focal_sum``,
  ``focal_mean``, ``focal_min``, ``focal_max``, ``focal_range``,
  ``focal_std`` (with ``ddof`` forwarding), ``focal_count``,
  ``focal_median``, ``convolve`` (custom kernels, ``normalize`` option),
  ``dilate``, ``erode``, ``opening``, ``closing``, and ``majority``.
  Features: five edge modes (``invalid``, ``constant`` with ``cval``,
  ``nearest``, ``reflect``, ``wrap``), three valid-neighbor policies
  (``require_all``, ``ignore_invalid`` using nan-aware reductions,
  ``propagate_center``), safe output dtypes (``int64`` for sum/count,
  ``float32``/``float64`` for mean/std/median/range), morphology validity
  masking (invalid cells forced to ``False`` before SciPy ops), validated
  finite convolution kernels, zero-width halo guarding, and expression
  dispatch via ``_wrap_focal`` so ``Raster.expression()`` operands return
  expression nodes.  Internal module: ``focal.py`` (560 lines).  Added 38
  tests covering all operations, dtypes, edge modes, validity policies,
  expression dispatch, ddof, and edge cases.
  Verification: 738 passed, 17 skipped (CPU suite).
- Implemented Phase F of the map-algebra plan (revised after three review
  rounds): global and zonal reduction operations — ``statistics()`` returning
  a ``RasterStatistics`` dataclass (count, invalid_count, sum, mean, min, max,
  range, variance, std), ``histogram()``, ``percentile()`` (exact linear /
  approximate nearest-rank, both in-memory with documented float64 precision
  limit), and ``unique_counts()`` (with ``max_unique`` safety bound); zonal
  ``ZonalStatistics`` dataclass with sorted zone IDs, per-column int64/float64
  arrays, ``include_zone_ids`` (dtype-validated), ``zone_nodata``, structured
  errors for unknown statistics, ``to_dict`` / ``to_json`` / ``to_records``
  (tuple of immutable ``MappingProxyType`` rows) / ``write_csv`` serializers,
  and write-protected result arrays; ``zonal_stats()`` correctly separates
  zone validity from value validity for accurate count/valid_count/
  invalid_count; and ``zonal_raster()`` broadcasting to all zone-valid cells.
  Internal modules: ``reductions.py``, ``zonal.py``.  Added 31 tests covering
  statistics, histogram, percentile, unique_counts, zonal stats with
  validity separation, percentiles, uint64 boundary IDs, zone_nodata,
  include_zone_ids, empty zones, and immutable records.  Streaming/bounded
  accumulators remain deferred.  Verification: 769 passed, 17 skipped
  (CPU suite).
- Implemented Phase G of the map-algebra plan (revised after review): eager
  distance fields with ``distance_to()`` and ``signed_distance()`` supporting
  three metrics (``euclidean`` via scipy EDT, ``taxicab``/``chessboard`` via
  2-pass algorithms), two unit modes (``pixels`` and ``physical``), and
  ``max_distance`` clipping in output units.  Corrected signed-distance
  semantics (True→dist to False, False→−dist to True).  Physical units
  require square isotropic projected CRS (validated via pyproj
  ``is_geographic`` and affine analysis); taxicab/chessboard physical
  rejected.  Input validity preserved through distance computation.
  Structured errors for no seeds, all-true, all-false, invalid max_distance,
  geographic CRS, anisotropic grids, and unknown units/metrics.  Internal
  module: ``distance.py``.  Added 21 tests covering metrics, units,
  max_distance, validity preservation, signed distance, and rejection of
  invalid inputs.  Verification: 790 passed, 17 skipped (CPU suite).
- Added ``docs/map-algebra-implementation-plan.md``, the reviewed ``0.2.0rc1``
  execution plan for a broad lunar map-algebra API. The plan defines eager
  ``Raster`` values, bounded and resumable ``RasterExpression`` execution,
  canonical validity and dtype semantics, local/focal/zonal/global/temporal
  operations, distance fields, explicit non-terrestrial assumptions, durable
  output, performance gates, and machine-readable explanation/provenance
  features intended to support future human-reviewed LLM-assisted mission
  analysis. This is a planning and API-design addition; it does not claim that
  the map-algebra surface is implemented.
- Revamped the example suite: renumbered scripts 00–10 to 01–10 for
  contiguous ordering; moved the historical HDF5 storage benchmark to
  ``benchmarks/``; deleted stale ``.pyc`` files; and added four new
  examples covering incremental temporal writing (``07``), SPICE body
  vectors and azimuth/elevation (``11``), body elevation and horizon
  plotting on synthetic data (``12``), and a CPU synthetic lightmap
  with explicit vectors (``13``).  Added a synthetic 256×256 DEM
  generator script, a GitHub-Releases-backed download-and-cache helper,
  a SHA-256 manifest, and a rewritten ``examples/README.md`` with a
  data-requirements table and per-script guidance.  Rewrote the
  horizon-generation example (``16``) with ``--primary-dem`` and
  ``--surrounding-dem`` arguments.
- Updated ``docs/USER_GUIDE.md`` with an Examples section linking to
  ``examples/README.md`` and an ``examples/`` domain summary table.
- Published ``synthetic-horizon-data-v1.tar.gz`` as a GitHub Release
  asset with tag ``synthetic-horizon-data-v1`` (37 MB, 256×256
  south-polar DEM with bowl, ridge, cone, and bump terrain plus four
  128×128 compressed ``.cbin`` horizon tiles).
- Bumped candidate version to ``0.1.0rc3``.  Updated the version assertion
  in ``tests/test_dependency_boundary.py`` to match.
- Deferred product performance benchmarking to a later release.  Marked the
  remaining Section 5 benchmarks in ``docs/PLAN1.md`` as deferred; correctness,
  restart, cancellation, and disabled-CUDA fallback evidence is complete.
  Noted the existing ``0.1.0rc1`` and ``0.1.0rc2`` TestPyPI publications in
  the plan's Sections 12 and M5.
- Added ``CONTRIBUTING.md`` covering dev setup, test commands, project layout,
  code conventions, version bumping, the release process, CUDA configuration,
  and the dependency boundary.
- Tuned the production Numba horizon kernel by capping it at 80 registers per
  thread, selecting 128-thread blocks, and keeping coordinate interpolation
  entirely in float32. The compiled kernel now uses zero local memory and
  contains zero PTX float64 operations. On the RTX 5090 Laptop validation
  system, isolated four-DEM kernel time improved by 11.0 percent and sustained
  16-patch throughput improved by 8.6 percent, from 0.17931 to 0.19465
  patches/s, with unchanged peak GPU memory. All 16 compressed horizon output
  hashes matched the previously accepted run exactly. Verification: 458
  ordinary tests passed with 17 skips; 139 explicitly CUDA-gated horizon tests
  passed with 1 skip.
- Corrected the monthly safe-haven streaming reducer so a low-Sun run that
  overlaps an Earth outage continues accumulating after Earth clears, through
  the actual end of the low-Sun run. The previous state transition truncated
  these durations at the last below-threshold Earth sample unless the low-Sun
  run was still active at the end of the complete evaluation history.
  Safe-haven restart manifests now record semantics version 2 so staged patches
  produced by the truncated reducer cannot be resumed into corrected outputs.
- Reworked the safe-haven point spot check to use the exact production
  spherical-stereographic pixel frame and geometric Moon-ME vectors, then
  compare an independently reduced full point history with an existing
  safe-haven raster. Added a single-pixel reference calculation and regression
  coverage against the compiled CPU fraction and horizon-margin paths. Direct
  reproduction showed that the previously reported 65-degree azimuth and
  37-degree elevation frame discrepancy was not produced by the library frame
  implementations. Regenerated the 4,992 by 5,248 Mons Mouton CPU product for
  September 2027 through April 2028 at two-hour resolution, then independently
  verified all eight bands at 20 spatially distributed locations (160 value
  comparisons, zero failures); visual inspection in QGIS also passed.
- Bumped candidate version to ``0.1.0rc2``.  Reviewed and enhanced
  ``pyproject.toml`` metadata: expanded description, keywords (PSR,
  safe-haven, mission-duration, SPICE, Numba, geospatial, raster),
  classifiers (Astronomy and GIS topics), and ``[dev]`` extras (coverage).
  Removed ``License`` classifier in favour of the PEP 639 license
  expression (``License-Expression: Apache-2.0``).
- Completed a full PLAN1.md audit, checking off 70+ items across all
  sections for which evidence now exists: horizon-format documentation,
  algorithm identifiers, metadata-field compatibility promises, signature/
  docstring freeze, exception and operational tests, independent file
  validation (horizon and GeoTIFF), pyproject.toml review, dev extras,
  and M0-M5 milestone gates.  Remaining unchecked items are deferred
  complexity (disk-full injection, per-stage timing), TestPyPI
  installation verification (M5), and post-0.1 roadmap items (M7/M8).
  Verification (depends-on-doc changes only): 456 passed, 17 skipped.
- Ran real-GPU acceptance suite on RTX 5090 Laptop GPU (Numba 0.66.0, CUDA
  driver 13.0, compute capability 12.0): 137 passed, 1 skipped including the
  public CPU/CUDA matrix (all 9 products agree), safe-haven CPU/CUDA stream
  identity, and the complete Phase 4-6b CUDA horizon/PSR/lightmap/elevation/
  mission-duration gated suites.  Rebuilt clean wheel (165,898 bytes, 52
  entries, sha256 ``39130245...5cd02c``) and sdist (142,924 bytes, 65
  entries, sha256 ``2de0c2af...639fe9``) from commit ``9841beb``; twine
  check passed; installed wheel passed 54 public CPU tests outside the
  checkout.  (deepseek)
- Added 17 M2 validation tests: corrupt ``.cbin`` tile handling (truncated
  file, invalid block length, missing tile all produce all-invalid masks);
  process-termination recovery (``os._exit(23)`` mid-calculation, ``start_fresh``
  resume succeeds); independent ``.bin``/``.cbin`` dimension, dtype, and
  round-trip validation including azimuth-ordering convention check and public
  ``Scenario`` horizon reader; CPU timing sanity checks for lightmap, PSR,
  safe havens, and mission duration; GeoTIFF tiling (128×128), compression
  (deflate / none), nodata, per-band timestamps, and backend metadata
  validation via Rasterio/GDAL.  Verification: 456 passed, 17 skipped
  (CPU suite).  (deepseek)
- Published the horizon-tile file-format, directory-layout, naming, and
  partial-edge contracts in ``docs/USER_GUIDE.md``: ``.bin`` little-endian
  float32 pixel-major layout, ``.cbin`` per-pixel 7/15-bit variable-length
  delta encoding with 16-bit length prefixes, file stem
  ``horizon_{tile_y:05d}_{tile_x:05d}_{height_dm:03d}``, ``{tile_y:05d}``
  subdirectory lookup with compressed-before-raw precedence, and
  ``-50``-degree deterministic partial-edge padding.
- Assigned and documented stable algorithm identifiers and the shared
  ``phase6b-v1`` version for all nine downstream product families: lightmap,
  PSR, Sun/Earth elevation, safe havens, and four mission-duration variants.
  These appear in staged-job manifests, restart metadata, and the
  ``docs/USER_GUIDE.md`` reference table.
- Rewrote the safe-haven algorithm with per-pixel Earth outage detection,
  calendar-month band structure, and a streaming state-machine reducer that
  consumes per-pixel Earth terrain-relative elevation tiles alongside
  sunlight fraction tiles.  Each pixel's outage boundaries are determined
  from its own terrain horizon, not from the DEM center pixel.  Each output
  band represents one calendar month with ``[start_utc, stop_utc)``
  labelling.  Pixels where Earth never crosses the threshold during a month
  (always above or always below) receive NODATA.  The streaming reducer
  uses fixed per-patch arrays proportional to ``(bands × y × x)`` rather
  than allocating full per-pixel boolean timelines.  Updated ARCHITECTURE.md
  section 9.3 with the complete algorithm description and design rationale.
  Verification: 439 passed, 17 skipped (CPU suite).
- Completed ``0.1.0rc1`` release-article preparation from commit ``14e019a``:
  built clean wheel (164,054 bytes, 52 entries) and sdist (141,103 bytes, 65
  entries), passed ``twine check``, and installed the wheel in a clean CPU-only
  environment.  The installed wheel passed 54 public tests with 1 gated skip,
  ``pip check`` found no lunarscout dependency issues, no forbidden modules
  (pythonnet, moonlib, clr, _native_runtime) are importable, ``import lunarscout``
  loads no Numba or SpiceyPy modules, ``backend="auto"`` falls back to CPU,
  explicit ``backend="cuda"`` raises a structured ``CudaError``, and
  ``overwrite=False`` rejects existing outputs.  The full PUBLIC_API_REVIEW.md
  decision checklist is approved for ``0.1.0rc1``.  SHA-256 and record:
  * wheel   ``ee953977a...80de0e9``
  * sdist   ``69eca0f7...0801969``
- Added 30 public tests across six categories: structured exception class, code,
  and output preservation (7 tests); safe-haven boundary and outage behaviour (4
  tests including no-outage, whole-interval outage, adjacent outages, and missing
  horizons); mission-duration inclusive thresholds, candidate-start windows,
  evaluation endpoints, no feasible start, unit conversion, and multi-band output
  (6 tests); public cancellation, restart, failed-overwrite, and invalid-tile
  journaling (5 tests); 65,535-band limit rejection via ``ProductJob.manifest()``
  (1 test); and per-product timestamp and backend metadata tags (5 parametrized
  variants). Verified: 435 passed, 17 skipped (CPU suite). (deepseek)
- Defined the public GeoTIFF metadata compatibility promise for ``0.1.0rc1``:
  dataset-level ``LUNARSCOUT_TIMESTAMPS_UTC`` and
  ``LUNARSCOUT_COMPUTE_BACKENDS``; per-band ``TIMESTAMP_UTC`` on time-series
  products; per-band ``DURATION_UNIT``, ``CANDIDATE_START_UTC``, and
  ``CANDIDATE_STOP_UTC`` on mission-duration products; tiled, compressed BigTIFF
  with integer predictor 2 or float predictor 3. The mask is authoritative for
  both byte and float products.
- Completed the Scenario signature and docstring review: made all nine
  downstream Scenario method signatures explicit with full typed keywords
  mirroring the corresponding root functions. Removed the private
  ``_generator`` test-injection parameter from
  ``Scenario.generate_horizons()``; tests now use ``monkeypatch`` on
  ``lunarscout.horizon.generate_horizons``. Removed the PSR-only
  ``horizons=`` override from ``scenario.psr()`` for a consistent Scenario
  facade. Enhanced every public root function and Scenario method docstring
  to document times/evaluation intervals, vector precedence, backend
  behavior, compress/nodata/mask, output transforms, overwrite/restart,
  return value, progress, cancellation, and scientific thresholds. Updated
  ``docs/PUBLIC_API_REVIEW.md`` to record the completed review findings and
  check the corresponding decision-checklist items. Verification: 405 passed,
  17 skipped (CPU suite). (deepseek)
- Made `compress=True` explicit as the default for every tiled downstream
  GeoTIFF operation. Float products now expose `nodata=np.nan` while retaining
  authoritative dataset masks; byte products retain a zero storage payload
  without treating valid zero values as nodata. Added bounded patch output
  transforms with an explicit NumPy-compatible output dtype and an optional
  restart identity; omitting the identity on both runs is restart-compatible.
  Transform results must preserve patch shape and return the exact requested
  dtype. Added a single detailed public-signature review document covering
  these defaults, scientific meanings, restart rules, and remaining decisions.
- Revised the candidate API review: renamed the sunlight-and-Earth mission
  function to `mission_duration_from_sunlight_and_earth_elevation`, made
  `TimeRange` the ordinary product time input, derived mission samples from
  evaluation start/stop plus a `timedelta` step, added public product-ready
  Moon-ME vector generation, and exposed optional GeoTIFF tile compression.
  Existing outputs are rejected before DEM, SPICE, or CUDA work begins.
- Corrected safe-haven duration semantics to measure the complete contiguous
  low-Sun interval that overlaps an Earth outage, including portions before or
  after the outage. This intentionally changes safe-haven scientific output
  where shadow crosses an outage boundary.
- Added a public downstream-product example that defaults to CPU and can run
  lightmap, PSR, both terrain-relative elevation products, safe havens, and all
  four mission-duration operations from one existing scenario. It documents
  outage bands, duration units, backend behavior, and the absence of implicit
  slope, battery, thermal, or traverse policy; CI checks its command line from
  an installed wheel outside the checkout.
- Documented PSR rendering with valid zero and 255 classes, per-product restart
  recomputation bounds, safe staged-product cleanup through `start_fresh`, and
  troubleshooting for CUDA profiles, hidden devices, SPICE, Rasterio/GDAL,
  grids, and corrupt or missing horizons.
- Completed unit, interval, invalid-pixel, output-unit, and return-value
  documentation for the promoted elevation, safe-haven, and mission-duration
  functions, and removed obsolete managed-era “native runtime” wording from
  public Scenario and example documentation.
- Added the limited-testing support matrix, explicit known limitations, and a
  pre-upload `0.1.0rc1` evidence report. Verified ordinary operation with a
  configured read-only Numba cache and recorded that the wheel vendors no
  third-party code or binaries requiring an additional bundled notice.
  Added an isolated working-directory import test proving that the curated
  root loads no Numba, CUDA, SPICE, or managed modules, opens no raster, and
  creates no working-directory files.
- Completed a current-tree pre-upload diagnostic: the CPU suite passed with
  395 tests and 17 gated skips; wheel and sdist content inspection and Twine
  checks passed; the installed wheel passed 59 public tests with 7 gated skips
  on both Python 3.11 and 3.12; and the installed real-GPU horizon plus complete
  downstream CPU/CUDA matrix passed 2 tests in 14.26 seconds. The diagnostic
  artifacts are explicitly marked dirty and are not upload candidates. With
  CUDA deliberately disabled, the installed CUDA-profile wheel also completed
  an automatic lightmap on CPU and rejected explicit CUDA without creating an
  output.
- Defined the post-`0.1` roadmap without expanding the first candidate: finish
  and evaluate the lighting release through TestPyPI first, design map algebra
  and CPU/CUDA distance fields for `0.2`, and build policy-explicit path
  planning on those accepted raster contracts for `0.3`. Later APIs must
  preserve explicit grids, masks, units, bounded memory, backend truthfulness,
  and separation between scientific products and application policy.
- Added the `lunarscout[cuda]` installation profile for supported NVIDIA
  systems. The extra installs the validated Numba-CUDA CUDA 12 user-space
  stack but not an NVIDIA driver; the base installation remains CPU-only.
  CUDA capability probes and explicit CUDA operations now reject an unrelated
  system Numba CUDA target and provide the exact extra-install command. A clean
  base-wheel environment passed 380 tests with 27 optional or real-GPU skips;
  a separate clean `cuda` installation passed its 159-test installed-wheel
  CUDA suite with one skip on an RTX 5090 Laptop GPU using Numba 0.66.0,
  Numba-CUDA 0.30.4, CUDA toolkit 12.9.2, and compute capability 12.0.
  `ls.cuda.status()` now exposes those runtime versions plus the CUDA driver
  API version and current free/total GPU memory as best-effort diagnostics.
  Numba-CUDA driver, PTX, JIT, and kernel exceptions are classified as
  structured CUDA execution failures at the public horizon and product
  boundaries rather than escaping as raw implementation exceptions.
  Added a gated public API matrix that compares complete CPU and CUDA arrays
  and masks for lightmap, PSR, both elevation products, safe havens, and all
  four mission-duration operations while checking truthful backend metadata.
- Added a clean-snapshot release-artifact workflow that refuses dirty release
  builds and nonempty output directories, builds wheel and sdist in isolation,
  runs Twine, enforces an explicit content policy, and records commit,
  environment, target, sizes, hashes, and entry counts without uploading.
  Added an explicit sdist manifest, installed-metadata `__version__`, and Linux
  Python 3.11/3.12 project classifiers and repository URLs.
- Added CPU CI for Python 3.11 and 3.12 plus a separate clean distribution job
  that inspects artifacts, rebuilds a wheel from the sdist, installs the wheel
  outside the checkout, runs `pip check`, verifies lightweight import, and runs
  installed public smoke tests. Real CUDA acceptance remains separately gated.
- Corrected the Rasterio requirement to `>=1.4.4,<1.6`: Rasterio 1.5 requires
  Python 3.12, while the supported Python 3.11 environment resolves to 1.4.4.
  Both interpreter environments remain covered by the same public API tests.
- Removed the historical HDF5 storage prototype from mandatory base-package
  example acceptance. It remains tested when its manual `h5py` and
  `hdf5plugin` packages are present, while clean base installations skip it.
- Verified the managed-code removal with the complete CPU suite, the explicitly
  gated real-CUDA suite, clean installed-wheel CPU tests, and installed-wheel
  CUDA horizon generation outside the checkout. Clean wheel and source
  distribution inspection found no managed sources or artifacts. The
  verification also exposed that setuptools can reuse stale files from an
  existing `build/lib` directory, so release artifacts must be constructed by
  a clean-build workflow rather than an in-place build with retained caches.
- Removed the superseded managed implementation after the boundary commit
  `c9c4e66`: the complete `native/` C# tree and bundled native assets, C#
  metric/oracle projects, Python.NET bootstrap and wrapper modules, managed-only
  tests and examples, transitional `Native*` exceptions, and managed terrain
  and temporal `Scenario` methods. Generated JSON/Markdown evaluations and
  language-neutral scientific fixtures remain as historical evidence. The
  production source tree, wheel, and source distribution are now
  Python/Numba-only.
- Recorded the final development checkpoint that retains the superseded C#,
  Python.NET, and managed-wrapper sources. They remain recoverable from this
  commit and the `main` branch and will be removed from the Python-only
  production tree in the following change.
- Prepared package metadata for the first immutable TestPyPI candidate,
  `0.1.0rc1`, and added build and Twine tooling to the development extra.
- Removed `ls.native`, `GenerateHorizons`, and `NativeHorizonProgress` from the
  curated package root. Transitional wrapper modules remain importable only by
  their explicit module paths as temporary migration evidence; ordinary
  `import lunarscout` no longer imports or advertises them.
- Promoted CUDA-only Python/Numba horizon generation as
  `ls.generate_horizons()` and `Scenario.generate_horizons()`. The public
  facade validates DEMs and output paths before execution, builds resident
  factor-four pyramids, uses the selected one-producer/one-CUDA-consumer/one-
  writer bounded pipeline, resumes structurally complete tiles, atomically
  publishes `.bin`/`.cbin` files, reports immutable CUDA progress events, and
  maps cancellation, CUDA capability, calculation, and storage failures to
  structured domain exceptions. Horizon generation intentionally has no
  backend argument or CPU fallback.
- Promoted Python-only public facades for lightmaps, PSR, Sun- and Earth-center
  terrain-relative elevation, safe havens, and all four landed
  mission-duration products. Root functions and `Scenario` conveniences share
  explicit vector/time resolution, `backend="auto"`, quiet-by-default verbose
  output, monotonic fraction and immutable structured progress callbacks,
  cooperative cancellation, restart/overwrite arguments, structured domain
  failures, and `Path` results. `Scenario.psr` now uses the Python product;
  historical managed-wrapper tests call that transitional wrapper directly.
- Replaced mandatory Python.NET and prototype HDF5 dependencies in package
  metadata with the validated Numba CPU runtime. SpiceyPy remains a core
  dependency because generated Sun/Earth vectors are part of the product
  scope, but it is imported lazily so explicit-vector operations do not load
  SPICE. No declared dependency or extra installs Python.NET, and HDF5 is not
  advertised because no public product writes HDF5.
- Adopted the initial Python-only public product API decisions: downstream
  products use keyword-only `backend="auto"` with strict `cpu` and `cuda`
  behavior, long operations default to `verbose=False`, and file-producing
  operations return `Path`. Added lazy `ls.cuda.is_available()` and
  `ls.cuda.status()` diagnostics without importing Numba or initializing CUDA
  during `import lunarscout`. Added the domain exception hierarchy that will
  replace transitional `Native*` failures in promoted product wrappers.
- Added durable compute-backend provenance to private staged products. Backend
  identity advances only with flushed, journaled valid patches; resumed jobs
  may truthfully accumulate CPU and CUDA execution, repair a stale manifest
  sidecar from the authoritative journal, and publish the ordered backend set
  in `LUNARSCOUT_COMPUTE_BACKENDS` GeoTIFF metadata. The accepted bounded PSR
  writer and 16-patch checkpoint behavior remain unchanged.
- Added reusable caller-owned horizon decode buffers and selected five pinned
  buffers for the private bounded CUDA PSR pipeline. `.cbin` data decodes
  directly into pinned memory, avoiding both per-patch 94 MiB allocations and
  an extra host copy; static metadata and reduced vectors remain resident after
  their first upload. A complete 1,599-patch run improved from `73.448` to
  `62.690` seconds and from `21.7704` to `25.5064 patches/s`, with identical
  values, masks, metadata, file size, and batched-file SHA-256. CPU and serial
  paths retain ordinary allocation and do not initialize CUDA.
- Replaced per-patch staged-TIFF reopen/close and journal writes in the private
  PSR path with a bounded 16-patch writer checkpoint. TIFF data is closed and
  synchronized before the journal advances, progress remains durable, and an
  interruption can require recomputing at most 16 unjournaled patches. A
  complete 1,599-patch run improved the retained four-reader pipeline from
  `80.184` to `73.448` seconds and from `19.9417` to `21.7704 patches/s`.
  Values, masks, metadata, and file size match; the physical TIFF hash changes
  because the open writer produces a different block layout.
- Added opt-in private PSR pipeline instrumentation separating horizon lookup,
  compressed read, decompression, host preparation, individual CUDA transfers,
  device-event kernel time, synchronization, result copy, TIFF write/close,
  TIFF synchronization, durable journal persistence, patch total, and pipeline
  total. A matched 16-patch all-valid Mons Mouton measurement found `.cbin`
  decompression dominant at `136.432 ms` of `183.680 ms` per durable patch;
  control and instrumented products have identical pixels, masks, metadata,
  and file SHA-256, with effectively zero measured instrumentation overhead.
- Added a bounded private PSR reader/CUDA/writer pipeline with an exact
  capacity-two decoded-horizon bound and one-item writer queue. The compiled
  `.cbin` decoder releases the GIL for overlap without changing arithmetic. A
  complete matched 1,599-patch Mons Mouton run improved from `299.925` to
  `250.052` seconds and from `5.3313` to `6.3947 patches/s`; pixels, masks,
  metadata, file bytes, and SHA-256 match exactly. Cancellation/resume and
  simulated calculation/writer failure draining preserve durable journals and
  atomic publication.
- Added ordered bounded parallel `.cbin` decompression with thread-safe first
  compilation and exact decoded-buffer accounting. A one-to-four-worker matrix
  selects four readers and five total decoded slots as the private default. A
  complete matched 1,599-patch run improves from `286.654` to `80.184` seconds
  and from `5.5782` to `19.9417 patches/s`; values, masks, metadata, file bytes,
  and SHA-256 remain identical. The selected path uses `3.81` CPU cores,
  1.441 GB sampled peak RSS, and the same 348 MiB process GPU memory.
- Added a runnable Python/Numba Mons Mouton PSR example using 108,113 exact
  Moon-ME Sun vectors and explicit CUDA execution. Its optional progress
  callback receives the monotonic fraction of durably completed horizon tiles;
  the example closure reports percentage, elapsed and remaining minutes, and
  estimated local completion time with resume-aware rate calculation. The
  complete 1,599-patch run finished in `306.45` seconds at `5.218 patches/s`
  and wrote 467,099 PSR pixels with no invalid pixels. About five percent GPU
  utilization, limited CPU use, and the much shorter retained warm-kernel time
  identify substantial opportunity for bounded decompression, CUDA, and writer
  overlap, batched durable checkpoints, asynchronous transfers, and
  multi-patch GPU scheduling.
- Unified private downstream backend and operational behavior. PSR now accepts
  explicit `auto`, `cpu`, and `cuda` selection, automatically falls back to
  its CPU implementation only for `auto`, and preserves explicit CUDA
  capability failures. Safe-haven generation now reports immediately flushed
  patch progress, checks cancellation across horizon reads and streamed time
  calculations, leaves resumable staging state, and resumes at the durable
  patch boundary. Forced-unavailable-CUDA tests now cover automatic CPU
  fallback for lightmaps, PSR, safe havens, and mission-duration products.
- Added separate private Sun- and Earth-elevation products. Each streams the
  shared CPU/CUDA body-center local-horizon-margin calculation into one
  timestamped `float32` BigTIFF band per vector, with bounded time batches,
  `auto` CPU fallback, masks, cancellation, and durable patch-level resume.
  Complete CPU and CUDA file pipelines agree in the explicit GPU test.
- Added private landed mission-duration products for four independently named
  conditions: sunlight fraction, Sun-center local-horizon margin, sunlight plus
  Earth-center margin, and Sun-center plus Earth-center margins. Inclusive
  thresholds, explicit candidate-start intervals, following-sample time
  ownership, right-censoring at the evaluation stop, irregular sample spacing,
  `float32` hour/day output, interval helpers, per-band interval metadata,
  missing-horizon masks, cancellation, and durable resume are covered. Shared
  CPU and CUDA lightmap sessions now also emit body-center local-horizon margin.
  A matched two-year real-terrain benchmark covers all four products on CPU and
  CUDA, records bounded memory and sparse threshold-amplified deltas, and
  optimizes margin-only calculation and inactive interval-state handling.
- Defined the initial private safe-haven reference semantics. Earth outages are
  maximal half-open intervals below the center-view threshold, all samples are
  included in the longest low-Sun run, and the first minimum-Earth sample
  supplies the interval timestamp. Default results are `float32` hours without
  the legacy final-sample omission, integer-hour truncation, or 255-hour clamp.
  A time-axis-bounded online reducer now consumes unquantized fraction batches
  from either compiled CPU or CUDA, with `auto` fallback, and writes one
  timestamped resumable BigTIFF band per Earth outage.
- Required CPU fallbacks for all downstream horizon-consuming products when
  NVIDIA CUDA is unavailable, while retaining CUDA-only production horizon
  generation. The private lightmap pipeline now accepts `auto`, `cpu`, and
  `cuda`, and its reusable CUDA session bounds output by configurable time
  batches. CPU and CUDA match the production C# `BuilderSunFraction` byte
  oracle. A Numba-parallel bounded CPU backend provides automatic fallback. In
  a four-patch, 2,921-band real-terrain BigTIFF run, CPU completed in 3.569
  seconds and CUDA in 2.178 seconds; all CPU/CUDA differences were one byte.
- Added the private reference/storage slice for time-series lightmaps. It ports
  the 16-slice C# `BuilderSunFraction` solar-disk calculation, encodes visible
  fraction as truncating `uint8(255 * fraction)`, and processes horizons
  patch-first while lazily yielding one 128 by 128 tile per time. The staged
  BigTIFF writer writes each yielded tile directly to its timestamped band, so
  neither a patch time cube nor a regional time cube is retained. Initial tests
  cover full, half, and zero illumination, timestamp metadata, band interleave,
  missing-patch invalid payloads, masks, and partial output edges. Numba CUDA
  time batching and a C# numerical oracle are now included in the follow-on
  Phase 6B work described above.
- Added the first private Phase 6B downstream-product vertical slice. Python
  now reads complete `.bin`/`.cbin` horizon tiles, accepts explicit timestamped
  Moon-ME vectors or lazily generates geometric SpiceyPy vectors, reproduces
  the five-viewpoint PSR reduction, and computes PSR with CPU-reference and
  reusable-buffer Numba CUDA paths. A dtype-generic staged BigTIFF store writes
  128 by 128 band-interleaved tiles with UTC band metadata, configurable
  invalid payloads, validity masks, durable per-patch restart journals, and
  partial-edge support. Deterministic Python CPU and Numba CUDA outputs match
  the actual C#/ILGPU PSR kernel byte-for-byte, including compressed-horizon
  quantization. A fresh-process compressed-horizon-to-GeoTIFF run loads no
  Python.NET, CLR, or moonlib modules. Real SPICE evidence now covers 108,113
  six-hour samples from 1970 through the start of 2044. Exact per-timestamp
  `utc2et` conversion remains the default, including for future mission
  periods after all published leap seconds. An explicit anchored-linear mode
  exactly reproduces C#, but is selected only where equivalence to `utc2et` is
  demonstrated for the intended calculation. That equivalence was established
  for the retained 16-patch real-terrain PSR product: both modes produced
  byte-identical results at about 1.19 patches/second. The downstream
  scheduler was still serial at that initial slice; the later entries above
  record the lightmap, safe-haven, and mission-duration implementations.
- Expanded the Python/Numba replacement evaluation to require a shared bounded
  downstream product pipeline for time-series lightmaps, optimized Metonic PSR,
  safe-haven maps, landed mission-duration maps, and dtype-generic
  horizon/vector reductions. The new gate requires a patch-major pipeline that
  loads one horizon tile, computes a 128 by 128 tile for each requested time,
  and writes it to that time's timestamped band in a tiled compressed BigTIFF.
  It also requires high-level SpiceyPy vector generation with explicit-vector
  override, full-DEM validity masks with configurable deterministic invalid
  payloads, durable per-patch restart journals, file staging, C#-oracle parity
  where available, and fresh-process execution without Python.NET or moonlib
  before downstream C# product code can be retired.
- Added the first private Phase 6 Numba horizon production pipeline: row-major
  full and partial patch enumeration, structurally validated skip/resume,
  bounded CPU preparation and CUDA work queues, cancellation boundaries,
  immediately flushed progress, fixed-contract partial-edge padding, and
  staged atomic `.bin`/`.cbin` writes. Python compressed files are readable by
  moonlib and existing Scenario readers; a 23,592,960-value real tile has at
  most `0.0007639` degrees of expected compression quantization error. In a
  matched warm four-patch, four-DEM compressed run, the serial pipeline reaches
  `0.1385` patches/second and the one-item-ahead pipeline reaches `0.1673`
  patches/second. A sustained 16-patch run with a bounded writer queue and
  reusable device buffers reaches `0.1793` patches/second, 63.8 percent of the
  matched C# throughput. It uses `4,458` MiB peak GPU memory and `9.02` GB peak
  host RSS. Preparation remains fully hidden after initial pipeline fill, so
  neighboring segment-cache reuse is intentionally deferred. Two- and
  four-stream runs produce byte-identical files but no material throughput gain,
  so the selected default remains one stream. Cross-process Numba disk caching
  reduces combined first CPU/CUDA-call time by `6.54` seconds with a `2.33` MB
  cache and falls back safely when no writable cache locator exists. The full
  failure matrix remains production-pipeline work; the implementation is still
  private.
- Added diagnostic Numba CUDA mechanics on a real GPU, including lazy device
  selection, launch/copy synchronization, pixel/azimuth indexing, C#-matching
  arithmetic helpers, fixed-step and adaptive level-0 traversal, exact
  factor-four max pyramids, and hierarchical traversal with C#/CPU/CUDA traces.
  The prototype pins NVIDIA's external CUDA target and a driver-compatible CUDA
  12.9 toolchain. It records narrow terrain skipped by the primary-DEM
  adaptive step floor. An inherited hierarchy defect at bilinear cell
  boundaries is corrected in both C# and Numba with four-cell culling bounds
  and boundary-capped level-0 steps. Production-shaped device subpatch
  interpolation, full and partial patches, multi-resolution DEM accumulation,
  and final degree buffers now match the selected C# fixtures. A
  hierarchy-enabled 16 by 16 LOLA patch differs by at most `5.9605e-8`
  degrees across 368,640 values. A bounded real two-DEM stack differs by at
  most `4.0412e-5` degrees, about 124 times below the adopted `0.005` degree
  angular acceptance limit; a uniform solar-disk model bounds the corresponding
  sunlight-fraction difference at `1.0291e-4`. The fixture also exposed a
  prototype orchestration bug, now corrected, where later passes did not carry
  prior horizon slopes into hierarchy culling as production C# does.
  Phase 5 preserves ILGPU's pixel-fast warp organization in a 256-thread Numba
  launch, removes local interpolation storage and most unintended float64 PTX,
  retains immutable pyramids on the GPU, and overlaps CPU segment preparation
  with CUDA execution. On a matched four-patch RTX 5090 Laptop benchmark, warm
  CUDA latency is `5.146` seconds, pipelined throughput is `0.1635` patches per
  second, peak GPU memory is `5,558` MiB, and peak host memory is `8.95` GB.
  These are respectively 1.196 times C# bounded wall time per patch, 70.3% of
  C# throughput, 1.141 times C# GPU memory, and 63.4% of C# host memory, passing
  all provisional Phase 5 gates. File output and product integration remain
  unimplemented.
- Ported the experimental horizon host-side geometry to Python/NumPy and an
  optional Numba CPU path, with C# oracle parity for sampling, polynomial ray
  segments, multi-DEM continuity, subpatch halos, deterministic cache reuse,
  real-terrain fitted paths, and bounded performance/memory evidence. This
  completed preprocessing Phase 3 before the diagnostic CUDA work began.
- Defined the private Python/NumPy horizon host/device data contract, including
  checked precision conversions, dense segment tensors, flattened pyramid
  storage, kernel/configuration validation, slope-buffer semantics, verified
  oracle loading, and Phase 1 artifact round-trip tests. CUDA and horizon
  algorithm implementation remain deferred to later evaluation phases.
- Established Phase 0 and Phase 1 evidence for evaluating a full Python/Numba
  horizon-generator port: reproducible C# production baselines and warm
  multi-patch benchmarks, GPU-memory sampling, independent reference-ray
  oracles, synthetic and real-terrain fixture manifests, immutable NPZ test
  artifacts, per-DEM and final horizon buffers, and selected CUDA hierarchy
  traversal traces. No horizon algorithm has been ported yet.
- Created standalone Lunarscout repository skeleton from Lunar Analyst packages/lunarscout.
- Replaced the internal architecture guide with a draft user guide covering purpose, installation, usage, maturity, architecture, examples, and roadmap stubs.
- Added a Lunarscout-specific `requirements.in` and removed inherited Lunar Analyst application dependencies.
- Updated package metadata so core installs include raster/geospatial, native bridge, and HDF5 dependencies.
- Verified the new local virtual environment with `pytest -q`: 195 passed, 1 skipped.
- Added map product catalog support, including product/region models, catalog loading, ordered text search, scenario-safe naming, download-directory resolution, file download helper, public exports, and tests.
- Added lunar map product support assets and utility scripts, including a south-pole overview GeoTIFF, a product catalog JSON file, catalog maintenance/download scripts, and Git LFS tracking for `data/product_overview.tif`.
- Added `ls.GenerateHorizons(...)` and `ls.native.GenerateHorizons(...)` as Python.NET wrappers around `QuadTreeHorizonGenerator.GenerateHorizonsForPatches`, with skip-existing patch filtering, compression selection, progress callbacks, cancellation checks, and tests.
- Added `scripts/run_generate_horizons.py` as an editable local runner for manually validating native horizon generation.
- Added `AGENTS.md` with project-specific guidance for future coding agents.
- Updated the native MaxRev GDAL package-version test to locate the extracted Lunarscout repository layout and scan `native/` projects.
- Added SPICE-backed lunar local-frame APIs for `LonLat`, inclusive datetime iteration, Sun/Earth NED vectors, azimuth/elevation histories, pandas DataFrames, and matplotlib elevation plots.
- Added `ls.spice` kernel helpers for furnishing, lazy default loading, reload/unload/clear state, NAIF kernel download/cache, generated meta-kernels, and SHA-256 verification from the checked-in default kernel manifest.
- Added default SPICE kernel manifests under `data/spice/` and package data, plus implementation tracking in `docs/spice-local-frame-api-plan.md`.
- Updated the user guide with SPICE kernel setup, local NED frame conventions, vector/angle APIs, DataFrame helpers, and plotting examples.
- Added `scripts/get_link_tree.py` for recursive same-site HTML link discovery.
- Updated the lunar map product GUI to display overview-map CRS and longitude/latitude mouse coordinates and copy either coordinate pair to the clipboard with keyboard shortcuts.
- Changed the canonical Scenario horizon directory from `lighting/horizons` to root-level `horizons`, with matching tests, examples, README, and guide updates.
- Added Scenario canonical path helpers for `root_path()`, `hillshade_path()`, `slope_path()`, `aspect_path()`, and `roughness_path()`.
- Added native GDAL-backed terrain product generation through `Scenario.create_hillshade()`, `create_slope()`, `create_aspect()`, and `create_roughness()`, backed by a new `moonlib.TerrainProducts` static helper.
- Added `Scenario.generate_horizons()` as a scenario-aware wrapper around native horizon generation, including `dem_paths` and `surrounding_dems` handling with scenario-relative DEM resolution.
- Added Python horizon tile access helpers on `Scenario`, including patch coordinate conversion, horizon file lookup, `.bin`/`.cbin` single-pixel horizon reads, one-file handle caching, and cache close support.
- Added Scenario longitude/latitude DEM pixel lookup and horizon plotting helpers, including centered azimuth windows and empty azimuth/elevation axes.
- Added Scenario Sun/Earth horizon plot overlays for center points, apparent limb markers, center paths, and upper/lower limb paths; Sun defaults to gold and Earth defaults to blue.
- Suppressed the noisy pyproj WKT-to-PROJ.4 information-loss warning during Lunarscout GeoTIFF metadata reads.
- Expanded `docs/USER_GUIDE.md` with Scenario path, native terrain, horizon generation/access, horizon plotting, and Sun/Earth overlay examples.
- Updated SPICE body geometry helpers and plotting helpers to accept `TimeRange` values returned by `ls.times(...)` directly.
- Changed body path limb rendering from upper/lower dashed lines to a translucent filled limb band, while preserving explicit Matplotlib style overrides.
- Added `ls.body_azimuth_elevation_over_horizon(...)` and `Scenario.body_azimuth_elevation_over_horizon(...)` for azimuth plus elevation over an interpolated 1440-sample horizon.
- Added `horizon=` support to `ls.plot_body_elevations(...)` and added `Scenario.plot_body_elevations(...)` with `over_horizon=True` to fetch scenario horizons automatically.
- Expanded `docs/USER_GUIDE.md` with a succinct function overview table covering root functions, Scenario methods, and file-backed temporal object methods.

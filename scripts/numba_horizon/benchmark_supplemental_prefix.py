#!/usr/bin/env python3
"""Measure adding direct near-field samples after the fitted horizon march."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

from audit_lighting_accuracy import publish
from benchmark_dem_handoff import (
    AUDIT, choose_tiles, compare_outputs, horizon_delta, lighting_vectors, load_dems, telemetry,
)
from lighting_audit_products import sunlight_metrics
from lighting_audit_reference import DirectReference
from lunarscout._cuda_runtime import import_numba_cuda
from lunarscout._numba_horizon.cuda_horizon_handoff import HandoffCudaSession
from lunarscout._numba_horizon.cuda_horizon_prefix import PREFIX_METRES, build_prefix_kernel
from lunarscout._numba_horizon.file_format import (
    HorizonTileStore, _ELEVATION_SCALE, _SHORT_SCALE, read_horizon_tile,
)
from lunarscout._numba_horizon.geometry import (
    DemGrid, ProjectionParameters, local_projection, observer_frames, projection_coefficients,
)
from lunarscout._numba_horizon.pipeline import enumerate_patches
from lunarscout._numba_horizon.lightmap_cpu import LightmapCpuSession
from lunarscout.horizon import _run_horizon_pipeline
from lunarscout.scenario import Scenario

REGRESSION_RAY = (5888, 24371, 27)
MODES = ("baseline", "supplement")


class SupplementalPrefixSession(HandoffCudaSession):
    """Finish all ordinary DEM passes before merging the near-field maximum."""

    _prefix_kernel = None

    def __init__(self, dems, **options):
        super().__init__(dems, **options)
        if SupplementalPrefixSession._prefix_kernel is None:
            SupplementalPrefixSession._prefix_kernel = build_prefix_kernel(self._cuda)

    def _launch_production_pass(self, slot, blocks, threads, pass_index, arguments):
        super()._launch_production_pass(slot, blocks, threads, pass_index, arguments)
        if pass_index + 1 != len(self._contexts):
            return
        stream = slot.stream if slot.stream is not None else 0
        state = self._tile_state[id(slot)]
        prefix_kernel = SupplementalPrefixSession._prefix_kernel
        _, primary, _, _, _, _, _, _, x, y, width, height, _, _, observer_height, output = arguments
        for index, context in enumerate(self._contexts):
            # All fitted passes on this stream have finished using the buffer.
            prefix_kernel[blocks, threads, stream](
                primary, self._production_device_pyramids[index][0],
                *state["coordinates"][index], state["azimuths"], state["buffer"], output,
                x, y, width, height, np.int32(index), np.int32(len(self._contexts)),
                np.float32(context.dem.projection.radius_m), np.float32(context.map_resolution_m),
                np.float32(context.ray_limit_m), observer_height,
            )


def smoke(cuda, *, simulator=False):
    projection = ProjectionParameters(1737400, -math.pi/2, 0, 1, 0, 0)
    primary = DemGrid(np.zeros((11, 11), dtype=np.float32),
                      np.array([72000, 20, 0, 25000, 0, -20], float), projection)
    outer = DemGrid(np.full((30, 30), 2, dtype=np.float32),
                    np.array([71800, 20, 0, 25200, 0, -20], float), projection)
    tile = (9, 5, 2, 2)
    frames = observer_frames(primary, *tile)
    api = SimpleNamespace(jit=cuda.jit, grid=None) if simulator else cuda
    kernel = build_prefix_kernel(api)
    transfer = np.copy if simulator else cuda.to_device
    seed = np.full((4, 8), .7, dtype=np.float32)
    seed[1, 0] = 0
    output = transfer(seed)
    crossings = transfer(np.full(32, np.nan, np.float32))
    azimuth = np.arange(8) * (2*np.pi/8)
    directions = transfer(np.column_stack((np.sin(azimuth), np.cos(azimuth))).astype(np.float32))
    for index, dem in enumerate((primary, outer)):
        coords, anchors = local_projection(projection_coefficients(dem), frames,
                                            primary_tile=tile if index == 0 else None)
        args = (transfer(primary.elevation_m), transfer(dem.elevation_m),
                transfer(coords), transfer(anchors), directions, crossings, output,
                *map(np.int32, tile), np.int32(index), np.int32(2), np.float32(projection.radius_m),
                np.float32(20), np.float32(260 if index == 0 else 720), np.float32(0))
        if simulator:
            for ray in range(32):
                api.grid = lambda _axis, ray=ray: ray
                kernel.fn(*args)
        else:
            kernel[1, 32](*args)
    angles = output if simulator else output.copy_to_host()
    start = crossings if simulator else crossings.copy_to_host()
    assert 20 < start[1] < 22, start[1]
    np.testing.assert_allclose(angles[1, 0], np.float32(2)/start[1], atol=1e-5)
    keep = seed == .7
    np.testing.assert_array_equal(angles[keep], seed[keep])
    return dict(rays=32, boundary_metres=float(start[1]), existing_maxima_preserved=int(keep.sum()))


def measure(output):
    import hashlib

    audit = json.loads(AUDIT.read_text())
    inputs = audit["manifest"]["input"]
    dems = load_dems(inputs)
    vectors, hours = lighting_vectors(inputs)
    selected = choose_tiles(audit, 1, 716)
    assert len(selected) == 5
    sites = {site["index"]: site for site in audit["sites"] if site["group"] == "main"}
    for tile in selected:
        site = sites[tile["site"]]
        tile["coordinates"] = (site["row"], site["column"])
    y, x, az = REGRESSION_RAY
    assert any((p["tile_y"], p["tile_x"]) == (y//128*128, x//128*128) for p in selected)
    descriptors = {(p.tile_x, p.tile_y): p for p in enumerate_patches(dems[0].width, dems[0].height)}
    matched = [descriptors[p["tile_x"], p["tile_y"]] for p in selected]
    evidence = output.with_suffix("")
    evidence.mkdir()
    timing, canonical = [], {}
    for round_number, order in enumerate((MODES, MODES[::-1]), 1):
        for name in order:
            directory = evidence / f"{round_number}-{name}"
            directory.mkdir()
            before = telemetry(f"before supplemental prefix {round_number} {name}")
            start = time.perf_counter()
            try:
                result = _run_horizon_pipeline(
                    dems, directory, observer_height_m=0, compress=True, overwrite=True,
                    progress_callback=None, cancellation_requested=None, _benchmark_patches=matched,
                    _benchmark_session_factory=lambda **options: (
                        HandoffCudaSession if name == "baseline" else SupplementalPrefixSession
                    )(dems, **options),
                )
                wall = time.perf_counter()-start
            finally:
                after = telemetry(f"after supplemental prefix {round_number} {name}")
            count = len(result.output_paths)
            assert count == len(matched) and not result.failed_patches and not result.skipped_patches
            hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in result.output_paths}
            if round_number == 1:
                canonical[name] = directory
            else:
                assert next(t for t in timing if t["name"] == name)["hashes"] == hashes
            timing.append(dict(round=round_number, name=name, tiles=count, warmed_seconds_per_tile=result.wall_seconds/count,
                               total_seconds_per_tile=wall/count, hashes=hashes, before=before, after=after))
            publish(evidence / "timings.json", timing)
            print(f"Round {round_number} {name}: {result.wall_seconds/count:.3f} s/tile warmed", flush=True)

    reference = DirectReference(dems)
    profiles = {}
    for tile in selected:
        row, col = tile["coordinates"]
        profiles[tile["site"]] = np.maximum(
            reference.trace(row, col, 0, .5, edge_posts=True)[:, 0],
            reference.trace(row, col, 0, .25, edge_posts=True)[:, 0],
        )
    comparisons = compare_outputs(canonical, selected, dems[0], vectors, hours, profiles)
    decreased = 0
    for tile in selected:
        x0, y0 = tile["tile_x"], tile["tile_y"]
        current, supplement = [
            read_horizon_tile(HorizonTileStore(canonical[name]).find_existing_path(y0, x0, 0))
            for name in MODES
        ]
        decreased += int(np.count_nonzero(supplement < current))
    regression = {"row": y, "column": x, "azimuth_bin": az,
                  "reference_deg": float(reference.trace(y, x, 0, .25, np.array([az], np.int32),
                                                          edge_posts=True)[0, 0])}
    for name in MODES:
        path = HorizonTileStore(canonical[name]).find_existing_path(y//128*128, x//128*128, 0)
        regression[name] = float(read_horizon_tile(path)[y % 128, x % 128, az])
    assert decreased == 0 and regression["baseline"] == regression["supplement"]
    return dict(trials=timing, comparisons=comparisons, regression=regression, decreasing_horizon_bins=decreased)


def holdout_replay(baseline_directory):
    """Model the supplemental pass at the separate production holdout pixels on the CPU."""
    audit = json.loads(AUDIT.read_text())
    inputs = audit["manifest"]["input"]
    selected = choose_tiles(audit, 3, 20261126)
    audit_sites = {p["index"]: p for p in audit["sites"] if p["group"] == "main"}
    dems = load_dems(inputs)
    (sun, earth), hours = lighting_vectors(inputs)
    direct = DirectReference(dems)
    prefix = DirectReference(dems)
    prefix.limits = np.minimum(prefix.limits, PREFIX_METRES)
    store = HorizonTileStore(baseline_directory)
    light = LightmapCpuSession()
    observations = []
    for tile in selected:
        site = audit_sites[tile["site"]]
        row, col = site["row"], site["column"]
        path = store.find_existing_path(tile["tile_y"], tile["tile_x"], 0)
        with path.open("rb") as handle:
            if handle.read(4) != b"LCBN":
                raise ValueError("The holdout baseline must use the escape-aware .cbin codec")
            baseline = Scenario.horizon_from_open_file(handle, col % 128, row % 128)
        # The direct reference uses 0.05 pixels below 5 km. Half of that
        # spacing matches the device experiment for these two DEM grids.
        near = prefix.trace(row, col, 0, .5, prefix_only=True, edge_posts=True)[:, 0]
        merged = np.maximum(baseline, near)
        quantized = np.copysign(np.floor(np.abs(merged.astype(np.float32)*_SHORT_SCALE) + .5), merged)
        supplement = quantized.astype(np.float32)*_ELEVATION_SCALE
        target = np.maximum(direct.trace(row, col, 0, .5, edge_posts=True)[:, 0],
                            direct.trace(row, col, 0, .25, edge_posts=True)[:, 0])
        kwargs = dict(row=row, column=col)
        target_sun = light.pixel_series(dems[0], target, sun, margin=False, **kwargs)
        target_earth = light.pixel_series(dems[0], target, earth, margin=True, **kwargs)
        results = {}
        for name, profile in zip(MODES, (baseline, supplement), strict=True):
            sun_series = light.pixel_series(dems[0], profile, sun, margin=False, **kwargs)
            earth_series = light.pixel_series(dems[0], profile, earth, margin=True, **kwargs)
            results[name] = dict(horizon=horizon_delta(profile, target),
                                 sun=sunlight_metrics(sun_series, target_sun, hours, 1-1e-6),
                                 earth_los_changed=int(np.count_nonzero((earth_series > 0) != (target_earth > 0))))
        observations.append(dict(row=row, column=col, stratum=tile["stratum"], **results))
        print(f"Held-out CPU pixel ({row}, {col}) checked", flush=True)
    return dict(pixels=observations, timestamps=len(sun))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("smoke", "measure", "holdout"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stored-baseline", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose an unused output path")
    if args.stage == "holdout":
        if args.stored_baseline is None:
            parser.error("Holdout replay requires --stored-baseline")
        publish(args.output, holdout_replay(args.stored_baseline))
        return
    if os.environ.get("LUNARSCOUT_REQUIRE_NUMBA_CUDA") != "1":
        parser.error("Real CUDA work requires explicit CUDA opt-in")
    before = telemetry(f"before supplemental prefix {args.stage}")
    _, cuda = import_numba_cuda()
    try:
        report = dict(before=before, smoke=smoke(cuda))
        print(report["smoke"], flush=True)
        if args.stage == "measure":
            report.update(measure(args.output))
    finally:
        report_after = telemetry(f"after supplemental prefix {args.stage}")
    report["after"] = report_after
    publish(args.output, report)


if __name__ == "__main__":
    main()

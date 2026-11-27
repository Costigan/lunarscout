#!/usr/bin/env python3
"""Bounded end-to-end benchmark of per-ray nested-DEM handoffs."""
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

from audit_lighting_accuracy import ROOT, publish
from benchmark_lighting_candidate_gpu import choose_tiles, sunlight_geometry, telemetry
from lighting_audit_products import sunlight_metrics
from lighting_audit_reference import DirectReference
from lunarscout._cuda_runtime import import_numba_cuda
from lunarscout._numba_horizon.cuda_backend import CudaSession, _build_kernels
from lunarscout._numba_horizon.cuda_horizon_candidate import local_projection, observer_frames, projection_coefficients
from lunarscout._numba_horizon.cuda_horizon_handoff import HandoffCudaSession
from lunarscout._numba_horizon.file_format import HorizonTileStore, read_horizon_tile
from lunarscout._numba_horizon.geometry import (
    DemGrid, ProjectionParameters, GridConvergenceInput, build_subpatch_segments_numba,
    build_dem_segment_contexts,
)
from lunarscout._numba_horizon.lightmap_cpu import LightmapCpuSession
from lunarscout._numba_horizon.pipeline import enumerate_patches
from lunarscout._numba_horizon.pyramid import build_max_pyramid
from lunarscout.horizon import _run_horizon_pipeline
from lunarscout.products import _load_dem


def smoke(cuda, *, simulator=False):
    projection = ProjectionParameters(1737400, -math.pi / 2, 0, 1, 0, 0)
    primary = DemGrid(np.zeros((11, 11), np.float32),
                      np.array([72000, 20, 0, 25000, 0, -20], float), projection)
    # Northward ray at last column crosses the primary footprint after ~20 m.
    # A 2 m elevation discontinuity in the middle DEM should set its horizon.
    middle = DemGrid(np.full((30, 30), 2, np.float32),
                     np.array([71800, 20, 0, 25200, 0, -20], float), projection)
    outer = DemGrid(np.zeros((40, 40), np.float32),
                    np.array([71200, 40, 0, 25800, 0, -40], float), projection)
    dems = (primary, middle, outer)
    contexts = build_dem_segment_contexts(dems, 1_000_000)
    azimuths = np.arange(8) * (2*np.pi/8)
    directions = np.column_stack((np.sin(azimuths), np.cos(azimuths))).astype(np.float32)
    tile = (9, 5, 2, 2)
    frames = observer_frames(primary, *tile)
    pyramids = [build_max_pyramid(dem) for dem in dems]
    segments, *_ = build_subpatch_segments_numba(
        dems, tile_column=tile[0], tile_row=tile[1], tile_width=2, azimuth_count=8,
        maximum_distance_m=1_000_000, observer_elevation_m=0, subpatch_size=2,
        grid_convergence=GridConvergenceInput(0, 0, 0), parallel=False,
    )
    api = cuda
    if simulator:
        def jit(*args, **kwargs):
            kwargs.pop("max_registers", None)
            kwargs.pop("cache", None)
            return cuda.jit(*args, **kwargs)
        api = SimpleNamespace(jit=jit, grid=None, local=SimpleNamespace(array=lambda n, dtype: np.empty(n, np.float32)))
    kernels = {prefix: _build_kernels(api, handoff=True, handoff_prefix=bool(prefix))[-1]
               for prefix in (0, 40)}
    baseline = _build_kernels(api)[-1]

    def transfer(values):
        return values if simulator else cuda.to_device(values)

    def result(values):
        return values.copy() if simulator else values.copy_to_host()

    def launch(dispatcher, *args):
        if simulator:
            from numba.cuda import libdevice
            saved = libdevice.fmaf
            try:
                libdevice.fmaf = lambda a, b, c: np.float32(float(a)*float(b)+float(c))
                for i in range(32):
                    api.grid = lambda dimension, index=i: index
                    dispatcher.fn(*args)
            finally:
                libdevice.fmaf = saved
        else:
            dispatcher[1, 32](*args)
            cuda.synchronize()

    exits, horizons = [], []
    for prefix in (0, 40):
        output = transfer(np.full((4, 8), -np.inf, np.float32))
        base_output = transfer(np.full((4, 8), -np.inf, np.float32))
        buffer = transfer(np.full(32, np.nan, np.float32))
        for index, (dem, pyramid, context) in enumerate(zip(dems, pyramids, contexts, strict=True)):
            coeff, anchors = local_projection(projection_coefficients(dem), frames,
                                              primary_tile=tile if index == 0 else None)
            args = (
                transfer(segments), transfer(primary.elevation_m), transfer(pyramids[0].map_parameters),
                transfer(pyramid.level0), transfer(pyramid.mips), transfer(pyramid.levels),
                transfer(pyramid.map_parameters), transfer(pyramid.projection_parameters),
                *map(np.int32, tile), np.int32(2), np.int32(index), np.float32(0),
            )
            launch(kernels[prefix], *args, output, transfer(coeff), transfer(anchors), transfer(directions),
                   buffer, np.float32(prefix), np.float32(context.ray_limit_m))
            if prefix == 0:
                launch(baseline, *args, base_output)
            if index < 2:
                # Azimuth-major flat index, last valid column, azimuth 0 degrees.
                exit_m = float(result(buffer)[1])
                exits.append(exit_m)
                if index == 0 and not 15 < exit_m < 30:
                    raise RuntimeError(f"Unexpected first boundary: {exit_m}")
                if index == 1 and not 170 < exit_m < 260:
                    raise RuntimeError(f"Unexpected second boundary: {exit_m}")
        degree = float(np.degrees(np.arctan(result(output)[1, 0])))
        if not 3 < degree < 8 or not np.isfinite(result(output)).all():
            raise RuntimeError(f"Outer DEM wall missed or nonfinite horizons: {degree}")
        horizons.append(degree)
    np.testing.assert_array_equal(exits[:2], exits[2:])
    expected = DirectReference(dems).trace(5, 10, 0, 1, np.array([0], np.int32), edge_posts=True)
    np.testing.assert_allclose(exits[:2], expected[0, [5, 8]], rtol=0, atol=.001)
    np.testing.assert_allclose(horizons, expected[0, 0], rtol=0, atol=.002)
    return dict(rays=32, dem_passes=3, crossings_metres=exits[:2], wall_angle_deg=horizons)


class TimedBaseline(CudaSession):
    def __init__(self, **options):
        self.tile_measurements = {}
        super().__init__(**options)

    def _record_production_passes(self, slot, tile_column, tile_row, pass_times):
        self.tile_measurements[tile_column, tile_row] = dict(pass_seconds=pass_times)


def buffer_probe(cuda, fields):
    """Isolate one pair of coalesced streaming passes on the actual slot size."""
    import importlib
    kernel_cuda = importlib.import_module("numba.cuda")

    @cuda.jit
    def write(buffer):
        i = kernel_cuda.grid(1)
        if i < buffer.size:
            buffer[i] = i % 128

    @cuda.jit
    def read(buffer, sink, use_buffer):
        i = kernel_cuda.grid(1)
        value = buffer[i] if use_buffer else np.float32(i % 128)
        for shift in (16, 8, 4, 2, 1):
            value += kernel_cuda.shfl_down_sync(0xffffffff, value, shift)
        if i % 32 == 0:
            sink[i//32] = value

    if fields % 128:
        raise ValueError("The memory probe requires complete CUDA blocks")
    tick = time.perf_counter()
    buffer = cuda.device_array(fields, np.float32)
    allocation = time.perf_counter()-tick
    sink = cuda.device_array(fields//32, np.float32)
    launch = (fields//128, 128)
    write[launch](buffer)
    read[launch](buffer, sink, True)
    expected = np.resize([496, 1520, 2544, 3568], fields//32)
    np.testing.assert_array_equal(sink.copy_to_host(), expected)
    begin, end = cuda.event(timing=True), cuda.event(timing=True)

    def timed(function):
        begin.record()
        function()
        end.record()
        end.synchronize()
        return begin.elapsed_time(end)

    samples = []
    for _ in range(7):
        samples.append(dict(write_ms=timed(lambda: write[launch](buffer)),
                            read_ms=timed(lambda: read[launch](buffer, sink, True)),
                            read_control_ms=timed(lambda: read[launch](buffer, sink, False))))
    return dict(bytes=buffer.nbytes, allocation_seconds=allocation, samples=samples)


def horizon_delta(profile, control):
    delta = np.abs(profile-control)
    peak = np.unravel_index(np.argmax(delta), delta.shape)
    return dict(values=int(delta.size), mean_abs_deg=float(delta.mean(dtype=np.float64)),
                max_abs_deg=float(delta[peak]), max_location=tuple(map(int, peak)),
                value_at_max=float(profile[peak]), control_at_max=float(control[peak]),
                above_0_05=int(np.count_nonzero(delta > .05)),
                above_0_5=int(np.count_nonzero(delta > .5)))


def compare_outputs(directories, selected, primary, vectors, hours, audit_profiles, *, sampled=True, observer_height_m=0):
    stores = {name: HorizonTileStore(path) for name, path in directories.items()}
    sun, earth = vectors
    session = LightmapCpuSession()
    output = []
    for descriptor in selected:
        x, y = descriptor["tile_x"], descriptor["tile_y"]
        height, width = min(128, primary.height-y), min(128, primary.width-x)
        arrays = {name: read_horizon_tile(store.find_existing_path(y, x, observer_height_m))[:height, :width]
                  for name, store in stores.items()}
        if not all(np.isfinite(a).all() for a in arrays.values()):
            raise ValueError(f"Nonfinite serialized horizons at ({x}, {y})")
        baseline = arrays["baseline"]
        changes = {name: horizon_delta(values, baseline) for name, values in arrays.items() if name != "baseline"}
        site = descriptor["coordinates"]
        ref = audit_profiles[descriptor["site"]]
        points = {(site[0]-y, site[1]-x)}
        if sampled:
            points.update((int(row), int(col)) for row in np.linspace(0, height-1, 5, dtype=int)
                          for col in np.linspace(0, width-1, 5, dtype=int))

        def signals(values, row, col):
            return (
                session.pixel_series(primary, values, sun, row=y+row, column=x+col, margin=False),
                session.pixel_series(primary, values, earth, row=y+row, column=x+col, margin=True),
            )

        def lighting(values, reference):
            sunlight = sunlight_metrics(values[0], reference[0], hours, 1-1e-6)
            delta = (values[1] > 0) != (reference[1] > 0)
            return dict(sun=sunlight, earth_los_changed=int(delta.sum()), earth_steps=int(delta.size))

        rows, accuracy = [], {}
        for row, col in sorted(points):
            control = signals(baseline[row, col], row, col)
            profiles = {name: signals(values[row, col], row, col) for name, values in arrays.items()
                        if name != "baseline"}
            rows.append(dict(row=row+y, column=col+x,
                             changes={name: lighting(v, control) for name, v in profiles.items()}))
            if (row+y, col+x) == tuple(site):
                reference = signals(ref, row, col)
                profiles["baseline"] = control
                accuracy = {
                    name: dict(horizon=horizon_delta(arrays[name][row, col], ref),
                               lighting=lighting(values, reference)) for name, values in profiles.items()
                }
        output.append(dict(tile=descriptor, horizon_changes=changes, lighting_changes=rows,
                           audited_reference_pixel=accuracy))
    return output


def lighting_vectors(inputs):
    import hashlib
    from lunarscout._numba_horizon.safe_haven_windows import FloodGrid, spice_vector_source

    timing = inputs["time"]
    sun, hours = sunlight_geometry(inputs)
    grid = FloodGrid(round(hours*60))
    first = grid.ceil_index(int(np.datetime64(timing["start"], "us").astype(np.int64)))
    earth = spice_vector_source("earth")(grid.times(np.arange(first, first+timing["steps"])))
    if hashlib.sha256(earth.tobytes()).hexdigest() != inputs["vectors_sha256"][1]:
        raise ValueError("Earth vectors disagree with the audit")
    return (sun, earth), hours


AUDIT = ROOT / "docs/horizon-lighting-accuracy-audit.json"


def load_dems(inputs):
    dems = []
    for item in inputs["files"][:-3]:
        path = Path(item["path"])
        stat = path.stat()
        if (stat.st_size, stat.st_mtime_ns) != (item["size"], item["mtime_ns"]):
            raise ValueError(f"Audit DEM identity changed: {path}")
        dems.append(_load_dem(path)[0])
    return tuple(dems)


def measure(cuda, output, *, production=False):
    import hashlib

    audit = json.loads(AUDIT.read_text())
    inputs = audit["manifest"]["input"]
    dems = load_dems(inputs)
    selected = choose_tiles(audit, 3 if production else 1, 20261126 if production else 716)
    by_index = {site["index"]: site for site in audit["sites"] if site["group"] == "main"}
    for tile in selected:
        site = by_index[tile["site"]]
        tile["coordinates"] = (site["row"], site["column"])
    if len(selected) > (15 if production else 5):
        raise ValueError("Exceeded the tile budget")
    patches = {(p.tile_x, p.tile_y): p for p in enumerate_patches(dems[0].width, dems[0].height)}
    matched = tuple(patches[t["tile_x"], t["tile_y"]] for t in selected)
    timing = inputs["time"]
    vectors, hours = lighting_vectors(inputs)
    with np.load(AUDIT.with_suffix(".npz")) as data:
        audit_profiles = {t["site"]: data["final"][t["site"], :, 0] for t in selected}
        for tile in selected:
            i = tile["site"]
            if tuple(tile["coordinates"]) != (data["rows"][i], data["columns"][i]):
                raise ValueError("Audit manifest and reference profile order differ")
    evidence = output.with_suffix("")
    evidence.mkdir()
    buffer = None if production else buffer_probe(cuda, 128*128*1440)
    factories = dict(baseline=CudaSession, handoff=lambda **kw: HandoffCudaSession(dems, **kw)) if production else dict(
        baseline=TimedBaseline,
        handoff=lambda **kw: HandoffCudaSession(dems, record_measurements=True, **kw),
        handoff_40m=lambda **kw: HandoffCudaSession(dems, prefix_metres=40, record_measurements=True, **kw),
    )
    results, canonical = [], {}
    for round_index, order in enumerate((tuple(factories), tuple(reversed(factories))), 1):
        for name in order:
            def factory(**kw):
                nonlocal session
                session = factories[name](**kw)
                return session

            session = None
            directory = evidence / f"{round_index}-{name}"
            directory.mkdir()
            before = telemetry(f"before {round_index} {name}")
            start = time.perf_counter()
            try:
                result = _run_horizon_pipeline(
                    dems, directory, observer_height_m=0, compress=True, overwrite=True,
                    progress_callback=None, cancellation_requested=None,
                    _benchmark_patches=matched,
                    _benchmark_session_factory=None if factories[name] is None else factory)
                elapsed = time.perf_counter()-start
            finally:
                after = telemetry(f"after {round_index} {name}")
            if len(result.output_paths) != len(matched) or result.skipped_patches or result.failed_patches:
                raise RuntimeError(f"{name} did not produce all matched tiles")
            metrics = asdict(result)
            metrics.pop("output_paths")
            metrics.pop("failed_patches")
            trial = dict(round=round_index, name=name, wall_seconds=elapsed, pipeline=metrics,
                         tile_count=len(result.output_paths),
                         wall_seconds_per_tile=elapsed/len(result.output_paths),
                         pipeline_seconds_per_tile=result.wall_seconds/len(result.output_paths),
                         tiles={f"{x},{y}": record for (x, y), record in
                                getattr(session, "tile_measurements", {}).items()},
                         buffer_allocations=getattr(session, "buffer_allocations", []),
                         before=before, after=after,
                         tile_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in result.output_paths})
            if round_index == 1:
                canonical[name] = directory
            else:
                prior = next(t for t in results if t["name"] == name)
                if prior["tile_sha256"] != trial["tile_sha256"]:
                    raise RuntimeError(f"{name} results changed between rounds")
            del session
            results.append(trial)
            publish(evidence / "timings.json", dict(buffer=buffer, trials=results, tiles=selected))
            if production:
                print(f"Round {round_index} {name}: "
                      f"{trial['pipeline_seconds_per_tile']:.3f} s/tile warmed, "
                      f"{trial['wall_seconds_per_tile']:.3f} s/tile end to end", flush=True)
            else:
                print(f"Round {round_index} {name} finished in {elapsed:.2f} s", flush=True)
    comparisons = compare_outputs(canonical, selected, dems[0], vectors, hours, audit_profiles)
    return dict(buffer=buffer, trials=results, comparisons=comparisons, time=timing)


def replay(evidence, *, match_edge_posts):
    timing = json.loads((evidence / "timings.json").read_text())
    selected = timing["tiles"]
    inputs = json.loads(AUDIT.read_text())["manifest"]["input"]
    dems = load_dems(inputs)
    vectors, hours = lighting_vectors(inputs)
    profiles, sensitivity = {}, {}
    paths = {trial["name"]: evidence / f"1-{trial['name']}"
             for trial in timing["trials"] if trial["round"] == 1}
    if not match_edge_posts:
        with np.load(AUDIT.with_suffix(".npz")) as data:
            for tile in selected:
                site = tile["site"]
                if tuple(tile["coordinates"]) != (data["rows"][site], data["columns"][site]):
                    raise ValueError("Audit manifest and reference profile order differ")
                profiles[site] = data["final"][site, :, 0]
        return dict(**timing, comparisons=compare_outputs(paths, selected, dems[0], vectors, hours, profiles))
    direct = DirectReference(dems)
    for tile in selected:
        row, col = tile["coordinates"]
        coarse = direct.trace(row, col, 0, .5, edge_posts=True)[:, 0]
        finer = direct.trace(row, col, 0, .25, edge_posts=True)[:, 0]
        # Use both nested grids to absorb small changes in numerical phase.
        profiles[tile["site"]] = np.maximum(coarse, finer)
        sensitivity[tile["site"]] = horizon_delta(finer, coarse)
        print(f"Independent edge-post reference finished at ({row}, {col})", flush=True)
    comparisons = compare_outputs(paths, selected, dems[0], vectors, hours, profiles, sampled=False)
    extreme_rays = []
    for comparison in comparisons:
        tile = comparison["tile"]
        for name, change in comparison["horizon_changes"].items():
            if change["max_abs_deg"] == 0:
                continue
            local_row, local_column, bin_index = change["max_location"]
            row, column = tile["tile_y"]+local_row, tile["tile_x"]+local_column
            reference = direct.trace(row, column, 0, .25, np.array([bin_index], np.int32), edge_posts=True)[0]
            extreme_rays.append(dict(method=name, row=row, column=column, azimuth_bin=bin_index,
                                     baseline_deg=change["control_at_max"], candidate_deg=change["value_at_max"],
                                     reference_deg=float(reference[0]), reference_peak_m=float(reference[1]),
                                     reference_dem=int(reference[2]), pass_ranges=reference[4:].tolist()))
    return dict(reference_spacing_sensitivity=sensitivity, comparisons=comparisons, extreme_rays=extreme_rays)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("smoke", "measure", "production", "replay", "reference"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evidence", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose an unused output path")
    if args.stage in ("replay", "reference"):
        if args.evidence is None:
            parser.error("The replay and reference stages need --evidence from the measurement")
        publish(args.output, replay(args.evidence, match_edge_posts=args.stage == "reference"))
        return
    if os.environ.get("LUNARSCOUT_REQUIRE_NUMBA_CUDA") != "1":
        parser.error("Real CUDA work requires the explicit CUDA opt-in")
    before = telemetry("before per-ray handoff " + args.stage)
    _, cuda = import_numba_cuda()
    try:
        report = dict(before=before)
        if args.stage != "production":
            report["smoke"] = smoke(cuda)
            print(report["smoke"], flush=True)
        if args.stage in ("measure", "production"):
            report.update(measure(cuda, args.output, production=args.stage == "production"))
    finally:
        report_after = telemetry("after per-ray handoff " + args.stage)
    report["after"] = report_after
    publish(args.output, report)


if __name__ == "__main__":
    main()

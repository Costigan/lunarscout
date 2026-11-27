#!/usr/bin/env python3
"""Plan, simulate, and time the opt-in 40 m CUDA horizon candidate."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import hashlib
import io
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace
import xml.etree.ElementTree as ET

from audit_lighting_accuracy import ROOT, publish
from lighting_audit_products import sunlight_metrics
from lighting_audit_reference import DirectReference
from lighting_candidate_traversal import NEAR_CROSSINGS, walk

import numpy as np

from lunarscout._numba_horizon.cuda_backend import CudaSession, _build_kernels
from lunarscout._numba_horizon.cuda_horizon_candidate import (
    BOUNDARY_REFINEMENT_STEPS, PREFIX_METRES, PREFIX_SAMPLE_LIMIT, PERIMETER_SAMPLE_LIMIT,
    CandidateCudaSession, build_direct_kernel, local_projection, observer_frames, projection_coefficients,
)
from lunarscout._numba_horizon.file_format import HorizonTileStore, PATCH_SIZE, read_horizon_tile
from lunarscout._numba_horizon.geometry import (
    DemGrid, GridConvergenceInput, ProjectionParameters, build_dem_segment_contexts,
    build_subpatch_segments_numba,
)
from lunarscout._numba_horizon.pipeline import enumerate_patches
from lunarscout._numba_horizon.pyramid import build_max_pyramid
from lunarscout._numba_horizon.lightmap_cpu import LightmapCpuSession
from lunarscout._numba_horizon.safe_haven_windows import FloodGrid, spice_vector_source
from lunarscout._numba_horizon.subpatch import interpolate_pixel_segment
from lunarscout.horizon import _pole_patch_origins, _run_horizon_pipeline
from lunarscout.products import _load_dem


def choose_tiles(manifest, per_stratum, seed):
    """Pick distinct audited patches with representation from each available stratum."""
    rng = np.random.default_rng(seed)
    picked = {}
    for stratum in manifest["manifest"]["populations"]:
        sites = [s for s in manifest["sites"] if s["group"] == "main" and s["stratum"] == stratum]
        count = 0
        for index in rng.permutation(len(sites)):
            site = sites[index]
            key = (site["column"] // PATCH_SIZE * PATCH_SIZE, site["row"] // PATCH_SIZE * PATCH_SIZE)
            if key not in picked:
                picked[key] = dict(tile_x=key[0], tile_y=key[1], site=site["index"], stratum=stratum)
                count += 1
                if count == per_stratum:
                    break
        if count != per_stratum:
            raise ValueError(f"Insufficient distinct audited tiles in {stratum}")
    return list(picked.values())


def own_pids():
    pids = {str(os.getpid())}
    status = Path("/proc/self/status")
    if status.is_file():
        for line in status.read_text().splitlines():
            if line.startswith("NSpid:"):
                pids.update(line.split()[1:])
                break
    return pids


def telemetry(stage):
    fields = "index,uuid,name,utilization.gpu,power.draw,pstate"
    lines = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                           check=True, capture_output=True, text=True).stdout
    rows = [dict(zip(fields.split(","), (v.strip() for v in row), strict=True))
            for row in csv.reader(io.StringIO(lines))]
    device = next(r for r in rows if r["index"] == "0")
    processes = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True).stdout
    pids = [row[1].strip() for row in csv.reader(io.StringIO(processes))
            if row and len(row) == 2 and row[0].strip() == device["uuid"]]
    report = dict(stage=stage, device=device, compute_pids=pids)
    utilization = float(device["utilization.gpu"])
    # The compute-only query omits display work such as the desktop compositor.
    if utilization > 0 and not pids:
        details = subprocess.run(["nvidia-smi", "-q", "-x", "-i", device["uuid"]],
                                 check=True, capture_output=True, text=True).stdout
        gpu = ET.fromstring(details).find("gpu")
        if gpu is None or gpu.findtext("uuid") != device["uuid"]:
            raise RuntimeError(f"GPU process telemetry is unavailable: {report}")
        report["graphics_pids"] = [
            entry.findtext("pid") for entry in gpu.findall("processes/process_info")
            if entry.findtext("type") == "G" and entry.findtext("pid")
        ]
    print(json.dumps(report), file=sys.stderr, flush=True)
    if not math.isfinite(float(device["power.draw"])) or not device["pstate"].startswith("P"):
        raise RuntimeError(f"GPU power or P-state is unavailable: {device}")
    ownerless_load = utilization > 0 and not (pids or report.get("graphics_pids"))
    if not math.isfinite(utilization) or set(pids) - own_pids() or ownerless_load:
        raise RuntimeError(f"GPU 0 is busy or telemetry is unavailable: {report}")
    return report


def smoke(cuda, *, simulator, precision):
    """Verify the same device kernels with tiny interior and perimeter launches."""
    projection = ProjectionParameters(1737400, -math.pi / 2, 0, 1, 0, 0)
    y, x = np.mgrid[:13, :15]
    inner = DemGrid(np.ascontiguousarray(3 * np.sin(x / 2) + .2 * y, dtype=np.float32),
                    np.array([72000, 20, 0, 25000, 0, -20], float), projection)
    y, x = np.mgrid[:64, :64]
    outer = DemGrid(np.ascontiguousarray(.05 * (x + y) + 2, dtype=np.float32),
                    np.array([71500, 20, 0, 25500, 0, -20], float), projection)
    dems = (inner, outer)
    contexts = build_dem_segment_contexts(dems, 1_000_000.0)
    pyramids = tuple(build_max_pyramid(d) for d in dems)
    kernel_api = cuda
    if simulator:
        def simulator_jit(*args, **options):
            options.pop("max_registers", None)
            return cuda.jit(*args, **options)
        kernel_api = SimpleNamespace(jit=simulator_jit, grid=None)
    suffix = _build_kernels(kernel_api, candidate=True)[-1]
    baseline = _build_kernels(kernel_api)[-1]
    local = precision == "local"
    direct = build_direct_kernel(kernel_api, perimeter_only=local)
    prefix = build_direct_kernel(kernel_api, local=True) if local else None
    angles = np.arange(8) * (2 * np.pi / 8)
    directions = np.column_stack((np.sin(angles), np.cos(angles)))
    direct_short = DirectReference(dems)
    direct_short.limits = np.minimum(direct_short.limits, PREFIX_METRES)
    direct_long = DirectReference(dems)
    maxima = {"direct_slope_delta": 0., "candidate_angle_delta_deg": 0.}

    def launch(kernel, *arrays):
        if simulator:
            # Production factories bind CUDA as a closure. The simulator's
            # global-module swap cannot see that closure, so drive its index
            # explicitly for the same Python implementations.
            from numba.cuda import libdevice
            fmaf = libdevice.fmaf
            try:
                # libdevice functions are NVVM stubs in the simulator.
                libdevice.fmaf = lambda a, b, c: np.float32(float(a) * float(b) + float(c))
                for i in range(32):
                    kernel_api.grid = lambda _dimensions, index=i: index
                    kernel.fn(*arrays)
            finally:
                libdevice.fmaf = fmaf
        else:
            kernel[1, 32](*arrays)
            cuda.synchronize()

    def transfer(values):
        return values if simulator else cuda.to_device(values)

    def results(values):
        return values.copy() if simulator else values.copy_to_host()

    for tile_x, tile_y, subpatch_size in ((5, 5, 2), (0, 5, 1)):
        output = transfer(np.full((4, 8), -np.inf, np.float32))
        base_output = transfer(np.full((4, 8), -np.inf, np.float32))
        start = transfer(np.empty((4, 8), np.float64))
        local_start = transfer(np.empty((4, 8), np.float32)) if local else None
        tile = (tile_x, tile_y, 2, 2)
        host_frames = observer_frames(inner, *tile)
        frames = transfer(host_frames)
        segments, _, _ = build_subpatch_segments_numba(
            dems, tile_column=tile_x, tile_row=tile_y, tile_width=2, azimuth_count=8,
            maximum_distance_m=1_000_000, observer_elevation_m=0, subpatch_size=subpatch_size,
            grid_convergence=GridConvergenceInput(0, 0, 0), parallel=False)
        device_segments = transfer(segments)
        primary = transfer(inner.elevation_m)
        azimuths = transfer(directions)
        local_azimuths = transfer(directions.astype(np.float32)) if local else None
        for i, context in enumerate(contexts):
            geometry = projection_coefficients(context.dem)
            terrain = transfer(context.dem.elevation_m)
            tile_args = (*map(np.int32, tile), np.int32(i))
            if local:
                coefficients, anchors = local_projection(geometry, host_frames, primary_tile=tile if i == 0 else None)
                launch(prefix, primary, terrain, transfer(coefficients), transfer(anchors), local_azimuths,
                       np.float32(projection.radius_m), np.float32(context.map_resolution_m),
                       np.float32(context.ray_limit_m), *tile_args, np.float32(0), output, local_start)
            if not local or tile_x == 0:
                launch(direct, primary, terrain, transfer(geometry), frames, azimuths,
                       np.float64(projection.radius_m), np.float64(context.map_resolution_m),
                       np.float64(context.ray_limit_m), *tile_args, np.float64(0), output, start)
            if i == 0 and tile_x == 0:
                # At this polar location the southward ray crosses the west grid edge.
                exit_m = results(local_start if local else start)[1, 4]
                expected = direct_short.trace(tile_y, 1, 0, .5, np.array([720], np.int32), prefix_only=True)
                if not 1 < expected[0, 5] < PREFIX_METRES:
                    raise RuntimeError("The smoke fixture failed to exercise a mid-prefix DEM handoff")
                np.testing.assert_allclose(exit_m, expected[0, 5], rtol=0, atol=.001)
        seeded = results(output)
        if subpatch_size == 2:
            np.testing.assert_array_equal(results(local_start if local else start), np.full((4, 8), PREFIX_METRES))
        for i, p in enumerate(pyramids):
            args = (device_segments, primary, transfer(pyramids[0].map_parameters),
                    transfer(p.level0), transfer(p.mips), transfer(p.levels), transfer(p.map_parameters),
                    transfer(p.projection_parameters), np.int32(tile_x), np.int32(tile_y),
                    np.int32(2), np.int32(2), np.int32(subpatch_size), np.int32(i), np.float32(0))
            launch(suffix, *args, output)
            launch(baseline, *args, base_output)
        actual = results(output)
        if not np.isfinite(actual).all() or not np.isfinite(results(base_output)).all():
            raise RuntimeError("The smoke fixture produced a non-finite horizon")
        for pixel in range(4):
            dy, dx = divmod(pixel, 2)
            col, row = tile_x + dx, tile_y + dy
            edge = col == 0
            model = direct_long if edge else direct_short
            expected = model.trace(row, col, 0, 2.0 if edge else .5,
                                   np.arange(8, dtype=np.int32) * 180, prefix_only=not edge)
            # The candidate keeps a slope, so compare unbounded direct angle
            # only within the reference's +/- 50 degree representable range.
            seed_degrees = np.clip(np.rad2deg(np.arctan(seeded[pixel])), -50, 50)
            np.testing.assert_allclose(seed_degrees, expected[:, 0], atol=2e-5, rtol=0)
            finite = np.isfinite(seeded[pixel]) & (np.abs(expected[:, 0]) < 50)
            slope_delta = np.abs(seeded[pixel, finite] - np.tan(np.deg2rad(expected[finite, 0])))
            maxima["direct_slope_delta"] = max(maxima["direct_slope_delta"], float(slope_delta.max(initial=0)))
            if edge:
                np.testing.assert_array_equal(actual[pixel], seeded[pixel])
                continue
            for az in range(8):
                z = inner.elevation_m[row, col]
                slope = seeded[pixel, az]
                for i, p in enumerate(pyramids):
                    if subpatch_size == 1:
                        # The production CUDA path uses an integer half
                        # subpatch shift. Size 1 selects the pixel's own fit.
                        segment = segments[az, (dy + 1) * 4 + dx + 1, i]
                    else:
                        segment = interpolate_pixel_segment(
                            segments, pyramids[0], p, tile_column=tile_x, tile_row=tile_y,
                            tile_width=2, subpatch_size=subpatch_size, pixel_column=dx, pixel_row=dy,
                            azimuth=az, pass_index=i)
                    slope, *_ = walk(segment, p.level0, p.mips, p.levels, z,
                                     np.float32(projection.radius_m), np.float32(20), i,
                                     slope, NEAR_CROSSINGS, np.float32(-1), np.float32(.04))
                delta = float(abs(np.rad2deg(np.arctan(actual[pixel, az])) - np.rad2deg(np.arctan(slope))))
                maxima["candidate_angle_delta_deg"] = max(maxima["candidate_angle_delta_deg"], delta)
                if delta >= .003:
                    raise RuntimeError(f"Fitted smoke check failed at row {row}, column {col}, bin {az}: {delta}°")
    return dict(rays=64, dem_passes=2, **maxima)


def sunlight_geometry(recorded):
    timing = recorded["time"]
    grid = FloodGrid(round(timing["step_hours"] * 60))
    first = grid.ceil_index(int(np.datetime64(timing["start"], "us").astype(np.int64)))
    timestamps = grid.times(np.arange(first, first + timing["steps"]))
    sun = spice_vector_source("sun")(timestamps)
    if hashlib.sha256(sun.tobytes()).hexdigest() != recorded["vectors_sha256"][0]:
        raise ValueError("Sun geometry disagrees with the accuracy audit")
    return sun, timing["step_hours"]


def spot_check(directory, checks, primary, sun, hours):
    """Compare generated tiles with the retained direct reference at the chosen pixels."""
    rows = []
    store = HorizonTileStore(directory)
    light = LightmapCpuSession()
    for tile, site, reference, reference_sun in checks:
        x, y = tile["tile_x"], tile["tile_y"]
        path = store.find_existing_path(y, x, 0.0)
        if path is None:
            raise ValueError(f"Missing benchmark tile ({x}, {y})")
        generated = read_horizon_tile(path)[site["row"] - y, site["column"] - x]
        err = np.abs(generated - reference)
        visible = light.pixel_series(primary, generated, sun, row=site["row"], column=site["column"], margin=False)
        rows.append(dict(site=site["index"], mean_abs_angle_deg=float(err.mean()),
                         max_abs_angle_deg=float(err.max()),
                         sunlight=sunlight_metrics(visible, reference_sun, hours, 1 - 1e-6)))
    return rows


def time_trials(manifest, audit, output, selected, precision):
    recorded = manifest["manifest"]["input"]
    inputs = recorded["files"][:-3]
    if len(inputs) != 2:
        raise ValueError("The benchmark uses the audit's primary and outer DEMs")
    paths = [Path(entry["path"]) for entry in inputs]
    for entry, path in zip(inputs, paths, strict=True):
        file = path.stat()
        if (file.st_size, file.st_mtime_ns) != (entry["size"], entry["mtime_ns"]):
            raise ValueError(f"DEM metadata differs from the accuracy audit: {path}")
    started = time.monotonic()
    dems = tuple(_load_dem(path)[0] for path in paths)
    load_seconds = time.monotonic() - started
    sun, hours = sunlight_geometry(recorded)
    light = LightmapCpuSession()
    sites = {site["index"]: site for site in manifest["sites"] if site["group"] == "main"}
    checks = []
    with np.load(audit.with_suffix(".npz")) as data:
        profiles = data["final"][:, :, 0]
        for tile in selected:
            index = tile["site"]
            site = sites[index]
            row, col = site["row"], site["column"]
            if (data["rows"][index], data["columns"][index]) != (row, col):
                raise ValueError("Audit manifest and profile order disagree")
            reference_sun = light.pixel_series(dems[0], profiles[index], sun, row=row, column=col, margin=False)
            checks.append((tile, site, profiles[index], reference_sun))
    tiles = {(p.tile_x, p.tile_y): p for p in enumerate_patches(dems[0].width, dems[0].height)}
    patches = [tiles[x["tile_x"], x["tile_y"]] for x in selected]
    records = []
    for paired_round, order in enumerate((("baseline", "candidate"), ("candidate", "baseline")), 1):
        for name in order:
            directory = output / f"{paired_round}-{name}"
            directory.mkdir()
            before = telemetry(f"before round {paired_round} {name}")
            started = time.monotonic()
            try:
                result = _run_horizon_pipeline(
                    dems, directory, observer_height_m=0, compress=True, overwrite=True,
                    progress_callback=None, cancellation_requested=None,
                    _benchmark_patches=patches, _benchmark_session_factory=(
                        None if name == "baseline" else lambda **kw: CandidateCudaSession(dems, precision=precision, **kw)),
                )
                wall_seconds = time.monotonic() - started
            finally:
                after = telemetry(f"after round {paired_round} {name}")
            if len(result.output_paths) != len(patches) or result.skipped_patches or result.failed_patches:
                raise RuntimeError("The trial did not generate every matched tile")
            record = asdict(result)
            record.pop("output_paths")
            record.pop("failed_patches")
            records.append(dict(round=paired_round, method=name,
                                wall_seconds=wall_seconds, setup_seconds=wall_seconds - result.wall_seconds,
                                pipeline=record, before=before, after=after,
                                output_bytes=sum(path.stat().st_size for path in result.output_paths),
                                lighting_spot_checks=spot_check(directory, checks, dems[0], sun, hours)))
            publish(output / "trials.json", dict(load_seconds=load_seconds, tiles=selected,
                                                 time=recorded["time"], trials=records))
    ratios = []
    steady_ratios = []
    for round_number in (1, 2):
        pair = {r["method"]: r for r in records if r["round"] == round_number}
        baseline, candidate = pair["baseline"], pair["candidate"]
        ratios.append(candidate["wall_seconds"] / baseline["wall_seconds"])
        steady_ratios.append(candidate["pipeline"]["wall_seconds"] / baseline["pipeline"]["wall_seconds"])
    publish(output / "summary.json", dict(precision=precision, paired_wall_ratios=ratios, median_ratio=statistics.median(ratios),
                                         paired_steady_ratios=steady_ratios, time=recorded["time"],
                                         passes_under_2x=all(r < 2 for r in ratios), trials=records,
                                         pole_special_tiles=len(_pole_patch_origins(dems[0], patches))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("plan", "simulate", "device-smoke", "benchmark"), default="plan")
    parser.add_argument("--audit", type=Path, default=ROOT / "docs/horizon-lighting-accuracy-audit")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device-smoke-result", type=Path)
    parser.add_argument("--tiles-per-stratum", type=int, choices=(1, 2), default=1)
    parser.add_argument("--precision", choices=("local", "double"), default="local")
    args = parser.parse_args()
    if args.stage != "plan" and args.output is None:
        parser.error("This stage requires a new --output path")
    if args.stage == "simulate":
        if os.environ.get("NUMBA_ENABLE_CUDASIM") != "1":
            parser.error("Set NUMBA_ENABLE_CUDASIM=1 for the CPU simulation")
        from numba import cuda
        result = smoke(cuda, simulator=True, precision=args.precision)
        if args.output.exists():
            raise FileExistsError(args.output)
        publish(args.output, dict(stage=args.stage, precision=args.precision, checks=result))
        return
    manifest = json.loads(args.audit.with_suffix(".json").read_text())
    selected = choose_tiles(manifest, args.tiles_per_stratum, seed=20261126)
    if len(selected) > 10:
        raise ValueError("The bounded benchmark supports at most ten matched tiles")
    plan = dict(precision=args.precision, tiles=selected, timed_rounds=2, full_tile_limit_per_invocation=4 * (len(selected) + 1),
                device_smoke_ray_limit=64, direct_prefix_sample_limit=PREFIX_SAMPLE_LIMIT,
                direct_perimeter_sample_limit=PERIMETER_SAMPLE_LIMIT,
                boundary_refinement_steps=BOUNDARY_REFINEMENT_STEPS)
    if args.stage == "plan":
        print(json.dumps(plan, indent=2))
        return
    if os.environ.get("LUNARSCOUT_REQUIRE_NUMBA_CUDA") != "1" or os.environ.get("NUMBA_ENABLE_CUDASIM") == "1":
        parser.error("A real run requires LUNARSCOUT_REQUIRE_NUMBA_CUDA=1 and the simulator disabled")
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in (None, "0"):
        parser.error("GPU telemetry must identify the same physical device as CUDA device 0")
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.stage == "benchmark" and args.device_smoke_result is None:
        parser.error("Run --stage device-smoke first and pass its report")
    before = telemetry(f"before {args.stage}")
    from lunarscout._cuda_runtime import import_numba_cuda
    _, cuda = import_numba_cuda()
    if cuda.get_current_device().uuid.lower() != before["device"]["uuid"].lower():
        raise RuntimeError("CUDA device UUID differs from the device measured by nvidia-smi")
    if args.stage == "device-smoke":
        try:
            checks = smoke(cuda, simulator=False, precision=args.precision)
        finally:
            after = telemetry("after device-smoke")
        publish(args.output, dict(stage=args.stage, precision=args.precision, before=before, after=after, checks=checks,
                                 source=source_hashes()))
        return
    previous = json.loads(args.device_smoke_result.read_text())
    if (previous.get("stage") != "device-smoke" or previous.get("checks", {}).get("rays") != 64
            or previous.get("precision") != args.precision
            or previous.get("source") != source_hashes()
            or previous["before"]["device"]["uuid"] != before["device"]["uuid"]):
        raise ValueError("Smoke result must come from this benchmark code and physical GPU")
    args.output.mkdir(parents=True)
    publish(args.output / "plan.json", dict(**plan, before=before, source=source_hashes()))
    time_trials(manifest, args.audit, args.output, selected, args.precision)


def source_hashes():
    paths = (Path(__file__), ROOT / "src/lunarscout/horizon.py",
             ROOT / "src/lunarscout/_numba_horizon/cuda_horizon_candidate.py",
             ROOT / "src/lunarscout/_numba_horizon/cuda_backend.py")
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


if __name__ == "__main__":
    main()

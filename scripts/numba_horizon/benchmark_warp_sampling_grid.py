#!/usr/bin/env python3
"""Compare warp sampling grids with production hierarchy culling."""
from __future__ import annotations

import argparse
import itertools
import json
import os
from pathlib import Path
import statistics

import numpy as np

from audit_lighting_accuracy import ROOT, publish
from benchmark_lighting_candidate_gpu import telemetry
from benchmark_warp_handoff import (
    AZIMUTHS, GROUPS, LAUNCHES_PER_ROUND, TIMING_ROUNDS, WARP, dense_reference, prepare,
)
from lunarscout._cuda_runtime import import_numba_cuda
from lunarscout._numba_horizon.cuda_backend import _build_kernels


METHODS = (
    ("adaptive_per_ray", False, False, 0),
    ("adaptive_shared", False, True, 0),
    ("one_pixel_per_ray", True, False, 1),
    ("one_pixel_shared", True, True, 1),
    ("half_pixel_per_ray", True, False, .5),
    ("half_pixel_shared", True, True, .5),
)
TRACE_DEPTH = 128
TRACE_WINDOWS = ((0, 1), (1, 8), (8, 32), (32, 64), (64, 128))


def make_kernel(cuda_runtime, regular_grid, trace_traversal):
    global cuda
    cuda = cuda_runtime
    march = _build_kernels(cuda_runtime, traversal_only=True, regular_grid=regular_grid,
                           trace_traversal=trace_traversal)

    @cuda.jit(device=True, inline=True)
    def interval(a, i, terrain, mips, levels, z, radius, resolution, best, start,
                 end, origin, spacing, exclusive, trace, trace_window):
        return march(a[i, 0], a[i, 1], a[i, 4], a[i, 5], a[i, 6], a[i, 7],
                     a[i, 8], a[i, 9], a[i, 10], a[i, 11], a[i, 12], a[i, 13],
                     a[i, 14], a[i, 15], a[i, 16], a[i, 17], terrain, mips, levels,
                     z, radius, resolution, 1, best, start, end, origin, spacing,
                     exclusive, trace, i, trace_window)

    @cuda.jit
    def run(segments, heights, seeds, handoffs, common, terrain, mips, levels,
            radius, resolution, spacing, shared, trace, out):
        i = cuda.grid(1)
        if i >= len(handoffs):
            return
        start, end = handoffs[i], segments[i, 13]
        origin = common[i // 32] if shared else start
        split = shared and origin > start and origin < end
        first = origin if split else start
        z = heights[i]
        value = interval(segments, i, terrain, mips, levels, z, radius, resolution,
                         seeds[i], first, end, origin, spacing, False, trace, True)
        if split:
            value = interval(segments, i, terrain, mips, levels, z, radius, resolution,
                             value, start, origin, origin, spacing, True, trace, False)
        out[i] = value
    return run


def gpu_suite(cuda, kernels, segments, heights, seeds, terrain, mips, levels, radius,
              resolution, rounds):
    handoffs = np.ascontiguousarray(segments[:, 12])
    common = handoffs.reshape(-1, WARP).max(axis=1)
    arguments = tuple(cuda.to_device(a) for a in
                      (segments, heights, seeds, handoffs, common, terrain, mips, levels))
    out = cuda.device_array(len(segments), dtype=np.float32)
    blocks = (len(segments) + 127) // 128
    empty_trace = (cuda.device_array((0, 0), np.float32),
                   cuda.device_array((0, 0), np.int32), cuda.device_array((0, 0), np.int32))

    def launch(method, traced=False, trace=None):
        _, regular, shared, multiplier = method
        spacing = np.float32(float(resolution) * multiplier * .001)
        kernels[regular, traced][blocks, 128](
            *arguments, radius, resolution, spacing, shared,
            empty_trace if trace is None else trace, out,
        )

    profiles, traces = {}, {}
    for method in METHODS:
        name = method[0]
        launch(method)
        profiles[name] = out.copy_to_host()
        if np.isnan(profiles[name]).any():
            raise RuntimeError(f"Traversal guard failed for {name}")
        shape = (len(segments), TRACE_DEPTH)
        trace = (cuda.to_device(np.full(shape, np.nan, np.float32)),
                 cuda.to_device(np.full(shape, -1, np.int32)),
                 cuda.to_device(np.zeros((len(segments), 4), np.int32)))
        launch(method, True, trace)
        if not np.array_equal(out.copy_to_host(), profiles[name]):
            raise RuntimeError(f"Instrumentation changed the result for {name}")
        traces[name] = tuple(a.copy_to_host() for a in trace)

    timings = {method[0]: [] for method in METHODS}
    if rounds:
        begin, end = cuda.event(timing=True), cuda.event(timing=True)
        for i in range(rounds):
            shift = i // 2
            ordered = METHODS[shift:] + METHODS[:shift]
            if i % 2:
                ordered = ordered[::-1]
            for method in ordered:
                begin.record()
                for _ in range(LAUNCHES_PER_ROUND):
                    launch(method)
                end.record()
                end.synchronize()
                timings[method[0]].append(begin.elapsed_time(end) / LAUNCHES_PER_ROUND)
    return profiles, traces, timings


def trace_summary(ranges, sectors, resolution):
    # Compare the same outer-loop iteration from each lane. Retain only full
    # warps so missing/finished lanes cannot artificially lower sector counts.
    sectors = sectors.reshape(-1, WARP, TRACE_DEPTH)
    ranges = ranges.reshape(-1, WARP, TRACE_DEPTH)
    result = []
    for lo, hi in TRACE_WINDOWS:
        addresses = sectors[:, :, lo:hi].transpose(0, 2, 1)
        full = (addresses >= 0).all(axis=-1)
        distances = ranges[:, :, lo:hi].transpose(0, 2, 1)[full]
        record = dict(iterations=[lo + 1, hi], full_warp_iterations=int(full.sum()))
        if distances.size:
            sorted_sectors = np.sort(addresses[full], axis=-1)
            sector_counts = 1 + (np.diff(sorted_sectors, axis=-1) != 0).sum(axis=-1)
            spread_metres = np.ptp(distances, axis=-1) * 1000
            record.update(
                mean_first_bound_sectors=float(sector_counts.mean()),
                median_range_spread_m=float(np.median(spread_metres)),
                # Allow for rounding a float32 range expressed in kilometres.
                fraction_within_one_pixel=float((spread_metres <= resolution + .1).mean()),
            )
        result.append(record)
    return result


def smoke(cuda, kernels):
    terrain = np.zeros((34, 96), np.float32)
    terrain[:, 3:5] = 100
    terrain[:, 22:24] = 200
    segments = np.zeros((32, 18), np.float32)
    segments[:, 0] = np.linspace(1, 12, len(segments))
    segments[:, 1] = np.arange(len(segments))
    segments[:, 4], segments[:, 15] = 50, 1
    segments[:, 12] = np.linspace(.010, .080, len(segments))
    segments[:, 13] = .65
    segments[0, 13] = .065
    segments[:, 14] = segments[:, 12]
    profiles, traces, _ = gpu_suite(
        cuda, kernels, segments, np.zeros(32, np.float32), np.full(32, -np.inf, np.float32),
        terrain, np.empty(0, np.float32), np.array([[0, 0, 96, 34]], np.int32),
        np.float32(1737400), np.float32(20), 0,
    )
    for name, regular, shared, multiplier in METHODS:
        values = profiles[name]
        if not np.isfinite(values).all() or values[0] <= 1 or values[-1] <= .1:
            raise RuntimeError(f"{name} missed the near-only or far ridge")
        ranges, _, work = traces[name]
        if not np.all(work[:, 0] >= work[:, 1] + work[:, 2]) or not np.any(work[:, 2]):
            raise RuntimeError(f"{name} did not report valid hierarchy work counts")
        if shared and not np.all(ranges[1:, 0] == segments[-1, 12]):
            raise RuntimeError(f"{name} did not start all long rays together")
        if regular:
            spacing = .020 * multiplier
            expected_origin = segments[-1, 12] if shared else segments[:, 12, None]
            grid_index = (ranges[:, 1:] - expected_origin) / spacing
            finite = grid_index[np.isfinite(grid_index)]
            if finite.size == 0 or np.max(np.abs(finite - np.rint(finite))) > .0001:
                raise RuntimeError(f"{name} left the grid after the initial sample")
    return {"rays": len(segments), "policies": list(profiles), "grid_and_ridges_checked": True}


def angle(profile):
    return np.degrees(np.arctan(profile.astype(float)))


def statistics_for(values, baseline, reference, check):
    error = np.abs(angle(values[check]) - reference)
    delta = np.abs(angle(values) - angle(baseline))
    return dict(mean_abs_error_deg=float(error.mean()), max_abs_error_deg=float(error.max()),
                rays_with_error_over_0_05_deg=int((error > .05).sum()),
                rays_changed_over_0_05_deg=int((delta > .05).sum()),
                max_change_deg=float(delta.max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("smoke", "measure"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warp-rows", type=int, choices=(1, 8), default=8)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    if os.environ.get("LUNARSCOUT_REQUIRE_NUMBA_CUDA") != "1" or os.environ.get("NUMBA_ENABLE_CUDASIM") == "1":
        parser.error("Real-device profiling requires explicit CUDA opt-in")
    before = telemetry(f"before warp grid {args.stage}")
    _, cuda = import_numba_cuda()
    if cuda.get_current_device().uuid.lower() != before["device"]["uuid"].lower():
        raise RuntimeError("CUDA selected a different device")
    report = {"before": before}
    try:
        kernels = {(g, t): make_kernel(cuda, g, t) for g, t in itertools.product((False, True), repeat=2)}
        report["smoke"] = smoke(cuda, kernels)
        if args.stage == "measure":
            audit = json.loads((ROOT / "docs/horizon-lighting-accuracy-audit.json").read_text())
            segments, z, seeds, groups, excluded, outer, radius, resolution = prepare(audit, args.warp_rows)
            if len(segments) > len(GROUPS) * len(AZIMUTHS) * WARP * args.warp_rows:
                raise ValueError("Exceeded the experiment ray budget")
            profiles, traces, timings = gpu_suite(cuda, kernels, segments, z, seeds, outer.level0,
                                                  outer.mips, outer.levels, radius, resolution, TIMING_ROUNDS)
            check = np.repeat([group["dense_reference_group"] for group in groups], WARP)
            dense = [angle(dense_reference(segments[check], z[check], seeds[check], outer.level0, radius,
                                           resolution, float(resolution) / divisor))
                     for divisor in (20_000, 40_000)]
            report.update(rays=len(segments), warps=len(groups), excluded_groups=excluded,
                          dense_reference_rays=int(check.sum()),
                          dense_reference_halving_max_deg=float(np.abs(dense[1] - dense[0]).max()),
                          trace_depth=TRACE_DEPTH, launches_per_timing=LAUNCHES_PER_ROUND, methods={})
            baseline = profiles["adaptive_per_ray"]
            for name, _, shared, _ in METHODS:
                ranges, sectors, work = traces[name]
                results = statistics_for(profiles[name], baseline, dense[1], check)
                results.update(times_ms=timings[name], median_ms=statistics.median(timings[name]),
                               paired_ratio_to_adaptive_per_ray=float(np.median(
                                   np.asarray(timings[name]) / timings["adaptive_per_ray"])),
                               trace=trace_summary(ranges, sectors, float(resolution)),
                               work=dict(zip(("iterations", "bilinear_lookups", "culled_blocks",
                                              "height_bound_queries"), map(int, work.sum(axis=0)), strict=True)))
                if shared:
                    same_grid = name.replace("_shared", "_per_ray")
                    results["paired_ratio_to_own_per_ray"] = float(np.median(
                        np.asarray(timings[name]) / timings[same_grid]))
                report["methods"][name] = results
                print(name, json.dumps(results), flush=True)
    finally:
        report["after"] = telemetry(f"after warp grid {args.stage}")
    publish(args.output, report)


if __name__ == "__main__":
    main()

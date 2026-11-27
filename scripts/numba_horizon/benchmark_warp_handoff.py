#!/usr/bin/env python3
"""Measure receiving-DEM march schedules on bounded, contiguous pixel groups."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import statistics
import time

import numpy as np
from numba import njit, prange

from audit_lighting_accuracy import ROOT, publish
from audit_lighting_target_rays import make_pyramid
from benchmark_lighting_candidate_gpu import telemetry
from experiment_lighting_candidates import projection_at
from lighting_audit_reference import projection_data
from lighting_candidate_traversal import BASELINE, inside, range_m, sample, slope, walk, xy
from lunarscout._cuda_runtime import import_numba_cuda
from lunarscout._numba_horizon.cuda_backend import _build_kernels
from lunarscout._numba_horizon.geometry import build_dem_segment_contexts, fit_ray_segment, vector_to_lat_lon
from lunarscout.products import _load_dem

POLICIES = ("per_ray", "far_first", "near_first")
GROUPS = ((0, 20320), (9635, 30304), (10880, 512), (16768, 0))
AZIMUTHS = range(0, 1440, 60)
WARP = 32
SUPPORT_PROBE_METRES = 250.0
TIMING_ROUNDS = 12
LAUNCHES_PER_ROUND = 4


def projected(coefficients, radius, ranges):
    numerator = coefficients[:2, 0] + ranges[..., None] * coefficients[:2, 1]
    denominator = np.hypot(radius, ranges) + coefficients[2, 0] + ranges * coefficients[2, 1]
    return numerator / denominator[..., None] + coefficients[3]


def coverage_end(coefficients, radius, start, stop, width, height):
    """Find the first tested exit; refine its bracket to below a millimetre."""
    if start > stop:
        return None

    def inside_bounds(ranges):
        pos = projected(coefficients, radius, np.asarray(ranges))
        return ((pos[..., 0] >= 0) & (pos[..., 0] < width)
                & (pos[..., 1] >= 0) & (pos[..., 1] < height))

    probe = np.r_[np.arange(start, stop, SUPPORT_PROBE_METRES), stop]
    outside = np.flatnonzero(~inside_bounds(probe))
    if not outside.size:
        return stop, stop
    first = int(outside[0])
    if first == 0:
        return None
    lo, hi = probe[first - 1:first + 1]
    for _ in range(24):
        mid = (lo + hi) / 2
        if inside_bounds(mid):
            lo = mid
        else:
            hi = mid
    return float(lo), float(hi)


def fit_interval(coefficients, observer, direction, radius, resolution, start, end):
    distances = np.linspace(start, end, 16)
    coordinates = projected(coefficients, radius, distances)
    directions = np.array([vector_to_lat_lon(observer + d * direction) for d in distances])
    samples = np.column_stack((distances, coordinates, directions))
    return fit_ray_segment(samples, resolution, observer, radius, start)


def fit_receiving_ray(contexts, projection, row, column, bin_index):
    z = float(contexts[0].dem.elevation_m[row, column])
    if not np.isfinite(z) or z <= -20000:
        return None
    observer, radius, basis = projection_at(contexts[0].dem, column, row, z)
    angle = bin_index * (2 * math.pi / 1440)
    direction = basis.T @ np.array([math.sin(angle), math.cos(angle), 0.0])
    # Match the local direction multiplied by the basis in fit_for_pixel.
    direction /= np.linalg.norm(direction)
    handoff = 1.0
    fits = []
    for context, matrix in zip(contexts, projection, strict=True):
        dem = context.dem
        coefficients = np.column_stack((matrix[:3] @ observer, matrix[:3] @ direction))
        coefficients = np.vstack((coefficients, matrix[3, :2]))
        bounds = coverage_end(coefficients, radius, handoff, context.ray_limit_m, dem.width, dem.height)
        if bounds is None and not fits:
            fits.append(None)  # Primary has no coverage at the first sample.
            continue
        if bounds is None:
            return None
        end_inside, next_start = bounds
        if end_inside - handoff < 1.0:
            return None
        fits.append(fit_interval(coefficients, observer, direction, radius,
                                 context.map_resolution_m, handoff, end_inside))
        handoff = next_start
    return fits[0], fits[1], np.float32(z)


def prepare(manifest, warp_rows):
    records = manifest["manifest"]["input"]["files"][:-3]
    for record in records:
        stat = Path(record["path"]).stat()
        if (stat.st_size, stat.st_mtime_ns) != (record["size"], record["mtime_ns"]):
            raise ValueError("DEM identity differs from the audit")
    dems = tuple(_load_dem(r["path"])[0] for r in records)
    if len(dems) != 2:
        raise ValueError("This bounded experiment uses two DEMs")
    contexts = build_dem_segment_contexts(dems, 1_000_000.0)
    projection = tuple(projection_data(d) for d in dems)
    pyramids = tuple(make_pyramid(d) for d in dems)
    groups, rows, excluded = [], [], []
    origins = [(row + offset, column) for row, column in GROUPS for offset in range(warp_rows)]
    for row, column in origins:
        for bin_index in AZIMUTHS:
            rays = [fit_receiving_ray(contexts, projection, row, column + i, bin_index) for i in range(WARP)]
            label = dict(row=row, column=column, azimuth_bin=bin_index,
                         dense_reference_group=(row, column) in GROUPS)
            if any(ray is None for ray in rays):
                excluded.append(label)
                continue
            groups.append(label)
            rows.extend(rays)
    if not rows:
        raise ValueError("No complete warp has outer coverage at the handoff")
    outgoing = np.asarray([r[1] for r in rows], np.float32)
    heights = np.asarray([r[2] for r in rows], np.float32)
    seeds = np.full(len(rows), -np.inf, np.float32)
    radius = np.float32(dems[0].projection.radius_m)
    primary, outer = pyramids
    for i, (seg, _, z) in enumerate(rows):
        if seg is not None:
            best, *_ = walk(seg, primary.level0, primary.mips, primary.levels, z, radius,
                            np.float32(contexts[0].map_resolution_m), 0, np.float32(-1e30),
                            BASELINE, np.float32(-1))
            seeds[i] = best
    return outgoing, heights, seeds, groups, excluded, outer, radius, np.float32(contexts[1].map_resolution_m)


@njit(parallel=True)
def dense_reference(segments, heights, initial, terrain, radius, resolution, spacing):
    maxima = initial.copy()
    for i in prange(len(segments)):
        segment = segments[i]
        start, end = segment[12], segment[13]
        steps = int(math.ceil((float(end) - float(start)) / spacing))
        for j in range(steps + 1):
            at = np.float32(min(float(end), float(start) + j * spacing))
            x, y = xy(segment, at)
            if not inside(terrain, x, y):
                break
            z = sample(terrain, x, y)
            if z > -20000:
                value = slope(range_m(segment, at, x, y, resolution), heights[i], radius, z)
                maxima[i] = max(maxima[i], value)
    return maxima


@njit(parallel=True)
def cpu_work(segments, heights, seeds, common_ranges, terrain, mips, levels, radius, resolution):
    work = np.zeros((len(segments), 3, 3), np.int64)
    for i in prange(len(segments)):
        s, end = segments[i, 12], segments[i, 13]
        common = min(end, max(s, common_ranges[i // 32]))
        for policy in range(3):
            best = seeds[i]
            for phase in range(2):
                if policy == 0 or common == s or common == end:
                    if phase == 1:
                        break
                    lo, hi = s, end
                elif (policy == 1 and phase == 0) or (policy == 2 and phase == 1):
                    lo, hi = common, end
                else:
                    lo, hi = s, common
                best, reads, samples, culls, _, _, _ = walk(
                    segments[i], terrain, mips, levels, heights[i], radius, resolution, 1,
                    best, BASELINE, np.float32(-1), lo, hi)
                work[i, policy, 0] += reads
                work[i, policy, 1] += samples
                work[i, policy, 2] += culls
    return work


def make_kernel(cuda):
    march = _build_kernels(cuda, traversal_only=True)

    @cuda.jit(device=True, inline=True)
    def interval(a, i, terrain, mips, levels, z, radius, resolution, best, start, end):
        return march(a[i, 0], a[i, 1], a[i, 4], a[i, 5], a[i, 6], a[i, 7],
                     a[i, 8], a[i, 9], a[i, 10], a[i, 11], a[i, 12], a[i, 13],
                     a[i, 14], a[i, 15], a[i, 16], a[i, 17], terrain, mips, levels,
                     z, radius, resolution, 1, best, start, end)

    @cuda.jit
    def run(segments, heights, seeds, handoffs, common_ranges, terrain, mips, levels,
            radius, resolution, policy, out):
        i = cuda.grid(1)
        if i >= len(handoffs):
            return
        start, end = handoffs[i], segments[i, 13]
        common = min(end, max(start, common_ranges[i // 32]))
        current = seeds[i]
        z = heights[i]
        if policy == 0:
            current = interval(segments, i, terrain, mips, levels, z, radius, resolution, current, start, end)
        else:
            if policy == 2 and common > start:
                current = interval(segments, i, terrain, mips, levels, z, radius, resolution, current, start, common)
            if common < end or common == start:
                current = interval(segments, i, terrain, mips, levels, z, radius, resolution, current, common, end)
            if policy == 1 and common > start:
                current = interval(segments, i, terrain, mips, levels, z, radius, resolution, current, start, common)
        out[i] = current
    return run


def start_sectors(segments, starts, width, height):
    """32-byte sectors for the containing-post load at a warp's first range."""
    counts = []
    for offset in range(0, len(segments), WARP):
        addresses = set()
        for i in range(offset, offset + WARP):
            x, y = xy(segments[i], starts[i])
            if 0 <= x < width and 0 <= y < height:
                addresses.add((int(y) * width + int(x)) // 8)
        counts.append(len(addresses))
    return counts


def run_suite(cuda, kernel, segments, heights, initial, terrain, mips, levels, radius, resolution, rounds):
    handoffs = np.ascontiguousarray(segments[:, 12])
    common = handoffs.reshape(-1, WARP).max(axis=1)
    output = cuda.device_array(len(handoffs), dtype=np.float32)
    arguments = tuple(cuda.to_device(a) for a in (segments, heights, initial, handoffs, common, terrain, mips, levels))
    blocks = (len(handoffs) + 127) // 128

    def launch(policy, timed=False):
        if timed:
            start, stop = cuda.event(timing=True), cuda.event(timing=True)
            start.record()
        count = LAUNCHES_PER_ROUND if timed else 1
        for _ in range(count):
            kernel[blocks, 128](*arguments, radius, resolution, np.int32(policy), output)
        if timed:
            stop.record()
            stop.synchronize()
            return start.elapsed_time(stop) / count
        cuda.synchronize()

    profiles = []
    for policy in range(3):
        launch(policy)
        result = output.copy_to_host()
        if np.isnan(result).any():
            raise RuntimeError(f"Traversal guard failed for {POLICIES[policy]}")
        profiles.append(result)
    timings = {name: [] for name in POLICIES}
    orders = ((0, 1, 2), (2, 1, 0), (1, 2, 0), (0, 2, 1), (2, 0, 1), (1, 0, 2))
    for i in range(rounds):
        order = orders[i % len(orders)]
        for policy in order:
            timings[POLICIES[policy]].append(launch(policy, timed=True))
    return profiles, timings, common


def smoke(cuda, kernel):
    # Two planar walls, one in the short interval and one in the far interval.
    # Their cross-sections are broad enough to be found regardless of phase.
    terrain = np.zeros((34, 96), np.float32)
    terrain[:, 3:5] = 100
    terrain[:, 22:24] = 200
    segments = np.zeros((32, 18), np.float32)
    segments[:, 0] = np.linspace(1, 12, len(segments))
    segments[:, 1] = np.arange(len(segments))
    segments[:, 4], segments[:, 15] = 50, 1
    segments[:, 12] = np.linspace(.010, .080, len(segments))
    segments[:, 13] = .65
    segments[0, 13] = .065  # Ends inside the near interval.
    segments[:, 14] = segments[:, 12]
    heights = np.zeros(len(segments), np.float32)
    initial = np.full(len(segments), -np.inf, np.float32)
    levels = np.array([[0, 0, 96, 34]], np.int32)
    profiles, _, _ = run_suite(cuda, kernel, segments, heights, initial, terrain,
                               np.empty(0, np.float32), levels, np.float32(1737400), np.float32(20), 0)
    for result in profiles:
        if not np.isfinite(result).all() or result[0] <= 1 or result[-1] <= .1:
            raise RuntimeError("Interval smoke test missed the near-only or far ridge")
    return {"rays": len(segments), "all_schedules_finite": True, "near_only_ray_recovered": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["smoke", "measure"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warp-rows", type=int, choices=(1, 8), default=1,
                        help="Use one or eight adjacent warp origins per site")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    if os.environ.get("LUNARSCOUT_REQUIRE_NUMBA_CUDA") != "1" or os.environ.get("NUMBA_ENABLE_CUDASIM") == "1":
        parser.error("Real-device profiling requires explicit CUDA opt-in")
    before = telemetry(f"before warp handoff {args.stage}")
    _, cuda = import_numba_cuda()
    if cuda.get_current_device().uuid.lower() != before["device"]["uuid"].lower():
        raise RuntimeError("CUDA selected a different device")
    t = time.monotonic()
    try:
        kernel = make_kernel(cuda)
        report = {"before": before, "smoke": smoke(cuda, kernel)}
        if args.stage == "measure":
            audit = json.loads((ROOT / "docs/horizon-lighting-accuracy-audit.json").read_text())
            a, z, seed, groups, excluded, outer, radius, res = prepare(audit, args.warp_rows)
            if len(a) > len(GROUPS) * len(AZIMUTHS) * WARP * args.warp_rows:
                raise ValueError("Exceeded the experiment ray budget")
            profile, times, common = run_suite(cuda, kernel, a, z, seed, outer.level0,
                                                outer.mips, outer.levels, radius, res, TIMING_ROUNDS)
            counts = cpu_work(a, z, seed, common, outer.level0, outer.mips, outer.levels, radius, res)
            expanded = np.repeat(common, WARP)
            actual = a[:, 12]
            h, w = outer.level0.shape
            sectors_actual = start_sectors(a, actual, w, h)
            sectors_common = start_sectors(a, np.minimum(expanded, a[:, 13]), w, h)
            check = np.repeat([g["dense_reference_group"] for g in groups], WARP)
            with np.errstate(invalid="ignore"):
                reference = dense_reference(a[check], z[check], seed[check], outer.level0,
                                            radius, res, float(res) / 20_000)
                finer = dense_reference(a[check], z[check], seed[check], outer.level0,
                                        radius, res, float(res) / 40_000)
            angle = lambda values: np.degrees(np.arctan(values.astype(float)))
            ref, half = angle(reference), angle(finer)
            report.update(rays=len(a), dense_reference_rays=int(check.sum()), groups=groups,
                          excluded_groups=excluded, warp_rows=args.warp_rows,
                          launches_per_timing=LAUNCHES_PER_ROUND,
                          per_warp_spread_m=(np.ptp(actual.reshape(-1, WARP), axis=1)*1000).tolist(),
                          per_warp_first_post_sectors={"per_ray": sectors_actual, "shared": sectors_common},
                          dense_reference_halving_max_deg=float(np.abs(ref-half).max()), methods={})
            for i, (name, values) in enumerate(zip(POLICIES, profile, strict=True)):
                error = angle(values[check])-half
                change = np.abs(angle(values)-angle(profile[0]))
                outlier = int(np.argmax(change))
                data = dict(samples_ms=times[name], median_ms=statistics.median(times[name]),
                            mean_abs_error_deg=float(np.abs(error).mean()),
                            max_abs_error_deg=float(np.abs(error).max()),
                            rays_with_error_over_0_05_deg=int((np.abs(error) > .05).sum()),
                            rays_changed_over_0_05_deg=int((change > .05).sum()),
                            max_change_from_per_ray_deg=float(change[outlier]),
                            cpu_logical_reads_samples_culls=counts[:, i].sum(axis=0).tolist(),
                            worst_change_location=dict(**groups[outlier // WARP], lane=outlier % WARP))
                report["methods"][name] = data
                print(name, json.dumps(data), flush=True)
        report["stage"] = args.stage
    finally:
        after = telemetry(f"after warp handoff {args.stage}")
    report["after"] = after
    report["elapsed_seconds"] = time.monotonic() - t
    publish(args.output, report)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Diagnose production fitted geometry and traversal on the targeted audit rays."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path

from audit_lighting_accuracy import publish
import numpy as np

from lunarscout._numba_horizon.geometry import (
    azimuth_direction, build_dem_segment_contexts, build_ray_samples, build_subpatch_centers,
    enu_to_moon_matrix, fit_ray_segment, inverse_stereographic, lat_lon_to_vector,
    segment_center_terrain,
)
from lunarscout._numba_horizon.hierarchy import traverse_hierarchy, traversal_counters
from lunarscout._numba_horizon.kernel_math import interpolation_selection, sample_bilinear
from lunarscout._numba_horizon.lightmap_cpu import LightmapCpuSession
from lunarscout._numba_horizon.pyramid import _level_layout, _pyramid_arrays
from lunarscout._numba_horizon.safe_haven_windows import FloodGrid, spice_vector_source
from lunarscout._numba_horizon.subpatch import interpolate_pixel_segment
from lunarscout.products import _load_dem


def make_pyramid(dem):
    """Factor-four max pyramid, using stripes to bound the temporary copies."""
    levels, count = _level_layout(dem)
    mips = np.empty(count, dtype=np.float32)
    source = dem.elevation_m
    for _, offset, cols, rows in levels[1:]:
        destination = mips[offset:offset + cols * rows].reshape(rows, cols)
        for first in range(0, rows, 64):
            stop = min(first + 64, rows)
            stripe = source[first * 4:stop * 4]
            padded = np.full(((stop - first) * 4, cols * 4), -32000.0, dtype=np.float32)
            padded[:len(stripe), :stripe.shape[1]] = np.where(
                np.isfinite(stripe) & (stripe > -20000), stripe, -32000)
            destination[first:stop] = padded.reshape(stop - first, 4, cols, 4).max(axis=(1, 3))
        source = destination
    return _pyramid_arrays(dem, mips, levels)


def fitted_segments(dems, pyramids, row, col, azimuth):
    tile_row, tile_column = row // 128 * 128, col // 128 * 128
    size = 8
    primary = dems[0]
    centers = build_subpatch_centers(tile_column=tile_column, tile_row=tile_row, tile_width=128,
                                    subpatch_size=size, primary_width=primary.width,
                                    primary_height=primary.height)
    indices = interpolation_selection(col - tile_column, row - tile_row, 128, size)[:4]
    values = np.zeros((1, len(centers), len(dems), 18), np.float32)
    for index in indices:
        center = centers[index]
        x, y = center.segment_center_column, center.segment_center_row
        latitude, longitude = inverse_stereographic(*primary.pixel_to_crs(x, y), primary.projection)
        z = segment_center_terrain(primary, min(x, primary.width - 1.001), min(y, primary.height - 1.001))
        radius = primary.projection.radius_m + z
        observer = lat_lon_to_vector(latitude, longitude, radius)
        direction = azimuth_direction(enu_to_moon_matrix(latitude, longitude), azimuth * np.pi / 720)
        start = 1.0
        for dem_index, context in enumerate(build_dem_segment_contexts(dems, 1_000_000.0)):
            samples = build_ray_samples(observer, direction, start, context.ray_limit_m, context.dem)
            values[0, index, dem_index] = fit_ray_segment(samples, context.map_resolution_m, observer, radius, start)
            if len(samples):
                start = min(context.ray_limit_m, samples[-1, 0])
    return [
        interpolate_pixel_segment(values, pyramids[0], pyramid,
                                  tile_column=tile_column, tile_row=tile_row, tile_width=128,
                                  subpatch_size=size, pixel_column=col - tile_column, pixel_row=row - tile_row,
                                  azimuth=0, pass_index=i)
        for i, pyramid in enumerate(pyramids)
    ]


def dense_peak(segment, dem, observer, step_m):
    start, end = max(float(segment[12]), .001), float(segment[13])
    if end < start:
        return -np.inf, None, None, 0
    count = max(1, int(math.ceil((end - start) * 1000 / step_m)))
    parameter = np.linspace(start, end, count + 1)
    delta = parameter - segment[12]
    x = np.polynomial.polynomial.polyval(delta, np.r_[segment[0], segment[4:8]])
    y = np.polynomial.polynomial.polyval(delta, np.r_[segment[1], segment[8:12]])
    inside = (x >= 0) & (x < dem.width - 1) & (y >= 0) & (y < dem.height - 1)
    stop = np.flatnonzero(~inside)[0] if not inside.all() else len(inside)
    if stop == 0:
        return -np.inf, None, None, 0
    x, y, parameter = x[:stop], y[:stop], parameter[:stop]
    ix, iy = x.astype(int), y.astype(int)
    offsets_x, offsets_y = x - ix, y - iy
    a, b = dem.elevation_m[iy, ix].astype(float), dem.elevation_m[iy, ix + 1].astype(float)
    c, d = dem.elevation_m[iy + 1, ix].astype(float), dem.elevation_m[iy + 1, ix + 1].astype(float)
    top, bottom = a + offsets_x * (b - a), c + offsets_x * (d - c)
    height = top + offsets_y * (bottom - top)
    planar = np.hypot(x - segment[0], y - segment[1]) * dem.map_resolution_m
    distance = np.where(parameter < .5, 1000 * parameter, 1000 * segment[14] +
                        np.polynomial.polynomial.polyval(planar, np.r_[0.0, segment[15:18]]))
    radius = dem.projection.radius_m + observer
    scale = (dem.projection.radius_m + height) / radius
    drop = 0.5 * distance**2 / radius
    slopes = (height - observer - drop * scale) / (distance * scale * np.sqrt(1 - (distance / (2 * radius))**2))
    valid = (np.minimum.reduce([a, b, c, d]) > -20000) & np.isfinite(slopes) & (distance > 0)
    if not valid.any():
        return -np.inf, None, None, stop
    winner = np.argmax(np.where(valid, slopes, -np.inf))
    return float(slopes[winner]), float(parameter[winner] * 1000), float(distance[winner]), stop


def target_diagnostic(dems, pyramids, site, compare_stepping=False):
    row, col = site["row"], site["column"]
    target = site["horizon"]["target"]
    segments = fitted_segments(dems, pyramids, row, col, target["bin"])
    observer = float(sample_bilinear(dems[0].elevation_m, col, row))
    current = -np.inf
    passes = []
    for index, (dem, pyramid, segment) in enumerate(zip(dems, pyramids, segments, strict=True)):
        trace = traverse_hierarchy(segment, pyramid, observer_z_m=observer, radius_m=dem.projection.radius_m,
                                   map_resolution_m=dem.map_resolution_m, pass_index=index, initial_slope=current)
        current = float(trace.maximum_slope)
        dense = []
        spacings = (1.0, .5, .25, .125, .0625) if compare_stepping and index == 0 else (1.0, .5, .25)
        for step in spacings:
            if step < .25 and dense[-1]["angle_deg"] is None:
                break
            slope, parameter, distance, samples = dense_peak(segment, dem, observer, step)
            dense.append(dict(step_m=step, angle_deg=math.degrees(math.atan(slope)) if samples and
                              math.isfinite(slope) else None, parameter_m=parameter,
                              range_m=distance, samples=int(samples)))
        peak = dense[-1]["parameter_m"]
        action = None
        actual_reads = 0
        for entry in trace.values:
            if np.isfinite(entry[7]):
                level, x, y = (int(n) for n in entry[2:5])
                _, _, cols, rows = pyramid.levels[level]
                actual_reads += min(2, cols - x) * min(2, rows - y)
            if peak is not None and entry[11] > 0 and entry[0] * 1000 <= peak < (entry[0] + entry[10]) * 1000:
                action = int(entry[11])
        counts = traversal_counters(trace.values)
        passes.append(dict(segment=segment.tolist(), start_m=float(segment[12] * 1000),
                           end_m=float(segment[13] * 1000),
                           baseline_running_deg=math.degrees(math.atan(current)) if math.isfinite(current) else None,
                           dense=dense, traversal=asdict(counts),
                           total_logical_reads=int(actual_reads + 4 * counts.level0_samples),
                           action_covering_dense_peak=action))
    result = dict(row=row, column=col, bin=target["bin"], stored_deg=target["production_deg"],
                  direct_deg=target["final"][0], production_observer_z_m=observer,
                  fitted_passes=passes)
    if compare_stepping:
        from lighting_candidate_traversal import ADAPTIVE_TERMINAL, BASELINE, TERMINAL, xy, range_m, walk

        comparisons = {}
        for name, policy in (("baseline", BASELINE), ("terminal", TERMINAL),
                             ("adaptive_terminal", ADAPTIVE_TERMINAL)):
            running = np.float32(-1e30)
            limiting_pass = limiting_range = None
            work = []
            for i, (segment, dem, pyramid) in enumerate(zip(segments, dems, pyramids, strict=True)):
                resolution = np.float32(dem.map_resolution_m)
                angle_slope, reads, samples, culls, peak, _, finished = walk(
                    segment, dem.elevation_m, pyramid.mips, pyramid.levels, np.float32(observer),
                    np.float32(dem.projection.radius_m), resolution, i, running, policy, np.float32(-1))
                if peak >= 0:
                    x, y = xy(segment, peak)
                    limiting_pass = i
                    limiting_range = float(range_m(segment, peak, x, y, resolution))
                running = angle_slope
                work.append(dict(logical_reads=reads, samples=samples, culls=culls,
                                 reached_segment_end=bool(finished)))
            angle = math.degrees(math.atan(running))
            comparisons[name] = dict(angle_deg=angle, error_vs_direct_deg=angle - result["direct_deg"],
                                     limiting_pass=limiting_pass, limiting_range_m=limiting_range,
                                     per_pass=work)
        result["stepping_comparison"] = comparisons
        result["planned_handoff_gaps_m"] = [
            outer["start_m"] - inner["end_m"] for inner, outer in zip(passes, passes[1:])
        ]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot_report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compare-stepping", action="store_true")
    args = parser.parse_args()
    pilot = json.loads(args.pilot_report.read_text())
    # The manifest begins with the primary and outer DEMs, followed by the two products and store manifest.
    paths = [entry["path"] for entry in pilot["input"]["files"][:-3]]
    dems = [_load_dem(path)[0] for path in paths]
    pyramids = [make_pyramid(dem) for dem in dems]
    time_grid = pilot["input"]["time"]
    grid = FloodGrid(round(time_grid["step_hours"] * 60))
    first = grid.ceil_index(int(np.datetime64(time_grid["start"], "us").astype(np.int64)))
    timestamps = grid.times(np.arange(first, first + time_grid["steps"]))
    session = LightmapCpuSession()
    sun, earth = [spice_vector_source(body)(timestamps) for body in ("sun", "earth")]
    earth_clearance = pilot["input"]["thresholds"][2]
    diagnostics = []
    for site in pilot["targets"]:
        diagnostic = target_diagnostic(dems, pyramids, site, compare_stepping=args.compare_stepping)
        row, col = site["row"], site["column"]
        with np.load(args.pilot_report.parent / f"target-{site['index']:04d}.npz") as evidence:
            production = evidence["production_horizon"]
        hybrid = production.copy()
        hybrid[diagnostic["bin"]] = diagnostic["direct_deg"]
        solar = [session.pixel_series(dems[0], h, sun, row=row, column=col, margin=False)
                 for h in (production, hybrid)]
        visible = [session.pixel_series(dems[0], h, earth, row=row, column=col, margin=True) >= earth_clearance
                   for h in (production, hybrid)]
        diagnostic["single_bin_impact"] = dict(
            solar_steps_changed=int((solar[0] != solar[1]).sum()),
            solar_steps_over_5pp=int((np.abs(solar[0] - solar[1]) > 0.05).sum()),
            earth_steps_changed=int((visible[0] != visible[1]).sum()),
        )
        diagnostics.append(diagnostic)
        print(diagnostic["row"], diagnostic["column"], diagnostic["bin"], flush=True)
    publish(args.output, diagnostics)


if __name__ == "__main__":
    main()

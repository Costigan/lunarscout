#!/usr/bin/env python3
"""CPU replay of horizon candidates on the saved south-polar probability sample."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

from audit_lighting_accuracy import ROOT, digest, publish
from audit_lighting_target_rays import dense_peak, make_pyramid
from lighting_audit_products import sunlight_metrics
from lighting_audit_reference import DirectReference
from lighting_audit_sampling import weighted_ratios
from lighting_candidate_traversal import (
    BASELINE, CELL_CROSSINGS, NEAR_CAP, NEAR_CAP_TERMINAL, NEAR_CROSSINGS, NEAR_CROSSINGS_EXTENDED,
    NEAR_CROSSINGS_QUARTER, TERMINAL, replay,
)
import numpy as np
from numba import njit

from lunarscout._numba_horizon.file_format import _ELEVATION_SCALE, _SHORT_SCALE
from lunarscout._numba_horizon.geometry import (
    build_dem_segment_contexts, enu_to_moon_matrix, inverse_stereographic, lat_lon_to_vector,
    segment_center_terrain,
)
from lunarscout._numba_horizon.geometry_numba import generate_segments_parallel
from lunarscout._numba_horizon.kernel_math import clamp_subpatch_center, interpolation_selection
from lunarscout._numba_horizon.lightmap_cpu import LightmapCpuSession
from lunarscout._numba_horizon.safe_haven_windows import FloodGrid, spice_vector_source
from lunarscout.horizon import _pole_patch_origins
from lunarscout.products import _load_dem

POLICIES = {
    "cpu_baseline": BASELINE,
    "near_cap_2km": NEAR_CAP,
    "near_crossings_2km": NEAR_CROSSINGS,
    "near_crossings_quarter_step": NEAR_CROSSINGS_QUARTER,
    "crossings_to_5km": NEAR_CROSSINGS_EXTENDED,
    "terminal_tail": TERMINAL,
    "near_cap_plus_terminal": NEAR_CAP_TERMINAL,
    "crossings_all_ranges": CELL_CROSSINGS,
}
BINS = np.arange(1440, dtype=np.int32)
OPERATING = 1 - 1e-6


def proj(dem):
    p = dem.projection
    return np.asarray([p.radius_m, p.latitude_origin_rad, p.longitude_origin_rad,
                       p.scale, p.false_easting_m, p.false_northing_m])


def projection_at(dem, x, y, terrain):
    latitude, longitude = inverse_stereographic(*dem.pixel_to_crs(x, y), dem.projection)
    radius = dem.projection.radius_m + terrain
    return lat_lon_to_vector(latitude, longitude, radius), radius, enu_to_moon_matrix(latitude, longitude)


def fit_for_pixel(contexts, row, col, bins, exact_pixel=False):
    primary = contexts[0].dem
    tile_x, tile_y = col // 128 * 128, row // 128 * 128
    if exact_pixel:
        centers = np.array([[col, row]])
    else:
        from types import SimpleNamespace
        width, height = min(128, primary.width - tile_x), min(128, primary.height - tile_y)
        patch = SimpleNamespace(tile_x=tile_x, tile_y=tile_y, width=width, height=height)
        size = 1 if _pole_patch_origins(primary, [patch]) else 8
        left, _, _, _, tx, ty = interpolation_selection(col - tile_x, row - tile_y, 128, size)
        top, left = divmod(left, 128 // size + 2)
        x0 = tile_x + (left - 1) * size + size // 2
        y0 = tile_y + (top - 1) * size + size // 2
        centers = np.array([(clamp_subpatch_center(x, primary.width, size),
                             clamp_subpatch_center(y, primary.height, size))
                            for y in (y0, y0 + size) for x in (x0, x0 + size)])
    azimuth = bins.astype(np.float64) * (2 * np.pi / 1440)
    angle = np.pi / 2 - azimuth
    local = np.column_stack((np.cos(angle), np.sin(angle), np.zeros(len(bins))))
    observers, radii, directions = [], [], []
    for x, y in centers:
        z = float(primary.elevation_m[row, col]) if exact_pixel else segment_center_terrain(
            primary, min(x, primary.width - 1.001), min(y, primary.height - 1.001))
        observer, radius, rotation = projection_at(primary, x, y, z)
        observers.append(observer)
        radii.append(radius)
        direction = local @ rotation
        directions.append(direction / np.linalg.norm(direction, axis=1, keepdims=True))
    observers = np.repeat(observers, len(bins), axis=0)
    radii = np.repeat(radii, len(bins))
    directions = np.concatenate(directions)
    starts = np.ones(len(radii))
    segments = np.empty((len(bins), len(contexts), 18), np.float32)
    for i, context in enumerate(contexts):
        dem = context.dem
        fitted = generate_segments_parallel(
            dem.elevation_m, dem.geo_transform, proj(dem), observers, directions, starts,
            np.full(len(starts), context.ray_limit_m), context.map_resolution_m, radii)
        starts = np.minimum(context.ray_limit_m, fitted[:, 13].astype(np.float64) * 1000)
        if exact_pixel:
            segments[:, i] = fitted
        else:
            values = fitted.reshape(4, len(bins), 18)
            ratio = np.float32(primary.map_resolution_m / context.map_resolution_m)
            shifts = (np.array([col, row]) - centers).astype(np.float32) * ratio
            values[:, :, :2] += shifts[:, None]
            values[:, :, 2:4] += shifts[:, None]
            top = values[0] + (values[1] - values[0]) * tx
            bottom = values[2] + (values[3] - values[2]) * tx
            segments[:, i] = top + (bottom - top) * ty
    return segments


@njit
def quantized(profile):
    result = np.empty_like(profile)
    previous = 0
    for i in range(len(profile)):
        scaled = np.float32(min(50, max(-50, profile[i]))) * _SHORT_SCALE
        target = int(np.floor(scaled + .5) if scaled >= 0 else np.ceil(scaled - .5))
        target = min(32767, max(-32767, target))
        previous = target if i == 0 else previous + min(16383, max(-16384, target - previous))
        result[i] = np.float32(previous) * _ELEVATION_SCALE
    return result


def sensitive(fraction, reference):
    dark, ref_dark = fraction == 0, reference == 0
    full, ref_full = fraction >= OPERATING, reference >= OPERATING
    return ((~dark & ~full) | (~ref_dark & ~ref_full) |
            (dark & ref_full) | (ref_dark & full))


def direct_sample_count(trace, resolutions, spacing):
    end, begin = trace[:, 5::3], trace[:, 4::3]
    near_span = np.maximum(0, np.minimum(end, 5000) - begin)
    far_span = np.maximum(0, end - np.maximum(begin, 5000))
    supported = trace[:, 6::3] != 0
    return int(np.sum(np.where(supported, 2 + near_span / (.05 * spacing * resolutions)
                               + far_span / (.25 * spacing * resolutions), 0)))


class Experiment:
    def __init__(self, manifest, evidence, group="main"):
        self.data = evidence
        self.sites = [s for s in manifest["sites"] if s["group"] == group]
        recorded = manifest["manifest"]["input"]
        self.contexts = build_dem_segment_contexts(
            [_load_dem(f["path"])[0] for f in recorded["files"][:-3]], 1_000_000.0)
        self.dems = tuple(c.dem for c in self.contexts)
        self.terrain = tuple(d.elevation_m for d in self.dems)
        pyramids = [make_pyramid(d) for d in self.dems]
        self.mips = tuple(p.mips for p in pyramids)
        self.levels = tuple(p.levels for p in pyramids)
        self.primary = self.dems[0]
        self.radius = np.float32(self.primary.projection.radius_m)
        self.resolutions = np.asarray([d.map_resolution_m for d in self.dems], np.float32)
        self.reference = DirectReference(self.dems)
        self.prefix_models = {}
        for limit in (40, 100, 2000):
            reference = DirectReference(self.dems)
            reference.limits = np.minimum(reference.limits, limit)
            self.prefix_models[limit] = reference
        timing = recorded["time"]
        self.hours = timing["step_hours"]
        grid = FloodGrid(round(self.hours * 60))
        first = grid.ceil_index(int(np.datetime64(timing["start"], "us").astype(np.int64)))
        self.timestamps = grid.times(np.arange(first, first + timing["steps"]))
        self.sun = spice_vector_source("sun")(self.timestamps)
        if hashlib.sha256(self.sun.tobytes()).hexdigest() != recorded["vectors_sha256"][0]:
            raise ValueError("Sun geometry disagrees with the audit")
        self.light = LightmapCpuSession()

    def fractions(self, site, profile, vectors=None):
        return self.light.pixel_series(
            self.primary, profile, self.sun if vectors is None else vectors,
            row=site["row"], column=site["column"], margin=False)

    def prefix_profile(self, row, col, segments, meters, policy):
        prefix = self.prefix_models[meters].trace(row, col, 0, .5, prefix_only=True)
        initial = np.where(prefix[:, 2] < 0, -1e30, np.tan(np.deg2rad(prefix[:, 0]))).astype(np.float32)
        suffix, suffix_work = replay(
            segments, self.terrain, self.mips, self.levels, self.primary.elevation_m[row, col],
            self.radius, self.resolutions, np.array([policy]), initial, np.float32(meters / 1000))
        samples = direct_sample_count(prefix, self.resolutions, .5)
        return quantized(suffix[0]), (suffix_work[0].sum(axis=0) + (4 * samples, samples, 0)).tolist()

    def compare_site(self, index):
        site = self.sites[index]
        row, col = site["row"], site["column"]
        if (row, col) != (self.data["rows"][index], self.data["columns"][index]):
            raise ValueError("Audit manifest and profile order disagree")
        stored = self.data["production_horizon"][index]
        reference = self.data["final"][index, :, 0].copy()
        z = self.primary.elevation_m[row, col]
        ref_sun = self.fractions(site, reference)
        base_sun = self.fractions(site, stored)
        original = sensitive(base_sun, ref_sun)
        start = time.monotonic()
        segments = fit_for_pixel(self.contexts, row, col, BINS)
        fit_seconds = time.monotonic() - start
        angles, work = replay(segments, self.terrain, self.mips, self.levels, z,
                              self.radius, self.resolutions, np.array(list(POLICIES.values())))
        profiles = {name: quantized(a) for name, a in zip(POLICIES, angles, strict=True)}
        counts = {name: w.sum(axis=0).tolist() for name, w in zip(POLICIES, work, strict=True)}
        exact_segments = fit_for_pixel(self.contexts, row, col, BINS, exact_pixel=True)
        pixel_angles, pixel_work = replay(exact_segments, self.terrain, self.mips, self.levels, z,
                                         self.radius, self.resolutions, np.array([BASELINE, NEAR_CAP_TERMINAL]))
        for i, name in enumerate(("pixel_fit", "pixel_fit_plus_refinement")):
            profiles[name] = quantized(pixel_angles[i])
            counts[name] = pixel_work[i].sum(axis=0).tolist()
        for name, limit, policy in (
            ("direct_prefix_40m_crossings", 40, NEAR_CROSSINGS),
            ("direct_prefix_100m_crossings", 100, NEAR_CROSSINGS),
            ("direct_prefix_2km", 2000, BASELINE),
        ):
            profiles[name], counts[name] = self.prefix_profile(row, col, segments, limit, policy)
        edge = row in (0, self.primary.height - 1) or col in (0, self.primary.width - 1)
        edge_trace = self.reference.trace(row, col, 0, 2.0) if edge else None
        fallback = quantized(edge_trace[:, 0].astype(np.float32)) if edge else None
        profiles["direct_edge_fallback"] = fallback if edge else stored
        edge_combinations = ("near_crossings_2km", "near_crossings_quarter_step", "direct_prefix_2km",
                             "direct_prefix_40m_crossings", "direct_prefix_100m_crossings")
        for candidate in edge_combinations:
            profiles[candidate + "_and_edge"] = fallback if edge else profiles[candidate]
        # Counting direct reads gives an approximate CPU work measure across two different loop types.
        edge_samples_estimate = direct_sample_count(edge_trace, self.resolutions, 2) if edge else 0
        for candidate in edge_combinations:
            counts[candidate + "_and_edge"] = ([4 * edge_samples_estimate, edge_samples_estimate, 0] if edge
                                                else counts[candidate])
        profiles["stored"] = stored
        results = {}
        for name, profile in profiles.items():
            fraction = self.fractions(site, profile)
            metrics = sunlight_metrics(fraction, ref_sun, self.hours, OPERATING)
            material = np.abs(fraction.astype(np.float64) - ref_sun) > .05
            metrics.update(
                original_sensitive=int(original.sum()),
                material_original=int((material & original).sum()),
                material_introduced=int((material & ~original).sum()),
                band_error_mean_deg=float(np.abs(profile - reference).mean()),
                band_error_max_deg=float(np.abs(profile - reference).max()),
                reads_samples_culls=counts.get(name),
            )
            results[name] = metrics
        return dict(index=index, row=row, column=col, stratum=site["stratum"],
                    weight=1 / site["inclusion_probability"], fit_seconds=fit_seconds,
                    seconds=time.monotonic() - start, edge_fallback=edge, edge_samples_estimate=edge_samples_estimate,
                    replay_max_deg=float(np.abs(profiles["cpu_baseline"] - stored).max()),
                    replay_mean_deg=float(np.abs(profiles["cpu_baseline"] - stored).mean()),
                    methods=results)


def infer(rows, populations):
    methods = [name for name in rows[0]["methods"]]
    active = {row["stratum"] for row in rows}
    populations = {name: size for name, size in populations.items() if name in active}
    fields = [
        ("sensitive", "steps"), ("relative_fail", "steps"), ("material", "steps"),
        ("material_sensitive", "sensitive"), ("material_original", "original_sensitive"),
        ("material_introduced", "steps"), ("absolute_sun_hours", None),
    ]
    result = {}
    for method in methods:
        data = {
            name: [dict(row["methods"][method],
                        reduction_vs_current=row["methods"]["cpu_baseline"]["material_original"]
                        - row["methods"][method]["material_original"])
                   for row in rows if name == row["stratum"]]
            for name in populations
        }
        rates = weighted_ratios(data, populations, fields + [("reduction_vs_current", "original_sensitive")])
        weighted_work = None
        if rows[0]["methods"][method]["reads_samples_culls"] is not None:
            weighted_work = np.average([row["methods"][method]["reads_samples_culls"] for row in rows],
                                       weights=[row["weight"] for row in rows], axis=0).tolist()
        result[method] = dict(rates=rates, per_site_reads_samples_culls=weighted_work)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, default=ROOT / "docs/horizon-lighting-accuracy-audit")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--group", choices=("main", "pilot"), default="main")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    manifest = json.loads(args.audit.with_suffix(".json").read_text())
    with np.load(args.audit.with_suffix(".npz")) as evidence:
        selected = evidence["groups"] == args.group
        arrays = {key: evidence[key][selected] for key in ("rows", "columns", "production_horizon", "final")}
    experiment = Experiment(manifest, arrays, args.group)
    stop = len(experiment.sites) if args.limit is None else min(args.start + args.limit, len(experiment.sites))
    rows = []
    for index in range(args.start, stop):
        result = experiment.compare_site(index)
        rows.append(result)
        if index == args.start or (index + 1) % 10 == 0:
            print(index + 1, stop, f"{result['seconds']:.2f}s", f"replay mean {result['replay_mean_deg']:.4f}°",
                  flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    publish(args.output, dict(group=args.group, start=args.start, stop=stop, sites=rows,
                              source={p.name: digest(p) for p in (Path(__file__), *(
                                  Path(__file__).with_name(n) for n in (
                                      "lighting_candidate_traversal.py", "lighting_audit_reference.py")))},
                              audit_sha256=digest(args.audit.with_suffix(".json")),
                              metrics=infer(rows, manifest["manifest"]["populations"])))


if __name__ == "__main__":
    main()

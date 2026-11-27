#!/usr/bin/env python3
"""Compare both direct-trace precisions on existing real-terrain audit pixels."""

import argparse
import json
from pathlib import Path

import numpy as np

from audit_lighting_accuracy import digest, publish
from experiment_lighting_candidates import BINS, OPERATING, Experiment, fit_for_pixel, quantized
from lighting_audit_products import sunlight_metrics
from lighting_audit_sampling import weighted_ratios
from lighting_candidate_traversal import NEAR_CROSSINGS, replay
from lunarscout._numba_horizon.cuda_horizon_candidate import (
    PREFIX_METRES, build_direct_kernel, local_projection, observer_frames, projection_coefficients,
)


def trace_pair(contexts):
    """Run the same bounded ray body as CUDA through Numba's CPU compiler."""
    primary = contexts[0].dem
    geometry = [projection_coefficients(context.dem) for context in contexts]
    angles = BINS * (2 * np.pi / len(BINS))
    directions = np.column_stack((np.sin(angles), np.cos(angles)))
    local_directions = directions.astype(np.float32)
    double = build_direct_kernel(None)
    local = build_direct_kernel(None, local=True)

    def trace(row, col):
        tile = (col, row, 1, 1)
        frames = observer_frames(primary, *tile)
        perimeter = row in (0, primary.height - 1) or col in (0, primary.width - 1)
        shape = (1, len(BINS))
        slopes = np.full(shape, -np.inf, np.float32)
        local_slopes = slopes.copy()
        handoff = np.empty(shape, np.float64)
        local_handoff = np.empty(shape, np.float32)
        primary_stops = []
        for index, context in enumerate(contexts):
            args = (*map(np.int32, tile), np.int32(index))
            double(primary.elevation_m, context.dem.elevation_m, geometry[index], frames, directions,
                   np.float64(primary.projection.radius_m), np.float64(context.map_resolution_m),
                   np.float64(context.ray_limit_m), *args, np.float64(0), slopes, handoff)
            if not perimeter:
                coefficients, anchors = local_projection(geometry[index], frames,
                                                         primary_tile=tile if index == 0 else None)
                local(primary.elevation_m, context.dem.elevation_m, coefficients, anchors, local_directions,
                      np.float32(primary.projection.radius_m), np.float32(context.map_resolution_m),
                      np.float32(context.ray_limit_m), *args, np.float32(0), local_slopes, local_handoff)
            if index == 0:
                primary_stops = [handoff[0].copy(), (handoff if perimeter else local_handoff)[0].copy()]
        if perimeter:
            local_slopes = slopes.copy()
        if np.isnan(slopes).any() or np.isnan(local_slopes).any():
            raise RuntimeError(f"Direct sampler hit a guard at row {row}, column {col}")
        return slopes[0], local_slopes[0], primary_stops, perimeter

    return trace


def direct_delta(row, col, double, local, stops, perimeter):
    angle64 = np.clip(np.rad2deg(np.arctan(double)), -50, 50)
    angle32 = np.clip(np.rad2deg(np.arctan(local)), -50, 50)
    delta = np.abs(angle64 - angle32)
    if not np.array_equal(stops[0] < PREFIX_METRES, stops[1] < PREFIX_METRES):
        raise RuntimeError(f"Precision changed primary-to-outer handoff decisions at {(row, col)}")
    if not np.array_equal(np.isfinite(double), np.isfinite(local)):
        raise RuntimeError(f"Precision changed direct horizon coverage at {(row, col)}")
    return dict(row=row, column=col, perimeter=perimeter, max_seed_delta_deg=float(delta.max()),
                max_seed_delta_bin=int(delta.argmax()),
                primary_exits_before_cutoff=int((stops[0] < PREFIX_METRES).sum()) if not perimeter else None,
                max_primary_exit_delta_m=float(np.abs(stops[0] - stops[1]).max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", required=True, type=Path, help="Base name of the audit JSON and NPZ")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    manifest_path = args.audit.with_suffix(".json")
    manifest = json.loads(manifest_path.read_text())
    with np.load(args.audit.with_suffix(".npz")) as evidence:
        selected = evidence["groups"] == "main"
        arrays = {key: evidence[key][selected] for key in ("rows", "columns", "production_horizon", "final")}
    experiment = Experiment(manifest, arrays)
    trace = trace_pair(experiment.contexts)
    primary = experiment.primary
    handoffs = [(1, primary.width // 3), (primary.height - 2, primary.width // 3),
                (primary.height // 3, 1), (primary.height // 3, primary.width - 2)]
    targets = [direct_delta(row, col, *trace(row, col)) for row, col in handoffs]
    rows = []
    for i, site in enumerate(experiment.sites):
        row, col = site["row"], site["column"]
        if (row, col) != (arrays["rows"][i], arrays["columns"][i]):
            raise ValueError("Audit profile order differs from its manifest")
        double, local, stops, perimeter = trace(row, col)
        comparison = direct_delta(row, col, double, local, stops, perimeter)
        if perimeter:
            profile = quantized(np.rad2deg(np.arctan(double)))
            profiles = [profile, profile]
        else:
            segments = fit_for_pixel(experiment.contexts, row, col, BINS)
            profiles = [quantized(replay(
                segments, experiment.terrain, experiment.mips, experiment.levels,
                primary.elevation_m[row, col], experiment.radius, experiment.resolutions,
                np.array([NEAR_CROSSINGS]), initial, np.float32(PREFIX_METRES / 1000),
            )[0][0]) for initial in (double, local)]
        reference = experiment.fractions(site, arrays["final"][i, :, 0])
        series = [experiment.fractions(site, profile) for profile in profiles]
        fraction_delta = np.abs(series[0] - series[1])
        comparison.update(i=i, stratum=site["stratum"], max_fraction_delta=float(fraction_delta.max()),
                          changed_fraction_steps=int(np.count_nonzero(fraction_delta)),
                          changed_encoded_bins=int(np.count_nonzero(profiles[0] != profiles[1])),
                          double=sunlight_metrics(series[0], reference, experiment.hours, OPERATING),
                          local=sunlight_metrics(series[1], reference, experiment.hours, OPERATING))
        rows.append(comparison)
        if (i + 1) % 30 == 0:
            print(f"Compared {i + 1} of {len(experiment.sites)} pixels", flush=True)
    populations = manifest["manifest"]["populations"]
    rates = {precision: weighted_ratios(
        {name: [row[precision] for row in rows if row["stratum"] == name] for name in populations},
        populations, [("relative_fail", "steps"), ("material_sensitive", "sensitive")],
    ) for precision in ("double", "local")}
    publish(args.output, dict(audit_sha256=digest(manifest_path), time=manifest["manifest"]["input"]["time"],
                              populations=populations, targeted_handoffs=targets, sites=rows, rates=rates))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Attribute sampled material lighting failures to implicated horizon rays."""

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path

import numpy as np

from audit_lighting_accuracy import ROOT, digest, publish
from audit_lighting_target_rays import dense_peak
from experiment_lighting_candidates import BINS, Experiment, fit_for_pixel, projection_at, quantized, sensitive
from lighting_candidate_traversal import (
    BASELINE, LEGACY, LEGACY_CULL, LEGACY_SLOPE, NEAR_CROSSINGS, NO_CULL, replay, walk,
)

POLICIES = {"current": BASELINE, "no_cull": NO_CULL, "old_slope": LEGACY_SLOPE,
            "old_cull": LEGACY_CULL, "old_arithmetic": LEGACY}


def select(experiment, events, seed, baseline):
    """Draw failing hours with map weights, plus control hours in the same strata."""
    rng = np.random.default_rng(seed)
    sites = [s for s in experiment.sites if s["stratum"].endswith("interior")]
    profiles = {}
    population = []
    for site in sites:
        i = site["index"]
        reference = experiment.data["final"][i, :, 0].copy()
        prod = experiment.data["production_horizon"][i]
        if baseline != "stored":
            row, col = site["row"], site["column"]
            segments = fit_for_pixel(experiment.contexts, row, col, BINS)
            policy = BASELINE if baseline == "current" else NEAR_CROSSINGS
            angles, _ = replay(
                segments, experiment.terrain, experiment.mips, experiment.levels,
                experiment.primary.elevation_m[row, col], experiment.radius, experiment.resolutions,
                np.array([policy]),
            )
            prod = quantized(angles[0])
        profiles[i] = prod
        ref_sun, prod_sun = [experiment.fractions(site, h) for h in (reference, prod)]
        fails = np.abs(prod_sun.astype(np.float64) - ref_sun) > .05
        if baseline == "stored" and int(fails.sum()) != site["material"]:
            raise ValueError(f"Stored failure count disagrees at site {i}")
        population.append((np.flatnonzero(fails), np.flatnonzero(sensitive(prod_sun, ref_sun) & ~fails)))
    masses = np.array([[len(t) / s["inclusion_probability"] for t in times]
                       for s, times in zip(sites, population, strict=True)])
    failed = rng.choice(len(sites), size=events, p=masses[:, 0] / masses[:, 0].sum())
    picks = []
    for index in failed:
        stratum = sites[index]["stratum"]
        eligible = [i for i, s in enumerate(sites) if s["stratum"] == stratum]
        control_weights = masses[eligible, 1]
        control = int(rng.choice(eligible, p=control_weights / control_weights.sum()))
        picks.append(("failed", sites[index], int(rng.choice(population[index][0]))))
        picks.append(("control", sites[control], int(rng.choice(population[control][1]))))
    return picks, profiles


def contributing_bin(experiment, site, step, profile):
    """Choose the largest actual one-bin effect around the Sun's interpolated footprint."""
    i, row, col = site["index"], site["row"], site["column"]
    reference = experiment.data["final"][i, :, 0].copy()
    vector = experiment.sun[step:step + 1]
    original = float(experiment.fractions(site, profile, vector)[0])
    correct = float(experiment.fractions(site, reference, vector)[0])
    observer, _, rotation = projection_at(experiment.primary, col, row, experiment.primary.elevation_m[row, col])
    east, north, _ = rotation @ (vector[0] - observer)
    center = math.atan2(east, north) * 720 / math.pi
    candidates = [(int(math.floor(center)) + offset) % 1440 for offset in range(-3, 4)]
    details = []
    for bin_index in candidates:
        working = profile.copy()
        working[bin_index] = reference[bin_index]
        revised = float(experiment.fractions(site, working, vector)[0])
        details.append(dict(bin=bin_index, delta_sun=revised - original, after=revised))
    # The largest single-bin perturbation is diagnostic even if several bins cancel.
    best = max(details, key=lambda d: abs(d["delta_sun"]))
    return best, original, correct, details


def compare(experiment, segments, site, policy, peaks):
    z = experiment.primary.elevation_m[site["row"], site["column"]]
    maximum = np.float32(-1e30)
    results = []
    for dem, segment in enumerate(segments):
        maximum, reads, samples, culls, peak, action, reached_end = walk(
            segment, experiment.terrain[dem], experiment.mips[dem], experiment.levels[dem],
            z, experiment.radius, experiment.resolutions[dem], dem, maximum, policy,
            np.float32(-1 if peaks[dem] is None else peaks[dem] / 1000),
        )
        results.append(dict(degrees=max(-50, min(50, math.degrees(math.atan(maximum)))),
                            reads=reads, samples=samples, culls=culls,
                            peak_km=float(peak), action_over_dense_peak=action, reached_end=bool(reached_end),
                            start_m=float(segment[12] * 1000), end_m=float(segment[13] * 1000)))
    return results


def corner_registered(contexts):
    result = []
    # Recreate index-at-corner registration using the current centre-based interfaces.
    for context in contexts:
        t = context.dem.geo_transform.copy()
        t[0] -= .5 * (t[1] + t[2])
        t[3] -= .5 * (t[4] + t[5])
        result.append(replace(context, dem=replace(context.dem, geo_transform=t)))
    return result


def diagnose(experiment, picks, profiles):
    corner = corner_registered(experiment.contexts)
    rows = []
    cache = {}
    for group, site, step in picks:
        i = site["index"]
        best, baseline_sun, ref_sun, footprint = contributing_bin(experiment, site, step, profiles[i])
        bin_index = best["bin"]
        key = (i, bin_index)
        if key not in cache:
            bins = np.array([bin_index], np.int32)
            segments = fit_for_pixel(experiment.contexts, site["row"], site["column"], bins)[0]
            corner_segments = fit_for_pixel(corner, site["row"], site["column"], bins)[0]
            z = float(experiment.primary.elevation_m[site["row"], site["column"]])
            dense = []
            for segment, dem in zip(segments, experiment.dems, strict=True):
                samples = []
                for spacing in (1.0, .5):
                    slope, distance, chord, reads = dense_peak(segment, dem, z, spacing)
                    samples.append(dict(degrees=max(-50, min(50, math.degrees(math.atan(slope)))),
                                        parameter_m=distance, range_m=chord, samples=int(reads)))
                dense.append(samples)
            peaks = [d[-1]["parameter_m"] for d in dense]
            policies = {name: compare(experiment, segments, site, policy, peaks)
                        for name, policy in POLICIES.items()}
            policies["old_registration"] = compare(experiment, corner_segments, site, BASELINE, peaks)
            policies["old_combined"] = compare(experiment, corner_segments, site, LEGACY, peaks)
            direct = experiment.data["final"][i, bin_index]
            stored = float(experiment.data["production_horizon"][i, bin_index])
            fitted_pass = max(range(len(dense)), key=lambda d: dense[d][-1]["degrees"])
            fitted = dense[fitted_pass][-1]["degrees"]
            current = policies["current"][-1]["degrees"]
            removed = policies["no_cull"][-1]["degrees"]
            geometry, traversal = fitted - float(direct[0]), current - fitted
            dense_delta = abs(max(d[0]["degrees"] for d in dense) - fitted)
            action = policies["current"][fitted_pass]["action_over_dense_peak"]
            if max(abs(geometry), abs(traversal)) <= max(.01, 2 * dense_delta):
                cause = "small_or_unresolved"
            elif abs(geometry) > abs(traversal):
                cause = "fitted_geometry_or_pass_coverage"
            elif traversal < 0 and action == 1:
                cause = "culled_at_fitted_crest"
            elif traversal < 0 and action == 4:
                cause = "ordinary_step_at_fitted_crest"
            else:
                cause = "traversal_or_numerics_unresolved"
            cache[key] = dict(direct=direct.tolist(), stored_deg=stored, dense=dense, policies=policies,
                              fitted_minus_direct_deg=geometry, current_minus_fitted_deg=traversal,
                              no_cull_minus_current_deg=removed - current, classification=cause)
        rows.append(dict(group=group, index=i, row=site["row"], column=site["column"],
                         stratum=site["stratum"], step=step, utc=str(experiment.timestamps[step]),
                         bin=bin_index, baseline_sun=baseline_sun, ref_sun=ref_sun, footprint=footprint,
                         selected_bin_delta_sun=best["delta_sun"], **cache[key]))
        if len(rows) % 20 == 0:
            print(f"Diagnosed {len(rows)} of {len(picks)} events ({len(cache)} distinct rays)", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, default=ROOT / "docs/horizon-lighting-accuracy-audit")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--event-pairs", type=int, default=96)
    parser.add_argument("--seed", type=int, default=20261126)
    parser.add_argument("--baseline", choices=("stored", "current", "near-crossings"), default="stored")
    args = parser.parse_args()
    manifest = json.loads(args.audit.with_suffix(".json").read_text())
    with np.load(args.audit.with_suffix(".npz")) as evidence:
        data = {key: evidence[key] for key in ("rows", "columns", "production_horizon", "final")}
    experiment = Experiment(manifest, data)
    picks, profiles = select(experiment, args.event_pairs, args.seed, args.baseline)
    rows = diagnose(experiment, picks, profiles)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    publish(args.output, dict(seed=args.seed, baseline=args.baseline, event_pairs=args.event_pairs, rows=rows,
                              audit_sha256=digest(args.audit.with_suffix(".json")),
                              source={p.name: digest(p) for p in (Path(__file__), *(
                                  Path(__file__).with_name(n) for n in (
                                      "experiment_lighting_candidates.py", "lighting_candidate_traversal.py")))}))


if __name__ == "__main__":
    main()

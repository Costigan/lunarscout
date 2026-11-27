#!/usr/bin/env python3
"""Replay Sun and Earth decisions for selected CPU candidates on the audit sample."""

import argparse
from datetime import timezone
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from audit_lighting_accuracy import ROOT, digest, publish
from experiment_lighting_candidates import BINS, Experiment, fit_for_pixel, quantized
from lighting_audit_products import (
    encode_hibernation, hibernation_monthly, lander_monthly, sunlight_metrics,
)
from lighting_audit_sampling import weighted_ratios
from lighting_candidate_traversal import ADAPTIVE_TERMINAL, BASELINE, NEAR_CROSSINGS, TERMINAL, replay
from lunarscout._numba_horizon import lander_sun_duration, safe_haven
from lunarscout._numba_horizon.safe_haven_check import plane_bits
from lunarscout._numba_horizon.safe_haven_lightstore import LightStoreSettings
from lunarscout._numba_horizon.safe_haven_stage1_store import flat_earth_elevation
from lunarscout._numba_horizon.safe_haven_windows import FloodGrid, spice_vector_source

METHODS = ("stored", "cpu_baseline", "near_crossings_and_edge", "direct_40m_and_crossings_and_edge")
STEPPING_METHODS = ("cpu_baseline", "terminal", "adaptive_terminal")


class Products:
    def __init__(self, manifest, arrays, stepping_only=False):
        self.audit = Experiment(manifest, arrays)
        self.arrays = arrays
        self.stepping_only = stepping_only
        recorded = manifest["manifest"]["input"]
        self.earth = spice_vector_source("earth")(self.audit.timestamps)
        if hashlib.sha256(self.earth.tobytes()).hexdigest() != recorded["vectors_sha256"][1]:
            raise ValueError("Earth geometry disagrees with the audit")
        self.thresholds = tuple(recorded["thresholds"])
        step_minutes = round(recorded["time"]["step_hours"] * 60)
        self.settings = LightStoreSettings(step_minutes=step_minutes,
                                           shadow_fraction=self.thresholds[0],
                                           operating_fraction=self.thresholds[1],
                                           earth_elevation_deg=self.thresholds[2])
        grid = FloodGrid(step_minutes)
        first = grid.ceil_index(int(self.audit.timestamps[0].astype("datetime64[us]").astype(np.int64)))
        month_of, months = lander_sun_duration.month_bands(first, first + len(self.earth), step_minutes)
        self.month_of = month_of.astype(np.int32)
        self.months = safe_haven.build_month_bands(
            [stamp.replace(tzinfo=timezone.utc) for stamp in months.astype("datetime64[us]").astype(object)])
        self.merge = recorded["stage1"]["merge_hours"]
        self.degenerate = recorded["stage1"]["degenerate_hours"]

    def run_site(self, site):
        i, row, col = site["index"], site["row"], site["column"]
        audit = self.audit
        dem = audit.primary
        z = dem.elevation_m[row, col]
        stored = self.arrays["production_horizon"][i]
        reference = self.arrays["final"][i, :, 0].copy()
        # Reuse fitted geometry as the production pipeline would. Time just the CPU horizon loops.
        segments = fit_for_pixel(audit.contexts, row, col, BINS)
        start = time.monotonic()
        policies = [BASELINE, TERMINAL, ADAPTIVE_TERMINAL] if self.stepping_only else [BASELINE]
        base, work = replay(segments, audit.terrain, audit.mips, audit.levels, z,
                            audit.radius, audit.resolutions, np.array(policies))
        profiles = [stored, quantized(base[0])]
        seconds = [None, time.monotonic() - start]
        edge = row in (0, dem.height - 1) or col in (0, dem.width - 1)
        if self.stepping_only:
            profiles = [quantized(profile) for profile in base]
            seconds = [None] * len(profiles)
        elif edge:
            start = time.monotonic()
            fallback = quantized(audit.reference.trace(row, col, 0, 2)[:, 0].astype(np.float32))
            profiles.extend((fallback, fallback))
            seconds.extend((time.monotonic() - start,) * 2)
        else:
            start = time.monotonic()
            refined, _ = replay(segments, audit.terrain, audit.mips, audit.levels, z,
                                audit.radius, audit.resolutions, np.array([NEAR_CROSSINGS]))
            profiles.append(quantized(refined[0]))
            seconds.append(time.monotonic() - start)
            start = time.monotonic()
            profiles.append(audit.prefix_profile(row, col, segments, 40, NEAR_CROSSINGS)[0])
            seconds.append(time.monotonic() - start)
        y, x = row // 128 * 128, col // 128 * 128
        masked = site["replay"]["hibernation_slope_masked"]
        flat = flat_earth_elevation(dem, self.earth, min(128, dem.height - y), min(128, dem.width - x),
                                    y, x, audit.light)

        def products(profile):
            sun = audit.fractions(site, profile)
            earth = audit.light.pixel_series(dem, profile, self.earth, row=row, column=col, margin=True)
            bits = plane_bits(sun, earth, self.settings)
            longest = lander_monthly(bits[1], self.month_of, len(self.months))
            haven = hibernation_monthly(
                bits, flat, self.month_of, self.months, self.thresholds,
                audit.hours, self.merge, self.degenerate, masked,
            )
            return bits, longest, haven, sun

        ref_bits, ref_lander, ref_haven, ref_sun = products(reference)
        if (not np.array_equal(ref_lander, self.arrays["lander"][i, 1])
                or not np.array_equal(ref_haven, self.arrays["hibernation"][i, 3], equal_nan=True)):
            raise ValueError(f"Reference products disagree with the audit at site {i}")
        output = {}
        methods = STEPPING_METHODS if self.stepping_only else METHODS
        for index, (name, profile, duration) in enumerate(zip(methods, profiles, seconds, strict=True)):
            bits, longest, haven, sun = products(profile)
            metrics = dict(
                hours=len(self.earth), months=len(self.months),
                eligible_months=0 if masked else len(self.months),
                earth_bit_error=int((bits[2] != ref_bits[2]).sum()),
                full_bit_error=int((bits[1] != ref_bits[1]).sum()),
                partial_bit_error=int((bits[0] != ref_bits[0]).sum()),
                lander_month_error=int((longest != ref_lander).sum()),
                lander_24h_error=int((np.abs(longest.astype(float) - ref_lander) * audit.hours >= 24).sum()),
                haven_byte_error=int((encode_hibernation(haven, 255) != encode_hibernation(ref_haven, 255)).sum()),
                haven_48h_decision_error=int(((haven <= 48) != (ref_haven <= 48)).sum()),
                haven_72h_decision_error=int(((haven <= 72) != (ref_haven <= 72)).sum()),
                horizon_loop_cpu_seconds=duration,
            )
            if self.stepping_only:
                metrics.update(sunlight_metrics(sun, ref_sun, audit.hours, self.thresholds[1]))
                metrics["reads_samples_culls"] = work[index].sum(axis=0).tolist()
                metrics["max_horizon_error_deg"] = float(np.abs(profile - reference).max())
            output[name] = metrics
        return dict(index=i, row=row, column=col, stratum=site["stratum"], weight=1/site["inclusion_probability"],
                    products=output)


def summarize(rows, populations, stepping_only=False):
    fields = [
        ("earth_bit_error", "hours"), ("full_bit_error", "hours"), ("partial_bit_error", "hours"),
        ("lander_month_error", "months"), ("lander_24h_error", "months"),
        ("haven_byte_error", "eligible_months"), ("haven_48h_decision_error", "eligible_months"),
        ("haven_72h_decision_error", "eligible_months"),
    ]
    if stepping_only:
        fields += [("relative_fail", "steps"), ("material_sensitive", "sensitive")]
    return {method: weighted_ratios(
        {name: [s["products"][method] for s in rows if s["stratum"] == name] for name in populations},
        populations, fields) for method in (STEPPING_METHODS if stepping_only else METHODS)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, default=ROOT / "docs/horizon-lighting-accuracy-audit")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stepping-only", action="store_true",
                        help="Compare baseline, terminal sampling, and slope-adaptive terminal sampling")
    args = parser.parse_args()
    manifest = json.loads(args.audit.with_suffix(".json").read_text())
    with np.load(args.audit.with_suffix(".npz")) as evidence:
        arrays = {key: evidence[key] for key in
                  ("rows", "columns", "production_horizon", "final", "lander", "hibernation")}
    experiment = Products(manifest, arrays, stepping_only=args.stepping_only)
    rows = []
    for site in experiment.audit.sites:
        rows.append(experiment.run_site(site))
        if len(rows) % 30 == 0:
            print(f"Replayed products at {len(rows)} sites", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    publish(args.output, dict(sites=rows, rates=summarize(rows, manifest["manifest"]["populations"],
                                                         stepping_only=args.stepping_only),
                              audit_sha256=digest(args.audit.with_suffix(".json")),
                              source={p.name: digest(p) for p in (Path(__file__), *(
                                  Path(__file__).with_name(n) for n in (
                                      "experiment_lighting_candidates.py", "lighting_candidate_traversal.py")))}))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Audit saved south-polar lighting and monthly products on a probability sample."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import rasterio
from rasterio.windows import Window

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from lighting_audit_products import (  # noqa: E402
    encode_hibernation, hibernation_monthly, lander_monthly, light_store_pixel, longest,
    outcome_delta, sunlight_metrics,
)
from lighting_audit_reference import DirectReference  # noqa: E402
from lighting_audit_sampling import (  # noqa: E402
    STRATA, allocate, binary_estimate, build_frame, draw_sites, weighted_quantiles, weighted_ratios,
)
from lunarscout._numba_horizon import lander_sun_duration, safe_haven  # noqa: E402
from lunarscout._numba_horizon.file_format import PATCH_SIZE, HorizonTileStore, read_horizon_tile  # noqa: E402
from lunarscout._numba_horizon.lightmap_cpu import LightmapCpuSession  # noqa: E402
from lunarscout._numba_horizon.pipeline import PatchDescriptor  # noqa: E402
from lunarscout._numba_horizon.safe_haven_check import plane_bits, reference_horizon, TraceSettings  # noqa: E402
from lunarscout._numba_horizon.safe_haven_lightstore import patch_geometry, plane_thresholds  # noqa: E402
from lunarscout._numba_horizon.safe_haven_pipeline import patch_slope_exceeds  # noqa: E402
from lunarscout._numba_horizon.safe_haven_stage0 import LightStoreDirectory, patch_file  # noqa: E402
from lunarscout._numba_horizon.safe_haven_stage1_store import flat_earth_elevation  # noqa: E402
from lunarscout._numba_horizon.safe_haven_windows import FloodGrid, spice_vector_source  # noqa: E402
from lunarscout.products import _load_dem  # noqa: E402


TARGETS = {(125, 20429): 1363, (1024, 30144): 1254, (8174, 30309): 1212, (9635, 30335): None}
SCENARIO = Path("/e/lunar_analyst_scenarios/70south")
DEMS = Path("/d/viper/maps/lola")
PLANES = ("partial_sun", "full_sun", "earth_visible")
RAY_COLUMNS = ("angle_deg", "limiting_range_m", "limiting_dem", "invalid_samples")


def file_info(path):
    stat = path.stat()
    return dict(path=str(path), size=stat.st_size, mtime_ns=stat.st_mtime_ns)


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def publish(path, document):
    staging = path.with_suffix(path.suffix + ".partial")
    staging.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    staging.replace(path)


def freeze(path, document):
    if path.exists():
        saved = json.loads(path.read_text())
        if saved != json.loads(json.dumps(document)):
            raise ValueError(f"Saved {path.name} differs from this audit. Use a new output directory.")
    else:
        publish(path, document)


def same_bands(raster, source, months):
    dates = np.array([raster.tags(i)["TIMESTAMP_UTC"].rstrip("Z") for i in raster.indexes],
                     dtype="datetime64[us]")
    return (raster.shape == source.shape and raster.transform == source.transform
            and raster.crs == source.crs and np.array_equal(dates, months))


def reference_diagnostics(production, coarse, fine, final):
    error = production - final[:, 0]
    indexed = np.argsort(np.abs(error))[-5:][::-1]
    return dict(mean_signed_deg=float(error.mean()), max_absolute_deg=float(np.abs(error).max()),
                max_halving_deg=float(np.abs(coarse[:, 0] - fine[:, 0]).max()),
                max_quarter_delta_deg=float(np.abs(fine[:, 0] - final[:, 0]).max()),
                unsupported_all_bins=int((final[:, 2] < 0).sum()),
                outer_limiting_bins=int((final[:, 2] > 0).sum()),
                bins_with_invalid_samples=int((final[:, 3] > 0).sum()),
                unsupported_start_bins_by_pass=np.count_nonzero(final[:, 6::3] == 0, axis=0).tolist(),
                max_pass_boundary_gap_m=float(np.abs(final[:, 7::3] - final[:, 5:-3:3]).max(initial=0)),
                worst_bins=[dict(bin=int(i), production_deg=float(production[i]),
                                 reference_deg=float(final[i, 0]), signed_error_deg=float(error[i]))
                            for i in indexed])


class Analysis:
    def __init__(self, args, stack):
        self.args = args
        self.dem, self.georef = _load_dem(args.dem)
        self.dems = [self.dem, *(_load_dem(path)[0] for path in args.outer)]
        self.reference = DirectReference(self.dems)
        self.directory = LightStoreDirectory(args.light_store, self.dem)
        self.settings = self.directory.settings
        self.hours = self.settings.step_minutes / 60
        if self.hours != 2 or self.settings.observer_height_m != 0:
            raise ValueError("Saved 70south product replay requires its two-hour grid and zero observer height")
        self.thresholds = (self.settings.shadow_fraction, self.settings.operating_fraction,
                           self.settings.earth_elevation_deg)
        self.operating = plane_thresholds(self.settings)[1]
        self.session = LightmapCpuSession()
        self.timestamps = FloodGrid(self.settings.step_minutes).times(
            np.arange(self.directory.first_step, self.directory.stop_step))
        self.month_of, self.months = lander_sun_duration.month_bands(
            self.directory.first_step, self.directory.stop_step, self.settings.step_minutes)
        self.month_slices = [slice(*pair) for pair in zip(
            np.searchsorted(self.month_of, np.arange(len(self.months))),
            np.searchsorted(self.month_of, np.arange(1, len(self.months) + 1)), strict=True)]
        self.month_bands = safe_haven.build_month_bands(
            [stamp.replace(tzinfo=timezone.utc) for stamp in self.months.astype("datetime64[us]").astype(object)])
        self.lander, self.haven = (stack.enter_context(rasterio.open(path)) for path in (args.lander, args.hibernation))
        with rasterio.open(args.dem) as source:
            for product, dtype, nodata in ((self.lander, "uint16", 65535), (self.haven, "uint8", 255)):
                if not (same_bands(product, source, self.months) and set(product.dtypes) == {dtype}
                        and product.nodata == nodata):
                    raise ValueError(f"Saved product metadata differ from the audit: {product.name}")
        print("Loading vectors and product inventories", flush=True)
        self.sun, self.earth = [spice_vector_source(body)(self.timestamps) for body in ("sun", "earth")]
        self.inventory = HorizonTileStore(args.horizons).inventory_tiles(0)
        self.light_keys = {(int(path.parent.name) * PATCH_SIZE, int(path.stem.rsplit("_", 1)[1]) * PATCH_SIZE)
                           for path in args.light_store.glob("[0-9][0-9][0-9]/light_*_*.lsl")}
        self.horizon_tile = None

    def input_record(self):
        args = self.args
        paths = (args.dem, *args.outer, args.lander, args.hibernation, args.light_store / "light_store.json")
        return dict(files=[file_info(path) for path in paths], dem_manifest=self.directory.dem,
                    time=dict(start=str(self.timestamps[0]), last=str(self.timestamps[-1]),
                              steps=len(self.timestamps), step_hours=self.hours),
                    months=self.months.astype(str).tolist(), thresholds=self.thresholds,
                    thresholds_battery_hours=[48, 72], stage1=dict(merge_hours=args.merge_hours,
                      degenerate_hours=args.degenerate_hours, max_slope_deg=args.max_slope_deg),
                    horizon_root=str(args.horizons), light_store_root=str(args.light_store),
                    vectors_sha256=[hashlib.sha256(v.tobytes()).hexdigest() for v in (self.sun, self.earth)],
                    code_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                    audit_source_sha256={path.name: digest(path) for path in sorted(
                        Path(__file__).parent.glob("lighting_audit_*.py")) + [Path(__file__)]})

    def signals(self, horizon, row, col):
        return (
            self.session.pixel_series(self.dem, horizon, self.sun, row=row, column=col, margin=False),
            self.session.pixel_series(self.dem, horizon, self.earth, row=row, column=col, margin=True),
        )

    def analyze(self, site, group, index):
        start = time.monotonic()
        row, column = site["row"], site["column"]
        patch_y, patch_x, height, width = patch_geometry(self.dem, row // PATCH_SIZE, column // PATCH_SIZE)
        key = patch_y, patch_x
        location = self.inventory[key].path
        if self.horizon_tile is None or self.horizon_tile[0] != key:
            self.horizon_tile = key, read_horizon_tile(location)
        production = self.horizon_tile[1][row - patch_y, column - patch_x].copy()
        if not np.isfinite(production).all():
            raise ValueError(f"Non-finite stored horizon at {(row, column)}")
        stored = light_store_pixel(self.directory, row, column, PATCH_SIZE)
        prod_sun, prod_earth = self.signals(production, row, column)
        prod_bits = plane_bits(prod_sun, prod_earth, self.settings)
        shape = PatchDescriptor(0, patch_x, patch_y, patch_x // PATCH_SIZE, patch_y // PATCH_SIZE, width, height)
        masked = bool(patch_slope_exceeds(self.dem, self.georef, shape, self.args.max_slope_deg)[
            row - patch_y, column - patch_x])
        flat = flat_earth_elevation(self.dem, self.earth, height, width, patch_y, patch_x, self.session)

        def lander(bits):
            return lander_monthly(bits[1], self.month_of, len(self.months))

        def haven(bits):
            return hibernation_monthly(bits, flat, self.month_of, self.month_bands,
                                      self.thresholds, self.hours, self.args.merge_hours,
                                      self.args.degenerate_hours, masked)

        land_base, haven_base = lander(stored), haven(stored)
        window = Window(column, row, 1, 1)
        land_saved, haven_saved = [r.read(window=window).ravel() for r in (self.lander, self.haven)]
        replay = dict(planes=np.count_nonzero(stored != prod_bits, axis=1).tolist(),
                      lander_months=int(np.count_nonzero(land_base != land_saved)),
                      hibernation_months=int(np.count_nonzero(encode_hibernation(haven_base, self.haven.nodata)
                                                              != haven_saved)),
                      hibernation_slope_masked=masked,
                      hibernation_encoded_saturation=int((haven_base >= 510).sum()))
        replay["differences"] = [
            dict(row=row, column=column, plane=int(plane), time_utc=str(self.timestamps[step]),
                 recomputed_value=float((prod_earth if plane == 2 else prod_sun)[step]),
                 saved_bit=bool(stored[plane, step]), recomputed_bit=bool(prod_bits[plane, step]))
            for plane, step in zip(*np.nonzero(stored != prod_bits), strict=True)
        ]

        coarse, fine = [self.reference.trace(row, column, 0, spacing) for spacing in (1.0, 0.5)]
        full_refinement = group != "main" or index % 20 == 0
        quarter_bins = (np.arange(1440) if full_refinement else
                        np.flatnonzero(np.abs(fine[:, 0] - coarse[:, 0]) > 0.005))
        final = fine.copy()
        if quarter_bins.size:
            final[quarter_bins] = self.reference.trace(row, column, 0, 0.25, quarter_bins)
        # A sampled maximum from a coarser pass is still a valid evaluated point.
        for previous in (fine, coarse):
            better = previous[:, 0] > final[:, 0]
            final[better, :3] = previous[better, :3]
        if (final[:, 2] < 0).any():
            raise ValueError(f"Reference terrain missing on one or more azimuths at {(row, column)}")
        ref_sun, ref_earth = self.signals(final[:, 0], row, column)
        ref_bits = plane_bits(ref_sun, ref_earth, self.settings)
        coarse_sun, coarse_earth = self.signals(coarse[:, 0], row, column)
        fine_sun, fine_earth = self.signals(fine[:, 0], row, column)
        sensitivity = {}
        for label, a, b in (("coarse_to_half", (coarse_sun, coarse_earth), (fine_sun, fine_earth)),
                            ("half_to_final", (fine_sun, fine_earth), (ref_sun, ref_earth))):
            a_bits, b_bits = [plane_bits(*signals, self.settings) for signals in (a, b)]
            sensitivity[label] = dict(planes=np.count_nonzero(a_bits != b_bits, axis=1).tolist(),
                                      solar_steps_over_5pp=int((np.abs(a[0] - b[0]) > 0.05).sum()),
                                      lander_months=int((lander(a_bits) != lander(b_bits)).sum()),
                                      hibernation_months=int((encode_hibernation(haven(a_bits), 255) !=
                                                              encode_hibernation(haven(b_bits), 255)).sum()))

        # Use recomputed production bits for horizon-only product differences.
        sun_only = np.vstack((ref_bits[:2], prod_bits[2]))
        earth_only = np.vstack((prod_bits[:2], ref_bits[2]))
        haven_versions = np.stack([haven(bits) for bits in (prod_bits, sun_only, earth_only, ref_bits)])
        land_versions = np.stack([lander(bits) for bits in (prod_bits, ref_bits)])
        horizon = reference_diagnostics(production, coarse, fine, final)
        if group == "target":
            bin_index = TARGETS[row, column]
            if bin_index is None:
                bin_index = int(np.argmax(abs(production - final[:, 0])))
            audit = reference_horizon(self.dems, row, column, azimuth_indices=[bin_index],
                                      settings=TraceSettings(near_step_fraction=.0125, far_step_fraction=.0625))
            horizon["target"] = dict(bin=int(bin_index), production_deg=float(production[bin_index]),
                                     coarse=coarse[bin_index].tolist(), half=fine[bin_index].tolist(),
                                     final=final[bin_index].tolist(), independent_existing_deg=float(audit[0]))
        summary = sunlight_metrics(prod_sun, ref_sun, self.hours, self.operating)
        summary.update(
            **site, group=group, index=index, replay=replay, horizon=horizon, convergence=sensitivity,
            quarter_bins=int(quarter_bins.size), full_refinement=full_refinement,
            plane_changes=np.count_nonzero(prod_bits != ref_bits, axis=1).tolist(),
            earth_visibility_lost_steps=int((prod_bits[2] & ~ref_bits[2]).sum()),
            earth_visibility_gained_steps=int((~prod_bits[2] & ref_bits[2]).sum()),
            earth_longest_outage_hours=[longest(~bits[2]) * self.hours for bits in (prod_bits, ref_bits)],
            power_negative_longest_hours=[longest(~bits[0]) * self.hours for bits in (prod_bits, ref_bits)],
            operating_dark_longest_hours=[longest(~bits[1]) * self.hours for bits in (prod_bits, ref_bits)],
            lander=outcome_delta(*land_versions, self.hours),
            hibernation={label: outcome_delta(haven_versions[0], version, 1, (48, 72))
                         for label, version in zip(("sun_only", "earth_only", "both"), haven_versions[1:])},
            hibernation_eligible_months=0 if masked else len(self.months),
            coordinates_m=self.dem.pixel_to_crs(column, row),
            horizon_file=file_info(location), light_store_file=file_info(
                patch_file(self.args.light_store, patch_y // PATCH_SIZE, patch_x // PATCH_SIZE)),
        )
        month_metrics = [sunlight_metrics(prod_sun[s], ref_sun[s], self.hours, self.operating)
                         for s in self.month_slices]
        arrays = dict(production_horizon=production, coarse=coarse.astype(np.float32),
                      half=fine.astype(np.float32), final=final.astype(np.float32), lander=land_versions,
                      hibernation=haven_versions, lander_saved=land_saved, hibernation_saved=haven_saved,
                      lander_replay=land_base, hibernation_replay=haven_base,
                      month_metrics=np.asarray([list(m.values()) for m in month_metrics]),
                      month_metric_names=np.asarray(list(month_metrics[0])),
                      planes_monthly=np.array([np.count_nonzero(prod_bits[:, s] != ref_bits[:, s], axis=1)
                                               for s in self.month_slices]))
        summary["seconds"] = time.monotonic() - start
        return summary, arrays


def run_sites(analysis, output, group, sites):
    results = []
    for index, site in enumerate(sites):
        stem = output / f"{group}-{index:04d}"
        evidence, record = stem.with_suffix(".npz"), stem.with_suffix(".json")
        if record.is_file() and evidence.is_file():
            existing = json.loads(record.read_text())
            if any(existing[k] != v for k, v in site.items()):
                raise ValueError(f"Checkpoint sample mismatch in {record}")
            results.append(existing)
            continue
        summary, arrays = analysis.analyze(site, group, index)
        staging = stem.with_suffix(".partial.npz")
        np.savez_compressed(staging, **arrays)
        staging.replace(evidence)
        publish(record, summary)
        results.append(summary)
        if group != "main" or (index + 1) % 10 == 0:
            print(f"{group} {index + 1}/{len(sites)} at ({site['row']}, {site['column']}) "
                  f"took {summary['seconds']:.2f} s, replay {summary['replay']['planes']}", flush=True)
    return results


def summarize(sites, populations):
    groups = {name: [site for site in sites if site["stratum"] == name] for name in populations}
    for site in sites:
        site["any_material"] = bool(site["material"])
        site["any_relative_fail"] = bool(site["relative_fail"])
        site["lander_changed"] = bool(site["lander"]["changed_hours_months"])
        site["hibernation_changed"] = any(site["hibernation"]["both"][key] > 0
                                          for key in ("changed_hours_months", "availability_months"))
        site["lander_changed_months"] = site["lander"]["changed_hours_months"]
        site["lander_comparable_months"] = site["lander"]["comparable_months"]
        site["hibernation_changed_months"] = sum(site["hibernation"]["both"][key] for key in
                                                ("changed_hours_months", "availability_months"))
        site["earth_changed_steps"] = site["plane_changes"][2]
        site["solar_partial_changed_steps"], site["solar_full_changed_steps"] = site["plane_changes"][:2]
    binary = {field: binary_estimate({name: [s[field] for s in v] for name, v in groups.items()}, populations)
              for field in ("any_material", "any_relative_fail", "lander_changed", "hibernation_changed")}
    rates = weighted_ratios(groups, populations, [
        ("sensitive", "steps"), ("material_sensitive", "sensitive"), ("material", "steps"),
        ("relative_fail_sensitive", "sensitive"), ("relative_fail", "steps"),
        ("earth_changed_steps", "steps"), ("solar_partial_changed_steps", "steps"),
        ("solar_full_changed_steps", "steps"),
        ("lander_changed_months", "lander_comparable_months"),
        ("hibernation_changed_months", "hibernation_eligible_months"),
        ("signed_sun_hours", None), ("absolute_sun_hours", None), ("false_lit", None), ("false_dark", None),
    ])
    sensitive = [site for site in sites if site["sensitive"]]
    quantiles = [0.5, 0.9, 0.95, 0.99]
    distribution = dict(probabilities=quantiles)
    if sensitive:
        distribution["material_share_of_sensitive_time"] = weighted_quantiles(
            [site["material_sensitive"] / site["sensitive"] for site in sensitive],
            [1 / site["inclusion_probability"] for site in sensitive], quantiles)
    variants = {}
    for variant in ("sun_only", "earth_only", "both"):
        fields = list(sites[0]["hibernation"][variant])
        variant_groups = {
            name: [{**s["hibernation"][variant], "eligible": s["hibernation_eligible_months"]} for s in rows]
            for name, rows in groups.items()
        }
        variants[variant] = weighted_ratios(variant_groups, populations, [
            (field, "eligible") for field in fields if field.endswith("_months")], replicates=2000)
    return dict(binary=binary, rates=rates, hibernation_variants=variants, per_site_distribution=distribution,
                stratum_totals={
                    name: dict(sites=len(rows), eligible_hibernation_sites=sum(
                        s["hibernation_eligible_months"] > 0 for s in rows), pixels_with_sensitive_time=sum(
                        s["sensitive"] > 0 for s in rows), sensitive_steps=sum(s["sensitive"] for s in rows),
                        material_sensitive_steps=sum(s["material_sensitive"] for s in rows))
                    for name, rows in groups.items()
                },
                raw_denominators=dict(sites=len(sites), time_steps=sum(s["steps"] for s in sites),
                                      sensitive_steps=sum(s["sensitive"] for s in sites)),
                replay=dict(planes=np.sum([s["replay"]["planes"] for s in sites], axis=0).tolist(),
                            lander_months=sum(s["replay"]["lander_months"] for s in sites),
                            hibernation_months=sum(s["replay"]["hibernation_months"] for s in sites)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dem", type=Path, default=DEMS / "ldem_80s_20m.clipped.tif")
    parser.add_argument("--outer", type=Path, nargs="+", default=[DEMS / "ldem_70s_118m.tif"])
    parser.add_argument("--horizons", type=Path, default=SCENARIO / "lighting/horizons")
    parser.add_argument("--light-store", type=Path, default=SCENARIO / "light_store")
    parser.add_argument("--lander", type=Path, default=SCENARIO / "lander_sun_longest_period.tif")
    parser.add_argument("--hibernation", type=Path,
                        default=SCENARIO / "safe_havens/safe_haven_stage_1_hibernation_hours.tif")
    parser.add_argument("--merge-hours", type=float, default=24)
    parser.add_argument("--degenerate-hours", type=float, default=24)
    parser.add_argument("--max-slope-deg", type=float, default=15)
    parser.add_argument("--sample-size", type=int, default=360)
    parser.add_argument("--minimum-stratum", type=int, default=24)
    parser.add_argument("--pilot-per-stratum", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--pilot-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if min(args.minimum_stratum, args.pilot_per_stratum) < 1:
        parser.error("Minimum and pilot allocations must be positive")
    args.output.mkdir(parents=True, exist_ok=True)

    with ExitStack() as stack:
        analysis = Analysis(args, stack)
        inputs = analysis.input_record()
        run_input = args.output / "run-input.json"
        if not run_input.exists() and any(args.output.glob("pilot-*.json")):
            raise ValueError("Existing pilot checkpoints have no run-input manifest. Use a new output directory.")
        freeze(run_input, dict(input=inputs, pilot_seed=args.seed, pilot_per_stratum=args.pilot_per_stratum))
        print("Counting population and drawing probability samples", flush=True)
        patches, counts, coverage = build_frame(
            analysis.dem, analysis.inventory, analysis.light_keys, PATCH_SIZE)
        populations = counts.sum(axis=0)
        pilot = draw_sites(analysis.dem, patches, counts, np.minimum(populations, args.pilot_per_stratum),
                           PATCH_SIZE, args.seed)
        target = [dict(row=row, column=column) for row, column in TARGETS]
        pilot_results = run_sites(analysis, args.output, "pilot", pilot)
        target_results = run_sites(analysis, args.output, "target", target)
        publish(args.output / "pilot.json", dict(pilot=pilot_results, targets=target_results, coverage=coverage,
                populations=dict(zip(STRATA, populations.tolist(), strict=True)), input=inputs))
        if args.pilot_only:
            return
        main_sites = draw_sites(analysis.dem, patches, counts,
                                allocate(populations, args.sample_size, args.minimum_stratum),
                                PATCH_SIZE, args.seed + 1)
        population = {name: int(n) for name, n in zip(STRATA, populations, strict=True) if n}
        manifest = dict(input=inputs, coverage=coverage, populations=population,
                        pilot_seed=args.seed, main_seed=args.seed + 1, pilot=pilot, main=main_sites, targets=target)
        freeze(args.output / "sample.json", manifest)
        result = run_sites(analysis, args.output, "main", main_sites)
        publish(args.output / "statistics.json", summarize(result, population))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Publish the statistical audit and compact paired evidence from a completed run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from audit_lighting_accuracy import digest, publish
from lighting_audit_products import encode_hibernation, outcome_delta
from lighting_audit_sampling import weighted_quantiles, weighted_ratios


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def percent(value):
    return "undefined" if value is None else f"{100 * value:.3g}%"


def interval(item):
    bounds = item["interval95"]
    return "unresolved" if bounds is None else f"{percent(bounds[0])} to {percent(bounds[1])}"


def pass_target(item, target):
    error_bounds = item["interval95"]
    if error_bounds is None:
        return "sample uncertainty is unresolved"
    lower, upper = 1 - error_bounds[1], 1 - error_bounds[0]
    bounds = f"95% interval {lower:.2%} to {upper:.2%}"
    if lower >= target:
        return f"{bounds} supports the target"
    if upper < target:
        return f"{bounds} falls below the target"
    return f"{bounds} straddles the target"


def collect(run):
    manifest = read_json(run / "sample.json")
    stats = read_json(run / "statistics.json")
    pilot = read_json(run / "pilot.json")
    fitted = read_json(run / "fitted.json")
    main = [read_json(run / f"main-{i:04d}.json") for i in range(len(manifest["main"]))]
    sites = main + pilot["pilot"] + pilot["targets"]
    data = {}
    for s in sites:
        file = run / f"{s['group']}-{s['index']:04d}.npz"
        with np.load(file) as packed:
            s["lander"] = outcome_delta(*packed["lander"], manifest["input"]["time"]["step_hours"])
            for key in packed.files:
                if key in ("coarse", "half"):
                    data.setdefault(key + "_angles", []).append(packed[key][:, 0])
                elif key == "month_metric_names":
                    data[key] = packed[key]
                else:
                    data.setdefault(key, []).append(packed[key])
    data = {key: np.asarray(value) for key, value in data.items()}
    data.update(rows=np.asarray([s["row"] for s in sites]), columns=np.asarray([s["column"] for s in sites]),
                groups=np.asarray([s["group"] for s in sites]), indices=np.asarray([s["index"] for s in sites]),
                months=np.asarray(manifest["input"]["months"]))

    metric_names = data["month_metric_names"].tolist()
    metrics = data["month_metrics"][:len(main)]
    weights = 1 / np.array([s["inclusion_probability"] for s in main])
    means = np.average(metrics, axis=0, weights=weights)
    plane_means = np.average(data["planes_monthly"][:len(main)], axis=0, weights=weights)
    monthly = []
    for month, values, plane in zip(data["months"], means, plane_means, strict=True):
        month_metrics = dict(zip(metric_names, values.tolist(), strict=True))
        monthly.append(dict(month=str(month), weighted_per_site=month_metrics,
                            weighted_threshold_changes_per_site=plane.tolist()))
    # Compare encoded production and reference products with the on-disk month values.
    hibernation = data["hibernation"][:len(main)]
    stored = data["hibernation_saved"][:len(main)]
    lander_changed = data["lander"][:len(main), 1] != data["lander_saved"][:len(main)]
    hibernation_changed = encode_hibernation(hibernation[:, 3], 255) != stored
    lander_hours = np.abs(data["lander"][:len(main), 1].astype(float) -
                          data["lander_saved"][:len(main)]) * manifest["input"]["time"]["step_hours"]
    hibernation_hours = np.abs(hibernation[:, 3] - hibernation[:, 0])
    groups = {name: [] for name in manifest["populations"]}
    for index, site in enumerate(main):
        groups[site["stratum"]].append(dict(
            saved_lander_changed=int(lander_changed[index].sum()),
            saved_hibernation_changed=int(hibernation_changed[index].sum()),
            lander_delta_at_least_24h=int((lander_hours[index] >= 24).sum()),
            hibernation_delta_at_least_24h=int((hibernation_hours[index] >= 24).sum()),
            months=len(data["months"]), eligible=site["hibernation_eligible_months"],
        ))
    stats["saved_value_impact"] = weighted_ratios(groups, manifest["populations"], [
        ("saved_lander_changed", "months"), ("saved_hibernation_changed", "eligible"),
        ("lander_delta_at_least_24h", "months"), ("hibernation_delta_at_least_24h", "eligible")])
    stats["changed_month_magnitudes_hours"] = {}
    for name, magnitudes in (("lander", lander_hours), ("hibernation_comparable", hibernation_hours)):
        selected = np.isfinite(magnitudes) & (magnitudes > 0)
        if selected.any():
            stats["changed_month_magnitudes_hours"][name] = dict(zip(
                ("median", "p90", "p95"), weighted_quantiles(
                    magnitudes[selected], np.broadcast_to(weights[:, None], magnitudes.shape)[selected],
                    [.5, .9, .95]), strict=True))
    for index, month in enumerate(monthly):
        month["weighted_lander_changed_share"] = float(np.average(lander_changed[:, index], weights=weights))
        eligibility = np.array([site["hibernation_eligible_months"] > 0 for site in main])
        month["weighted_hibernation_changed_share_if_eligible"] = (
            float(np.average(hibernation_changed[eligibility, index], weights=weights[eligibility]))
            if eligibility.any() else None)
    tie_path = run / "replay-ties.json"
    replay_details = [item for s in sites for item in s["replay"].get("differences", [])]
    if not replay_details and tie_path.exists():
        replay_details = read_json(tie_path)
    return dict(manifest=manifest, statistics=stats, monthly=monthly, sites=sites, fitted_targets=fitted,
                report_source_sha256={path.name: digest(path) for path in (
                    Path(__file__), Path(__file__).with_name("audit_lighting_target_rays.py"),
                    Path(__file__).with_name("lighting_audit_products.py"))},
                replay_tie_diagnostics=replay_details), data


def render(result):
    main = [s for s in result["sites"] if s["group"] == "main"]
    pilot = [s for s in result["sites"] if s["group"] == "pilot"]
    targets = [s for s in result["sites"] if s["group"] == "target"]
    manifest, stats = result["manifest"], result["statistics"]
    rates, binary, raw = stats["rates"], stats["binary"], stats["raw_denominators"]
    weights = [1 / s["inclusion_probability"] for s in main]
    inputs = manifest["input"]
    hours = inputs["time"]["step_hours"]
    population = sum(manifest["populations"].values())
    exposures = rates["sensitive"]["weighted_numerator_per_site"] * hours
    affected = rates["material"]["weighted_numerator_per_site"] * hours
    lines = [
        "# South-polar lighting accuracy audit",
        "",
        f"An estimated **{percent(rates['material_sensitive']['estimate'])} of horizon-sensitive hours** changed "
        f"by more than five percentage points of Sun visibility (95% interval "
        f"{interval(rates['material_sensitive'])}). Horizon-sensitive hours accounted for "
        f"{percent(rates['sensitive']['estimate'])} of all hours. The all-hours material error rate was "
        f"{percent(rates['material']['estimate'])}, equivalent to an estimated {affected:,.1f} hours per "
        f"pixel over eight years.",
        "",
        f"A stratified probability sample of {len(main)} pixels represents {population:,} raster nodes. "
        f"Each site used {inputs['time']['steps']:,} {hours:g}-hour steps from "
        f"{inputs['time']['start'][:16]} to {inputs['time']['last'][:16]} UTC, inclusive. "
        f"The raw sample contains {raw['time_steps']:,} pixel-times, including "
        f"{raw['sensitive_steps']:,} sensitive observations. The estimates weight pixels by the inverse of "
        f"their inclusion probabilities. The {len(pilot)} pilot and {len(targets)} targeted sites are diagnostic.",
        "",
        "## Sun and Earth",
        "",
        "Sensitive hours include partial Sun under either horizon and opposite fully lit and dark predictions. "
        "Partial Sun uses the same numerical tolerance for full Sun as the production store. Relative errors "
        "are measured against the reference, with any positive production fraction counted as a relative "
        "failure when the reference is zero.",
        "",
        "| Measurement | Estimate | 95% interval |",
        "|---|---:|---:|",
    ]
    for name, label in [
        ("sensitive", "Horizon-sensitive hours / all hours"),
        ("material_sensitive", "Change >5 percentage points / sensitive hours"),
        ("material", "Change >5 percentage points / all hours"),
        ("relative_fail_sensitive", "Relative error >5% / sensitive hours"),
        ("relative_fail", "Relative error >5% / all hours"),
        ("solar_partial_changed_steps", "Power threshold (0.2) changes / all hours"),
        ("solar_full_changed_steps", "Full-Sun threshold changes / all hours"),
        ("earth_changed_steps", "Earth visibility (2°) changes / all hours"),
    ]:
        lines.append(f"| {label} | {percent(rates[name]['estimate'])} | {interval(rates[name])} |")
    lines += [
        "",
        f"The estimated pixel averaged {exposures:,.1f} sensitive hours. Production minus reference integrated "
        f"Sun was {rates['signed_sun_hours']['estimate']:+,.2f} sun-equivalent hours per pixel. Integrating "
        f"absolute errors gave {rates['absolute_sun_hours']['estimate']:,.2f} sun-equivalent hours. "
        f"Production predicted light in {rates['false_lit']['estimate'] * hours:,.1f} hours when the reference "
        f"gave zero, and darkness in {rates['false_dark']['estimate'] * hours:,.1f} hours when the reference "
        f"gave positive Sun, per pixel.",
        "",
        f"Substituting the reference horizon gained "
        f"{np.average([s['earth_visibility_gained_steps'] for s in main], weights=weights) * hours:,.1f} "
        f"hours of Earth visibility and lost "
        f"{np.average([s['earth_visibility_lost_steps'] for s in main], weights=weights) * hours:,.1f} "
        "hours per pixel over the record.",
        "",
        "| Pixel diagnostic | Estimated map share | 95% interval |",
        "|---|---:|---:|",
    ]
    for key, label in [("any_material", "At least one change >5 percentage points"),
                       ("any_relative_fail", "At least one relative failure >5%"),
                       ("lander_changed", "At least one changed lander month"),
                       ("hibernation_changed", "At least one changed hibernation month across the full frame")]:
        lines.append(f"| {label} | {percent(binary[key]['estimate'])} | {interval(binary[key])} |")
    quantiles = stats["per_site_distribution"].get("material_share_of_sensitive_time")
    if quantiles:
        lines += ["", "Across pixels with sensitive hours, the weighted 50th, 90th, 95th and 99th percentiles "
                  f"of their material error rates were {', '.join(percent(value) for value in quantiles)}."]
    lines += [
        "",
        "Time and pixel-month intervals use a stratified bootstrap of pixels. Binary pixel intervals invert "
        "sampling without replacement within each stratum and combine simultaneous stratum bounds. "
        "The binary criterion of any error measures how widespread errors are over eight years. The "
        "conditional rate measures how often they occur when illumination is sensitive.",
        "",
        "| Accuracy target | Production pass rate | Evidence |",
        "|---|---:|---|",
        f"| 99% of all hours within 5% relative error | {1 - rates['relative_fail']['estimate']:.2%} | "
        f"{pass_target(rates['relative_fail'], 0.99)} |",
        f"| 95% of sensitive hours within 5 percentage points | {1 - rates['material_sensitive']['estimate']:.2%} | "
        f"{pass_target(rates['material_sensitive'], 0.95)} |",
        "",
        f"For comparison, the absolute five-percentage-point pass rate is "
        f"{1 - rates['material']['estimate']:.2%} over all hours. The relative pass rate is "
        f"{1 - rates['relative_fail_sensitive']['estimate']:.2%} over sensitive hours.",
        "",
        "## Saved product replay and impact",
        "",
        "The replay uses saved packed planes, the production monthly reducers and the same 15° Horn slope "
        "mask, 24-hour merge interval and 24-hour degenerate-outage window for hibernation. "
        "The reference uses a 0.2 solar power threshold and 2° Earth clearance. The lander duration uses "
        "the full-Sun threshold. Run lengths reaching the analysis stop reflect the available record.",
        "",
        f"Across {len(main)} main sites, the lighting calculation reproduced the three saved planes with "
        f"{stats['replay']['planes']} mismatching bits (partial Sun, full Sun, Earth). Replaying saved planes "
        f"produced {stats['replay']['lander_months']} lander and {stats['replay']['hibernation_months']} "
        f"hibernation mismatches against {len(main) * len(inputs['months']):,} saved pixel-month values per raster.",
        "",
    ]
    for tie in result["replay_tie_diagnostics"]:
        name = ("partial Sun", "full Sun", "Earth")[tie["plane"]]
        lines.append(f"The {name} replay difference at ({tie['row']}, {tie['column']}) and "
                     f"{tie['time_utc'][:16]} UTC had a recomputed value of "
                     f"`{tie['recomputed_value']:.10f}`. Its saved bit was "
                     f"`{int(tie['saved_bit'])}` and its recomputed bit was `{int(tie['recomputed_bit'])}`.")
    if result["replay_tie_diagnostics"]:
        lines.append("")
    lines += [
        "| Change after substituting reference horizons | Sample changes / sample denominator | Map estimate | 95% interval |",
        "|---|---:|---:|---:|",
    ]
    land_n = sum(s["lander"]["comparable_months"] for s in main)
    haven_n = sum(s["hibernation_eligible_months"] for s in main)
    item = rates["lander_changed_months"]
    lines.append(f"| Lander duration | {sum(s['lander']['changed_hours_months'] for s in main):,} / "
                 f"{land_n:,} | {percent(item['estimate'])} | {interval(item)} |")
    item = rates["hibernation_changed_months"]
    haven_changes = sum(s["hibernation"]["both"][key] for s in main
                        for key in ("changed_hours_months", "availability_months"))
    lines.append(f"| Hibernation value or no-event status in eligible pixels | {haven_changes:,} / {haven_n:,} | "
                 f"{percent(item['estimate'])} | {interval(item)} |")
    for key, label in [("lost_48h_months", "Loss of 48 h haven eligibility"),
                       ("gained_48h_months", "Gain of 48 h haven eligibility"),
                       ("lost_72h_months", "Loss of 72 h haven eligibility"),
                       ("gained_72h_months", "Gain of 72 h haven eligibility")]:
        item = stats["hibernation_variants"]["both"][key]
        hits = sum(s["hibernation"]["both"][key] for s in main)
        lines.append(f"| {label} | {hits:,} / {haven_n:,} | {percent(item['estimate'])} | {interval(item)} |")
    lines += [
        "",
        "| Hibernation input replaced | Changed hours at comparable months | Changed availability |",
        "|---|---:|---:|",
    ]
    for key, label in [("sun_only", "Sun"), ("earth_only", "Earth"), ("both", "Sun and Earth")]:
        count, availability = [sum(s["hibernation"][key][field] for s in main)
                               for field in ("changed_hours_months", "availability_months")]
        lines.append(f"| {label} | {count:,} | {availability:,} |")
    lines += [
        "",
        "Hibernation effects above use unencoded durations. The estimated share of eligible saved byte values "
        f"that would change is {percent(stats['saved_value_impact']['saved_hibernation_changed']['estimate'])} "
        f"(95% interval {interval(stats['saved_value_impact']['saved_hibernation_changed'])}).",
        "",
    ]
    for key, label in [("lander_delta_at_least_24h", "Lander duration"),
                       ("hibernation_delta_at_least_24h", "Comparable hibernation duration")]:
        item = stats["saved_value_impact"][key]
        lines.append(f"- {label} changed by at least 24 hours in {percent(item['estimate'])} of "
                     f"eligible pixel-months (95% interval {interval(item)}).")
    lines += [
        "",
        f"The largest observed lander change was {max(s['lander']['max_absolute_hours'] for s in main):g} hours. "
        f"The largest hibernation change in comparable months was "
        f"{max(s['hibernation']['both']['max_absolute_hours'] for s in main):,.0f} hours. At two outermost "
        "pixels the reference gave a merged shadow spanning the record. The audit retains "
        "unencoded hibernation hours when comparing paired reductions. Saved byte rasters saturate at 510 hours "
        "and use the same code for no event as for saturation.",
        "",
        "## Where errors occur",
        "",
        "| Stratum | Map pixels | Sampled pixels | Sensitive hours with >5 pp error | Pixels with any >5 pp error |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, counts in stats["stratum_totals"].items():
        sites = binary["any_material"]["by_stratum"][name]
        sensitivity = (counts["material_sensitive_steps"] / counts["sensitive_steps"]
                       if counts["sensitive_steps"] else None)
        lines.append(f"| {name.replace('_', ' ')} | {sites['population']:,} | {sites['sites']} | "
                     f"{percent(sensitivity)} | {sites['hits']} / {sites['sites']} |")
    edge_strata = {"outermost_posts", "upper_right_edge", "other_edges"}
    all_failures = sum(s["material_sensitive"] * w for s, w in zip(main, weights, strict=True))
    edge_failures = sum(s["material_sensitive"] * w for s, w in zip(main, weights, strict=True)
                        if s["stratum"] in edge_strata)
    original_sensitive = sum(s["sensitive"] * w for s, w in zip(main, weights, strict=True))
    if all_failures:
        lines += [
            "",
            f"The edge strata account for {percent(edge_failures / all_failures)} of weighted material "
            f"failures. If every failure at those pixels were fixed, "
            f"{percent((all_failures - edge_failures) / original_sensitive)} of the original sensitive "
            "hours would still fail. This counterfactual uses the original sensitive-hours denominator.",
        ]
    lines += [
        "",
        "The frame excludes DEM nodata and patches missing horizons or light-store files. Counts for this run "
        f"were {manifest['coverage']['invalid_dem']:,} invalid DEM nodes and "
        f"{sum(n for name, n in manifest['coverage'].items() if name != 'invalid_dem'):,} valid nodes with "
        "missing coverage. The hibernation denominator excludes slope-masked pixels.",
        "",
        "## Named rays",
        "",
        "| Pixel (row, column) / bin | Stored | CPU hierarchy | Dense on fitted ray | Direct ray | Sun steps >5 pp | Earth bit changes |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for s in result["fitted_targets"]:
        passes = s["fitted_passes"]
        dense = max(p["dense"][-1]["angle_deg"] for p in passes if p["dense"][-1]["angle_deg"] is not None)
        impact = s["single_bin_impact"]
        lines.append(f"| ({s['row']}, {s['column']}) / {s['bin']} | {s['stored_deg']:.3f}° | "
                     f"{passes[-1]['baseline_running_deg']:.3f}° | {dense:.3f}° | {s['direct_deg']:.3f}° | "
                     f"{impact['solar_steps_over_5pp']} | {impact['earth_steps_changed']} |")
    lines += [
        "",
        "The dense maxima of the first three rays fall within ordinary level-0 advances on the fitted primary "
        "pass. At the last-column pixel, the fitted ray starts outside the primary's bilinear support and "
        "contributes no primary samples. The independent direct ray has primary support for that bin. "
        "The stored and CPU hierarchy angles differ by up to 0.043° on these targeted rays. "
        "The step and bit counts use a counterfactual that replaces only the listed bin and spans the "
        "full product time grid at that pixel.",
        "",
        "## Numerical scope",
        "",
    ]
    for key, qualifier in (("coarse_to_half", "Halving spacing"), ("half_to_final", "Quarter-spacing refinements")):
        planes = np.sum([s["convergence"][key]["planes"] for s in main], axis=0).tolist()
        solar = sum(s["convergence"][key]["solar_steps_over_5pp"] for s in main)
        lander = sum(s["convergence"][key]["lander_months"] for s in main)
        haven = sum(s["convergence"][key]["hibernation_months"] for s in main)
        lines.append(f"- {qualifier} changed {planes} bits on the three planes and {solar:,} Sun fractions by "
                     f"more than five percentage points. The corresponding changes affected {lander:,} lander "
                     f"and {haven:,} encoded hibernation pixel-months.")
    lines += [
        f"- All bins were traced at two spacings. The third spacing covered "
        f"{sum(s['quarter_bins'] for s in main):,} of {len(main) * 1440:,} main rays, including every bin "
        f"at {sum(s['full_refinement'] for s in main)} main sites. Results use the largest sampled "
        "elevation across refinements. Confidence intervals measure sample uncertainty. The convergence "
        "counts characterize numerical sensitivity at the available DEM resolution.",
        "- The paired calculation uses the existing lighting model and original two-hour sampling. The estimates "
        "apply to the saved lander and hibernation products at sampled pixels. Rover flood, seed selection "
        "and chain products require a spatial replay.",
        "",
        f"Main site processing took {sum(s['seconds'] for s in main) / 60:.1f} minutes in total, "
        "excluding input loading, inventory and summary generation.",
        "",
        "The JSON records the sampling manifest, input identities, per-site diagnostics, inference and "
        "month-by-month statistics. The NPZ contains the actual horizon profiles and monthly results "
        "keyed by group and site index. Its ray columns are horizon angle, limiting range, limiting DEM "
        "(zero based), invalid sample count, then start range, end range and coverage flag for each DEM.",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="Base path for MD, JSON, and NPZ")
    args = parser.parse_args()
    result, data = collect(args.run)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    publish(args.output.with_suffix(".json"), result)
    staging = args.output.with_suffix(".partial.npz")
    np.savez_compressed(staging, **data)
    staging.replace(args.output.with_suffix(".npz"))
    report = args.output.with_suffix(".md")
    staging = report.with_suffix(".partial")
    staging.write_text(render(result), encoding="utf-8")
    staging.replace(report)


if __name__ == "__main__":
    main()

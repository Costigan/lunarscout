#!/usr/bin/env python3
"""Benchmark replacing fitted samples below 40 m while preserving the march."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from audit_lighting_accuracy import publish
from benchmark_dem_handoff import (
    AUDIT, choose_tiles, compare_outputs, lighting_vectors, load_dems, telemetry,
)
from benchmark_supplemental_prefix import REGRESSION_RAY
from lunarscout._numba_horizon.cuda_horizon_prefix import build_prefix_kernel
from lighting_audit_reference import DirectReference
from lunarscout._cuda_runtime import import_numba_cuda
from lunarscout._numba_horizon.cuda_backend import _CANDIDATE_FAILURE_BASE, _build_kernels
from lunarscout._numba_horizon.cuda_horizon_handoff import HandoffCudaSession
from lunarscout._numba_horizon.file_format import HorizonTileStore, read_horizon_tile
from lunarscout._numba_horizon.pipeline import enumerate_patches
from lunarscout.horizon import _run_horizon_pipeline


def build_selection_kernel(cuda):
    @cuda.jit
    def select(output, corrected, rejected, stage):
        index = cuda.grid(1)
        pixels = output.shape[0]
        if index >= pixels * output.shape[1]:
            return
        azimuth, pixel = divmod(index, pixels)
        if stage == 0:
            corrected[pixel, azimuth] = -math.inf
            rejected[pixel, azimuth] = -math.inf
        else:
            control = output[pixel, azimuth]
            if math.isnan(control) or control >= _CANDIDATE_FAILURE_BASE:
                # An interval-budget error is more specific than the enclosing pass error.
                if not corrected[pixel, azimuth] >= _CANDIDATE_FAILURE_BASE:
                    corrected[pixel, azimuth] = control
            if stage == 1:
                output[pixel, azimuth] = -math.inf
            else:
                output[pixel, azimuth] = corrected[pixel, azimuth]

    return select


class ReplacementSession(HandoffCudaSession):
    _kernels = None

    def __init__(self, dems, *, recovery, **options):
        super().__init__(dems, **options)
        self._recovery = recovery
        if ReplacementSession._kernels is None:
            ReplacementSession._kernels = (
                _build_kernels(self._cuda, handoff=True, replace_prefix=True, prefix_recovery=True)[-1],
                build_prefix_kernel(self._cuda),
                build_selection_kernel(self._cuda),
            )

    def _launch_production_pass(self, slot, blocks, threads, pass_index, arguments):
        stream = slot.stream if slot.stream is not None else 0
        state = self._tile_state[id(slot)]
        march, prefix, select = self._kernels
        dem_count = len(self._contexts)
        output = arguments[-1]
        if "corrected" not in state:
            state["corrected"] = self._cuda.device_array(output.shape, np.float32, stream=stream)
            state["rejected"] = self._cuda.device_array(output.shape, np.float32, stream=stream)
            # Single-DEM production does not need a handoff buffer. The prefix
            # also avoids touching it when there is only one DEM.
        corrected = state["corrected"]
        rejected = state["rejected"]
        if pass_index == 0:
            state["passes"] = []
            select[blocks, threads, stream](output, corrected, rejected, np.int32(0))
        context = self._contexts[pass_index]
        call = (
            *arguments, *state["coordinates"][pass_index], state["azimuths"], state["buffer"],
            self.prefix_metres, np.float32(context.ray_limit_m), corrected, rejected,
        )
        state["passes"].append(call)
        march[blocks, threads, stream](*call, False)
        if pass_index + 1 < dem_count:
            return
        _, primary, _, _, _, _, _, _, x, y, width, height, _, _, observer_height, _ = arguments
        for index, context in enumerate(self._contexts):
            prefix[blocks, threads, stream](
                primary, self._production_device_pyramids[index][0],
                *state["coordinates"][index], state["azimuths"], state["buffer"], corrected,
                x, y, width, height, np.int32(index), np.int32(dem_count),
                np.float32(context.dem.projection.radius_m), np.float32(context.map_resolution_m),
                np.float32(context.ray_limit_m), observer_height,
            )
        if self._recovery:
            select[blocks, threads, stream](output, corrected, rejected, np.int32(1))
            for call in state["passes"]:
                march[blocks, threads, stream](*call, True)
        select[blocks, threads, stream](output, corrected, rejected, np.int32(2))
        state["passes"].clear()


def smoke(cuda):
    """Force a maximum below 40 m, a post-40 m maximum, and a useful culled interval."""
    from numba import float32
    from numba.cuda import libdevice

    simulator = bool(cuda.config.ENABLE_CUDASIM)
    if simulator:
        from types import SimpleNamespace

        cuda.local = SimpleNamespace(array=lambda size, dtype: np.empty(size, dtype=np.float32))
        libdevice.fmaf = lambda a, b, c: np.float32(float(a)*float(b)+float(c))
    march = _build_kernels(cuda, handoff=True, traversal_only=True, trace_traversal=True,
                           replace_prefix=True, prefix_recovery=True)
    production = _build_kernels(cuda, handoff=True, traversal_only=True, trace_traversal=True,
                                replace_prefix=True)
    ordinary = _build_kernels(cuda, handoff=True, traversal_only=True, trace_traversal=True)

    @cuda.jit
    def trace(terrain, mips, levels, result, ranges, sectors, work):
        zero, one = float32(0), float32(1)
        lo, hi = float32(.001), float32(.15)
        far = cuda.local.array(1, dtype=float32)
        state = cuda.local.array(3, dtype=float32)
        state[0] = state[1] = float32(-math.inf)
        state[2] = float32(4096)
        args = (zero, one, float32(50), zero, zero, zero, zero, zero, zero, zero,
                lo, hi, lo, one, zero, zero, terrain, mips, levels,
                zero, float32(1737400), float32(20), 0, float32(-math.inf), lo, hi,
                zero, zero, False, (ranges, sectors, work))
        result[0] = ordinary(*args, 0, True, far, None)
        result[1] = march(*args, 1, True, far, None, state, False)
        result[2] = state[0]
        result[3] = state[1]
        result[4] = march(*args, 2, True, far, None, state, True)
        result[5] = state[0]
        result[6] = state[2]
        retained = cuda.local.array(1, dtype=float32)
        retained[0] = float32(-math.inf)
        result[7] = production(*args, 3, True, far, None, retained)
        result[8] = retained[0]

    # At 1 m, the 10 m post ahead of the origin gives a slope just under
    # 0.5. The 16 m crest later gets culled by that early maximum.
    terrain = np.zeros((3, 11), np.float32)
    terrain[:, 1] = 10
    terrain[:, 4] = 16
    terrain[:, 7] = 4
    terrain[2, 7] = 100  # Raise the bound without raising samples along row 1.
    result = np.zeros(9, np.float32)
    d_result = cuda.to_device(result)
    ranges = cuda.to_device(np.zeros((4, 256), np.float32))
    sectors = cuda.to_device(np.zeros((4, 256), np.int32))
    work = cuda.to_device(np.zeros((4, 4), np.int32))
    trace[1, 1](
        cuda.to_device(terrain), cuda.to_device(np.zeros(1, np.float32)),
        cuda.to_device(np.array([[0, 0, 11, 3]], np.int32)), d_result, ranges, sectors, work,
    )
    for recorded in (ranges, sectors, work):
        ordinary_trace, instrumented_trace, recovery_trace, production_trace = recorded.copy_to_host()
        np.testing.assert_array_equal(ordinary_trace, instrumented_trace)
        np.testing.assert_array_equal(ordinary_trace, recovery_trace)
        np.testing.assert_array_equal(ordinary_trace, production_trace)
    steps = int(work.copy_to_host()[0, 0])
    assert 0 < steps <= ranges.shape[1]
    (baseline, control, later, rejected, replay, recovered, remaining,
     production_control, production_later) = map(float, d_result.copy_to_host())
    assert baseline == control == replay == production_control
    assert later == production_later
    assert later < recovered < baseline and rejected > later and 0 <= remaining < 4096, (
        baseline, later, rejected, recovered, remaining,
    )
    return dict(control_slope=control, post_40_slope=later, rejected_bound=rejected,
                recovered_slope=recovered, additional_samples=4096-int(remaining),
                original_steps_preserved=steps)


def session_smoke(*, recovery=True):
    """Exercise prefix selection and the fitted replay through the session hooks."""
    from lunarscout._numba_horizon.geometry import (
        DemGrid, GridConvergenceInput, ProjectionParameters, build_subpatch_segments_numba,
    )
    from lunarscout._numba_horizon.pyramid import build_max_pyramid

    projection = ProjectionParameters(1737400, -math.pi/2, 0, 1, 0, 0)
    primary = DemGrid(np.zeros((11, 11), np.float32),
                      np.array([72000, 20, 0, 25000, 0, -20], float), projection)
    outer = DemGrid(np.full((30, 30), 2, np.float32),
                    np.array([71800, 20, 0, 25200, 0, -20], float), projection)
    dems = primary, outer
    segments, *_ = build_subpatch_segments_numba(
        dems, tile_column=9, tile_row=5, tile_width=2, azimuth_count=8,
        maximum_distance_m=1_000_000, observer_elevation_m=0, subpatch_size=2,
        grid_convergence=GridConvergenceInput(0, 0, 0), parallel=False,
    )
    pyramids = tuple(map(build_max_pyramid, dems))
    options = dict(tile_column=9, tile_row=5, tile_width=2, tile_height=2, subpatch_size=2)
    baseline, _ = HandoffCudaSession(dems).subpatch_hierarchical_all_passes(segments, pyramids, **options)
    replacement, _ = ReplacementSession(dems, recovery=recovery).subpatch_hierarchical_all_passes(
        segments, pyramids, **options,
    )
    assert np.isfinite(replacement).all()
    # Major terrain discontinuity is inside 40 m in the middle of this ray.
    np.testing.assert_allclose(replacement[1, 0], baseline[1, 0], atol=1e-6, rtol=0)
    assert 0.08 < replacement[1, 0] < .11
    return dict(rays=replacement.size, dem_passes=len(dems), wall_slope=float(replacement[1, 0]))


def measure(output, *, holdout=False):
    audit = json.loads(AUDIT.read_text())
    inputs = audit["manifest"]["input"]
    dems = load_dems(inputs)
    vectors, hours = lighting_vectors(inputs)
    pilot = choose_tiles(audit, 1, 716)
    selected = choose_tiles(audit, 3, 20261126) if holdout else pilot
    modes = ("baseline", "replacement") if holdout else ("baseline", "replacement", "recovery")
    if holdout:
        pilot_origins = {(tile["tile_x"], tile["tile_y"]) for tile in pilot}
        assert len(selected) == 15 and all(
            (tile["tile_x"], tile["tile_y"]) not in pilot_origins for tile in selected
        )
    else:
        assert len(selected) == 5
    sites = {site["index"]: site for site in audit["sites"] if site["group"] == "main"}
    for tile in selected:
        site = sites[tile["site"]]
        tile["coordinates"] = (site["row"], site["column"])
    y, x, azimuth = REGRESSION_RAY
    if not holdout:
        assert any((p["tile_y"], p["tile_x"]) == (y//128*128, x//128*128) for p in selected)
    patches = {(p.tile_x, p.tile_y): p for p in enumerate_patches(dems[0].width, dems[0].height)}
    matched = [patches[p["tile_x"], p["tile_y"]] for p in selected]
    evidence = output.with_suffix("")
    evidence.mkdir()
    timing, directories = [], {}
    for trial, order in enumerate((modes, modes[::-1]), 1):
        for mode in order:
            directory = evidence / f"{trial}-{mode}"
            directory.mkdir()
            before = telemetry(f"before prefix replacement trial {trial} {mode}")
            started = time.perf_counter()
            try:
                result = _run_horizon_pipeline(
                    dems, directory, observer_height_m=0, compress=True, overwrite=True,
                    progress_callback=None, cancellation_requested=None, _benchmark_patches=matched,
                    _benchmark_session_factory=lambda **options: (
                        HandoffCudaSession(dems, **options) if mode == "baseline"
                        else ReplacementSession(dems, recovery=mode == "recovery", **options)
                    ),
                )
                wall_seconds = time.perf_counter() - started
            finally:
                after = telemetry(f"after prefix replacement trial {trial} {mode}")
            tiles = len(result.output_paths)
            if tiles != len(matched) or result.failed_patches or result.skipped_patches:
                raise RuntimeError(f"Incomplete {mode} trial: {result}")
            hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in result.output_paths}
            if trial == 1:
                directories[mode] = directory
            else:
                assert hashes == next(t["hashes"] for t in timing if t["mode"] == mode)
            timing.append(dict(trial=trial, mode=mode, tiles=tiles,
                               seconds_per_tile=result.wall_seconds/tiles,
                               including_setup_seconds_per_tile=wall_seconds/tiles,
                               hashes=hashes, before=before, after=after))
            publish(evidence / "timings.json", timing)
            print(f"Trial {trial} {mode}: {result.wall_seconds/tiles:.3f} s/tile", flush=True)

    reference = DirectReference(dems)
    profiles = {}
    for tile in selected:
        row, column = tile["coordinates"]
        profiles[tile["site"]] = np.maximum(
            reference.trace(row, column, 0, .5, edge_posts=True)[:, 0],
            reference.trace(row, column, 0, .25, edge_posts=True)[:, 0],
        )
    comparisons = compare_outputs(directories, selected, dems[0], vectors, hours, profiles)
    if holdout:
        return dict(trials=timing, comparisons=comparisons, reference_timestamps=len(vectors[0]))
    regression = dict(row=y, column=x, azimuth_bin=azimuth, reference_deg=float(
        reference.trace(y, x, 0, .25, np.array([azimuth], np.int32), edge_posts=True)[0, 0]))
    counts = dict(replacement_decreased=0, replacement_increased=0, recovery_increased=0)
    for tile in selected:
        row, column = tile["tile_y"], tile["tile_x"]
        baseline, replacement, recovery = [
            read_horizon_tile(HorizonTileStore(directories[mode]).find_existing_path(row, column, 0))
            for mode in modes
        ]
        assert np.all(recovery >= replacement)
        counts["replacement_decreased"] += int(np.count_nonzero(replacement < baseline))
        counts["replacement_increased"] += int(np.count_nonzero(replacement > baseline))
        counts["recovery_increased"] += int(np.count_nonzero(recovery > replacement))
        if (row, column) == (y//128*128, x//128*128):
            for mode, values in zip(modes, (baseline, replacement, recovery)):
                regression[mode] = float(values[y%128, x%128, azimuth])
    assert regression["baseline"] == regression["replacement"] <= regression["recovery"], regression
    return dict(trials=timing, comparisons=comparisons, regression=regression, counts=counts)


def verify_production(output):
    """Check saved zero-height hashes and audit two raised observer heights."""
    audit = json.loads(AUDIT.read_text())
    inputs = audit["manifest"]["input"]
    dems = load_dems(inputs)
    vectors, hours = lighting_vectors(inputs)
    patches = {(p.tile_x, p.tile_y): p for p in enumerate_patches(dems[0].width, dems[0].height)}
    evidence = output.with_suffix("")
    evidence.mkdir()

    def generate(name, sites, height, *, baseline=False):
        directory = evidence / name
        directory.mkdir()
        matched = [patches[tile["tile_x"], tile["tile_y"]] for tile in sites]
        before = telemetry(f"before prefix production validation {name}")
        try:
            result = _run_horizon_pipeline(
                dems, directory, observer_height_m=height, compress=True, overwrite=True,
                progress_callback=None, cancellation_requested=None, _benchmark_patches=matched,
                _benchmark_session_factory=(lambda **kw: HandoffCudaSession(dems, **kw)) if baseline else None,
            )
        finally:
            after = telemetry(f"after prefix production validation {name}")
        assert len(result.output_paths) == len(matched) and not result.failed_patches and not result.skipped_patches
        metrics = dict(tiles=len(matched), seconds_per_tile=result.wall_seconds/len(matched),
                       hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in result.output_paths},
                       before=before, after=after)
        publish(directory / "timing.json", metrics)
        print(f"{name}: {metrics['seconds_per_tile']:.3f} s/tile", flush=True)
        return directory, metrics

    parity = {}
    for name, suffix in (("pilot", ""), ("holdout", "-holdout")):
        prior = json.loads((AUDIT.parent / f"horizon-prefix-replacement{suffix}-results.json").read_text())
        selected = [row["tile"] for row in prior["comparisons"]]
        _, metrics = generate(name, selected, 0)
        expected = next(t["hashes"] for t in prior["trials"] if t["mode"] == "replacement")
        differences = [name for name, digest in metrics["hashes"].items() if expected.get(name) != digest]
        if differences or metrics["hashes"].keys() != expected.keys():
            raise AssertionError(f"Production {name} differs from experimental tiles: {differences}")
        parity[name] = metrics
        publish(evidence / "parity.json", parity)

    # Use one held-out tile per stratum, following the existing selection order.
    by_stratum = {}
    for tile in selected:
        by_stratum.setdefault(tile["stratum"], tile)
    raised_tiles = list(by_stratum.values())
    assert len(raised_tiles) == 5
    raised = {}
    reference = DirectReference(dems)
    for height in (1.5, 10.0):
        base, baseline = generate(f"{height:g}m-baseline", raised_tiles, height, baseline=True)
        current, production = generate(f"{height:g}m-production", raised_tiles, height)
        profiles = {}
        for tile in raised_tiles:
            row, column = tile["coordinates"]
            profiles[tile["site"]] = np.maximum(
                reference.trace(row, column, height, .5, edge_posts=True)[:, 0],
                reference.trace(row, column, height, .25, edge_posts=True)[:, 0],
            )
        comparisons = compare_outputs(
            {"baseline": base, "production": current}, raised_tiles, dems[0], vectors, hours,
            profiles, sampled=False, observer_height_m=height,
        )
        raised[str(height)] = dict(baseline=baseline, production=production, comparisons=comparisons)
        publish(evidence / "raised.json", raised)
    peaks = audit_peak_changes(dems, vectors, hours, evidence, raised)
    return dict(parity=parity, raised=raised, peak_changes=peaks, reference_timestamps=len(vectors[0]))


def audit_peak_changes(dems, vectors, hours, evidence, raised):
    """Check the largest changed ray on each raised-observer tile."""
    reference = DirectReference(dems)
    output = {}
    for label, result in raised.items():
        height = float(label)
        selected, profiles, rays = [], {}, []
        for item in result["comparisons"]:
            tile = item["tile"].copy()
            change = item["horizon_changes"]["production"]
            row, column, azimuth = change["max_location"]
            row += tile["tile_y"]
            column += tile["tile_x"]
            tile["coordinates"] = row, column
            profile = np.maximum(
                reference.trace(row, column, height, .5, edge_posts=True)[:, 0],
                reference.trace(row, column, height, .25, edge_posts=True)[:, 0],
            )
            selected.append(tile)
            profiles[tile["site"]] = profile
            rays.append(dict(row=row, column=column, azimuth_bin=azimuth,
                             baseline_deg=change["control_at_max"],
                             production_deg=change["value_at_max"], reference_deg=float(profile[azimuth])))
        directories = {name: evidence / f"{height:g}m-{name}" for name in ("baseline", "production")}
        comparisons = compare_outputs(
            directories, selected, dems[0], vectors, hours, profiles,
            sampled=False, observer_height_m=height,
        )
        for ray, comparison in zip(rays, comparisons, strict=True):
            ray["reference_pixel"] = comparison["audited_reference_pixel"]
        output[label] = rays
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("smoke", "measure", "holdout", "production"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose an unused output path")
    if os.environ.get("LUNARSCOUT_REQUIRE_NUMBA_CUDA") != "1":
        parser.error("Real CUDA work requires explicit CUDA opt-in")
    before = telemetry(f"before prefix replacement {args.stage}")
    _, cuda = import_numba_cuda()
    try:
        report = dict(before=before)
        if args.stage == "production":
            report.update(verify_production(args.output))
        else:
            holdout = args.stage == "holdout"
            if not holdout:
                report["smoke"] = smoke(cuda)
            report["session_smoke"] = session_smoke(recovery=not holdout)
            print(report["session_smoke"], flush=True)
            if args.stage != "smoke":
                report.update(measure(args.output, holdout=holdout))
    finally:
        after = telemetry(f"after prefix replacement {args.stage}")
    report["after"] = after
    publish(args.output, report)


if __name__ == "__main__":
    main()

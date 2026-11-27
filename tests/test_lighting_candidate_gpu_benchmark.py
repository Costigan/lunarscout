"""CPU checks for the opt-in CUDA lighting benchmark."""

from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from lunarscout.errors import HorizonGenerationError
from lunarscout._numba_horizon import cuda_backend, cuda_horizon_candidate

SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts/numba_horizon"
sys.path.insert(0, str(SCRIPT_DIR))
try:
    import benchmark_lighting_candidate_gpu as benchmark
    from benchmark_warp_handoff import coverage_end
finally:
    sys.path.pop(0)


def test_plan_picks_distinct_tiles_across_strata():
    sites = [dict(index=i, group="main", stratum=stratum, column=col, row=row)
             for i, (stratum, col, row) in enumerate((
                 ("rim", 5, 5), ("rim", 135, 5), ("interior", 5, 265), ("interior", 135, 265),
             ))]
    manifest = dict(manifest=dict(populations={"rim": 256, "interior": 16384}), sites=sites)
    tiles = benchmark.choose_tiles(manifest, per_stratum=2, seed=72)
    assert tiles == benchmark.choose_tiles(manifest, per_stratum=2, seed=72)
    assert {tile["stratum"] for tile in tiles} == {"rim", "interior"}
    assert {(tile["tile_x"], tile["tile_y"]) for tile in tiles} == {(0, 0), (128, 0), (0, 256), (128, 256)}


def test_warp_handoff_brackets_exit_and_detects_start_outside():
    coefficients = np.array([[0., 10.], [0., 0.], [0., 0.], [9., 1.]])
    lo, hi = coverage_end(coefficients, 1000., 1., 500., 10, 10)
    crossing = 1000. / np.sqrt(99.)
    assert lo <= crossing <= hi
    assert hi - lo < .001
    assert coverage_end(coefficients, 1000., 200., 500., 10, 10) is None


def test_candidate_guard_preserves_check_pass_and_ray_on_cpu():
    seed = cuda_horizon_candidate.build_direct_kernel(None)
    terrain = np.zeros((2, 2), np.float32)
    slopes = np.full((1, 1), -np.inf, np.float32)
    starts = np.ones((1, 1), np.float64)
    seed(terrain, terrain, np.zeros((4, 3)), np.zeros((1, 9)), np.zeros((1, 2)),
         1737400., 20., 1_000_001., 0, 0, 1, 1, 1, 0., slopes, starts)
    original = slopes.copy()
    seed(terrain, terrain, np.zeros((4, 3)), np.zeros((1, 9)), np.zeros((1, 2)),
         1737400., 19., 100., 0, 0, 1, 1, 0, 0., slopes, starts)
    np.testing.assert_array_equal(slopes, original)
    with pytest.raises(HorizonGenerationError, match="direct_range_invalid") as exc:
        cuda_horizon_candidate._check_candidate_failures(slopes, 128, 256, 1)
    assert exc.value.code == "horizon_candidate_ray_guard"
    assert exc.value.details["examples"] == [
        dict(row=256, column=128, azimuth_bin=0, dem_pass=1, reason="direct_range_invalid")
    ]


def test_fitted_guard_reports_global_pixel():
    slopes = np.full((6, 4), -np.inf, np.float32)
    slopes[5, 3] = (cuda_backend._CANDIDATE_FAILURE_BASE
                    + cuda_backend._FITTED_STALL * cuda_backend._CANDIDATE_FAILURE_UNIT)
    with pytest.raises(HorizonGenerationError, match="fitted_step_not_advancing") as exc:
        cuda_horizon_candidate._check_candidate_failures(slopes, 128, 256, 3)
    assert exc.value.details["examples"] == [
        dict(row=257, column=130, azimuth_bin=3, dem_pass=0, reason="fitted_step_not_advancing")
    ]


def test_shallow_axis_at_large_grid_coordinate_finishes_within_budget():
    program = """
import inspect
from types import SimpleNamespace
import numpy as np
from numba import cuda
from numba.cuda import libdevice
from lunarscout._numba_horizon.cuda_backend import _build_kernels

def jit(*args, **kwargs):
    kwargs.pop("max_registers", None)
    kwargs.pop("cache", None)
    return cuda.jit(*args, **kwargs)

libdevice.fmaf = lambda a, b, c: np.float32(float(a) * float(b) + float(c))
kernel = _build_kernels(SimpleNamespace(jit=jit), candidate=True)[-1]
implementation = inspect.getclosurevars(kernel.fn).nonlocals["subpatch_hierarchy_impl"].fn
march = inspect.getclosurevars(implementation).nonlocals["hierarchy_maximum"].fn
terrain = np.zeros((10, 27833), np.float32)
levels = np.array([[0, 0, terrain.shape[1], terrain.shape[0]]], np.int32)
segment = np.array([27831, 7.949, -.0062, 0, 0, 0, -50.66, 0, 0, 0,
                    .001, .1579, .001, 1, 0, 0], np.float32)
slope = march(*segment, terrain, np.empty(0, np.float32), levels,
              np.float32(0), np.float32(1737400), np.float32(20), np.int32(0), np.float32(-.05),
              segment[12], segment[13])
assert -.001 < slope <= 0, slope
"""
    completed = subprocess.run(
        [sys.executable, "-c", program],
        capture_output=True, text=True, env=dict(os.environ, NUMBA_ENABLE_CUDASIM="1"), timeout=30,
    )
    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize("utilization,compute_pids,graphics_pid,should_stop", [
    (0, [], None, False),
    (75, ["42"], None, False),
    (57, [], "5013", False),
    (4, ["123"], None, True),
    (100, [], None, True),
])
def test_telemetry_stops_for_other_work_or_an_ownerless_busy_device(
    monkeypatch, utilization, compute_pids, graphics_pid, should_stop,
):
    processes = "".join(f"GPU-fixture, {pid}\n" for pid in compute_pids)
    graphics = f"<process_info><pid>{graphics_pid}</pid><type>G</type></process_info>" if graphics_pid else ""
    details = f"<nvidia_smi_log><gpu><uuid>GPU-fixture</uuid><processes>{graphics}</processes></gpu></nvidia_smi_log>"
    replies = iter((f"0, GPU-fixture, Test device, {utilization}, 31.5, P8\n", processes, details))
    monkeypatch.setattr(benchmark.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout=next(replies)))
    monkeypatch.setattr(benchmark, "own_pids", lambda: {"42"})
    if should_stop:
        with pytest.raises(RuntimeError, match="GPU 0 is busy"):
            benchmark.telemetry("test")
    else:
        report = benchmark.telemetry("test")
        assert report["compute_pids"] == compute_pids
        if graphics_pid:
            assert report["graphics_pids"] == [graphics_pid]


@pytest.mark.parametrize("precision", ["local", "double"])
def test_two_dem_candidate_matches_cpu_in_simulator(tmp_path, precision):
    try:
        version("numba-cuda")
    except PackageNotFoundError:
        pytest.skip("Numba-CUDA simulator is unavailable")
    report = tmp_path / "smoke.json"
    env = dict(os.environ, NUMBA_ENABLE_CUDASIM="1", OPENBLAS_NUM_THREADS="1")
    completed = subprocess.run(
        [sys.executable, str(SCRIPT_DIR / "benchmark_lighting_candidate_gpu.py"),
         "--stage", "simulate", "--precision", precision, "--output", str(report)],
        capture_output=True, text=True, env=env, timeout=120,
    )
    assert completed.returncode == 0, completed.stderr
    checks = json.loads(report.read_text())["checks"]
    assert checks["rays"] == 64
    assert checks["dem_passes"] == 2
    assert checks["direct_slope_delta"] < 1e-6
    assert checks["candidate_angle_delta_deg"] < 0.003

"""Focused behavioural checks for the standalone interval experiment."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location("interval_experiment", Path(__file__).parents[1] / "scripts/numba_horizon/experiment_interval_refinement.py")
e = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(e)

def _ray(end=780, resolution=10):
    return e.step.straight_segment(1, 5, 0, end, resolution)

def test_terminal_endpoint_peak_changes_reported_angle():
    terrain = np.zeros((10, 100), np.float32); terrain[5, 79] = 500
    result = e.run_interval_modes(_ray(), terrain, 0, 10)["variants"]
    assert result["terminal_baseline"]["angle_deg"] > result["baseline"]["angle_deg"] + .01
    assert result["terminal_baseline"]["extra_samples"] >= 1

def test_terminal_sampling_recovers_peak_inside_final_interval():
    terrain = np.zeros((3, 4000), np.float32); terrain[1, 3501] = 2000
    segment = e.step.straight_segment(1, 1, 0, 70005, 20)
    result = e.run_interval_modes(segment, terrain, 0, 20)["variants"]
    peak = np.degrees(np.arctan(e.spherical_slope(70000, 2000, 0)))
    endpoint = np.degrees(np.arctan(e.sample(segment, terrain, 0, 20, float(segment[13]), e.counters())))
    assert result["terminal_baseline"]["angle_deg"] > result["baseline"]["angle_deg"]
    assert result["terminal_baseline"]["angle_deg"] > endpoint
    assert abs(result["terminal_baseline"]["angle_deg"] - peak) < .05

def test_negative_height_stationary_spherical_bound():
    near, far, z, observer = 10000., 30000., -100., 0.
    stationary = np.sqrt(2 * e.step.RADIUS * 100.)
    bound = e.spherical_upper(near, far, z, observer)
    assert near < stationary < far
    assert bound >= e.spherical_slope(stationary, z, observer) - 1e-12
    assert bound >= max(e.spherical_slope(near, z, observer), e.spherical_slope(far, z, observer))

def test_below_observer_bound_is_above_dense_interval_samples():
    terrain = np.full((10, 100), -100, np.float32); terrain[5, 35] = -101
    segment = _ray(500, 10)
    counters = e.counters()
    upper = e.interval_upper(segment, terrain, 0, 10, .2, .5, counters)
    dense = max(e.sample(segment, terrain, 0, 10, s, e.counters()) for s in np.linspace(.2, .5, 101))
    assert upper >= dense - 1e-12

def test_counts_separate_samples_bounds_and_node_reads():
    terrain = np.zeros((10, 100), np.float32)
    result = e.run_interval_modes(_ray(), terrain, 0, 10)
    overhead = result["variants"]["interval_bound_0.005"]
    assert overhead["bound_evaluations"] > 0
    assert overhead["bound_node_reads"] >= 4
    assert result["variants"]["interval_bound_0.005"]["extra_samples"] >= 0
    assert overhead["total_node_reads"] == 4 * overhead["samples"] + overhead["bound_node_reads"]
    assert e.run_interval_modes(_ray(), terrain, 0, 10, threshold_deg=.05)["variants"]["interval_bound_0.05"]

def test_invalid_inputs_are_rejected():
    terrain = np.zeros((10, 100), np.float32)
    with pytest.raises(ValueError):
        e.run_interval_modes(_ray(), terrain, 0, 0)
    with pytest.raises(ValueError):
        e.run_interval_modes(e.step.straight_segment(1, 5, .1, 800, 10), terrain, 0, 10)

def test_invalid_terrain_reports_coverage_gap():
    terrain = np.zeros((10, 100), np.float32); terrain[:, 30] = np.nan
    result = e.run_interval_modes(_ray(), terrain, 0, 10)
    bound = result["variants"]["interval_bound_0.005"]
    assert bound["coverage_gap_checks"] > 0

def test_all_invalid_terrain_finishes_with_coverage_flags():
    terrain = np.full((5, 20), np.nan, np.float32)
    result = e.run_interval_modes(e.step.straight_segment(1, 1, 0, 100, 10), terrain, 0, 10)
    bound = result["variants"]["interval_bound_0.005"]
    assert bound["angle_deg"] == -90.
    assert bound["coverage_gap_checks"] > 0
    assert bound["unresolved_intervals"] == 0

def test_diagonal_saddle_bound_covers_interior_peak():
    terrain = np.zeros((12, 12), np.float32)
    terrain[5, 6] = 100
    terrain[6, 5] = 100
    segment = e.step.straight_segment(1, 1, np.pi/4, 140, 10)
    counts = e.counters()
    lo = (5.0 - 1) / float(segment[4])
    hi = (6.0 - 1) / float(segment[4])
    upper = e.interval_upper(segment, terrain, 0, 10, lo, hi, counts)
    dense = max(e.sample(segment, terrain, 0, 10, s, e.counters())
                for s in np.linspace(lo, hi, 401))
    assert dense > max(e.sample(segment, terrain, 0, 10, lo, e.counters()),
                       e.sample(segment, terrain, 0, 10, hi, e.counters())) + .1
    assert upper >= dense - 1e-10
    assert counts["bound_surface_evaluations"] > 0

def test_hidden_peak_is_recovered():
    result = e.hidden_peak_case()
    assert result["known_peak_angle_deg"] > .48
    assert result["result"]["variants"]["interval_bound_0.005"]["angle_deg"] > .48

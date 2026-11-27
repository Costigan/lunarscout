"""CPU candidate traversal parity and local refinement controls."""

from pathlib import Path
import sys

import numpy as np
import pytest

from lunarscout._numba_horizon.geometry import DemGrid, ProjectionParameters
from lunarscout._numba_horizon.hierarchy import traversal_counters, traverse_hierarchy
from lunarscout._numba_horizon.pyramid import build_max_pyramid

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/numba_horizon"))
try:
    from experiment_lighting_candidates import quantized, sensitive
    from lighting_candidate_traversal import (
        ADAPTIVE_TERMINAL, BASELINE, CELL_CROSSINGS, NEAR_CAP, NO_CULL, TERMINAL, walk,
    )
finally:
    sys.path.pop(0)


def inputs(heights, x, y, dx, dy, end):
    radius = 1_737_400
    dem = DemGrid(np.ascontiguousarray(heights, dtype=np.float32),
                  np.array([0, 20, 0, 0, 0, -20], dtype=np.float64),
                  ProjectionParameters(radius, -np.pi / 2, 0, 1, 0, 0))
    segment = np.zeros(18, np.float32)
    segment[:2] = (x, y)
    segment[4], segment[8] = dx, dy
    segment[13] = end
    segment[15] = 1
    return segment, build_max_pyramid(dem), radius


def compiled(data, policy, probe=-1):
    segment, pyramid, radius = data
    return walk(segment, pyramid.level0, pyramid.mips, pyramid.levels, np.float32(0),
                np.float32(radius), np.float32(20), 0, np.float32(-1e30), policy, np.float32(probe))


@pytest.mark.parametrize("direction", [(39, 22), (42, -19), (50, 0)])
def test_baseline_matches_python_hierarchy_trace(direction):
    heights = np.random.default_rng(14).normal(0, 30, (73, 512)).astype(np.float32)
    data = inputs(heights, 5, 35, *direction, 8)
    result = compiled(data, BASELINE)
    segment, pyramid, radius = data
    oracle = traverse_hierarchy(
        segment, pyramid, observer_z_m=0, radius_m=radius, map_resolution_m=20, pass_index=0)
    expected = traversal_counters(oracle.values)
    assert result[0] == pytest.approx(oracle.maximum_slope, abs=2e-7)
    assert result[2] == expected.level0_samples
    assert result[3] == expected.culled_blocks
    assert result[1] >= 4 * result[2]


def test_local_controls_improve_a_narrow_crest_in_an_ordinary_advance():
    heights = np.zeros((11, 127), dtype=np.float32)
    heights[5, 12] = 14
    data = inputs(heights, 5.15, 5.0, 50, 0, .23)
    baseline = compiled(data, BASELINE, probe=(12 - 5.15) / 50)
    assert baseline[5] == 4
    assert compiled(data, NEAR_CAP)[0] > baseline[0]
    assert compiled(data, CELL_CROSSINGS)[0] > baseline[0]
    assert compiled(data, NO_CULL)[3] == 0


def test_metrics_expose_new_material_errors_and_codec_delta_saturation():
    assert sensitive(np.array([0, 1, .5, 1]), np.array([0, 0, .5, 1])).tolist() == [
        False, True, True, False]
    compressed = quantized(np.array([-50, 50, 50, 50, 50], dtype=np.float32))
    expected = np.arange(5) * 16383 - 32767
    np.testing.assert_array_equal(compressed, expected.astype(np.float32) * np.float32(50 / 32767))


def test_adaptive_terminal_recovers_crest_inside_fitted_traversal():
    heights = np.zeros((11, 127), dtype=np.float32)
    heights[5, 12] = 14
    data = inputs(heights, 5.15, 5.0, 50, 0, .23)
    terminal = compiled(data, TERMINAL)
    adaptive = compiled(data, ADAPTIVE_TERMINAL)
    assert adaptive[0] > terminal[0]
    assert adaptive[1] > terminal[1]
    assert adaptive[2] > terminal[2]
    assert .12 < adaptive[4] < .15


@pytest.mark.parametrize("origin,direction,edge,crest", [
    ((11.25, 4.75), (-50, 0), (5, 11), (5, 8)),
    ((4.75, 11.25), (0, -50), (11, 5), (8, 5)),
])
def test_fitted_ray_samples_edge_then_walks_inward(origin, direction, edge, crest):
    terrain = np.zeros((12, 12), np.float32)
    terrain[edge] = 1
    terrain[crest] = 200
    segment, pyramid, radius = inputs(terrain, *origin, *direction, .12)
    trace = traverse_hierarchy(segment, pyramid, observer_z_m=0, radius_m=radius,
                               map_resolution_m=20, pass_index=0)
    samples = trace.values[trace.values[:, 11] == 4]
    assert samples[0, 8] == 1
    assert samples[:, 8].max() > 30
    assert compiled((segment, pyramid, radius), BASELINE)[0] == pytest.approx(trace.maximum_slope, abs=2e-7)


def test_fitted_ray_stops_outside_without_reentering_or_clamping():
    terrain = np.zeros((12, 12), np.float32)
    terrain[5, 11] = 100
    inside = inputs(terrain, 11, 5, 50, 0, .08)
    outside = inputs(terrain, 12.125, 5, -50, 0, .08)
    assert compiled(inside, BASELINE)[0] > 0
    assert compiled(outside, BASELINE)[2] == 0

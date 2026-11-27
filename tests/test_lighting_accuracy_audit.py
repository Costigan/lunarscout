from pathlib import Path
import sys

import numpy as np
import pytest

from lunarscout._numba_horizon.geometry import DemGrid, ProjectionParameters
from lunarscout._numba_horizon.pyramid import build_max_pyramid
from lunarscout._numba_horizon.safe_haven_check import TraceSettings, reference_horizon

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/numba_horizon"))
try:
    from audit_lighting_accuracy import freeze
    from audit_lighting_target_rays import make_pyramid
    from lighting_audit_products import lander_monthly, outcome_delta, sunlight_metrics
    from lighting_audit_reference import DirectReference
    from lighting_audit_sampling import STRATA, build_frame, draw_sites, exact_interval, weighted_ratios
finally:
    sys.path.pop(0)


def dem(terrain, x0=3000, y0=-1000, step=20):
    return DemGrid(np.asarray(terrain, np.float32), np.array([x0, step, 0, y0, 0, -step], float),
                   ProjectionParameters(1737400, -np.pi / 2, 0, 1, 0, 0))


def test_horizon_sensitive_counts_include_opposite_full_and_dark_states():
    production = np.array([0, 1, 1, 0, .01, .25, .3], np.float32)
    reference = np.array([0, 1, 0, 1, 0, .25, .4], np.float32)
    values = sunlight_metrics(production, reference, 2, .999999)
    assert values["sensitive"] == 5
    assert values["material_sensitive"] == 3
    assert values["relative_fail_sensitive"] == 4
    assert values["false_lit"] == 2
    assert values["false_dark"] == 1
    assert values["absolute_sun_hours"] == pytest.approx(4.22)
    assert values["signed_sun_hours"] == pytest.approx(-.18)


def test_lander_credits_remaining_run_forward_from_each_month():
    count = lander_monthly(np.array([False, True, True, True, True, False, True]),
                           np.array([0, 0, 0, 1, 1, 2, 2]), 3)
    assert count.tolist() == [4, 2, 1]
    values = outcome_delta([20, np.nan, 51], [73, 12, np.nan], 1, (48, 72))
    assert values["gained_48h_months"] == values["lost_48h_months"] == 1
    assert values["availability_months"] == 2
    loss = outcome_delta(np.array([143], np.uint16), np.array([0], np.uint16), 2)
    assert loss["signed_hours_sum"] == -286 and loss["max_absolute_hours"] == 286


def test_frame_accounts_for_every_pixel_and_probability_draw_is_reproducible():
    terrain = np.arange(25, dtype=np.float32).reshape(5, 5)
    terrain[0, 0] = np.nan
    grid = dem(terrain)
    horizon = {(0, 0), (0, 3), (3, 0), (3, 3)}
    light = {(0, 0), (0, 3), (3, 0)}
    patches, counts, exclusions = build_frame(grid, horizon, light, 3)
    assert dict(exclusions) == dict(invalid_dem=1, missing_horizon_only=0, missing_light_only=4, missing_both=0)
    assert counts.sum() == 20
    populations = counts.sum(axis=0)
    sample_sizes = np.minimum(populations, 3)
    sample = draw_sites(grid, patches, counts, sample_sizes, 3, 11)
    assert sample == draw_sites(grid, patches, counts, sample_sizes, 3, 11)
    assert len({(s["row"], s["column"]) for s in sample}) == int(sample_sizes.sum())
    for site in sample:
        index = STRATA.index(site["stratum"])
        assert site["inclusion_probability"] == sample_sizes[index] / populations[index]


def test_weighted_conditional_rate_uses_a_ratio_of_totals_and_keeps_zero_uncertainty_open():
    groups = {"a": [{"hits": 1, "exposure": 2}], "b": [{"hits": 0, "exposure": 8}]}
    result = weighted_ratios(groups, {"a": 8, "b": 2}, [("hits", "exposure")])["hits"]
    assert result["estimate"] == pytest.approx(.25)
    assert result["interval95"] is None
    lo, hi = exact_interval(0, 100, 1_000_000, .05)
    assert lo == 0 and .03 < hi < .04
    assert exact_interval(4, 10, 10, .05) == (.4, .4)


def test_direct_trace_agrees_on_flat_sphere_and_carries_horizon_across_dems():
    inner = dem(np.zeros((20, 20)))
    outer_terrain = np.zeros((70, 70))
    outer_terrain[:, 40] = 20.0
    outer = dem(outer_terrain, x0=2700, y0=-700)
    bins = [0, 180, 360, 720, 1080, 1439]
    result = DirectReference([inner, outer]).trace(9, 9, 0, .05, bins)
    np.testing.assert_array_equal(result[:, 5], result[:, 7])
    assert np.all(result[:, 6::3] == 1)
    assert np.any(result[:, 2] == 1)
    expected = reference_horizon(
        [inner, outer], 9, 9, azimuth_indices=bins, settings=TraceSettings(near_step_fraction=.0025))
    np.testing.assert_allclose(result[:, 0], expected, atol=.01)


def test_direct_prefix_limits_outer_pass_to_a_real_primary_exit():
    inner = dem(np.zeros((20, 20)))
    outer = dem(np.full((80, 80), 20), x0=2500, y0=-500)
    ref = DirectReference([inner, outer])
    ref.limits[:] = 40
    interior = ref.trace(10, 10, 0, .5, [0], prefix_only=True)[0]
    assert interior[0] < 0 and interior[2] == 0 and interior[9] == 0
    boundary = ref.trace(0, 0, 0, .5, [720], prefix_only=True)[0]
    assert boundary[0] > 0 and boundary[2] == 1 and boundary[9] == 1


def test_factor_four_stripe_pyramid_matches_oracle_on_odd_shape_and_invalid_nodes():
    terrain = np.random.default_rng(5).normal(size=(269, 23))
    terrain[1, 1] = np.nan
    terrain[6:12, 4:12] = -25000
    model = dem(terrain)
    ours, expected = make_pyramid(model), build_max_pyramid(model)
    np.testing.assert_array_equal(ours.levels, expected.levels)
    np.testing.assert_array_equal(ours.mips, expected.mips)


def test_checkpoint_manifest_checks_inputs_before_reusing_sites(tmp_path):
    manifest = tmp_path / "run-input.json"
    freeze(manifest, {"input": {"thresholds": (.2, 1, 2)}})
    freeze(manifest, {"input": {"thresholds": (.2, 1, 2)}})
    with pytest.raises(ValueError, match="Use a new output directory"):
        freeze(manifest, {"input": {"thresholds": (.1, 1, 2)}})

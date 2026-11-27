"""Small CPU experiment checks; the full comparison is a standalone script."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location('step_experiment', Path(__file__).parents[1]/'scripts/numba_horizon/experiment_step_caps.py')
e = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(e)


def fixture():
    y,x=np.mgrid[:41,:41]
    terrain=(2*np.sin(x/3)+3*np.cos(y/4)).astype(np.float32)
    return terrain,e.straight_segment(20,20,.35,180,20),float(terrain[20,20])


def test_baseline_matches_existing_oracle_exactly():
    terrain,segment,observer=fixture()
    expected=e.oracle.traverse_level0_adaptive(segment,terrain,observer_z_m=observer,radius_m=e.RADIUS,map_resolution_m=20)
    actual=e.run_ray(segment,terrain,observer,20,keep_trace=True)
    np.testing.assert_array_equal(actual['trace'],expected.values)
    assert actual['samples']==len(expected.values)
    assert actual['backward_samples']==0


def test_backward_refinement_counts_and_revisits_preceding_interval():
    terrain,segment,observer=fixture()
    terrain=np.zeros((41,41),np.float32)
    terrain[:,21]=2
    terrain[:,27]=50
    segment=e.straight_segment(20,20,0,180,20)
    result=e.run_ray(segment,terrain,0,20,'adaptive',keep_trace=True)
    assert result['backward_samples']>0
    assert result['samples']==result['forward_samples']+result['backward_samples']
    assert len(result['backward_positions'])==result['backward_samples']
    assert all(previous < back < forward for forward,back,previous in result['backward_positions'])


def test_cap_changes_final_step_and_dense_reference_converges():
    terrain,segment,observer=fixture()
    result=e.run_ray(segment,terrain,observer,20,'cap',keep_trace=True)
    trace=result['trace']
    assert np.all(trace[:,7]*1000 <= np.maximum(.5,.005*trace[:,1])+1e-5)
    coarse=e.dense_reference(segment,terrain,observer,20,.1)
    fine=e.dense_reference(segment,terrain,observer,20,.05)
    assert abs(coarse['angle_deg']-fine['angle_deg']) < .005


def test_invalid_inputs_and_invalid_terrain_terminate():
    terrain,segment,observer=fixture()
    for k in (0,-1,np.nan,np.inf):
        with pytest.raises(ValueError):
            e.run_ray(segment,terrain,observer,20,'cap',k)
    with pytest.raises(ValueError):
        e.run_ray(segment,terrain,observer,20,'typo')
    result=e.run_ray(segment,np.full_like(terrain,np.nan),observer,20,'adaptive')
    assert result['angle_deg']==-90
    assert result['backward_samples']==0


def test_endpoint_peak_is_included_in_reference():
    terrain=np.zeros((5,20),np.float32)
    terrain[:,11]=100
    segment=e.straight_segment(1,2,0,200,20)
    result=e.dense_reference(segment,terrain,0,20,.3)
    assert abs(result['distance_m']-200)<1e-4
    assert result['angle_deg']>26


def test_hidden_peak_demonstrates_endpoint_trigger_blind_spot():
    result=e.hidden_peak_case()
    assert result['known_peak_angle_deg']>.48
    assert result['variants']['adaptive']['angle_deg']<.001


def test_real_window_scale_offset_and_nodata_are_normalized():
    raw=np.array([[100,-32768],[-200,0]],np.int16)
    result=e.normalize_window(raw,.5,e.RADIUS,-32768)
    assert result[0,0]==50
    assert result[1,0]==-100
    assert result[1,1]==0
    assert np.isnan(result[0,1])

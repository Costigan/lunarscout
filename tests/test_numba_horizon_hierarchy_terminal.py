"""Behavioural checks for CPU hierarchy/terminal integration."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

SPEC=importlib.util.spec_from_file_location('hierarchy_terminal',Path(__file__).parents[1]/'scripts/numba_horizon/experiment_hierarchy_terminal.py')
e=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(e)


def test_baseline_hook_preserves_original_hierarchy_exactly():
    y,x=np.mgrid[:41,:41]
    terrain=(4*np.sin(x/3)+6*np.cos(y/5)).astype(np.float32)
    p=e.make_pyramid(terrain,20);s=e.step.straight_segment(20,20,.4,180,20)
    z=float(terrain[20,20])
    original=e.hierarchy.traverse_hierarchy(s,p,observer_z_m=z,radius_m=e.step.RADIUS,map_resolution_m=20,pass_index=0)
    actual=e.run_ray(s,p,z,20,keep_trace=True)
    np.testing.assert_array_equal(actual['trace'],original.values)
    assert actual['angle_deg']==np.degrees(np.arctan(float(original.maximum_slope)))


def test_endpoint_peak_and_terminal_positions(monkeypatch):
    terrain=np.zeros((10,100),np.float32);terrain[5,79]=500
    p=e.make_pyramid(terrain,10);s=e.step.straight_segment(1,5,0,780,10)
    baseline=e.run_ray(s,p,0,10)
    positions=[];original=e.interval.sample
    def tracked(segment,terrain,observer,resolution,at,counts):
        positions.append(at)
        return original(segment,terrain,observer,resolution,at,counts)
    monkeypatch.setattr(e.interval,'sample',tracked)
    result=e.run_ray(s,p,0,10,terminal='interval')
    assert result['angle_deg']>baseline['angle_deg']+20
    assert max(positions)==float(s[13])
    assert min(positions)>=result['terminal_start_m']/1000
    assert result['terminal_samples']==len(positions)


def test_terminal_interior_crest_requires_more_than_endpoint():
    terrain=np.zeros((3,4000),np.float32);terrain[1,3501]=2000
    p=e.make_pyramid(terrain,20);s=e.step.straight_segment(1,1,0,70005,20)
    endpoint=e.run_ray(s,p,0,20,terminal='endpoint')
    result=e.run_ray(s,p,0,20,terminal='interval')
    expected=np.degrees(np.arctan(e.interval.spherical_slope(70000,2000,0)))
    assert result['angle_deg']>endpoint['angle_deg']+.3
    assert abs(result['angle_deg']-expected)<1e-6


def test_culled_suffix_does_not_restart_from_last_sample():
    terrain=np.zeros((3,4000),np.float32)
    p=e.make_pyramid(terrain,20);s=e.step.straight_segment(1,1,0,70000,20)
    result=e.run_ray(s,p,0,20,terminal='interval',keep_trace=True)
    samples=result['trace'][result['trace'][:,11]==4]
    assert result['terminal_action']==1
    assert result['terminal_samples']==1
    assert result['terminal_start_m']>float(samples[-1,0])*1000+1000


def test_negative_horizon_is_preserved_and_refined():
    terrain=np.zeros((10,100),np.float32)
    p=e.make_pyramid(terrain,10);s=e.step.straight_segment(1,5,0,785,10)
    baseline=e.run_ray(s,p,100,10)
    result=e.run_ray(s,p,100,10,terminal='interval')
    assert baseline['angle_deg']<=result['angle_deg']<0
    expected=e.step.dense_reference(s,terrain,100,10,.05)
    assert abs(result['angle_deg']-expected['angle_deg'])<1e-5


def test_invalid_terrain_and_unsupported_rays():
    terrain=np.full((10,100),np.nan,np.float32)
    p=e.make_pyramid(terrain,10);s=e.step.straight_segment(1,5,0,780,10)
    result=e.run_ray(s,p,0,10,terminal='interval')
    assert result['angle_deg']==-90
    assert result['level0_samples']==0
    assert result['nodata_skips']>0
    assert result['coverage_gap_checks']>0
    assert result['terminal_samples']==1
    with pytest.raises(ValueError):
        e.run_ray(s,p,0,10,mode='invalid')
    with pytest.raises(ValueError):
        e.run_ray(e.step.straight_segment(1,5,0,2000,10),p,0,10)


def test_counts_include_pyramid_reads_and_extra_samples():
    terrain=np.zeros((10,100),np.float32);terrain[5,79]=500
    p=e.make_pyramid(terrain,10);s=e.step.straight_segment(1,5,0,780,10)
    result=e.run_ray(s,p,0,10,mode='adaptive',terminal='interval',keep_trace=True)
    assert result['samples']==result['level0_samples']+result['backward_samples']+result['terminal_samples']
    assert result['logical_reads']==4*result['samples']+result['pyramid_bound_reads']
    assert result['pyramid_bound_reads']==result['level0_bound_reads']+result['mip_bound_reads']
    reads=0
    for row in result['trace']:
        if np.isfinite(row[7]):
            _,_,w,h=p.levels[int(row[2])]
            reads+=len(range(int(row[3]),min(int(row[3])+2,int(w))))*len(range(int(row[4]),min(int(row[4])+2,int(h))))
    assert result['pyramid_bound_reads']==reads


def test_cap_changes_only_level0_advances():
    terrain=np.zeros((3,4000),np.float32)
    p=e.make_pyramid(terrain,20);s=e.step.straight_segment(1,1,0,70000,20)
    result=e.run_ray(s,p,0,20,mode='cap',keep_trace=True)
    sample_rows=result['trace'][result['trace'][:,11]==4]
    assert np.all(sample_rows[:,10]*1000<=np.maximum(.5,.005*sample_rows[:,1])+1e-4)
    assert result['culled_blocks']>0
    assert result['backward_samples']==0


def test_backward_refinement_does_not_cross_culled_steps(monkeypatch):
    terrain=np.zeros((41,41),np.float32);terrain[:,21]=2;terrain[:,27]=50
    p=e.make_pyramid(terrain,20);s=e.step.straight_segment(20,20,0,180,20)
    calls=[];original=e.interval.sample
    def tracked(segment,terrain,observer,resolution,at,counts):
        calls.append((counts['advance_events']-1,at))
        return original(segment,terrain,observer,resolution,at,counts)
    monkeypatch.setattr(e.interval,'sample',tracked)
    result=e.run_ray(s,p,0,20,'adaptive',keep_trace=True)
    advanced=result['trace'][result['trace'][:,11]!=0]
    assert calls and result['culled_blocks']>0
    assert len(calls)==result['backward_samples']
    for index,at in calls:
        assert advanced[index,11]==advanced[index-1,11]==4
        assert advanced[index-1,0]<at<advanced[index,0]


def test_trace_read_counts_match_actual_pyramid_accesses(monkeypatch):
    terrain=np.zeros((3,4000),np.float32);terrain[1,3000]=2000
    p=e.make_pyramid(terrain,20);s=e.step.straight_segment(1,1,0,70000,20)
    reads=[];original=e.hierarchy._cell
    def tracked(pyramid,level,x,y):
        reads.append(level)
        return original(pyramid,level,x,y)
    monkeypatch.setattr(e.hierarchy,'_cell',tracked)
    result=e.run_ray(s,p,0,20,terminal='interval')
    assert result['pyramid_bound_reads']==len(reads)
    assert result['mip_bound_reads']==sum(level>0 for level in reads)
    assert result['level0_bound_reads']==sum(level==0 for level in reads)


def test_endpoint_guard_when_cull_starts_exactly_at_end():
    terrain=np.zeros((3,4000),np.float32)
    p=e.make_pyramid(terrain,20)
    end_km=np.float32(1.000100016593933)
    s=e.step.straight_segment(1,1,0,float(end_km)*1000,20)
    result=e.run_ray(s,p,0,20,terminal='interval')
    assert result['terminal_action']==1
    assert result['terminal_samples']==1
    assert result['terminal_start_m']==float(s[13])*1000

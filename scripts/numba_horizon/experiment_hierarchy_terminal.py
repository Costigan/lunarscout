#!/usr/bin/env python3
"""CPU-only integration of stepping/terminal policies with hierarchy culling.

Uses an asserted in-memory hook in the current diagnostic hierarchy oracle;
production sources and prior experiment artifacts remain unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
import math
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
SPEC=importlib.util.spec_from_file_location('interval_experiment',Path(__file__).with_name('experiment_interval_refinement.py'))
interval=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(interval)
step=interval.step
from lunarscout._numba_horizon import hierarchy
from lunarscout._numba_horizon.geometry import DemGrid,ProjectionParameters
from lunarscout._numba_horizon.pyramid import build_max_pyramid


def make_pyramid(terrain,resolution):
    dem=DemGrid(np.ascontiguousarray(terrain,dtype=np.float32),
                np.array([0.,resolution,0.,0.,0.,-resolution],dtype=np.float64),
                ProjectionParameters(step.RADIUS,-math.pi/2,0.,1.,0.,0.))
    return build_max_pyramid(dem)


def make_traversal(hook):
    source=inspect.getsource(hierarchy.traverse_hierarchy)
    anchor='                trace.append(row)\n                s += advance\n'
    if source.count(anchor)!=4:
        raise RuntimeError('hierarchy oracle changed; review advance hook')
    source=source.replace(anchor,
        '                current, advance = hook(current, row, advance)\n'
        '                row[10] = advance\n'+anchor)
    namespace=dict(vars(hierarchy),hook=hook)
    exec(compile(source,'<hierarchy experimental advance hook>','exec'),namespace)
    return namespace['traverse_hierarchy']


def run_ray(segment,pyramid,observer,resolution,mode='baseline',terminal='none',keep_trace=False):
    if mode not in ('baseline','cap','adaptive') or terminal not in ('none','endpoint','interval'):
        raise ValueError('unknown experimental policy')
    interval.validate(segment,pyramid.level0,observer,resolution,.005,.05)
    counts=interval.counters()
    counts.update(backward_samples=0,terminal_samples=0,advance_events=0,
                  last_action=-1,terminal_action=-1,terminal_start_m=None)
    previous=None
    previous_max=-np.inf
    grid=interval.crossings(segment,pyramid.level0)
    end=float(segment[13])

    def evaluate(s,kind):
        counts[kind]+=1
        return interval.sample(segment,pyramid.level0,observer,resolution,float(s),counts)

    def hook(current,row,advance):
        nonlocal previous,previous_max
        counts['advance_events']+=1
        if counts['advance_events']>200000:
            raise RuntimeError('hierarchy advance limit')
        action=int(row[11]);s=float(row[0]);distance=float(row[1])
        counts['last_action']=action
        if action==4:
            slope=float(row[9])
            near=slope > -1e29 and (not np.isfinite(previous_max) or
                math.atan(slope)>=math.atan(previous_max)-math.radians(.1))
            if mode=='adaptive' and near and previous is not None:
                # Only refine an interval reached directly by the preceding
                # level-0 sample step. Never backtrack over hierarchy skips.
                spacing=max(.5,.005*previous[1])/1000
                pieces=max(1,math.ceil((s-previous[0])/spacing-1e-4))
                if pieces>200000:
                    raise RuntimeError('backward subdivision limit')
                for j in range(1,pieces):
                    current=max(current,evaluate(s-(s-previous[0])*j/pieces,'backward_samples'))
            if mode=='cap' or (mode=='adaptive' and near):
                advance=np.float32(min(float(advance),max(.5,.005*distance)/1000))
            previous=(s,distance)
        else:
            previous=None
        previous_max=float(current)
        next_s=float(np.float32(np.float32(s)+advance))
        if next_s<=s:
            raise RuntimeError('hierarchy step does not advance')
        # Only the final advance is relevant, not the last level-0 sample:
        # many safely skipped blocks can lie between that sample and the end.
        if terminal!='none' and action!=3 and next_s>end and (s<end or (s==end and action!=4)):
            positions=np.array([end])
            if terminal=='interval' and action==4 and s<end:
                pieces=max(1,math.ceil((end-s)*1000/max(.5,.005*distance)))
                positions=np.unique(np.concatenate((np.linspace(s,end,pieces+1)[1:],grid[(grid>s)&(grid<end)])))
            counts['terminal_action']=action
            counts['terminal_start_m']=s*1000
            for at in positions[::-1]:
                current=max(current,evaluate(at,'terminal_samples'))
        return current,advance

    trace=make_traversal(hook)(segment,pyramid,observer_z_m=observer,radius_m=step.RADIUS,
                              map_resolution_m=resolution,pass_index=0)
    values=trace.values
    summary=hierarchy.traversal_counters(values)
    bound_reads=0;level0_bound_reads=0;mip_bound_reads=0
    for row in values:
        if np.isfinite(row[7]):
            level,x,y=int(row[2]),int(row[3]),int(row[4])
            _,_,width,height=pyramid.levels[level]
            reads=min(2,int(width)-x)*min(2,int(height)-y)
            bound_reads+=reads
            if level==0:
                level0_bound_reads+=reads
            else:
                mip_bound_reads+=reads
    samples=summary.level0_samples+counts['extra_samples']
    result={'angle_deg':math.degrees(math.atan(float(trace.maximum_slope))),
            'samples':samples,'level0_samples':summary.level0_samples,
            'culled_blocks':summary.culled_blocks,'nodata_skips':summary.nodata_skips,
            'out_of_bounds':summary.out_of_bounds,'iterations':summary.iterations,
            'pyramid_bound_reads':bound_reads,'level0_bound_reads':level0_bound_reads,'mip_bound_reads':mip_bound_reads,
            'logical_reads':4*samples+bound_reads,**counts}
    if keep_trace:
        result['trace']=values
    return result


CONFIGS=[('baseline','baseline','none'),('endpoint','baseline','endpoint'),
         ('terminal','baseline','interval'),('cap','cap','none'),('cap_terminal','cap','interval'),
         ('adaptive','adaptive','none'),('adaptive_terminal','adaptive','interval')]


def run_matrix(real_path=None,azimuths=24):
    results=[]
    for name,terrain,res,metadata in step.cases(real_path):
        pyramid=make_pyramid(terrain,res);n=terrain.shape[0];rows=[]
        for ox,oy in [(n//2,n//2),(n//2-28,n//2+17),(n//2+31,n//2-21)]:
            end_m=min(ox,oy,n-2-ox,n-2-oy)*.92*res
            for az in range(azimuths):
                segment=step.straight_segment(ox,oy,2*math.pi*az/azimuths,end_m,res)
                observer=float(terrain[oy,ox])
                coarse=step.dense_reference(segment,terrain,observer,res,.1)
                reference=step.dense_reference(segment,terrain,observer,res,.05)
                variants={label:run_ray(segment,pyramid,observer,res,mode,terminal)
                          for label,mode,terminal in CONFIGS}
                level0=step.run_ray(segment,terrain,observer,res)
                rows.append({'observer_xy':[ox,oy],'azimuth_index':az,'end_m':end_m,'reference':reference,
                             'reference_halving_delta_deg':abs(coarse['angle_deg']-reference['angle_deg']),
                             'level0_control':level0,'variants':variants})
        summary={}
        for label,_,_ in CONFIGS:
            vals=[r['variants'][label] for r in rows]
            errors=np.array([v['angle_deg']-r['reference']['angle_deg'] for v,r in zip(vals,rows)])
            base_samples=sum(r['variants']['baseline']['samples'] for r in rows)
            base_reads=sum(r['variants']['baseline']['logical_reads'] for r in rows)
            summary[label]={'mean_abs_deg':float(np.abs(errors).mean()),'p95_abs_deg':float(np.percentile(np.abs(errors),95)),
                'max_abs_deg':float(np.abs(errors).max()),'max_underestimate_deg':float(max(0,-errors.min())),
                'max_overestimate_deg':float(max(0,errors.max())),
                'samples':sum(v['samples'] for v in vals),'sample_ratio':sum(v['samples'] for v in vals)/base_samples,
                'logical_reads':sum(v['logical_reads'] for v in vals),'read_ratio':sum(v['logical_reads'] for v in vals)/base_reads,
                'terminal_samples':sum(v['terminal_samples'] for v in vals),'backward_samples':sum(v['backward_samples'] for v in vals),
                'culled_blocks':sum(v['culled_blocks'] for v in vals),'pyramid_bound_reads':sum(v['pyramid_bound_reads'] for v in vals),
                'terminal_after_sample':sum(v['terminal_action']==4 for v in vals),
                'terminal_after_cull':sum(v['terminal_action']==1 for v in vals),
                'terminal_after_nodata':sum(v['terminal_action']==2 for v in vals)}
        results.append({'case':name,'resolution_m':res,'metadata':metadata,'ray_count':len(rows),
                        'reference_halving_max_deg':max(r['reference_halving_delta_deg'] for r in rows),
                        'summary':summary,'rays':rows})
        print(name,json.dumps(summary),flush=True)
    return results


def stress_cases():
    results={}
    for label,node,end in [('hidden_peak',3497,70000),('midrange_hidden_peak',3000,70000),('terminal_interior_peak',3501,70005),('flat_culled',None,70000)]:
        terrain=np.zeros((3,4000),np.float32)
        if node:
            terrain[1,node]=2000
        segment=step.straight_segment(1,1,0,end,20)
        pyramid=make_pyramid(terrain,20)
        results[label]={'reference':step.dense_reference(segment,terrain,0,20,.05),
                        'variants':{key:run_ray(segment,pyramid,0,20,mode,terminal) for key,mode,terminal in CONFIGS}}
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--real-path',type=Path)
    parser.add_argument('--azimuths',type=int,default=24)
    parser.add_argument('--output',type=Path,default=ROOT/'docs/numba-horizon-hierarchy-terminal-experiment.json')
    args=parser.parse_args()
    if args.azimuths<1:
        parser.error('--azimuths must be positive')
    result={'scope':'CPU hierarchy stepping and terminal integration, straight projected rays only',
            'precision':'unchanged hierarchy math plus float64 auxiliary samples; no error certificate',
            'cost':'logical bilinear + pyramid-bound reads, excludes common pyramid construction; not GPU runtime',
            'terminal_policy':'interval after level0 sample advance; endpoint only after cull or nodata advance',
            'results':run_matrix(args.real_path,args.azimuths),'stress_cases':stress_cases(),
            'source_hashes':{str(Path(p).relative_to(ROOT)):hashlib.sha256(Path(p).read_bytes()).hexdigest()
                for p in (__file__,interval.__file__,step.__file__,hierarchy.__file__)}}
    temporary=args.output.with_suffix('.tmp')
    temporary.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    temporary.replace(args.output)


if __name__=='__main__':
    main()

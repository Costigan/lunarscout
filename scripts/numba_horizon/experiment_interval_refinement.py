#!/usr/bin/env python3
"""CPU-only terminal/interval refinement on frozen straight-ray schedules.

No production changes. Bounds cover the bilinear surface in the clipped
rectangle of each interval. Counters are logical reads, not GPU traffic.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location('step_caps', Path(__file__).with_name('experiment_step_caps.py'))
step = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(step)
FLOOR_M = .05
MAX_DEPTH = 24
MAX_LOOKUPS = 200000


def counters():
    return dict(extra_samples=0, bound_evaluations=0, bound_node_reads=0,
                bound_surface_evaluations=0, coverage_gap_checks=0,
                unresolved_intervals=0, unresolved_max_gap_deg=0., floor_limited_visits=0)


def validate(segment, terrain, observer, resolution, tolerance_deg, minimum_m):
    if np.shape(segment) != (18,) or not np.all(np.isfinite(segment)):
        raise ValueError('finite 18-field segment required')
    if terrain.ndim != 2 or min(terrain.shape) < 2:
        raise ValueError('terrain must be at least 2 by 2')
    if not np.isfinite(observer) or step.RADIUS+observer <= 0:
        raise ValueError('invalid observer')
    if not np.isfinite(resolution) or resolution <= 0:
        raise ValueError('positive finite resolution required')
    if not 0 < tolerance_deg < 90 or not np.isfinite(minimum_m) or minimum_m <= 0:
        raise ValueError('positive tolerance below 90 degrees and positive minimum required')
    if np.any(segment[[5,6,7,9,10,11,12,14,16,17]] != 0) or segment[15] != 1:
        raise ValueError('only origin-anchored straight rays with identity chord fit are supported')
    if not math.isclose(math.hypot(segment[4],segment[8])*resolution/1000,1.,rel_tol=1e-6):
        raise ValueError('ray speed must match resolution')
    if not .001 < segment[13] < 1000:
        raise ValueError('ray end must be between 1 m and 1000 km')
    for s in (.001,float(segment[13])):
        x,y,_ = geometry(segment,s,resolution)
        if not (0 <= x < terrain.shape[1]-1 and 0 <= y < terrain.shape[0]-1):
            raise ValueError('ray endpoints must lie inside bilinear coverage')


def geometry(segment,s,resolution):
    x=float(segment[0])+float(segment[4])*s
    y=float(segment[1])+float(segment[8])*s
    c=s*1000 if s < .5 else math.hypot(x-float(segment[0]),y-float(segment[1]))*resolution
    return x,y,c


def spherical_slope(c,z,observer):
    r0=step.RADIUS+observer
    q=c*c/(2*r0*r0)
    if not (0 < q < 2 and step.RADIUS+z > 0):
        raise ValueError('invalid spherical slope domain')
    return (z-observer-(step.RADIUS+z)*q)/((step.RADIUS+z)*math.sqrt(q*(2-q)))


def spherical_upper(near,far,z,observer):
    """Real-arithmetic maximum with a one-ULP nudge, not an FP certificate."""
    r0=step.RADIUS+observer
    if not (0 < near <= far < 2*r0 and step.RADIUS+z > 0):
        raise ValueError('invalid bound domain')
    peak=near if z >= observer else min(far,max(near,math.sqrt(2*r0*(observer-z))))
    result=max(spherical_slope(c,z,observer) for c in (near,far,peak))
    return float(np.nextafter(result,np.inf))


def bilinear(c,tx,ty):
    return (c[0,0]*(1-tx)+c[0,1]*tx)*(1-ty)+(c[1,0]*(1-tx)+c[1,1]*tx)*ty


def sample(segment,terrain,observer,resolution,s,counts):
    counts['extra_samples']+=1
    if counts['extra_samples'] > MAX_LOOKUPS:
        raise RuntimeError('sample lookup limit')
    x,y,d=geometry(segment,s,resolution)
    ix,iy=math.floor(x),math.floor(y)
    c=terrain[iy:iy+2,ix:ix+2].astype(float)
    if c.shape != (2,2):
        raise ValueError('sample outside coverage')
    if not np.all(np.isfinite(c)&(c > -20000)):
        counts['coverage_gap_checks']+=1
        return -np.inf
    return spherical_slope(d,float(bilinear(c,x-ix,y-iy)),observer)


def interval_upper(segment,terrain,observer,resolution,lo,hi,counts):
    """Bound every valid bilinear cell in the straight interval's AABB.

    Clipped-rectangle corner heights tighten as the interval shrinks. A cell
    with any invalid node has no valid bilinear samples under current semantics;
    it is skipped and the missing-coverage diagnostic is retained.
    """
    counts['bound_evaluations']+=1
    if counts['bound_evaluations'] > 2*MAX_LOOKUPS:
        raise RuntimeError('bound evaluation limit')
    pa,pb=geometry(segment,lo,resolution),geometry(segment,hi,resolution)
    xmin,xmax=sorted((pa[0],pb[0])); ymin,ymax=sorted((pa[1],pb[1]))
    height=-np.inf
    for iy in range(math.floor(ymin),min(math.floor(ymax),terrain.shape[0]-2)+1):
        for ix in range(math.floor(xmin),min(math.floor(xmax),terrain.shape[1]-2)+1):
            c=terrain[iy:iy+2,ix:ix+2].astype(float)
            counts['bound_node_reads']+=4
            if not np.all(np.isfinite(c)&(c > -20000)):
                counts['coverage_gap_checks']+=1
                continue
            txs=(max(xmin,ix)-ix,min(xmax,ix+1)-ix)
            tys=(max(ymin,iy)-iy,min(ymax,iy+1)-iy)
            for tx in txs:
                for ty in tys:
                    height=max(height,float(bilinear(c,tx,ty)))
                    counts['bound_surface_evaluations']+=1
    if not np.isfinite(height):
        return -np.inf
    # Include both sides of the oracle's near-field distance switch.
    distances=[pa[2],pb[2]]
    if lo <= .5 <= hi:
        distances.extend([500.,geometry(segment,.5,resolution)[2]])
    return spherical_upper(min(distances),max(distances),height,observer)


def crossings(segment,terrain):
    values=[]
    for origin,speed,size in ((segment[0],segment[4],terrain.shape[1]),(segment[1],segment[8],terrain.shape[0])):
        if abs(speed)>1e-10:
            values.extend(((np.arange(size)-float(origin))/float(speed)).tolist())
    return np.unique(np.array([s for s in values if .001 < s < float(segment[13])]))


def finish(base,maximum,counts,**extra):
    out={k:v for k,v in base.items() if k not in ('trace','backward_positions')}
    out.update(counts)
    out['angle_deg']=math.degrees(math.atan(maximum))
    out['samples']=base['samples']+counts['extra_samples']
    out['total_node_reads']=4*out['samples']+counts['bound_node_reads']
    out.update(extra)
    return out


def terminal_variant(base,segment,terrain,observer,resolution,grid):
    counts=counters()
    lo=float(base['trace'][-1,0]); hi=float(segment[13])
    maximum=math.tan(math.radians(base['angle_deg']))
    if hi > lo:
        # Match the preceding experiment's 0.5 m floor; also inspect kinks.
        pieces=max(1,math.ceil((hi-lo)*1000/max(.5,.005*lo*1000)))
        positions=np.unique(np.concatenate((np.linspace(lo,hi,pieces+1)[1:],grid[(grid>lo)&(grid<hi)])))
        for s in positions[::-1]:
            maximum=max(maximum,sample(segment,terrain,observer,resolution,float(s),counts))
    return finish(base,maximum,counts,terminal_start_m=lo*1000)


def bound_variant(base,segment,terrain,observer,resolution,grid,tolerance_deg,minimum_m):
    counts=counters(); trace=base['trace']; leaf_bounds=[]
    maximum=float(trace[0,5]); end=float(segment[13])
    points=[float(row[0]) for row in trace]
    slopes=[float(row[5]) for row in trace]
    if points[-1] < end:
        points.append(end)
        slopes.append(None)
    for i in range(len(points)-1):
        lo,hi=points[i:i+2]
        # Advance to the far endpoint, then refine backward; no later endpoint
        # participates in this prefix maximum. Baseline schedule stays frozen.
        value=slopes[i+1]
        if value is None:
            value=sample(segment,terrain,observer,resolution,hi,counts)
        maximum=max(maximum,value)
        pending=[(lo,hi,0)]
        while pending:
            a,b,depth=pending.pop()
            upper=interval_upper(segment,terrain,observer,resolution,a,b,counts)
            target_angle=math.atan(maximum)+math.radians(tolerance_deg)
            target=math.tan(target_angle) if target_angle < math.pi/2 else np.inf
            if upper <= target:
                continue
            if (b-a)*1000 <= minimum_m or depth >= MAX_DEPTH:
                counts['floor_limited_visits']+=1
                leaf_bounds.append(upper)
                continue
            ia,ib=np.searchsorted(grid,[a,b],side='right')
            candidates=grid[ia:ib]
            candidates=candidates[(candidates>a+1e-12)&(candidates<b-1e-12)]
            split=float(candidates[np.argmin(np.abs(candidates-(a+b)/2))]) if candidates.size else (a+b)/2
            maximum=max(maximum,sample(segment,terrain,observer,resolution,split,counts))
            # LIFO: inspect farther half first, then back up toward observer.
            pending.extend(((a,split,depth+1),(split,b,depth+1)))
    gaps=[math.degrees(math.atan(upper)-math.atan(maximum)) for upper in leaf_bounds]
    remaining=[gap for gap in gaps if gap > tolerance_deg]
    counts['unresolved_intervals']=len(remaining)
    counts['unresolved_max_gap_deg']=max(remaining,default=0.)
    return finish(base,maximum,counts,tolerance_deg=tolerance_deg,minimum_m=minimum_m,
                  refinement_direction='far endpoint, then backward subdivisions')


def run_interval_modes(segment,terrain,observer,resolution,threshold_deg=.005,minimum_m=FLOOR_M):
    validate(segment,terrain,observer,resolution,threshold_deg,minimum_m)
    grid=crossings(segment,terrain)
    values={}
    bases={name:step.run_ray(segment,terrain,observer,resolution,mode,.005,keep_trace=True)
           for name,mode in [('baseline','baseline'),('cap_0.005','cap'),('adaptive_0.005','adaptive')]}
    for name,base in bases.items():
        maximum=math.tan(math.radians(base['angle_deg']))
        values[name]=finish(base,maximum,counters())
        values['terminal_'+name]=terminal_variant(base,segment,terrain,observer,resolution,grid)
    values[f'interval_bound_{threshold_deg:g}']=bound_variant(bases['baseline'],segment,terrain,observer,resolution,grid,threshold_deg,minimum_m)
    if threshold_deg != .05:
        values['interval_bound_0.05']=bound_variant(bases['baseline'],segment,terrain,observer,resolution,grid,.05,minimum_m)
    return {'variants':values}


def hidden_peak_case():
    terrain=np.zeros((3,4000),np.float32);terrain[1,3497]=2000
    segment=step.straight_segment(1,1,0,70000,20)
    known=spherical_slope(69920.,2000.,0.)
    return {'known_peak_angle_deg':math.degrees(math.atan(known)),
            'result':run_interval_modes(segment,terrain,0.,20.)}


def run_matrix(real_path=None,azimuths=24):
    results=[]
    for name,terrain,res,metadata in step.cases(real_path):
        n=terrain.shape[0];rows=[]
        for ox,oy in [(n//2,n//2),(n//2-28,n//2+17),(n//2+31,n//2-21)]:
            end_m=min(ox,oy,n-2-ox,n-2-oy)*.92*res
            for az in range(azimuths):
                segment=step.straight_segment(ox,oy,2*math.pi*az/azimuths,end_m,res)
                observer=float(terrain[oy,ox])
                coarse=step.dense_reference(segment,terrain,observer,res,.1)
                reference=step.dense_reference(segment,terrain,observer,res,.05)
                measured=run_interval_modes(segment,terrain,observer,res)
                rows.append({'observer_xy':[ox,oy],'azimuth_index':az,'end_m':end_m,
                             'reference':reference,'reference_halving_delta_deg':abs(coarse['angle_deg']-reference['angle_deg']),**measured})
        summary={}
        for key in rows[0]['variants']:
            errors=np.array([r['variants'][key]['angle_deg']-r['reference']['angle_deg'] for r in rows])
            vals=[r['variants'][key] for r in rows]
            base_samples=sum(r['variants']['baseline']['samples'] for r in rows)
            interior=[i for i,r in enumerate(rows) if r['reference']['distance_m'] < r['end_m']-res]
            summary[key]={'mean_abs_deg':float(np.abs(errors).mean()),'p95_abs_deg':float(np.percentile(np.abs(errors),95)),
                'max_abs_deg':float(np.abs(errors).max()),'max_underestimate_deg':float(max(0,-errors.min())),
                'max_overestimate_deg':float(max(0,errors.max())), 'fraction_over_0.005deg':float((np.abs(errors)>.005).mean()),
                'samples':sum(v['samples'] for v in vals),'sample_ratio':sum(v['samples'] for v in vals)/base_samples,
                'node_read_ratio':sum(v['total_node_reads'] for v in vals)/(4*base_samples),
                'bound_evaluations':sum(v['bound_evaluations'] for v in vals),'bound_node_reads':sum(v['bound_node_reads'] for v in vals),
                'bound_surface_evaluations':sum(v['bound_surface_evaluations'] for v in vals),
                'unresolved_intervals':sum(v['unresolved_intervals'] for v in vals),
                'rays_with_unresolved_intervals':sum(v['unresolved_intervals']>0 for v in vals),
                'floor_limited_visits':sum(v['floor_limited_visits'] for v in vals),
                'max_unresolved_gap_deg':max(v['unresolved_max_gap_deg'] for v in vals),
                'coverage_gap_checks':sum(v['coverage_gap_checks'] for v in vals),
                'interior_rays':len(interior),'interior_mean_abs_deg':float(np.abs(errors[interior]).mean()) if interior else None,
                'interior_max_abs_deg':float(np.abs(errors[interior]).max()) if interior else None}
        results.append({'case':name,'resolution_m':res,'metadata':metadata,'ray_count':len(rows),'summary':summary,
                        'reference_halving_max_deg':max(r['reference_halving_delta_deg'] for r in rows),'rays':rows})
        print(name,json.dumps(summary),flush=True)
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--real-path',type=Path)
    parser.add_argument('--azimuths',type=int,default=24)
    parser.add_argument('--output',type=Path,default=ROOT/'docs/numba-horizon-interval-refinement-experiment.json')
    args=parser.parse_args()
    if args.azimuths < 1:
        parser.error('--azimuths must be positive')
    result={'scope':'CPU level-0, frozen straight-ray schedules; no production/GPU changes',
            'bound_tolerances_deg':[.005,.05],'refinement_floor_m':FLOOR_M,'maximum_depth':MAX_DEPTH,
            'reference_steps_m':[.1,.05],'reference_includes_grid_crossings_and_endpoint':True,
            'precision':'original coarse samples float32, new samples/bounds float64; no formal floating-point error certificate',
            'coverage_gap_checks_meaning':'invalid sample or enclosing-AABB cell inspections; may include off-ray cells',
            'results':run_matrix(args.real_path,args.azimuths),'hidden_peak_case':hidden_peak_case(),
            'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'step_script_sha256':hashlib.sha256(Path(step.__file__).read_bytes()).hexdigest()}
    temporary=args.output.with_suffix('.tmp')
    temporary.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    temporary.replace(args.output)


if __name__=='__main__':
    main()

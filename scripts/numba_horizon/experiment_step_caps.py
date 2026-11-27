#!/usr/bin/env python3
"""CPU level-0 stepping isolation; never imports or launches CUDA.

Uses the existing adaptive CPU oracle with an asserted, in-memory step hook.
Straight projected rays isolate stepping, not fitted/subpatch geometry or
hierarchy culling. Counts include every backward bilinear lookup.
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from lunarscout._numba_horizon import fixed_step as oracle
from lunarscout._numba_horizon.kernel_math import (
    sample_bilinear, evaluate_quartic, evaluate_planar_chord, far_field_slope,
)

RADIUS = 1737400.0


def straight_segment(x, y, angle, end_m, resolution):
    segment = np.zeros(18, np.float32)
    segment[:4] = (x, y, x, y)
    segment[4] = math.cos(angle) * 1000 / resolution
    segment[8] = math.sin(angle) * 1000 / resolution
    segment[13] = end_m / 1000
    segment[15] = 1
    return segment


def make_traversal(hook):
    source = inspect.getsource(oracle.traverse_level0_adaptive)
    anchor = '        advance = max(advance, floor)\n'
    assert source.count(anchor) == 1, 'CPU oracle changed; review experiment hook'
    source = source.replace(anchor, anchor + '        current, advance = hook(s, true_m, slope, current, advance)\n')
    source = source.replace('    while s <= segment[13]:\n',
                            '    while s <= segment[13]:\n        if len(trace) >= 200000:\n            raise RuntimeError("forward iteration limit")\n')
    namespace = dict(vars(oracle), hook=hook)
    exec(compile(source, '<experimental step hook>', 'exec'), namespace)
    return namespace['traverse_level0_adaptive']


def run_ray(segment, terrain, observer, resolution, mode='baseline', k=.005,
            threshold_deg=.1, keep_trace=False):
    if mode not in ('baseline', 'cap', 'adaptive'):
        raise ValueError('unknown stepping mode')
    if not np.isfinite(k) or k <= 0 or not np.isfinite(threshold_deg) or threshold_deg < 0:
        raise ValueError('positive finite k and nonnegative finite threshold required')
    extra, back_positions = 0, []
    previous_s = None
    previous_max = -np.inf

    def sample(s):
        nonlocal extra
        extra += 1
        if extra > 200000:
            raise RuntimeError('refinement lookup limit')
        delta = np.float32(s - segment[12])
        x = evaluate_quartic(segment[0], segment[4:8], delta)
        y = evaluate_quartic(segment[1], segment[8:12], delta)
        if not (0 <= x < terrain.shape[1]-1 and 0 <= y < terrain.shape[0]-1):
            raise RuntimeError('refinement outside valid ray interval')
        planar = np.float32(np.hypot((x-segment[0])*np.float32(resolution),
                                    (y-segment[1])*np.float32(resolution)))
        distance = np.float32(s*1000) if s < .5 else np.float32(segment[14]*1000 + evaluate_planar_chord(segment, planar))
        z = sample_bilinear(terrain, float(x), float(y))
        return far_field_slope(distance, observer, RADIUS, z) if np.isfinite(z) and z > -20000 else np.float32(-1e30)

    def hook(s, distance, slope, current, advance):
        nonlocal previous_s, previous_max
        # Angular proximity mapped exactly into slope units, including negative horizons.
        lower_angle = math.atan(previous_max)-math.radians(threshold_deg)
        near = slope > -1e29 and (not np.isfinite(previous_max) or
            lower_angle <= -math.pi/2 or slope >= math.tan(lower_angle))
        refine = mode == 'adaptive' and near
        cap_m = max(.5, k*float(distance))
        if refine and previous_s is not None:
            # Use the nearer endpoint's cap so the whole interval meets that spacing.
            spacing = max(.5, k*float(previous_s)*1000)/1000
            pieces = max(1, int(math.ceil((float(s)-previous_s)/spacing-1e-4)))
            if pieces > 200000:
                raise RuntimeError('refinement subdivision limit')
            for j in range(1, pieces):
                back_s = np.float32(float(s)-(float(s)-previous_s)*j/pieces)
                if keep_trace:
                    back_positions.append((float(s), float(back_s), previous_s))
                current = max(current, sample(back_s))
        if mode == 'cap' or refine:
            advance = np.float32(min(float(advance), cap_m/1000))
        if np.float32(s+advance) <= s:
            raise RuntimeError('step does not advance')
        previous_s, previous_max = float(s), float(current)
        return current, advance

    trace = make_traversal(hook)(segment, terrain, observer_z_m=observer,
                                radius_m=RADIUS, map_resolution_m=resolution)
    return {'angle_deg': float(np.degrees(np.arctan(float(trace.maximum_slope)))),
            'samples': len(trace.values)+extra, 'forward_samples': len(trace.values),
            'backward_samples': extra, 'backward_positions': back_positions,
            **({'trace': trace.values} if keep_trace else {})}


def dense_reference(segment, terrain, observer, resolution, step_m):
    """Independent vectorized float64 geometry/bilinear/spherical calculation."""
    s = np.arange(max(float(segment[12])*1000, 1), float(segment[13])*1000, step_m)/1000
    # Add the exact end and all grid crossings for these straight rays. This
    # prevents narrow bilinear crests from fooling a uniform-grid convergence check.
    if np.any(segment[[5,6,7,9,10,11]] != 0):
        raise ValueError('reference crossing enrichment requires straight rays')
    crossings = [s, np.array([float(segment[13])])]
    for origin, speed, size in ((segment[0],segment[4],terrain.shape[1]),
                                 (segment[1],segment[8],terrain.shape[0])):
        if abs(speed) > 1e-10:
            points = float(segment[12])+(np.arange(size)-float(origin))/float(speed)
            crossings.append(points[(points >= max(float(segment[12]),.001)) & (points <= float(segment[13]))])
    s = np.unique(np.concatenate(crossings))
    delta = s-float(segment[12])
    x = float(segment[0])+sum(float(segment[4+i])*delta**(i+1) for i in range(4))
    y = float(segment[1])+sum(float(segment[8+i])*delta**(i+1) for i in range(4))
    ok = (x >= 0)&(x < terrain.shape[1]-1)&(y >= 0)&(y < terrain.shape[0]-1)
    x, y, s = x[ok], y[ok], s[ok]
    ix, iy = x.astype(int), y.astype(int)
    tx, ty = x-ix, y-iy
    corners = np.stack([terrain[iy,ix], terrain[iy,ix+1],terrain[iy+1,ix],terrain[iy+1,ix+1]]).astype(float)
    valid = np.all(np.isfinite(corners)&(corners > -20000),axis=0)
    z = (corners[0]*(1-tx)+corners[1]*tx)*(1-ty)+(corners[2]*(1-tx)+corners[3]*tx)*ty
    planar = np.hypot(x-float(segment[0]),y-float(segment[1]))*resolution
    chord = np.where(s < .5, s*1000, float(segment[14])*1000 + sum(float(segment[15+i])*planar**(i+1) for i in range(3)))
    q = chord**2/(2*(RADIUS+observer)**2)
    slope = (z-observer-(RADIUS+z)*q)/((RADIUS+z)*np.sqrt(q*(2-q)))
    if not np.any(valid):
        return {'angle_deg': -90., 'distance_m': None, 'samples':len(s)}
    slope[~valid] = -np.inf
    idx = int(np.argmax(slope))
    return {'angle_deg':float(np.degrees(np.arctan(slope[idx]))), 'distance_m':float(s[idx]*1000), 'samples':len(s)}


def normalize_window(raw, scale, offset, nodata):
    from lunarscout.products import _normalize_dem_elevations
    return _normalize_dem_elevations(raw, scale=scale, offset=offset,
                                     radius_m=RADIUS, nodata=nodata)


def cases(real_path):
    y,x = np.mgrid[:257,:257]
    smooth = (18*np.sin(x/31)+12*np.cos(y/37)+.03*x+.02*y).astype(np.float32)
    rng = np.random.default_rng(20261108)
    rugged = smooth+(rng.normal(0,8,x.shape)+28*np.sin(x/3.2)*np.cos(y/4.1)).astype(np.float32)
    result = [('synthetic_smooth',smooth,30.,{}),('synthetic_rugged',rugged,30.,{})]
    if real_path is not None:
        import rasterio
        from rasterio.windows import Window
        with rasterio.open(real_path) as ds:
            if ds.res != (20.,20.):
                raise ValueError('selected real-data windows require the 20m fixture')
            for label,col,row in [('smooth',19744,19744),('rugged',29824,7918)]:
                if col+512 > ds.width or row+512 > ds.height:
                    raise ValueError('real DEM does not contain experiment windows')
                data = normalize_window(ds.read(1,window=Window(col,row,512,512)),
                                        ds.scales[0],ds.offsets[0],ds.nodata)
                if not np.all(np.isfinite(data)):
                    raise ValueError('comparison windows must contain valid data')
                gradients = np.concatenate([np.abs(np.diff(data,axis=0)).ravel(),np.abs(np.diff(data,axis=1)).ravel()])/20
                result.append(('real_'+label,data,20.,{'source':str(real_path), 'window_col_row_width_height':[col,row,512,512],
                    'band_scale':ds.scales[0], 'band_offset':ds.offsets[0],
                    'normalization':'declared scale/offset, then radius-from-centre removal',
                    'gradient_p50_p95':np.percentile(gradients,[50,95]).tolist()}))
    return result


def hidden_peak_case():
    """A distant one-node peak completely between two coarse samples."""
    terrain = np.zeros((3,4000),np.float32)
    terrain[1,3497] = 2000
    segment = straight_segment(1,1,0,70000,20)
    distance = (3497-1)*20
    peak_angle = float(np.degrees(np.arctan(float(far_field_slope(distance,0,RADIUS,2000)))))
    values = {mode:run_ray(segment,terrain,0,20,mode) for mode in ('baseline','cap','adaptive')}
    return {'description':'One 2000m node at 69.92km on flat 20m terrain; endpoint-trigger blind spot',
            'peak_distance_m':distance, 'known_peak_angle_deg':peak_angle, 'variants':values}


def run_matrix(real_path=None, azimuths=24):
    results=[]
    configs=[('baseline','baseline',.005),('cap_0.002','cap',.002),('cap_0.005','cap',.005),('cap_0.01','cap',.01),('adaptive_0.005','adaptive',.005)]
    for name,terrain,res,metadata in cases(real_path):
        n=terrain.shape[0]; rows=[]
        for ox,oy in [(n//2,n//2),(n//2-28,n//2+17),(n//2+31,n//2-21)]:
            end_m=(min(ox,oy,n-2-ox,n-2-oy)*.92)*res
            for az in range(azimuths):
                segment=straight_segment(ox,oy,2*math.pi*az/azimuths,end_m,res)
                observer=float(terrain[oy,ox])
                reference=dense_reference(segment,terrain,observer,res,.1)
                half=dense_reference(segment,terrain,observer,res,.05)
                values={key:run_ray(segment,terrain,observer,res,mode,k) for key,mode,k in configs}
                rows.append({'observer_xy':[ox,oy],'azimuth_index':az,'end_m':end_m,'reference':half,
                    'reference_halving_delta_deg':abs(reference['angle_deg']-half['angle_deg']),'variants':values})
        summary={}
        for key,_,_ in configs:
            errors=np.array([r['variants'][key]['angle_deg']-r['reference']['angle_deg'] for r in rows])
            samples=sum(r['variants'][key]['samples'] for r in rows)
            baseline=sum(r['variants']['baseline']['samples'] for r in rows)
            summary[key]={'mean_abs_deg':float(np.abs(errors).mean()),'p95_abs_deg':float(np.percentile(np.abs(errors),95)),
                'max_abs_deg':float(np.abs(errors).max()),'max_underestimate_deg':float(max(0,-errors.min())),
                'fraction_over_0.05deg':float((np.abs(errors)>.05).mean()),'samples':samples,'sample_ratio':samples/baseline,
                'backward_samples':sum(r['variants'][key]['backward_samples'] for r in rows)}
            interior = [i for i,r in enumerate(rows) if r['reference']['distance_m'] < r['end_m']-res]
            summary[key]['interior_rays'] = len(interior)
            summary[key]['interior_mean_abs_deg'] = float(np.abs(errors[interior]).mean()) if interior else None
            summary[key]['interior_max_abs_deg'] = float(np.abs(errors[interior]).max()) if interior else None
        result={'case':name,'resolution_m':res,'metadata':metadata,'ray_count':len(rows),'summary':summary,
                'reference_halving_max_deg':max(r['reference_halving_delta_deg'] for r in rows),'rays':rows}
        results.append(result)
        print(name,json.dumps(summary),flush=True)
    return {'scope':'CPU level-0 stepping only; straight projected rays, no hierarchy/subpatch or GPU timing',
            'minimum_step_m':.5,'adaptive_threshold_deg':.1,'reference_steps_m':[.1,.05],'reference_includes_grid_crossings_and_endpoint':True,
            'hidden_peak_case':hidden_peak_case(),'results':results}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--real-path',type=Path)
    parser.add_argument('--output',type=Path,default=ROOT/'docs/numba-horizon-step-cap-experiment.json')
    parser.add_argument('--azimuths',type=int,default=24)
    args=parser.parse_args()
    if args.azimuths < 1:
        parser.error('--azimuths must be positive')
    result=run_matrix(args.real_path,args.azimuths)
    import hashlib
    result['script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    temporary=args.output.with_suffix('.tmp')
    temporary.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    temporary.replace(args.output)


if __name__=='__main__':
    main()

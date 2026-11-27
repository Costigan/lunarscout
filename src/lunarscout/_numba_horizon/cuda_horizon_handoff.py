"""Device-to-device DEM crossings for the fitted horizon pipeline."""
from __future__ import annotations

import math
import threading
import time

import numpy as np

from ..errors import HorizonGenerationError
from .cuda_backend import (
    CudaSession, _build_kernels, _CANDIDATE_FAILURE_BASE, _CANDIDATE_FAILURE_STRIDE,
    _CANDIDATE_FAILURE_UNIT, _HANDOFF_ENTRY, _HANDOFF_FITTED, _HANDOFF_PREFIX, _HANDOFF_RECOVERY, _HANDOFF_TAIL,
)
from .geometry import build_dem_segment_contexts, local_projection, observer_frames, projection_coefficients


def build_handoff_geometry(cuda):
    """Device functions shared by the handoff marcher and its boundary tests."""
    from numba import float32, float64

    device = cuda.jit(device=True, inline=True)

    @device
    def position(d, radius, u0, u1, denominator, v0, v1, v2, x0, y0):
        q = d / radius
        norm = math.sqrt(float32(1) + q*q)
        curvature = q*q / (norm + float32(1))
        inv = float32(1) / (denominator + q*v2 + curvature)
        return (x0 + (q*v0 - u0*curvature)*inv,
                y0 + (q*v1 - u1*curvature)*inv, norm)

    @device
    def outward_root(a, b, c, start, stop):
        # The inside of the edge is positive. At a crossing to outside,
        # the quadratic derivative is negative. Stable q-form avoids
        # cancellation on rays starting very close to the edge.
        if a == 0:
            if b < 0:
                root = -c / b
                if start <= root < stop:
                    return root
            return stop
        discriminant = b*b - 4*a*c
        if discriminant <= 0:
            return stop
        square_root = math.sqrt(discriminant)
        q = -0.5 * (b + math.copysign(square_root, b))
        if q == 0:
            return stop
        root = q/a if b >= 0 else c/q
        return root if start <= root < stop else stop

    @device
    def edge(u, denominator, v, vz, origin, boundary, inward, start, stop):
        diff = float64(origin) - float64(boundary)
        # Substitute t = tan(theta/2), theta = atan(distance / radius),
        # into the observer-relative stereographic projection.
        a = inward * (diff*(2-float64(denominator)) - 2*float64(u))
        b = 2 * inward * (diff*float64(vz) + float64(v))
        c = inward * diff*float64(denominator)
        return outward_root(a, b, c, start, stop)

    @device
    def exit_distance(start, limit, radius, u0, u1, denominator, v0, v1, v2,
                      x0, y0, low_x, low_y, high_x, high_y):
        x, y, _ = position(start, radius, u0, u1, denominator, v0, v1, v2, x0, y0)
        if not (low_x <= x < high_x and low_y <= y < high_y):
            return start
        q0, q1 = float64(start)/float64(radius), float64(limit)/float64(radius)
        t0 = q0 / (math.sqrt(1+q0*q0) + 1)
        t1 = q1 / (math.sqrt(1+q1*q1) + 1)
        stop = edge(u0, denominator, v0, v2, x0, low_x, 1, t0, t1)
        stop = edge(u0, denominator, v0, v2, x0, high_x, -1, t0, stop)
        stop = edge(u1, denominator, v1, v2, y0, low_y, 1, t0, stop)
        stop = edge(u1, denominator, v1, v2, y0, high_y, -1, t0, stop)
        if stop == t1:
            return limit
        return float32(2*float64(radius)*stop / (1-stop*stop))

    @device
    def direct_sample(terrain, x, y, norm, distance, anchor_x, anchor_y,
                      observer_z, radius, observer_radius):
        width, height = terrain.shape[1], terrain.shape[0]
        if not (-anchor_x <= x < width-anchor_x and -anchor_y <= y < height-anchor_y):
            return float32(-math.inf)
        x_floor, y_floor = int(math.floor(x)), int(math.floor(y))
        ix, iy = x_floor+anchor_x, y_floor+anchor_y
        if ix == width-1 or iy == height-1:
            ox = min(ix+int(x-x_floor >= float32(.5)), width-1)
            oy = min(iy+int(y-y_floor >= float32(.5)), height-1)
            post = terrain[oy, ox]
            if not math.isfinite(post) or post <= -20000:
                return float32(-math.inf)
            rise = post-observer_z
        else:
            a, b = terrain[iy, ix], terrain[iy, ix+1]
            c, e = terrain[iy+1, ix], terrain[iy+1, ix+1]
            if not (min(a, b, c, e) > -20000 and math.isfinite(a+b+c+e)):
                return float32(-math.inf)
            a, b, c, e = a-observer_z, b-observer_z, c-observer_z, e-observer_z
            fx, fy = x-float32(x_floor), y-float32(y_floor)
            upper, lower = a+fx*(b-a), c+fx*(e-c)
            rise = upper+fy*(lower-upper)
        return ((rise / distance) * norm / (float32(1) + rise / observer_radius)
                - (distance / observer_radius) / (norm + float32(1)))

    return position, exit_distance, direct_sample


_KERNELS = {}
_GUARD_STAGES = {
    _HANDOFF_ENTRY: "entry_bridge",
    _HANDOFF_FITTED: "fitted_march",
    _HANDOFF_PREFIX: "direct_prefix",
    _HANDOFF_TAIL: "exit_bridge",
    _HANDOFF_RECOVERY: "culled_interval_recovery",
}


def _check_handoff_failures(slopes, tile_column, tile_row, tile_width):
    failed = slopes >= _CANDIDATE_FAILURE_BASE
    count = int(np.count_nonzero(failed))
    if not count:
        return
    examples = []
    for pixel in np.flatnonzero(np.any(failed, axis=1)):
        for azimuth in np.flatnonzero(failed[pixel])[:8-len(examples)]:
            tag = (int(slopes[pixel, azimuth])-_CANDIDATE_FAILURE_BASE)//_CANDIDATE_FAILURE_UNIT
            dem_pass, reason = divmod(tag, _CANDIDATE_FAILURE_STRIDE)
            examples.append(dict(row=tile_row+int(pixel)//tile_width,
                                 column=tile_column+int(pixel)%tile_width,
                                 azimuth_bin=int(azimuth), dem_pass=dem_pass,
                                 stage=_GUARD_STAGES.get(reason, "unknown")))
        if len(examples) == 8:
            break
    raise HorizonGenerationError(
        f"{count} horizon rays exceeded a DEM handoff iteration limit in tile "
        f"({tile_column}, {tile_row}). First stage: {examples[0]['stage']}.",
        code="horizon_handoff_step_limit_exceeded",
        details=dict(tile_column=tile_column, tile_row=tile_row, ray_count=count, examples=examples),
    )


class HandoffCudaSession(CudaSession):
    """Run fitted passes with a resident, coalesced distance buffer per slot."""

    def __init__(self, dems, *, prefix_metres=0, record_measurements=False, **options):
        if prefix_metres not in (0, 40):
            raise ValueError("The experiment supports a 0 m or 40 m direct prefix")
        self.prefix_metres = np.float32(prefix_metres)
        self._contexts = build_dem_segment_contexts(dems, 1_000_000.0)
        self._geometry = tuple(projection_coefficients(dem) for dem in dems)
        self._tile_state = {}
        self._directions = {}
        self._setup_lock = threading.Lock()
        self._record_measurements = record_measurements
        self.tile_measurements = {}
        self.buffer_allocations = []
        super().__init__(**options)
        prefix = bool(prefix_metres)
        if prefix not in _KERNELS:
            _KERNELS[prefix] = _build_kernels(self._cuda, handoff=True, handoff_prefix=prefix)[-1]
        self._handoff_kernel = _KERNELS[prefix]

    def subpatch_hierarchical_all_passes(self, segment_values, pyramids, **options):
        output, timings = super().subpatch_hierarchical_all_passes(segment_values, pyramids, **options)
        _check_handoff_failures(output, options["tile_column"], options["tile_row"], options["tile_width"])
        return output, timings

    def _seed_production_output(self, slot, device_pyramids, tile_column, tile_row,
                                tile_width, tile_height, azimuth_count, observer_elevation_m):
        started = time.perf_counter()
        tile = tile_column, tile_row, tile_width, tile_height
        stream = slot.stream if slot.stream is not None else 0
        primary = self._contexts[0].dem
        frames = observer_frames(primary, *tile)
        geometry = [
            local_projection(matrix, frames, primary_tile=tile if index == 0 else None)
            for index, matrix in enumerate(self._geometry)
        ]
        allocation = 0.0
        with self._setup_lock:
            if azimuth_count not in self._directions:
                angles = np.arange(azimuth_count) * (2*np.pi / azimuth_count)
                self._directions[azimuth_count] = self._cuda.to_device(
                    np.column_stack((np.sin(angles), np.cos(angles))).astype(np.float32))
            state = self._tile_state.setdefault(id(slot), {})
            if "buffer" not in state:
                tick = time.perf_counter()
                size = tile_width*tile_height*azimuth_count if len(self._contexts) > 1 else 0
                state["buffer"] = self._cuda.device_array(size, np.float32)
                allocation = time.perf_counter()-tick
                if self._record_measurements:
                    self.buffer_allocations.append(dict(bytes=state["buffer"].nbytes, seconds=allocation))
        state["coordinates"] = tuple(
            (self._cuda.to_device(coefficients, stream=stream),
             self._cuda.to_device(anchors, stream=stream))
            for coefficients, anchors in geometry
        )
        state["azimuths"] = self._directions[azimuth_count]
        state["allocation_seconds"] = allocation
        state["setup_seconds"] = time.perf_counter()-started

    def _launch_production_pass(self, slot, blocks, threads, pass_index, arguments):
        stream = slot.stream if slot.stream is not None else 0
        state = self._tile_state[id(slot)]
        self._handoff_kernel[blocks, threads, stream](
            *arguments, *state["coordinates"][pass_index], state["azimuths"],
            state["buffer"], self.prefix_metres, np.float32(self._contexts[pass_index].ray_limit_m),
        )

    def _record_production_passes(self, slot, tile_column, tile_row, pass_times):
        if not self._record_measurements:
            return
        state = self._tile_state[id(slot)]
        with self._setup_lock:
            self.tile_measurements[tile_column, tile_row] = dict(
                pass_seconds=pass_times,
                buffer_bytes=state["buffer"].nbytes,
                buffer_allocation_seconds=state["allocation_seconds"],
                geometry_setup_seconds=state["setup_seconds"]-state["allocation_seconds"],
            )

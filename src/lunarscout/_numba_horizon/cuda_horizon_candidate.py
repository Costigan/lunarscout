"""Private, bounded CUDA prototype for the 40 m horizon candidate."""

from __future__ import annotations

import math
import threading

import numpy as np

from ..errors import HorizonGenerationError
from .cuda_backend import (
    CudaSession, _CANDIDATE_FAILURE_BASE, _CANDIDATE_FAILURE_STRIDE, _CANDIDATE_FAILURE_UNIT,
    _DIRECT_BUDGET, _DIRECT_RANGE, _DIRECT_RESOLUTION, _DIRECT_START,
    _FITTED_BUDGET, _FITTED_RANGE, _FITTED_RESOLUTION, _FITTED_STALL,
    _HANDOFF_ENTRY, _HANDOFF_FITTED, _HANDOFF_PREFIX, _HANDOFF_TAIL,
    _PRODUCTION_THREADS, _build_kernels,
)
from .geometry import (
    build_dem_segment_contexts, local_projection, observer_frames, projection_coefficients,
)

PREFIX_METRES = 40.0
RANGE_LIMIT_METRES = 1_000_000.0
PREFIX_SAMPLE_LIMIT = 128
PERIMETER_SAMPLE_LIMIT = 131_072
BOUNDARY_REFINEMENT_STEPS = 32
_CANDIDATE_KERNELS = {}
_FAILURE_REASONS = {
    _DIRECT_START: "direct_start_invalid",
    _DIRECT_RANGE: "direct_range_invalid",
    _DIRECT_RESOLUTION: "direct_resolution_invalid",
    _DIRECT_BUDGET: "direct_sample_budget",
    _FITTED_RANGE: "fitted_range_invalid",
    _FITTED_RESOLUTION: "fitted_resolution_invalid",
    _FITTED_STALL: "fitted_step_not_advancing",
    _FITTED_BUDGET: "fitted_step_budget",
    _HANDOFF_PREFIX: "handoff_prefix_budget",
    _HANDOFF_ENTRY: "handoff_entry_bridge_budget",
    _HANDOFF_TAIL: "handoff_exit_bridge_budget",
    _HANDOFF_FITTED: "handoff_fitted_step_budget",
}


def _check_candidate_failures(slopes, tile_column, tile_row, tile_width):
    failed = slopes >= _CANDIDATE_FAILURE_BASE
    count = int(np.count_nonzero(failed))
    if not count:
        return
    examples = []
    for pixel in np.flatnonzero(failed.any(axis=1)):
        for azimuth in np.flatnonzero(failed[pixel])[:8 - len(examples)]:
            tag = (int(slopes[pixel, azimuth]) - _CANDIDATE_FAILURE_BASE) // _CANDIDATE_FAILURE_UNIT
            pass_index, reason = divmod(tag, _CANDIDATE_FAILURE_STRIDE)
            examples.append(dict(row=int(tile_row + pixel // tile_width),
                                 column=int(tile_column + pixel % tile_width),
                                 azimuth_bin=int(azimuth), dem_pass=pass_index,
                                 reason=_FAILURE_REASONS.get(reason, "unknown")))
        if len(examples) == 8:
            break
    first = examples[0]
    raise HorizonGenerationError(
        f"CUDA horizon candidate rejected {count} rays in tile ({tile_column}, {tile_row}). "
        f"First failure: {first['reason']} at pixel ({first['row']}, {first['column']}), "
        f"azimuth bin {first['azimuth_bin']}, DEM pass {first['dem_pass']}.",
        code="horizon_candidate_ray_guard",
        details=dict(tile_column=tile_column, tile_row=tile_row, ray_count=count, examples=examples),
    )


def build_direct_kernel(cuda, *, local=False, perimeter_only=False):
    scalar = np.float32 if local else np.float64
    if cuda is None:
        from numba import njit
        device = njit(inline="always")
    else:
        device = cuda.jit(device=True, inline=True)

    @device
    def position(d, r0, a0, a1, a2, b0, b1, b2, offset_x, offset_y):
        if local:
            q = d / r0
            norm = math.sqrt(scalar(1) + q * q)
            # sqrt(1 + q*q) - 1, evaluated without cancellation.
            curvature = q * q / (norm + scalar(1))
            denominator = a2 + q * b2 + curvature
            x = offset_x + (q * b0 - a0 * curvature) / denominator
            y = offset_y + (q * b1 - a1 * curvature) / denominator
            return x, y, norm
        norm = math.sqrt(r0 * r0 + d * d)
        denominator = norm + a2 + d * b2
        return (a0 + d * b0) / denominator + offset_x, (a1 + d * b1) / denominator + offset_y, norm

    @device
    def supported(dem, x, y, anchor_x, anchor_y):
        return (scalar(-anchor_x) <= x < scalar(dem.shape[1] - 1 - anchor_x)
                and scalar(-anchor_y) <= y < scalar(dem.shape[0] - 1 - anchor_y))

    @device
    def direct_slope(dem, x, y, d, norm, radius, z, height, r0, anchor_x, anchor_y):
        floor_x, floor_y = np.int32(math.floor(x)), np.int32(math.floor(y))
        ix, iy = floor_x + anchor_x, floor_y + anchor_y
        a = scalar(dem[iy, ix])
        b = scalar(dem[iy, ix + 1])
        c = scalar(dem[iy + 1, ix])
        e = scalar(dem[iy + 1, ix + 1])
        invalid = scalar(-20000)
        if (not (a > invalid and b > invalid and c > invalid and e > invalid)
                or not math.isfinite(a + b + c + e)):
            return scalar(-math.inf)
        fx, fy = x - scalar(floor_x), y - scalar(floor_y)
        if local:
            # Subtract the observer post before interpolating small differences.
            a, b, c, e = a - z, b - z, c - z, e - z
        top = a + fx * (b - a)
        bottom = c + fx * (e - c)
        terrain = top + fy * (bottom - top)
        if local:
            rise = terrain - height
            return (rise / d) * norm / (scalar(1) + rise / r0) - (d / r0) / (norm + scalar(1))
        target_radius = radius + terrain
        vertical = terrain - (z + height) - target_radius * d * d / (norm * (norm + r0))
        return vertical / (target_radius * d / norm)

    @device
    def trace(index, primary, terrain, geometry, frames, azimuths, radius, resolution, ray_limit,
              tile_x, tile_y, width, height, pass_index, observer_height, output, next_start):
        pixel_count = width * height
        if index >= pixel_count * azimuths.shape[0]:
            return
        pixel = index % pixel_count
        azimuth = index // pixel_count
        row, col = tile_y + pixel // width, tile_x + pixel % width
        if row >= primary.shape[0] or col >= primary.shape[1]:
            return
        perimeter = row == 0 or col == 0 or row == primary.shape[0] - 1 or col == primary.shape[1] - 1
        if (local and perimeter) or (perimeter_only and not perimeter):
            return
        start = scalar(1) if pass_index == 0 else next_start[pixel, azimuth]
        next_start[pixel, azimuth] = start
        if math.isnan(output[pixel, azimuth]) or output[pixel, azimuth] >= np.float32(_CANDIDATE_FAILURE_BASE):
            return
        z = scalar(primary[row, col])
        observer_z = z + observer_height
        if not math.isfinite(observer_z) or observer_z <= scalar(-20000):
            return
        stop = ray_limit if perimeter else min(ray_limit, scalar(PREFIX_METRES))
        marker = _CANDIDATE_FAILURE_BASE + np.int64(pass_index) * (
            _CANDIDATE_FAILURE_STRIDE * _CANDIDATE_FAILURE_UNIT
        )
        if not math.isfinite(start) or start < scalar(1):
            output[pixel, azimuth] = np.float32(marker + _DIRECT_START * _CANDIDATE_FAILURE_UNIT)
            return
        if not math.isfinite(stop) or stop > scalar(RANGE_LIMIT_METRES):
            output[pixel, azimuth] = np.float32(marker + _DIRECT_RANGE * _CANDIDATE_FAILURE_UNIT)
            return
        if not math.isfinite(resolution) or resolution < scalar(20):
            output[pixel, azimuth] = np.float32(marker + _DIRECT_RESOLUTION * _CANDIDATE_FAILURE_UNIT)
            return
        if start >= stop:
            # The previous pass used all the prefix. In particular, do not
            # take one outer-DEM sample at the artificial cutoff.
            return
        r0 = radius + observer_z
        sin_az, cos_az = azimuths[azimuth, 0], azimuths[azimuth, 1]
        if local:
            anchor_x, anchor_y = frames[pixel, 0], frames[pixel, 1]
            offset_x, offset_y = geometry[pixel, 0], geometry[pixel, 1]
            a0, a1, a2 = geometry[pixel, 2], geometry[pixel, 3], geometry[pixel, 4]
            b0 = sin_az * geometry[pixel, 5] + cos_az * geometry[pixel, 8]
            b1 = sin_az * geometry[pixel, 6] + cos_az * geometry[pixel, 9]
            b2 = sin_az * geometry[pixel, 7] + cos_az * geometry[pixel, 10]
        else:
            anchor_x, anchor_y = 0, 0
            vx, vy, vz = r0 * frames[pixel, 0], r0 * frames[pixel, 1], r0 * frames[pixel, 2]
            ux = sin_az * frames[pixel, 3] + cos_az * frames[pixel, 6]
            uy = sin_az * frames[pixel, 4] + cos_az * frames[pixel, 7]
            uz = sin_az * frames[pixel, 5] + cos_az * frames[pixel, 8]
            a0 = geometry[0, 0] * vx + geometry[0, 1] * vy + geometry[0, 2] * vz
            a1 = geometry[1, 0] * vx + geometry[1, 1] * vy + geometry[1, 2] * vz
            a2 = geometry[2, 0] * vx + geometry[2, 1] * vy + geometry[2, 2] * vz
            b0 = geometry[0, 0] * ux + geometry[0, 1] * uy + geometry[0, 2] * uz
            b1 = geometry[1, 0] * ux + geometry[1, 1] * uy + geometry[1, 2] * uz
            b2 = geometry[2, 0] * ux + geometry[2, 1] * uy + geometry[2, 2] * uz
            offset_x, offset_y = geometry[3, 0], geometry[3, 1]
        x, y, _ = position(start, r0, a0, a1, a2, b0, b1, b2, offset_x, offset_y)
        if not supported(terrain, x, y, anchor_x, anchor_y):
            return

        best = scalar(output[pixel, azimuth])
        remaining = PERIMETER_SAMPLE_LIMIT if perimeter else PREFIX_SAMPLE_LIMIT
        last = start
        for part in range(2):
            far = part == 1
            end = stop if far else min(stop, scalar(5000))
            if start > end or (far and start >= stop):
                continue
            fraction = (0.5 if far else 0.1) if perimeter else 0.025
            step = resolution * scalar(fraction)
            n = int(math.ceil((end - start) / step))
            if n + 1 > remaining:
                output[pixel, azimuth] = np.float32(marker + _DIRECT_BUDGET * _CANDIDATE_FAILURE_UNIT)
                return
            remaining -= n + 1
            for k in range(n + 1):
                d = min(end, start + scalar(k) * step)
                x, y, norm = position(d, r0, a0, a1, a2, b0, b1, b2, offset_x, offset_y)
                if not supported(terrain, x, y, anchor_x, anchor_y):
                    lo, hi = last, d
                    for _ in range(BOUNDARY_REFINEMENT_STEPS):
                        mid = (lo + hi) * scalar(.5)
                        px, py, _ = position(mid, r0, a0, a1, a2, b0, b1, b2, offset_x, offset_y)
                        if supported(terrain, px, py, anchor_x, anchor_y):
                            lo = mid
                        else:
                            hi = mid
                    x, y, norm = position(lo, r0, a0, a1, a2, b0, b1, b2, offset_x, offset_y)
                    if supported(terrain, x, y, anchor_x, anchor_y):
                        best = max(best, direct_slope(terrain, x, y, lo, norm, radius, z, observer_height,
                                                      r0, anchor_x, anchor_y))
                    output[pixel, azimuth] = np.float32(best)
                    next_start[pixel, azimuth] = hi
                    return
                best = max(best, direct_slope(terrain, x, y, d, norm, radius, z, observer_height,
                                              r0, anchor_x, anchor_y))
                last = d
            start = end
        next_start[pixel, azimuth] = stop
        output[pixel, azimuth] = np.float32(best)

    if cuda is None:
        @njit
        def seed_cpu(primary, terrain, geometry, frames, azimuths, radius, resolution, ray_limit,
                     tile_x, tile_y, width, height, pass_index, observer_height, output, next_start):
            for index in range(width * height * azimuths.shape[0]):
                trace(index, primary, terrain, geometry, frames, azimuths, radius, resolution, ray_limit,
                      tile_x, tile_y, width, height, pass_index, observer_height, output, next_start)
        return seed_cpu

    @cuda.jit
    def seed(primary, terrain, geometry, frames, azimuths, radius, resolution, ray_limit,
             tile_x, tile_y, width, height, pass_index, observer_height, output, next_start):
        trace(cuda.grid(1), primary, terrain, geometry, frames, azimuths, radius, resolution, ray_limit,
              tile_x, tile_y, width, height, pass_index, observer_height, output, next_start)

    return seed


class CandidateCudaSession(CudaSession):
    """Run the candidate as part of a normal tile pipeline, explicitly opted in."""

    def subpatch_hierarchical_all_passes(self, segment_values, pyramids, **options):
        slopes, timings = super().subpatch_hierarchical_all_passes(segment_values, pyramids, **options)
        _check_candidate_failures(slopes, options["tile_column"], options["tile_row"], options["tile_width"])
        return slopes, timings

    def __init__(self, dems, *, precision="local", **options):
        if precision not in {"local", "double"}:
            raise ValueError(f"Unknown direct-trace precision: {precision}")
        self._direct_contexts = build_dem_segment_contexts(dems, RANGE_LIMIT_METRES)
        if not self._direct_contexts or any(c.map_resolution_m < 20 for c in self._direct_contexts):
            raise ValueError("The bounded prototype requires DEM resolution of at least 20 m")
        super().__init__(**options)
        self._local = precision == "local"
        if "fitted" not in _CANDIDATE_KERNELS:
            _CANDIDATE_KERNELS["fitted"] = _build_kernels(self._cuda, candidate=True)[-1]
        if precision not in _CANDIDATE_KERNELS:
            _CANDIDATE_KERNELS[precision] = build_direct_kernel(self._cuda, local=self._local)
        if self._local and "perimeter" not in _CANDIDATE_KERNELS:
            _CANDIDATE_KERNELS["perimeter"] = build_direct_kernel(self._cuda, perimeter_only=True)
        self._subpatch_hierarchy_kernel = _CANDIDATE_KERNELS["fitted"]
        self._direct_kernel = _CANDIDATE_KERNELS[precision]
        self._direct_geometry = tuple(projection_coefficients(c.dem) for c in self._direct_contexts)
        self._device_geometry = None
        self._direct_slots = {}
        self._direct_lock = threading.Lock()
        self._azimuths = {}

    def _seed_production_output(self, slot, device_pyramids, tile_column, tile_row,
                                tile_width, tile_height, azimuth_count, observer_elevation_m):
        if len(device_pyramids) != len(self._direct_contexts):
            raise ValueError("Candidate DEM and pyramid counts disagree")
        cuda = self._cuda
        stream = slot.stream if slot.stream is not None else 0
        primary = self._direct_contexts[0].dem
        touches_perimeter = (tile_column == 0 or tile_row == 0 or tile_column + tile_width >= primary.width
                             or tile_row + tile_height >= primary.height)
        use_double = not self._local or touches_perimeter
        scalar = np.float32 if self._local else np.float64
        with self._direct_lock:
            if use_double and self._device_geometry is None:
                self._device_geometry = tuple(cuda.to_device(g) for g in self._direct_geometry)
            angle_key = azimuth_count
            if angle_key not in self._azimuths:
                self._azimuths[angle_key] = {}
            for dtype in ({scalar, np.float64} if use_double else {scalar}):
                if dtype not in self._azimuths[angle_key]:
                    angles = np.arange(azimuth_count) * (2 * np.pi / azimuth_count)
                    directions = np.column_stack((np.sin(angles), np.cos(angles))).astype(dtype)
                    self._azimuths[angle_key][dtype] = cuda.to_device(directions)
                key = (id(slot), dtype)
                if key not in self._direct_slots:
                    self._direct_slots[key] = cuda.device_array(slot.device_output.shape, dtype=dtype)
        frames = observer_frames(primary, tile_column, tile_row, tile_width, tile_height)
        device_frames = cuda.to_device(frames, stream=stream) if use_double else None
        count = tile_width * tile_height * azimuth_count
        threads = _PRODUCTION_THREADS
        tile = (tile_column, tile_row, tile_width, tile_height)
        tile_args = tuple(np.int32(value) for value in tile)
        launch = ((count + threads - 1) // threads, threads, stream)
        for index, context in enumerate(self._direct_contexts):
            if self._local:
                coefficients, anchors = local_projection(
                    self._direct_geometry[index], frames, primary_tile=tile if index == 0 else None)
                device_coefficients = cuda.to_device(coefficients, stream=stream)
                device_anchors = cuda.to_device(anchors, stream=stream)
                self._direct_kernel[launch](
                    device_pyramids[0][0], device_pyramids[index][0],
                    device_coefficients, device_anchors,
                    self._azimuths[angle_key][np.float32], np.float32(primary.projection.radius_m),
                    np.float32(context.map_resolution_m), np.float32(context.ray_limit_m), *tile_args,
                    np.int32(index), np.float32(observer_elevation_m), slot.device_output,
                    self._direct_slots[id(slot), np.float32],
                )
            if use_double:
                kernel = _CANDIDATE_KERNELS["perimeter"] if self._local else self._direct_kernel
                kernel[launch](
                    device_pyramids[0][0], device_pyramids[index][0], self._device_geometry[index],
                    device_frames, self._azimuths[angle_key][np.float64], np.float64(primary.projection.radius_m),
                    np.float64(context.map_resolution_m), np.float64(context.ray_limit_m), *tile_args,
                    np.int32(index), np.float64(observer_elevation_m), slot.device_output,
                    self._direct_slots[id(slot), np.float64],
                )
            if slot.stream is not None:
                slot.stream.synchronize()
            else:
                cuda.synchronize()

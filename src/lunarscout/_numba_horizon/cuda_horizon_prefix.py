"""Preserve the fitted marcher while replacing its near-field output samples."""
from __future__ import annotations

import math

import numpy as np

from .cuda_backend import (
    _build_kernels, _CANDIDATE_FAILURE_BASE, _CANDIDATE_FAILURE_STRIDE,
    _CANDIDATE_FAILURE_UNIT, _HANDOFF_PREFIX,
)
from .cuda_horizon_handoff import HandoffCudaSession, build_handoff_geometry


PREFIX_METRES = 40
MINIMUM_STEP_METRES = 0.1
MAX_INTERVALS = 400


def build_prefix_kernel(cuda):
    position, exit_distance, direct_sample = build_handoff_geometry(cuda)

    @cuda.jit
    def sample_prefix(primary, active, geometry, anchors, directions, next_start, output,
                      tile_x, tile_y, width, height, pass_index, dem_count, radius,
                      resolution, range_limit, observer_height):
        index = cuda.grid(1)
        pixel_count = width*height
        if index >= pixel_count*directions.shape[0]:
            return
        azimuth, pixel = index//pixel_count, index % pixel_count
        row, column = tile_y+pixel//width, tile_x+pixel % width
        if row >= primary.shape[0] or column >= primary.shape[1]:
            return
        best = output[pixel, azimuth]
        if math.isnan(best) or best >= np.float32(_CANDIDATE_FAILURE_BASE):
            return
        start = np.float32(1) if pass_index == 0 else next_start[index]
        more_passes = pass_index + 1 < dem_count
        limit = min(np.float32(PREFIX_METRES), range_limit)
        if more_passes:
            next_start[index] = start
        height_at_observer = primary[row, column]
        if start >= limit or not math.isfinite(height_at_observer) or height_at_observer <= -20000:
            return
        observer_z = height_at_observer + observer_height
        r0 = radius+observer_z
        ax, ay = anchors[pixel, 0], anchors[pixel, 1]
        x0, y0, u0, u1, denominator = (
            geometry[pixel, 0], geometry[pixel, 1], geometry[pixel, 2], geometry[pixel, 3],
            geometry[pixel, 4],
        )
        sin_az, cos_az = directions[azimuth, 0], directions[azimuth, 1]
        v0 = sin_az*geometry[pixel, 5] + cos_az*geometry[pixel, 8]
        v1 = sin_az*geometry[pixel, 6] + cos_az*geometry[pixel, 9]
        v2 = sin_az*geometry[pixel, 7] + cos_az*geometry[pixel, 10]
        stop = exit_distance(start, limit, r0, u0, u1, denominator, v0, v1, v2, x0, y0,
                             -ax, -ay, active.shape[1]-ax, active.shape[0]-ay)
        if more_passes:
            next_start[index] = stop
        if stop <= start:
            return
        end = stop if stop == limit else max(start, stop-np.float32(.0001))
        step = max(np.float32(MINIMUM_STEP_METRES), resolution*np.float32(.025))
        intervals = int(math.ceil((end-start)/step))
        if not 0 <= intervals <= MAX_INTERVALS:
            marker = _CANDIDATE_FAILURE_BASE + pass_index*_CANDIDATE_FAILURE_STRIDE*_CANDIDATE_FAILURE_UNIT
            output[pixel, azimuth] = np.float32(marker + _HANDOFF_PREFIX*_CANDIDATE_FAILURE_UNIT)
            return
        for sample in range(intervals+1):
            d = min(end, start+np.float32(sample)*step)
            x, y, norm = position(d, r0, u0, u1, denominator, v0, v1, v2, x0, y0)
            best = max(best, direct_sample(active, x, y, norm, d, ax, ay, observer_z, radius, r0))
        output[pixel, azimuth] = best

    return sample_prefix


def build_prefix_output_kernel(cuda):
    @cuda.jit
    def publish(control, corrected):
        index = cuda.grid(1)
        pixel_count = control.shape[0]
        if index >= pixel_count * control.shape[1]:
            return
        azimuth, pixel = divmod(index, pixel_count)
        slope = control[pixel, azimuth]
        if not math.isnan(slope) and slope < _CANDIDATE_FAILURE_BASE:
            control[pixel, azimuth] = corrected[pixel, azimuth]

    return publish


_KERNELS = {}


class PrefixReplacementCudaSession(HandoffCudaSession):
    """Run the existing fitted schedule and publish the replaced horizon."""

    def __init__(self, dems, **options):
        super().__init__(dems, **options)
        handoff = len(dems) > 1
        if handoff not in _KERNELS:
            _KERNELS[handoff] = (
                _build_kernels(self._cuda, handoff=handoff, replace_prefix=True)[-1],
                build_prefix_kernel(self._cuda),
                build_prefix_output_kernel(self._cuda),
            )
        self._replacement_kernels = _KERNELS[handoff]

    def _launch_production_pass(self, slot, blocks, threads, pass_index, arguments):
        stream = slot.stream if slot.stream is not None else 0
        state = self._tile_state[id(slot)]
        march, prefix, publish = self._replacement_kernels
        dem_count = len(self._contexts)
        output = arguments[-1]
        if "corrected" not in state:
            state["corrected"] = self._cuda.device_array(output.shape, np.float32, stream=stream)
        corrected = state["corrected"]
        context = self._contexts[pass_index]
        march[blocks, threads, stream](
            *arguments, *state["coordinates"][pass_index], state["azimuths"], state["buffer"],
            np.float32(context.ray_limit_m), corrected,
        )
        if pass_index + 1 < dem_count:
            return

        _, primary, _, _, _, _, _, _, x, y, width, height, _, _, observer_height, _ = arguments
        # The fitted march has finished all handoffs. Reuse its distance buffer
        # for the direct prefix's shorter, independently determined intervals.
        for index, context in enumerate(self._contexts):
            prefix[blocks, threads, stream](
                primary, self._production_device_pyramids[index][0],
                *state["coordinates"][index], state["azimuths"], state["buffer"], corrected,
                x, y, width, height, np.int32(index), np.int32(dem_count),
                np.float32(context.dem.projection.radius_m), np.float32(context.map_resolution_m),
                np.float32(context.ray_limit_m), observer_height,
            )
        publish[blocks, threads, stream](output, corrected)

"""Lazy, diagnostic Numba CUDA mechanics for Phase 4A.

This module deliberately contains no module-level Numba import. Constructing a
``CudaSession`` is the explicit boundary that imports Numba CUDA and selects a
device.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import math
from queue import Queue
import threading
import time

import numpy as np


class CudaBackendError(RuntimeError):
    """Raised when the explicitly requested prototype CUDA backend is unavailable."""


def _is_cuda_stack_error(error: BaseException) -> bool:
    """Recognize Numba CUDA / CUDA binding exceptions without importing them."""
    module = type(error).__module__.lower()
    return module == "cuda" or module.startswith(("cuda.", "numba.cuda"))


@contextmanager
def cuda_session_setup(description: str):
    """Report CUDA failures while a session allocates or compiles as unavailable.

    Out-of-memory and driver errors during construction then let
    ``backend="auto"`` fall back to the CPU (review finding M-H).
    """
    try:
        yield
    except CudaBackendError:
        raise
    except Exception as error:
        if not _is_cuda_stack_error(error):
            raise
        raise CudaBackendError(
            f"{description} setup failed: {type(error).__name__}: {error}"
        ) from error


_KERNELS = None
_PRODUCTION_MAX_REGISTERS = 80
_PRODUCTION_THREADS = 128
# Candidate failures ride in the private slope buffer until it reaches the
# host. Each integer tag is exactly representable at this float32 spacing.
_CANDIDATE_FAILURE_BASE = 2**40
_CANDIDATE_FAILURE_UNIT = 2**20
_CANDIDATE_FAILURE_STRIDE = 16
_DIRECT_START, _DIRECT_RANGE, _DIRECT_RESOLUTION, _DIRECT_BUDGET = range(1, 5)
_FITTED_RANGE, _FITTED_RESOLUTION, _FITTED_STALL, _FITTED_BUDGET = range(5, 9)
_HANDOFF_PREFIX, _HANDOFF_ENTRY, _HANDOFF_TAIL, _HANDOFF_FITTED = range(9, 13)
_HANDOFF_RECOVERY = 13
_REPLACEMENT_RECOVERY_LIMIT = 4096


def _build_kernels(cuda, *, candidate=False, traversal_only=False,
                   regular_grid=False, trace_traversal=False, handoff=False, handoff_prefix=False,
                   replace_prefix=False, prefix_recovery=False):
    from numba import float32, int32
    from numba.cuda import libdevice

    def cuda_jit_cached(**options):
        def decorate(function):
            try:
                return cuda.jit(cache=True, **options)(function)
            except RuntimeError as error:
                if "no locator available" not in str(error):
                    raise
                return cuda.jit(**options)(function)

        return decorate

    @cuda.jit(device=True)
    def valid_elevation(value):
        return not math.isnan(value) and not math.isinf(value) and value > -20000.0

    @cuda.jit(device=True)
    def hierarchy_bilinear_bound(
        level0, mips, offset, width, height, level, cell_x, cell_y
    ):
        maximum = float32(-32000.0)
        for neighbor_y in range(cell_y, min(cell_y + 2, height)):
            for neighbor_x in range(cell_x, min(cell_x + 2, width)):
                if level == 0:
                    value = level0[neighbor_y, neighbor_x]
                else:
                    value = mips[offset + neighbor_y * width + neighbor_x]
                if valid_elevation(value) and value > maximum:
                    maximum = value
        return maximum

    @cuda.jit(device=True)
    def far_field_slope(chord_m, observer_z, radius, height):
        # Slope from the observer (radius R0 = radius + observer_z) to terrain
        # at height h, where chord_m is the distance from the observer to the
        # ground-sphere point below the target, not to the target itself:
        # q = 1 - cos(theta) = c^2 / (2 R0^2), z = dh - R_p q, x = R_p sqrt(q (2 - q)).
        # Written so float32 never subtracts two lunar radii.
        inverse = float32(float32(1.0) / float32(radius + observer_z))
        height_delta = float32(height - observer_z)
        scale = float32(float32(1.0) + float32(height_delta * inverse))
        ratio = float32(chord_m * inverse)
        drop = float32(float32(float32(0.5) * chord_m) * ratio)
        local_z = float32(height_delta - float32(drop * scale))
        shrink = float32(float32(float32(0.25) * ratio) * ratio)
        local_x = float32(
            float32(chord_m * scale)
            * float32(math.sqrt(float32(float32(1.0) - shrink)))
        )
        if local_x <= float32(0.0):
            return float32(-1e30)
        return float32(local_z / local_x)

    @cuda.jit(device=True)
    def cull_bound_distance(
        true_m, block_m, maximum_height, observer_z, radius, near_field
    ):
        # Distance at which a block of height <= maximum_height can reach its
        # largest slope. Above the observer the slope falls with distance, so
        # the nearest point bounds it. Below the observer the slope rises with
        # distance (flat model) or peaks at d* = sqrt(-2 R0 dh / (1 + dh / R0))
        # (curved model, far_field_slope), so the far side of the block, or
        # d*, bounds it.
        true_near = float32(max(float32(true_m - block_m), float32(1.0)))
        height_delta = float32(maximum_height - observer_z)
        if height_delta >= float32(0.0):
            return true_near
        true_far = float32(true_m + float32(block_m * float32(1.4142136)))
        if near_field:
            return true_far
        observer_radius = float32(radius + observer_z)
        scale = float32(
            float32(1.0) + float32(height_delta / observer_radius)
        )
        peak = float32(math.sqrt(float32(
            float32(float32(-2.0) * observer_radius) * height_delta / scale
        )))
        return float32(min(max(peak, true_near), true_far))

    @cuda.jit(device=True)
    def evaluate(x0, a1, a2, a3, a4, distance):
        distance = float32(distance)
        distance2 = float32(distance * distance)
        distance3 = float32(distance2 * distance)
        distance4 = float32(distance2 * distance2)
        result = float32(x0 + float32(a1 * distance))
        result = float32(result + float32(a2 * distance2))
        result = float32(result + float32(a3 * distance3))
        return float32(result + float32(a4 * distance4))

    @cuda.jit(device=True)
    def tangent(a1, a2, a3, a4, distance):
        distance = float32(distance)
        distance2 = float32(distance * distance)
        distance3 = float32(distance2 * distance)
        result = float32(a1 + float32(float32(2.0) * a2 * distance))
        result = float32(
            result + float32(float32(3.0) * a3 * distance2)
        )
        return float32(
            result + float32(float32(4.0) * a4 * distance3)
        )

    @cuda.jit(device=True)
    def planar_chord(segment, distance):
        distance = float32(distance)
        distance2 = float32(distance * distance)
        distance3 = float32(distance2 * distance)
        result = float32(segment[15] * distance)
        result = float32(result + float32(segment[16] * distance2))
        return float32(result + float32(segment[17] * distance3))

    @cuda.jit(device=True)
    def clamp_center(requested, dem_size, subpatch_size):
        half = subpatch_size // 2
        maximum = dem_size - half
        if maximum < half:
            maximum = half
        if requested < half:
            return half
        if requested > maximum:
            return maximum
        return requested

    @cuda.jit(device=True)
    def bilinear(elevation, column, row):
        width = elevation.shape[1]
        height = elevation.shape[0]
        column = float32(column)
        row = float32(row)
        if not (float32(0.0) <= column < width and float32(0.0) <= row < height):
            return float32(-32000.0)
        x0 = int(math.floor(column))
        y0 = int(math.floor(row))
        # The last row or column has no complete bilinear neighborhood.
        if x0 == width - 1 or y0 == height - 1:
            edge_x = min(int(column + float32(0.5)), width - 1)
            edge_y = min(int(row + float32(0.5)), height - 1)
            edge = elevation[edge_y, edge_x]
            return edge if valid_elevation(edge) else float32(-32000.0)
        q00 = elevation[y0, x0]
        q10 = elevation[y0, x0 + 1]
        q01 = elevation[y0 + 1, x0]
        q11 = elevation[y0 + 1, x0 + 1]
        if not (
            valid_elevation(q00) and valid_elevation(q10)
            and valid_elevation(q01) and valid_elevation(q11)
        ):
            return float32(-32000.0)
        tx = float32(column - float32(x0))
        ty = float32(row - float32(y0))
        top = float32(q00 + tx * float32(q10 - q00))
        bottom = float32(q01 + tx * float32(q11 - q01))
        return float32(top + ty * (bottom - top))

    @cuda_jit_cached()
    def pyramid_downsample_kernel(source, destination):
        column, row = cuda.grid(2)
        if column >= destination.shape[1] or row >= destination.shape[0]:
            return
        maximum = float32(-32000.0)
        source_column = column * 4
        source_row = row * 4
        for dy in range(4):
            for dx in range(4):
                sample_column = source_column + dx
                sample_row = source_row + dy
                if (
                    sample_column < source.shape[1]
                    and sample_row < source.shape[0]
                ):
                    value = source[sample_row, sample_column]
                    if valid_elevation(value) and value > maximum:
                        maximum = value
        destination[row, column] = maximum

    @cuda.jit
    def mapping_kernel(output, pixel_count, azimuth_count):
        pixel, azimuth = cuda.grid(2)
        if pixel >= pixel_count or azimuth >= azimuth_count:
            return
        output[pixel, azimuth] = pixel * azimuth_count + azimuth

    @cuda.jit
    def helper_kernel(
        segments, shifts, scales, weights, distances, planar_distances,
        elevation, sample_coordinates, requested_centers, dem_sizes,
        tile_widths, subpatch_sizes, pixel_coordinates, output,
    ):
        index = cuda.grid(1)
        if index >= output.shape[0]:
            return
        interpolated = cuda.local.array(18, dtype=float32)
        for field in range(18):
            values = cuda.local.array(4, dtype=float32)
            for corner in range(4):
                value = segments[index, corner, field]
                if field == 0 or field == 2:
                    value += shifts[index, corner, 0] * scales[index]
                elif field == 1 or field == 3:
                    value += shifts[index, corner, 1] * scales[index]
                values[corner] = value
            top = values[0] + (values[1] - values[0]) * weights[index, 0]
            bottom = values[2] + (values[3] - values[2]) * weights[index, 0]
            interpolated[field] = top + (bottom - top) * weights[index, 1]
        distance = distances[index]
        output[index, 0] = evaluate(
            interpolated[2], interpolated[4], interpolated[5],
            interpolated[6], interpolated[7], distance,
        )
        output[index, 1] = evaluate(
            interpolated[3], interpolated[8], interpolated[9],
            interpolated[10], interpolated[11], distance,
        )
        output[index, 2] = tangent(
            interpolated[4], interpolated[5], interpolated[6],
            interpolated[7], distance,
        )
        output[index, 3] = tangent(
            interpolated[8], interpolated[9], interpolated[10],
            interpolated[11], distance,
        )
        output[index, 4] = planar_chord(interpolated, planar_distances[index])
        sampled = bilinear(
            elevation, sample_coordinates[index, 0], sample_coordinates[index, 1]
        )
        output[index, 5] = sampled
        output[index, 6] = 1.0 if valid_elevation(sampled) else 0.0
        output[index, 7] = clamp_center(
            requested_centers[index], dem_sizes[index], subpatch_sizes[index]
        )

        count = tile_widths[index] // subpatch_sizes[index] + 2
        gx = (
            (pixel_coordinates[index, 0] - subpatch_sizes[index] / 2.0)
            / subpatch_sizes[index] + 1.0
        )
        gy = (
            (pixel_coordinates[index, 1] - subpatch_sizes[index] / 2.0)
            / subpatch_sizes[index] + 1.0
        )
        left = int(gx)
        top = int(gy)
        tx = gx - left
        ty = gy - top
        if left < 0:
            left = 0
            tx = 0.0
        if top < 0:
            top = 0
            ty = 0.0
        if left > count - 2:
            left = count - 2
            tx = 1.0
        if top > count - 2:
            top = count - 2
            ty = 1.0
        output[index, 8] = top * count + left
        output[index, 9] = top * count + left + 1
        output[index, 10] = (top + 1) * count + left
        output[index, 11] = (top + 1) * count + left + 1
        output[index, 12] = tx
        output[index, 13] = ty

    @cuda.jit
    def fixed_step_kernel(
        segments, elevation, observer_z, radius, map_resolution, step_km,
        maximum_slopes, traces, trace_counts,
    ):
        index = cuda.grid(1)
        if index >= segments.shape[0]:
            return
        segment = segments[index]
        s_start = segment[12]
        s = max(s_start, 0.001) + step_km
        current = -1e30
        count = 0
        while s <= segment[13] and count < traces.shape[1]:
            delta = s - s_start
            pixel_x = evaluate(
                segment[0], segment[4], segment[5], segment[6], segment[7], delta
            )
            pixel_y = evaluate(
                segment[1], segment[8], segment[9], segment[10], segment[11], delta
            )
            if (
                math.isnan(pixel_x) or math.isnan(pixel_y)
                or pixel_x < 0.0 or pixel_y < 0.0
                or pixel_x >= elevation.shape[1]
                or pixel_y >= elevation.shape[0]
            ):
                break
            planar_x = (pixel_x - segment[0]) * map_resolution
            planar_y = (pixel_y - segment[1]) * map_resolution
            planar_m = math.sqrt(planar_x * planar_x + planar_y * planar_y)
            if s < 0.5:
                true_m = s * 1000.0
            else:
                true_m = segment[14] * 1000.0 + planar_chord(segment, planar_m)
            height = bilinear(elevation, pixel_x, pixel_y)
            slope = -1e30
            if valid_elevation(height):
                # Curved at every range; the flat near-field slope jumped by
                # d / 2R (0.008 deg) at 0.5 km (review finding M-B).
                slope = (
                    far_field_slope(
                        true_m, observer_z[index], radius[index], height
                    )
                    if true_m > 1e-6 else -1e30
                )
                if slope > current:
                    current = slope
            traces[index, count, 0] = s
            traces[index, count, 1] = true_m
            traces[index, count, 2] = pixel_x
            traces[index, count, 3] = pixel_y
            traces[index, count, 4] = height
            traces[index, count, 5] = slope
            traces[index, count, 6] = current
            count += 1
            s += step_km
        trace_counts[index] = count
        maximum_slopes[index] = current if current > -1e29 else -np.inf

    @cuda.jit
    def adaptive_kernel(
        segments, elevation, observer_z, radius, map_resolution, pass_index,
        maximum_slopes, traces, trace_counts,
    ):
        index = cuda.grid(1)
        if index >= segments.shape[0]:
            return
        segment = segments[index]
        s_start = segment[12]
        s = float32(max(s_start, float32(0.001)))
        current = float32(-1e30)
        minimum_step = float32(
            float32(float32(0.5) * map_resolution) * float32(0.001)
        )
        primary_far_step = float32(
            float32(float32(0.8) * map_resolution) * float32(0.001)
        )
        count = 0
        while s <= segment[13] and count < traces.shape[1]:
            delta = s - s_start
            pixel_x = evaluate(
                segment[0], segment[4], segment[5], segment[6], segment[7], delta
            )
            pixel_y = evaluate(
                segment[1], segment[8], segment[9], segment[10], segment[11], delta
            )
            if (
                math.isnan(pixel_x) or math.isnan(pixel_y)
                or pixel_x < 0.0 or pixel_y < 0.0
                or pixel_x >= elevation.shape[1]
                or pixel_y >= elevation.shape[0]
            ):
                break
            planar_x = (pixel_x - segment[0]) * map_resolution
            planar_y = (pixel_y - segment[1]) * map_resolution
            planar_m = math.sqrt(planar_x * planar_x + planar_y * planar_y)
            if s < 0.5:
                true_m = s * 1000.0
            else:
                true_m = segment[14] * 1000.0 + planar_chord(segment, planar_m)
            height = bilinear(elevation, pixel_x, pixel_y)
            slope = -1e30
            if valid_elevation(height):
                # Curved at every range; the flat near-field slope jumped by
                # d / 2R (0.008 deg) at 0.5 km (review finding M-B).
                slope = (
                    far_field_slope(
                        true_m, observer_z[index], radius[index], height
                    )
                    if true_m > 1e-6 else -1e30
                )
                if slope > current:
                    current = slope
            dx = tangent(segment[4], segment[5], segment[6], segment[7], delta)
            dy = tangent(segment[8], segment[9], segment[10], segment[11], delta)
            magnitude = math.sqrt(dx * dx + dy * dy)
            pixel_step = 1.0 / magnitude if magnitude > 1e-6 else 0.001
            margin = current - slope
            margin_step = margin * true_m * 1.732 / 1000.0 if margin > 0 else 0.0
            angular_step = true_m * 0.00151 / 1000.0
            advance = max(pixel_step, min(margin_step, angular_step))
            if s < 0.5:
                advance *= 0.25
            floor = (
                primary_far_step
                if pass_index == 0 and true_m >= 100.0 else minimum_step
            )
            advance = max(advance, floor)
            traces[index, count, 0] = s
            traces[index, count, 1] = true_m
            traces[index, count, 2] = pixel_x
            traces[index, count, 3] = pixel_y
            traces[index, count, 4] = height
            traces[index, count, 5] = slope
            traces[index, count, 6] = current
            traces[index, count, 7] = advance
            count += 1
            s += advance
        trace_counts[index] = count
        maximum_slopes[index] = current if current > -1e29 else -np.inf

    @cuda.jit
    def hierarchy_kernel(
        segments, level0, mips, levels, observer_z, radius, map_resolution,
        pass_index, maximum_slopes, traces, trace_counts,
    ):
        index = cuda.grid(1)
        if index >= segments.shape[0]:
            return
        segment = segments[index]
        s_start = segment[12]
        s = float32(max(s_start, float32(0.001)))
        current = float32(-1e30)
        minimum_step = float32(
            float32(float32(0.5) * map_resolution) * float32(0.001)
        )
        primary_far_step = float32(
            float32(float32(0.8) * map_resolution) * float32(0.001)
        )
        count = 0
        ray_out = False
        while s <= segment[13] and count < traces.shape[1]:
            delta = s - s_start
            pixel_x = evaluate(
                segment[0], segment[4], segment[5], segment[6], segment[7], delta
            )
            pixel_y = evaluate(
                segment[1], segment[8], segment[9], segment[10], segment[11], delta
            )
            if (
                math.isnan(pixel_x) or math.isnan(pixel_y)
                or pixel_x < float32(0.0) or pixel_y < float32(0.0)
                or pixel_x >= float32(level0.shape[1])
                or pixel_y >= float32(level0.shape[0])
            ):
                break
            planar_x = (pixel_x - segment[0]) * map_resolution
            planar_y = (pixel_y - segment[1]) * map_resolution
            planar_m = math.sqrt(planar_x * planar_x + planar_y * planar_y)
            if s < float32(0.5):
                true_m = float32(s * float32(1000.0))
            else:
                true_m = float32(
                    segment[14] * float32(1000.0)
                    + planar_chord(segment, planar_m)
                )
            footprint = float32(
                true_m * float32(2.0 * math.pi / 1440.0)
            )
            level = levels.shape[0] - 1
            while level > 0:
                side = float32(float32(1 << (level * 2)) * map_resolution)
                if side <= footprint:
                    break
                level -= 1
            while level >= 0 and count < traces.shape[1]:
                offset = levels[level, 1]
                level_width = levels[level, 2]
                level_height = levels[level, 3]
                shift = level * 2
                scale = 1 << shift
                cell_x = int(pixel_x) >> shift
                cell_y = int(pixel_y) >> shift
                traces[index, count, 0] = s
                traces[index, count, 1] = true_m
                traces[index, count, 2] = level
                traces[index, count, 3] = cell_x
                traces[index, count, 4] = cell_y
                traces[index, count, 5] = pixel_x
                traces[index, count, 6] = pixel_y
                traces[index, count, 7] = np.nan
                traces[index, count, 8] = np.nan
                traces[index, count, 9] = np.nan
                traces[index, count, 10] = 0.0
                traces[index, count, 11] = -1.0
                if not (
                    0 <= cell_x < level_width and 0 <= cell_y < level_height
                ):
                    step_km = float32(
                        float32(float32(scale) * map_resolution)
                        * float32(0.001)
                    )
                    advance = float32(max(float32(0.001), step_km))
                    traces[index, count, 10] = advance
                    traces[index, count, 11] = 3.0
                    count += 1
                    s = float32(s + advance)
                    ray_out = True
                    break
                maximum_height = hierarchy_bilinear_bound(
                    level0,
                    mips,
                    offset,
                    level_width,
                    level_height,
                    level,
                    cell_x,
                    cell_y,
                )
                traces[index, count, 7] = maximum_height
                minimum_x = float32(cell_x * scale)
                minimum_y = float32(cell_y * scale)
                maximum_x = float32(minimum_x + float32(scale))
                maximum_y = float32(minimum_y + float32(scale))
                dx = tangent(segment[4], segment[5], segment[6], segment[7], delta)
                dy = tangent(segment[8], segment[9], segment[10], segment[11], delta)
                inverse_x = (
                    float32(float32(1.0) / dx)
                    if abs(dx) > float32(1e-8) else float32(1e30)
                )
                inverse_y = (
                    float32(float32(1.0) / dy)
                    if abs(dy) > float32(1e-8) else float32(1e30)
                )
                t1 = float32(float32(minimum_x - pixel_x) * inverse_x)
                t2 = float32(float32(maximum_x - pixel_x) * inverse_x)
                t3 = float32(float32(minimum_y - pixel_y) * inverse_y)
                t4 = float32(float32(maximum_y - pixel_y) * inverse_y)
                exit_distance = float32(min(max(t1, t2), max(t3, t4)))
                fallback = float32(
                    float32(
                        float32(float32(scale) * map_resolution) * float32(0.5)
                    ) * float32(0.001)
                )
                distance_to_exit = float32(
                    exit_distance if exit_distance > float32(0.0) else fallback
                )
                if maximum_height < float32(-20000.0):
                    advance = float32(
                        distance_to_exit + float32(0.0001)
                        if distance_to_exit > float32(0.0) else fallback
                    )
                    traces[index, count, 10] = advance
                    traces[index, count, 11] = 2.0
                    count += 1
                    s = float32(s + advance)
                    break
                block_m = float32(float32(scale) * map_resolution)
                bound_m = cull_bound_distance(
                    true_m, block_m, maximum_height, observer_z[index],
                    radius[index], s < float32(0.5),
                )
                if s < float32(0.5):
                    possible = float32(
                        float32(maximum_height - observer_z[index]) / bound_m
                    )
                else:
                    possible = far_field_slope(
                        bound_m, observer_z[index], radius[index], maximum_height
                    )
                if possible <= current:
                    advance = float32(
                        distance_to_exit + float32(0.0001)
                        if distance_to_exit > float32(0.0) else fallback
                    )
                    traces[index, count, 10] = advance
                    traces[index, count, 11] = 1.0
                    count += 1
                    s = float32(s + advance)
                    break
                if level == 0:
                    height = bilinear(level0, pixel_x, pixel_y)
                    slope = float32(-1e30)
                    if valid_elevation(height):
                        # Curved at every range; the flat near-field slope jumped by
                        # d / 2R (0.008 deg) at 0.5 km (review finding M-B).
                        slope = far_field_slope(
                            true_m, observer_z[index], radius[index], height
                        )
                        if slope > current:
                            current = slope
                    traces[index, count, 8] = height
                    traces[index, count, 9] = slope
                    magnitude = float32(math.sqrt(float32(
                        float32(dx * dx) + float32(dy * dy)
                    )))
                    pixel_step = (
                        float32(float32(1.0) / magnitude)
                        if magnitude > float32(1e-6) else float32(0.0005)
                    )
                    margin = float32(current - slope)
                    margin_step = (
                        float32(
                            float32(float32(margin * true_m) * float32(1.732))
                            / float32(1000.0)
                        )
                        if margin > float32(0.0) else float32(0.0)
                    )
                    angular_step = float32(
                        float32(true_m * float32(0.00151)) / float32(1000.0)
                    )
                    advance = float32(
                        max(pixel_step, min(margin_step, angular_step))
                    )
                    if s < float32(0.5):
                        advance = float32(advance * float32(0.25))
                    floor = (
                        primary_far_step
                        if pass_index == 0 and true_m >= float32(100.0)
                        else minimum_step
                    )
                    advance = float32(max(advance, floor))
                    # Like production (hierarchy_maximum), advance by the adaptive
                    # step without stopping at the level-0 cell exit (d543e6e).
                    traces[index, count, 10] = advance
                    traces[index, count, 11] = 4.0
                    count += 1
                    s = float32(s + advance)
                    break
                traces[index, count, 11] = 0.0
                count += 1
                level -= 1
            if ray_out:
                break
        trace_counts[index] = count
        maximum_slopes[index] = current if current > -1e29 else -np.inf

    @cuda.jit(device=True, inline=True)
    def next_grid_sample(at, target, origin, spacing):
        index = int(math.floor(float32((at - origin) / spacing))) + 1
        after = float32(origin + float32(index) * spacing)
        if after <= at:
            index += 1
        target_index = int(math.floor(float32((target - origin) / spacing)))
        if float32(origin + float32(target_index) * spacing) < target:
            target_index += 1
        return float32(origin + float32(max(index, target_index)) * spacing)

    handoff_position = exit_distance = direct_sample = None
    if handoff:
        from .cuda_horizon_handoff import build_handoff_geometry

        handoff_position, exit_distance, direct_sample = build_handoff_geometry(cuda)

    @cuda.jit(device=True, inline=True)
    def fitted_chord(s, x, y, start_x, start_y, resolution, s_start_chord, c1, c2, c3):
        if s < float32(0.5):
            return float32(s * float32(1000.0))
        planar_x = (x - start_x) * resolution
        planar_y = (y - start_y) * resolution
        planar_m = math.sqrt(planar_x * planar_x + planar_y * planar_y)
        planar_m2 = float32(planar_m * planar_m)
        planar_m3 = float32(planar_m2 * planar_m)
        chord = float32(c1 * planar_m)
        chord = float32(chord + float32(c2 * planar_m2))
        chord = float32(chord + float32(c3 * planar_m3))
        return float32(s_start_chord * float32(1000.0) + chord)

    @cuda.jit(device=True)
    def hierarchy_maximum(
        start_x, start_y, a1, a2, a3, a4, b1, b2, b3, b4,
        s_start, s_end, s_start_chord, chord_c1, chord_c2, chord_c3,
        level0, mips, levels, observer_z, radius, map_resolution, pass_index,
        initial, sample_start, sample_end, grid_origin=float32(0),
        grid_spacing=float32(0), exclusive_stop=False, trace=None, trace_ray=-1,
        trace_window=True, fitted_reached=None, direct_geometry=None,
        replacement=None, recover=False,
    ):
        if math.isnan(initial) or (candidate and initial >= float32(_CANDIDATE_FAILURE_BASE)):
            # An earlier DEM pass hit the step limit; keep the marker.
            return initial
        if candidate:
            marker = _CANDIDATE_FAILURE_BASE + np.int64(pass_index) * (
                _CANDIDATE_FAILURE_STRIDE * _CANDIDATE_FAILURE_UNIT
            )
            if not math.isfinite(s_start) or not math.isfinite(s_end) or s_end > float32(1000.001):
                return float32(marker + _FITTED_RANGE * _CANDIDATE_FAILURE_UNIT)
            if not math.isfinite(map_resolution) or map_resolution < float32(20):
                return float32(marker + _FITTED_RESOLUTION * _CANDIDATE_FAILURE_UNIT)
        start_floor = float32(0.04) if candidate else float32(0.001)
        s = float32(max(sample_start, s_start, start_floor))
        stop = float32(min(sample_end, s_end))
        current = float32(-1e30) if math.isinf(initial) else float32(initial)
        minimum_step = float32(
            float32(float32(0.5) * map_resolution) * float32(0.001)
        )
        primary_far_step = float32(
            float32(float32(0.8) * map_resolution) * float32(0.001)
        )
        # Step limit (review finding M-G): a ray that stops advancing must
        # not keep the GPU busy. Normal rays need at most a few steps per
        # pixel of range; 16 per pixel plus 1000 is a wide margin. A capped
        # ray returns NaN, which generate_patch_horizons reports as
        # horizon_step_limit_exceeded.
        step_limit = int(
            float32(16.0) * s_end / float32(map_resolution * float32(0.001))
        ) + 1000
        step_count = 0
        if trace_traversal:
            sample_count = 0
            cull_count = 0
            bound_count = 0
        ray_out = False
        previous_s = float32(-1)
        last_inside = s
        while s <= stop:
            if regular_grid and exclusive_stop and s == stop:
                break
            step_count += 1
            if candidate and not s > previous_s:
                return float32(marker + _FITTED_STALL * _CANDIDATE_FAILURE_UNIT)
            if step_count > step_limit:
                if candidate:
                    return float32(marker + _FITTED_BUDGET * _CANDIDATE_FAILURE_UNIT)
                return float32(np.nan)
            previous_s = s
            delta = s - s_start
            if handoff and direct_geometry is not None:
                r0, u0, u1, denom, v0, v1, v2, x0, y0, ax, ay = direct_geometry
                q = s*float32(1000)/r0
                norm = math.sqrt(float32(1) + q*q)
                curve = q*q/(norm + float32(1))
                inv = float32(1)/(denom + q*v2 + curve)
                px = x0 + (q*v0-u0*curve)*inv
                py = y0 + (q*v1-u1*curve)*inv
                if not (-ax <= px < level0.shape[1]-ax and -ay <= py < level0.shape[0]-ay):
                    break
                pixel_x = min(px+float32(ax), float32(level0.shape[1])-float32(.004))
                pixel_y = min(py+float32(ay), float32(level0.shape[0])-float32(.004))
                cz = q/norm
                derivative = (v2+cz)*inv
                scale = inv*float32(1000)/r0
                direction_x = scale*(v0-u0*cz-(px-x0)*derivative/inv)
                direction_y = scale*(v1-u1*cz-(py-y0)*derivative/inv)
            else:
                pixel_x = evaluate(start_x, a1, a2, a3, a4, delta)
                pixel_y = evaluate(start_y, b1, b2, b3, b4, delta)
            if (
                math.isnan(pixel_x) or math.isnan(pixel_y)
                or pixel_x < float32(0.0) or pixel_y < float32(0.0)
                or pixel_x >= float32(level0.shape[1])
                or pixel_y >= float32(level0.shape[0])
            ):
                break
            if handoff:
                last_inside = s
            if handoff and direct_geometry is not None:
                true_m = s*float32(1000)*math.sqrt(float32(2)/(norm*(norm + float32(1))))
            else:
                true_m = fitted_chord(
                    s, pixel_x, pixel_y, start_x, start_y, map_resolution,
                    s_start_chord, chord_c1, chord_c2, chord_c3,
                )
            footprint = float32(true_m * float32(0.004363323129985824))
            level = levels.shape[0] - 1
            while level > 0:
                side = float32(float32(1 << (level * 2)) * map_resolution)
                if side <= footprint:
                    break
                level -= 1
            first_level = level
            while level >= 0:
                offset = levels[level, 1]
                level_width = levels[level, 2]
                level_height = levels[level, 3]
                shift = level * 2
                scale = 1 << shift
                cell_x = int(pixel_x) >> shift
                cell_y = int(pixel_y) >> shift
                if not (0 <= cell_x < level_width and 0 <= cell_y < level_height):
                    step_km = float32(
                        float32(float32(scale) * map_resolution)
                        * float32(0.001)
                    )
                    advance = float32(max(float32(0.001), step_km))
                    s = float32(s + advance)
                    ray_out = True
                    break
                if trace_traversal:
                    bound_count += 1
                    if trace_window and level == first_level:
                        ranges, sectors, _ = trace
                        if step_count <= ranges.shape[1]:
                            ranges[trace_ray, step_count - 1] = s
                            address = offset + cell_y * level_width + cell_x
                            # Separate address spaces for the base DEM and mip cells.
                            sectors[trace_ray, step_count - 1] = (
                                address // 8 + (0 if level == 0 else 1 << 30)
                            )
                maximum_height = hierarchy_bilinear_bound(
                    level0,
                    mips,
                    offset,
                    level_width,
                    level_height,
                    level,
                    cell_x,
                    cell_y,
                )
                minimum_x = float32(cell_x * scale)
                minimum_y = float32(cell_y * scale)
                maximum_x = float32(minimum_x + float32(scale))
                maximum_y = float32(minimum_y + float32(scale))
                if handoff and direct_geometry is not None:
                    dx, dy = direction_x, direction_y
                else:
                    dx = tangent(a1, a2, a3, a4, delta)
                    dy = tangent(b1, b2, b3, b4, delta)
                inverse_x = (
                    float32(float32(1.0) / dx)
                    if abs(dx) > float32(1e-8) else float32(1e30)
                )
                inverse_y = (
                    float32(float32(1.0) / dy)
                    if abs(dy) > float32(1e-8) else float32(1e30)
                )
                t1 = float32(float32(minimum_x - pixel_x) * inverse_x)
                t2 = float32(float32(maximum_x - pixel_x) * inverse_x)
                t3 = float32(float32(minimum_y - pixel_y) * inverse_y)
                t4 = float32(float32(maximum_y - pixel_y) * inverse_y)
                exit_x = float32(max(t1, t2))
                exit_y = float32(max(t3, t4))
                exit_distance = float32(min(exit_x, exit_y))
                fallback = float32(
                    float32(
                        float32(float32(scale) * map_resolution) * float32(0.5)
                    ) * float32(0.001)
                )
                distance_to_exit = float32(
                    exit_distance if exit_distance > float32(0.0) else fallback
                )
                if maximum_height < float32(-20000.0):
                    advance = float32(
                        distance_to_exit + float32(0.0001)
                        if distance_to_exit > float32(0.0) else fallback
                    )
                    if regular_grid:
                        s = next_grid_sample(s, float32(s + distance_to_exit),
                                             grid_origin, grid_spacing)
                    else:
                        s = float32(s + advance)
                    break
                block_m = float32(float32(scale) * map_resolution)
                bound_m = cull_bound_distance(
                    true_m, block_m, maximum_height, observer_z,
                    radius, s < float32(0.5),
                )
                if s < float32(0.5):
                    possible = float32(
                        float32(maximum_height - observer_z) / bound_m
                    )
                else:
                    possible = far_field_slope(
                        bound_m, observer_z, radius, maximum_height
                    )
                if possible <= current:
                    if trace_traversal:
                        cull_count += 1
                    advance = float32(
                        distance_to_exit + float32(0.0001)
                        if distance_to_exit > float32(0.0) else fallback
                    )
                    if prefix_recovery:
                        lo = max(s, float32(.04))
                        hi = min(stop, float32(s + distance_to_exit))
                        if lo <= hi:
                            if not recover:
                                replacement[1] = max(replacement[1], possible)
                            elif possible > replacement[0]:
                                interval_step = float32(map_resolution * float32(.00025))
                                steps = int(math.ceil((hi-lo)/interval_step))
                                if steps + 1 > replacement[2]:
                                    replacement[2] = float32(-1)
                                    return float32(np.nan)
                                replacement[2] -= float32(steps + 1)
                                for i in range(steps + 1):
                                    sample = min(hi, float32(lo + float32(i)*interval_step))
                                    if direct_geometry is not None:
                                        distance = sample*float32(1000)
                                        x, y, n = handoff_position(
                                            distance, r0, u0, u1, denom, v0, v1, v2, x0, y0,
                                        )
                                        extra = direct_sample(
                                            level0, x, y, n, distance, ax, ay, observer_z, radius, r0,
                                        )
                                    else:
                                        d = sample - s_start
                                        x = evaluate(start_x, a1, a2, a3, a4, d)
                                        y = evaluate(start_y, b1, b2, b3, b4, d)
                                        height = bilinear(level0, x, y)
                                        extra = float32(-np.inf)
                                        if valid_elevation(height):
                                            chord = fitted_chord(
                                                sample, x, y, start_x, start_y, map_resolution,
                                                s_start_chord, chord_c1, chord_c2, chord_c3,
                                            )
                                            extra = far_field_slope(chord, observer_z, radius, height)
                                    replacement[0] = max(replacement[0], extra)
                    if regular_grid:
                        s = next_grid_sample(s, float32(s + distance_to_exit),
                                             grid_origin, grid_spacing)
                    else:
                        s = float32(s + advance)
                    break
                if level == 0:
                    if trace_traversal:
                        sample_count += 1
                    slope = float32(-1e30)
                    if handoff and direct_geometry is not None:
                        slope = direct_sample(level0, px, py, norm, s*float32(1000),
                                              ax, ay, observer_z, radius, r0)
                        if slope > current:
                            current = slope
                    else:
                        height = bilinear(level0, pixel_x, pixel_y)
                        if valid_elevation(height):
                            # Curved at every range to avoid the slope jump
                            # of d / 2R at the 0.5 km near-field boundary.
                            slope = far_field_slope(true_m, observer_z, radius, height)
                            if slope > current:
                                current = slope
                    if replace_prefix and (not prefix_recovery or not recover) and s >= float32(.04):
                        replacement[0] = max(replacement[0], slope)
                    if regular_grid:
                        s = next_grid_sample(s, s, grid_origin, grid_spacing)
                        break
                    magnitude = float32(math.sqrt(float32(
                        float32(dx * dx) + float32(dy * dy)
                    )))
                    pixel_step = (
                        float32(float32(1.0) / magnitude)
                        if magnitude > float32(1e-6) else float32(0.0005)
                    )
                    # The margin step cannot jump over terrain rising more
                    # slowly than 1/1.732 (about 30 degrees) along the ray;
                    # steeper terrain can be skipped.  It binds only where
                    # angular_step exceeds a pixel, beyond about 13 km on a
                    # 20 m grid (review finding M-A).
                    margin = float32(current - slope)
                    margin_step = (
                        float32(
                            float32(float32(margin * true_m) * float32(1.732))
                            / float32(1000.0)
                        )
                        if margin > float32(0.0) else float32(0.0)
                    )
                    angular_step = float32(
                        float32(true_m * float32(0.00151)) / float32(1000.0)
                    )
                    advance = float32(
                        max(pixel_step, min(margin_step, angular_step))
                    )
                    if s < float32(0.5):
                        advance = float32(advance * float32(0.25))
                    floor = (
                        primary_far_step
                        if pass_index == 0 and true_m >= float32(100.0)
                        else minimum_step
                    )
                    advance = float32(max(advance, floor))
                    # The production C# kernel advances by the adaptive step
                    # directly here.  Do not constrain it to the current
                    # level-0 cell exit: distant outer-DEM rays intentionally
                    # cross multiple pixels under the angular error budget.
                    if candidate and true_m < float32(2000.0):
                        crossing_distance = exit_distance
                        if exit_distance == float32(0.0):
                            # At an exactly rounded grid line, allow enough motion
                            # to change that coordinate in float32. A shallow
                            # component must not suppress crossings on the other
                            # axis. Cap the extra step at a quarter pixel of path.
                            crossing_x = exit_x
                            crossing_y = exit_y
                            if exit_x == float32(0.0):
                                crossing_x = float32(abs(pixel_x * inverse_x) * float32(5.960464477539063e-8))
                            if exit_y == float32(0.0):
                                crossing_y = float32(abs(pixel_y * inverse_y) * float32(5.960464477539063e-8))
                            crossing_distance = min(crossing_x, crossing_y, float32(pixel_step * float32(0.25)))
                        advance = float32(min(
                            advance, max(float32(0.0001), float32(crossing_distance + float32(0.0001)))
                        ))
                    s = float32(s + advance)
                    break
                level -= 1
            if ray_out:
                break
        if handoff:
            fitted_reached[0] = stop if s > stop and not ray_out else last_inside
        if trace_traversal:
            _, _, work = trace
            work[trace_ray, 0] += step_count
            work[trace_ray, 1] += sample_count
            work[trace_ray, 2] += cull_count
            work[trace_ray, 3] += bound_count
        return (
            current if current > float32(-1e29)
            else float32(-np.inf)
        )

    if traversal_only:
        return hierarchy_maximum

    direct_bridge = None
    if handoff:
        @cuda.jit(device=True)
        def direct_bridge(terrain, mips, levels, start, stop, step, radius, observer_z,
                          resolution, pass_index, geometry, best, replacement, recover):
            if stop < start:
                return best
            r0, u0, u1, denominator, v0, v1, v2, x0, y0, ax, ay = geometry
            count = int(math.ceil((stop - start) / step))
            if count > 1024:
                # Long unsupported fits occur on grazing edges. Retain
                # hierarchy skipping on the direct path in that case.
                zero = float32(0)
                lo, hi = start*float32(.001), stop*float32(.001)
                reached = cuda.local.array(1, dtype=float32)
                best = hierarchy_maximum(
                    zero, zero, zero, zero, zero, zero, zero, zero, zero, zero,
                    lo, hi, lo, float32(1), zero, zero, terrain, mips, levels,
                    observer_z, radius, resolution, pass_index, best, lo, hi,
                    zero, zero, False, None, -1, True, reached, geometry, replacement, recover,
                )
                if math.isnan(best):
                    return best
                x, y, norm = handoff_position(stop, r0, u0, u1, denominator, v0, v1, v2, x0, y0)
                measured = direct_sample(terrain, x, y, norm, stop, ax, ay, observer_z, radius, r0)
                if replace_prefix and (not prefix_recovery or not recover) and stop >= float32(40):
                    replacement[0] = max(replacement[0], measured)
                return max(best, measured)
            for i in range(count + 1):
                d = min(stop, start + float32(i)*step)
                x, y, norm = handoff_position(d, r0, u0, u1, denominator, v0, v1, v2, x0, y0)
                measured = direct_sample(terrain, x, y, norm, d, ax, ay, observer_z, radius, r0)
                best = max(best, measured)
                if replace_prefix and (not prefix_recovery or not recover) and d >= float32(40):
                    replacement[0] = max(replacement[0], measured)
            return best

    @cuda.jit(device=True)
    def interpolate_subpatch_segment(
        segments, primary_level0, primary_map, active_map, tile_column,
        tile_row, tile_width, subpatch_size, pass_index, pixel, azimuth,
        segment,
    ):
        row = pixel // tile_width
        column = pixel % tile_width
        count = tile_width // subpatch_size + 2
        gx = float32(
            float32(column - subpatch_size // 2) / float32(subpatch_size)
            + float32(1.0)
        )
        gy = float32(
            float32(row - subpatch_size // 2) / float32(subpatch_size)
            + float32(1.0)
        )
        left = int(gx)
        top = int(gy)
        tx = float32(gx - left)
        ty = float32(gy - top)
        if left < 0:
            left = 0
            tx = 0.0
        if top < 0:
            top = 0
            ty = 0.0
        if left > count - 2:
            left = count - 2
            tx = 1.0
        if top > count - 2:
            top = count - 2
            ty = 1.0
        indices = cuda.local.array(4, dtype=int32)
        indices[0] = top * count + left
        indices[1] = top * count + left + 1
        indices[2] = (top + 1) * count + left
        indices[3] = (top + 1) * count + left + 1
        primary_resolution = float32(math.sqrt(float32(
            float32(primary_map[6] * primary_map[6])
            + float32(primary_map[9] * primary_map[9])
        )))
        active_resolution = float32(math.sqrt(float32(
            float32(active_map[6] * active_map[6])
            + float32(active_map[9] * active_map[9])
        )))
        scale_ratio = float32(primary_resolution / active_resolution)
        requested_left = tile_column + (left - 1) * subpatch_size + subpatch_size // 2
        requested_right = requested_left + subpatch_size
        requested_top = tile_row + (top - 1) * subpatch_size + subpatch_size // 2
        requested_bottom = requested_top + subpatch_size
        center_left = clamp_center(
            requested_left, primary_level0.shape[1], subpatch_size
        ) - tile_column
        center_right = clamp_center(
            requested_right, primary_level0.shape[1], subpatch_size
        ) - tile_column
        center_top = clamp_center(
            requested_top, primary_level0.shape[0], subpatch_size
        ) - tile_row
        center_bottom = clamp_center(
            requested_bottom, primary_level0.shape[0], subpatch_size
        ) - tile_row
        shifts_x = cuda.local.array(4, dtype=float32)
        shifts_y = cuda.local.array(4, dtype=float32)
        shifts_x[0] = float32(float32(column - center_left) * scale_ratio)
        shifts_x[1] = float32(float32(column - center_right) * scale_ratio)
        shifts_x[2] = shifts_x[0]
        shifts_x[3] = shifts_x[1]
        shifts_y[0] = float32(float32(row - center_top) * scale_ratio)
        shifts_y[1] = shifts_y[0]
        shifts_y[2] = float32(float32(row - center_bottom) * scale_ratio)
        shifts_y[3] = shifts_y[2]
        for field in range(18):
            values = cuda.local.array(4, dtype=float32)
            for corner in range(4):
                value = segments[azimuth, indices[corner], pass_index, field]
                if field == 0 or field == 2:
                    value = float32(value + shifts_x[corner])
                elif field == 1 or field == 3:
                    value = float32(value + shifts_y[corner])
                values[corner] = value
            upper_difference = float32(values[1] - values[0])
            lower_difference = float32(values[3] - values[2])
            upper = libdevice.fmaf(upper_difference, tx, values[0])
            lower = libdevice.fmaf(lower_difference, tx, values[2])
            vertical_difference = float32(lower - upper)
            segment[field] = libdevice.fmaf(vertical_difference, ty, upper)

    @cuda.jit(device=True, inline=True)
    def interpolate_subpatch_field(
        segments, azimuth, pass_index, field,
        index00, index10, index01, index11, tx, ty,
        shift_x_left, shift_x_right, shift_y_top, shift_y_bottom,
    ):
        value00 = segments[azimuth, index00, pass_index, field]
        value10 = segments[azimuth, index10, pass_index, field]
        value01 = segments[azimuth, index01, pass_index, field]
        value11 = segments[azimuth, index11, pass_index, field]
        if field == 0:
            value00 = float32(value00 + shift_x_left)
            value10 = float32(value10 + shift_x_right)
            value01 = float32(value01 + shift_x_left)
            value11 = float32(value11 + shift_x_right)
        elif field == 1:
            value00 = float32(value00 + shift_y_top)
            value10 = float32(value10 + shift_y_top)
            value01 = float32(value01 + shift_y_bottom)
            value11 = float32(value11 + shift_y_bottom)
        upper = libdevice.fmaf(float32(value10 - value00), tx, value00)
        lower = libdevice.fmaf(float32(value11 - value01), tx, value01)
        return libdevice.fmaf(float32(lower - upper), ty, upper)

    @cuda.jit
    def subpatch_interpolation_kernel(
        segments, primary_level0, primary_map, active_map, tile_column,
        tile_row, tile_width, subpatch_size, pass_index, pixels, azimuths,
        output,
    ):
        index = cuda.grid(1)
        if index >= output.shape[0]:
            return
        segment = cuda.local.array(18, dtype=float32)
        interpolate_subpatch_segment(
            segments, primary_level0, primary_map, active_map, tile_column,
            tile_row, tile_width, subpatch_size, pass_index, pixels[index],
            azimuths[index], segment,
        )
        for field in range(18):
            output[index, field] = segment[field]

    @cuda.jit(device=True, inline=True)
    def subpatch_hierarchy_impl(
        segments, primary_level0, primary_map, active_level0, active_mips,
        active_levels, active_map, active_projection, tile_column, tile_row,
        tile_width, tile_height, subpatch_size, pass_index, observer_elevation,
        output, geometry, anchors, azimuths, handoffs, prefix_metres, range_limit,
        corrected=None, rejected=None, recover=False,
    ):
        linear_index = cuda.grid(1)
        pixel_count = tile_width * tile_height
        if linear_index >= pixel_count * segments.shape[0]:
            return
        # Match ILGPU's auto-grouped Index2D reconstruction: X (pixel) is the
        # contiguous coordinate and Y (azimuth) advances after all pixels.
        pixel = linear_index % pixel_count
        azimuth = linear_index // pixel_count
        row = pixel // tile_width
        column = pixel % tile_width
        if prefix_recovery and recover and not rejected[pixel, azimuth] > corrected[pixel, azimuth]:
            return
        if replace_prefix and not prefix_recovery and pass_index == 0:
            corrected[pixel, azimuth] = float32(-np.inf)
        # Production files are always 128x128, including partial DEM edge
        # patches. Keep the established square segment/interpolation layout but
        # leave padded observer threads at the initialized -infinity sentinel.
        if (
            tile_column + column >= primary_level0.shape[1]
            or tile_row + row >= primary_level0.shape[0]
        ):
            return
        if candidate and (
            tile_column + column == 0 or tile_row + row == 0
            or tile_column + column == primary_level0.shape[1] - 1
            or tile_row + row == primary_level0.shape[0] - 1
        ):
            # The exact direct-ray passes provide the whole perimeter horizon.
            return
        active_column_resolution = float32(math.sqrt(float32(
            float32(active_map[6] * active_map[6])
            + float32(active_map[9] * active_map[9])
        )))
        active_row_resolution = float32(math.sqrt(float32(
            float32(active_map[7] * active_map[7])
            + float32(active_map[10] * active_map[10])
        )))
        count = tile_width // subpatch_size + 2
        gx = float32(
            float32(column - subpatch_size // 2) / float32(subpatch_size)
            + float32(1.0)
        )
        gy = float32(
            float32(row - subpatch_size // 2) / float32(subpatch_size)
            + float32(1.0)
        )
        left = int(gx)
        top = int(gy)
        tx = float32(gx - float32(left))
        ty = float32(gy - float32(top))
        if left < 0:
            left = 0
            tx = float32(0.0)
        if top < 0:
            top = 0
            ty = float32(0.0)
        if left > count - 2:
            left = count - 2
            tx = float32(1.0)
        if top > count - 2:
            top = count - 2
            ty = float32(1.0)
        index00 = top * count + left
        index10 = index00 + 1
        index01 = (top + 1) * count + left
        index11 = index01 + 1
        primary_resolution = float32(math.sqrt(float32(
            float32(primary_map[6] * primary_map[6])
            + float32(primary_map[9] * primary_map[9])
        )))
        scale_ratio = float32(primary_resolution / active_column_resolution)
        requested_left = (
            tile_column + (left - 1) * subpatch_size + subpatch_size // 2
        )
        requested_right = requested_left + subpatch_size
        requested_top = tile_row + (top - 1) * subpatch_size + subpatch_size // 2
        requested_bottom = requested_top + subpatch_size
        center_left = clamp_center(
            requested_left, primary_level0.shape[1], subpatch_size
        ) - tile_column
        center_right = clamp_center(
            requested_right, primary_level0.shape[1], subpatch_size
        ) - tile_column
        center_top = clamp_center(
            requested_top, primary_level0.shape[0], subpatch_size
        ) - tile_row
        center_bottom = clamp_center(
            requested_bottom, primary_level0.shape[0], subpatch_size
        ) - tile_row
        shift_x_left = float32(float32(column - center_left) * scale_ratio)
        shift_x_right = float32(float32(column - center_right) * scale_ratio)
        shift_y_top = float32(float32(row - center_top) * scale_ratio)
        shift_y_bottom = float32(float32(row - center_bottom) * scale_ratio)
        start_x = interpolate_subpatch_field(
            segments, azimuth, pass_index, 0, index00, index10, index01,
            index11, tx, ty, shift_x_left, shift_x_right, shift_y_top,
            shift_y_bottom,
        )
        start_y = interpolate_subpatch_field(
            segments, azimuth, pass_index, 1, index00, index10, index01,
            index11, tx, ty, shift_x_left, shift_x_right, shift_y_top,
            shift_y_bottom,
        )
        a1 = interpolate_subpatch_field(segments, azimuth, pass_index, 4, index00, index10, index01, index11, tx, ty, shift_x_left, shift_x_right, shift_y_top, shift_y_bottom)
        a2 = interpolate_subpatch_field(segments, azimuth, pass_index, 5, index00, index10, index01, index11, tx, ty, shift_x_left, shift_x_right, shift_y_top, shift_y_bottom)
        a3 = interpolate_subpatch_field(segments, azimuth, pass_index, 6, index00, index10, index01, index11, tx, ty, shift_x_left, shift_x_right, shift_y_top, shift_y_bottom)
        a4 = interpolate_subpatch_field(segments, azimuth, pass_index, 7, index00, index10, index01, index11, tx, ty, shift_x_left, shift_x_right, shift_y_top, shift_y_bottom)
        b1 = interpolate_subpatch_field(segments, azimuth, pass_index, 8, index00, index10, index01, index11, tx, ty, shift_x_left, shift_x_right, shift_y_top, shift_y_bottom)
        b2 = interpolate_subpatch_field(segments, azimuth, pass_index, 9, index00, index10, index01, index11, tx, ty, shift_x_left, shift_x_right, shift_y_top, shift_y_bottom)
        b3 = interpolate_subpatch_field(segments, azimuth, pass_index, 10, index00, index10, index01, index11, tx, ty, shift_x_left, shift_x_right, shift_y_top, shift_y_bottom)
        b4 = interpolate_subpatch_field(segments, azimuth, pass_index, 11, index00, index10, index01, index11, tx, ty, shift_x_left, shift_x_right, shift_y_top, shift_y_bottom)
        s_start = interpolate_subpatch_field(segments, azimuth, pass_index, 12, index00, index10, index01, index11, tx, ty, shift_x_left, shift_x_right, shift_y_top, shift_y_bottom)
        s_end = interpolate_subpatch_field(segments, azimuth, pass_index, 13, index00, index10, index01, index11, tx, ty, shift_x_left, shift_x_right, shift_y_top, shift_y_bottom)
        s_start_chord = interpolate_subpatch_field(segments, azimuth, pass_index, 14, index00, index10, index01, index11, tx, ty, shift_x_left, shift_x_right, shift_y_top, shift_y_bottom)
        chord_c1 = interpolate_subpatch_field(segments, azimuth, pass_index, 15, index00, index10, index01, index11, tx, ty, shift_x_left, shift_x_right, shift_y_top, shift_y_bottom)
        chord_c2 = interpolate_subpatch_field(segments, azimuth, pass_index, 16, index00, index10, index01, index11, tx, ty, shift_x_left, shift_x_right, shift_y_top, shift_y_bottom)
        chord_c3 = interpolate_subpatch_field(segments, azimuth, pass_index, 17, index00, index10, index01, index11, tx, ty, shift_x_left, shift_x_right, shift_y_top, shift_y_bottom)
        # The observer stands on its own DEM node. A bilinear read would
        # return the invalid sentinel whenever any of the three neighbouring
        # nodes is NaN/nodata, corrupting valid pixels next to a hole.
        observer_terrain = primary_level0[tile_row + row, tile_column + column]
        if not valid_elevation(observer_terrain):
            observer_terrain = float32(-32000.0)
        observer_z = float32(observer_terrain + observer_elevation)
        map_resolution = float32(
            float32(active_column_resolution + active_row_resolution)
            * float32(0.5)
        )
        replacement = None
        if replace_prefix:
            if prefix_recovery:
                replacement = cuda.local.array(3, dtype=float32)
                replacement[1] = rejected[pixel, azimuth]
                replacement[2] = float32(_REPLACEMENT_RECOVERY_LIMIT)
            else:
                replacement = cuda.local.array(1, dtype=float32)
            replacement[0] = corrected[pixel, azimuth]
        if handoff:
            initial = output[pixel, azimuth]
            if math.isnan(initial) or initial >= float32(_CANDIDATE_FAILURE_BASE):
                return
            marker = _CANDIDATE_FAILURE_BASE + np.int64(pass_index) * (
                _CANDIDATE_FAILURE_STRIDE * _CANDIDATE_FAILURE_UNIT
            )
            start = float32(1) if pass_index == 0 else handoffs[linear_index]
            if not valid_elevation(observer_terrain) or start >= range_limit:
                if pass_index + 1 < segments.shape[2]:
                    handoffs[linear_index] = start
                return
            radius = active_projection[0]
            r0 = radius + observer_z
            ax, ay = anchors[pixel, 0], anchors[pixel, 1]
            x0, y0 = geometry[pixel, 0], geometry[pixel, 1]
            u0, u1, denominator = geometry[pixel, 2], geometry[pixel, 3], geometry[pixel, 4]
            sin_az, cos_az = azimuths[azimuth, 0], azimuths[azimuth, 1]
            v0 = sin_az*geometry[pixel, 5] + cos_az*geometry[pixel, 8]
            v1 = sin_az*geometry[pixel, 6] + cos_az*geometry[pixel, 9]
            v2 = sin_az*geometry[pixel, 7] + cos_az*geometry[pixel, 10]
            direct = r0, u0, u1, denominator, v0, v1, v2, x0, y0, ax, ay
            stop = exit_distance(start, range_limit, r0, u0, u1, denominator,
                                 v0, v1, v2, x0, y0, -ax, -ay,
                                 active_level0.shape[1]-ax, active_level0.shape[0]-ay)
            if pass_index + 1 < segments.shape[2]:
                handoffs[linear_index] = stop
            if stop <= start:
                return
            # Both passes own their side of the boundary. The fitted origin
            # remains separate from the physical sampling interval.
            inner_end = max(start, stop - max(float32(.0001), stop*float32(1e-7)))
            prefix_end = start
            current = initial
            if handoff_prefix and prefix_metres > start:
                prefix_end = min(inner_end, prefix_metres)
                current = direct_bridge(active_level0, active_mips, active_levels,
                                        start, prefix_end, map_resolution*float32(.025), radius,
                                        observer_z, map_resolution, pass_index, direct, current, replacement, recover)
                if math.isnan(current):
                    output[pixel, azimuth] = float32(marker + _HANDOFF_PREFIX * _CANDIDATE_FAILURE_UNIT)
                    return
            bridge_step = map_resolution*float32(.25)
            fit_start = max(prefix_end, s_start*float32(1000))
            fit_stop = min(inner_end, s_end*float32(1000))
            entry_steps = 0
            while fit_start < fit_stop:
                offset = fit_start*float32(.001) - s_start
                x = evaluate(start_x, a1, a2, a3, a4, offset)
                y = evaluate(start_y, b1, b2, b3, b4, offset)
                if (float32(0) <= x < active_level0.shape[1]
                        and float32(0) <= y < active_level0.shape[0]):
                    break
                entry_steps += 1
                if entry_steps > 1024:
                    fit_start = fit_stop
                    break
                fit_start += bridge_step
            if fit_start >= fit_stop:
                current = direct_bridge(active_level0, active_mips, active_levels,
                                        prefix_end, inner_end, bridge_step, radius, observer_z,
                                        map_resolution, pass_index, direct, current, replacement, recover)
                if replace_prefix:
                    corrected[pixel, azimuth] = replacement[0]
                    if prefix_recovery:
                        rejected[pixel, azimuth] = replacement[1]
                        if replacement[2] < 0:
                            corrected[pixel, azimuth] = float32(marker + _HANDOFF_RECOVERY * _CANDIDATE_FAILURE_UNIT)
                output[pixel, azimuth] = (float32(marker + _HANDOFF_ENTRY * _CANDIDATE_FAILURE_UNIT)
                                          if math.isnan(current) else current)
                return
            if fit_start > prefix_end:
                current = direct_bridge(active_level0, active_mips, active_levels,
                                        prefix_end, fit_start, bridge_step, radius, observer_z,
                                        map_resolution, pass_index, direct, current, replacement, recover)
                if math.isnan(current):
                    if prefix_recovery and replacement[2] < 0:
                        corrected[pixel, azimuth] = float32(marker + _HANDOFF_RECOVERY * _CANDIDATE_FAILURE_UNIT)
                    output[pixel, azimuth] = float32(marker + _HANDOFF_ENTRY * _CANDIDATE_FAILURE_UNIT)
                    return
            reached = cuda.local.array(1, dtype=float32)
            current = hierarchy_maximum(
                    start_x, start_y, a1, a2, a3, a4, b1, b2, b3, b4,
                    s_start, s_end, s_start_chord, chord_c1, chord_c2, chord_c3,
                    active_level0, active_mips, active_levels, observer_z, radius, map_resolution,
                    pass_index, current, fit_start*float32(.001), fit_stop*float32(.001),
                    float32(0), float32(0), False, None, -1, True, reached, None,
                    replacement, recover,
            )
            if math.isnan(current):
                if prefix_recovery and replacement[2] < 0:
                    corrected[pixel, azimuth] = float32(marker + _HANDOFF_RECOVERY * _CANDIDATE_FAILURE_UNIT)
                output[pixel, azimuth] = float32(marker + _HANDOFF_FITTED * _CANDIDATE_FAILURE_UNIT)
                return
            trail = max(fit_start, reached[0]*float32(1000)-map_resolution)
            current = direct_bridge(active_level0, active_mips, active_levels,
                                    trail, inner_end, bridge_step, radius, observer_z,
                                    map_resolution, pass_index, direct, current, replacement, recover)
            if replace_prefix:
                corrected[pixel, azimuth] = replacement[0]
                if prefix_recovery:
                    rejected[pixel, azimuth] = replacement[1]
                    if replacement[2] < 0:
                        corrected[pixel, azimuth] = float32(marker + _HANDOFF_RECOVERY * _CANDIDATE_FAILURE_UNIT)
            output[pixel, azimuth] = (float32(marker + _HANDOFF_TAIL * _CANDIDATE_FAILURE_UNIT)
                                      if math.isnan(current) else current)
            return
        output[pixel, azimuth] = hierarchy_maximum(
            start_x, start_y, a1, a2, a3, a4, b1, b2, b3, b4,
            s_start, s_end, s_start_chord, chord_c1, chord_c2, chord_c3,
            active_level0, active_mips, active_levels, observer_z,
            active_projection[0], map_resolution, pass_index,
            output[pixel, azimuth], s_start, s_end,
            float32(0), float32(0), False, None, -1, True, None, None, replacement,
        )
        if replace_prefix:
            corrected[pixel, azimuth] = replacement[0]

    if prefix_recovery:
        @cuda.jit(max_registers=_PRODUCTION_MAX_REGISTERS)
        def subpatch_hierarchy_kernel(
            segments, primary_level0, primary_map, active_level0, active_mips,
            active_levels, active_map, active_projection, tile_column, tile_row,
            tile_width, tile_height, subpatch_size, pass_index, observer_elevation,
            output, geometry, anchors, azimuths, handoffs, prefix_metres, range_limit,
            corrected, rejected, recover,
        ):
            subpatch_hierarchy_impl(
                segments, primary_level0, primary_map, active_level0, active_mips,
                active_levels, active_map, active_projection, tile_column, tile_row,
                tile_width, tile_height, subpatch_size, pass_index, observer_elevation,
                output, geometry, anchors, azimuths, handoffs, prefix_metres, range_limit,
                corrected, rejected, recover,
            )
    elif replace_prefix:
        @cuda.jit(max_registers=_PRODUCTION_MAX_REGISTERS)
        def subpatch_hierarchy_kernel(
            segments, primary_level0, primary_map, active_level0, active_mips,
            active_levels, active_map, active_projection, tile_column, tile_row,
            tile_width, tile_height, subpatch_size, pass_index, observer_elevation,
            output, geometry, anchors, azimuths, handoffs, range_limit, corrected,
        ):
            subpatch_hierarchy_impl(
                segments, primary_level0, primary_map, active_level0, active_mips,
                active_levels, active_map, active_projection, tile_column, tile_row,
                tile_width, tile_height, subpatch_size, pass_index, observer_elevation,
                output, geometry, anchors, azimuths, handoffs, float32(0), range_limit,
                corrected,
            )
    elif handoff:
        @cuda.jit(max_registers=_PRODUCTION_MAX_REGISTERS)
        def subpatch_hierarchy_kernel(
            segments, primary_level0, primary_map, active_level0, active_mips,
            active_levels, active_map, active_projection, tile_column, tile_row,
            tile_width, tile_height, subpatch_size, pass_index, observer_elevation,
            output, geometry, anchors, azimuths, handoffs, prefix_metres, range_limit,
        ):
            subpatch_hierarchy_impl(
                segments, primary_level0, primary_map, active_level0, active_mips,
                active_levels, active_map, active_projection, tile_column, tile_row,
                tile_width, tile_height, subpatch_size, pass_index, observer_elevation,
                output, geometry, anchors, azimuths, handoffs, prefix_metres, range_limit,
            )
    else:
        @cuda_jit_cached(max_registers=_PRODUCTION_MAX_REGISTERS)
        def subpatch_hierarchy_kernel(
            segments, primary_level0, primary_map, active_level0, active_mips,
            active_levels, active_map, active_projection, tile_column, tile_row,
            tile_width, tile_height, subpatch_size, pass_index, observer_elevation,
            output,
        ):
            subpatch_hierarchy_impl(
                segments, primary_level0, primary_map, active_level0, active_mips,
                active_levels, active_map, active_projection, tile_column, tile_row,
                tile_width, tile_height, subpatch_size, pass_index, observer_elevation,
                output, None, None, None, None, float32(0), float32(0),
            )

    return (
        mapping_kernel, helper_kernel, fixed_step_kernel, adaptive_kernel,
        pyramid_downsample_kernel,
        hierarchy_kernel, subpatch_interpolation_kernel, subpatch_hierarchy_kernel,
    )


@dataclass(frozen=True, slots=True)
class CudaDeviceInfo:
    name: str
    compute_capability: tuple[int, int]


@dataclass(slots=True)
class _ProductionWorkSlot:
    stream: object | None
    device_segments: object
    device_output: object
    output_reset: np.ndarray


class CudaSession:
    """An explicitly initialized diagnostic CUDA session."""

    def __init__(self, device_id: int = 0, *, production_concurrency: int = 1) -> None:
        global _KERNELS
        if production_concurrency < 1:
            raise ValueError("production_concurrency must be positive")
        try:
            from .._cuda_runtime import import_numba_cuda

            _numba, cuda = import_numba_cuda()
        except ImportError as error:
            raise CudaBackendError(str(error)) from error
        if not cuda.is_available():
            raise CudaBackendError("Numba CUDA cannot see a usable device")
        try:
            cuda.select_device(device_id)
            device = cuda.get_current_device()
        except Exception as error:
            raise CudaBackendError(f"cannot select CUDA device {device_id}") from error
        self._cuda = cuda
        name = device.name.decode() if isinstance(device.name, bytes) else str(device.name)
        self.info = CudaDeviceInfo(name, tuple(device.compute_capability))
        if _KERNELS is None:
            _KERNELS = _build_kernels(cuda)
        (
            self._mapping_kernel, self._helper_kernel, self._fixed_step_kernel,
            self._adaptive_kernel, self._pyramid_downsample_kernel,
            self._hierarchy_kernel,
            self._subpatch_interpolation_kernel,
            self._subpatch_hierarchy_kernel,
        ) = _KERNELS
        self._production_pyramids = None
        self._production_device_pyramids = None
        self._production_pyramid_lock = threading.Lock()
        self._production_concurrency = production_concurrency
        self._production_slots = {}
        self._production_slot_lock = threading.Lock()
        self._production_timings = threading.local()

    @property
    def last_production_timings(self):
        return getattr(self._production_timings, "value", None)

    def _prepare_production_slots(self, segment_shape, output_shape):
        # One slot set per shape: pole patches (subpatch size 1) have far
        # larger segment tensors than ordinary patches in the same run.
        signature = (segment_shape, output_shape)
        with self._production_slot_lock:
            if signature in self._production_slots:
                return self._production_slots[signature]
            slots = Queue(maxsize=self._production_concurrency)
            output_reset = np.full(output_shape, -np.inf, dtype=np.float32)
            for _ in range(self._production_concurrency):
                stream = (
                    None
                    if self._production_concurrency == 1
                    else self._cuda.stream()
                )
                slots.put(
                    _ProductionWorkSlot(
                        stream,
                        self._cuda.device_array(segment_shape, dtype=np.float32),
                        self._cuda.device_array(output_shape, dtype=np.float32),
                        output_reset,
                    )
                )
            self._production_slots[signature] = slots
            return slots

    def _prepare_production_pyramids(self, pyramids):
        """Keep immutable production pyramid inputs resident across patches."""
        host_pyramids = tuple(pyramids)
        with self._production_pyramid_lock:
            if (
                self._production_pyramids is not None
                and len(host_pyramids) == len(self._production_pyramids)
                and all(
                    current is cached
                    for current, cached in zip(
                        host_pyramids, self._production_pyramids, strict=True
                    )
                )
            ):
                return self._production_device_pyramids
            device_pyramids = [
                (
                    self._cuda.to_device(pyramid.level0),
                    self._cuda.to_device(pyramid.mips),
                    self._cuda.to_device(pyramid.levels),
                    self._cuda.to_device(pyramid.map_parameters),
                    self._cuda.to_device(pyramid.projection_parameters),
                )
                for pyramid in host_pyramids
            ]
            self._production_pyramids = host_pyramids
            self._production_device_pyramids = device_pyramids
            return device_pyramids

    def _seed_production_output(self, slot, device_pyramids, tile_column, tile_row,
                                tile_width, tile_height, azimuth_count, observer_elevation_m):
        """Extension point for the private candidate benchmark."""

    def _launch_production_pass(self, slot, blocks, threads, pass_index, arguments):
        if slot.stream is None:
            self._subpatch_hierarchy_kernel[blocks, threads](*arguments)
        else:
            self._subpatch_hierarchy_kernel[blocks, threads, slot.stream](*arguments)

    def _record_production_passes(self, slot, tile_column, tile_row, pass_times):
        """Extension point for benchmark-specific pass measurements."""

    def build_max_pyramid(self, dem):
        """Build the production factor-four max pyramid on this CUDA device."""
        from .pyramid import _level_layout, _pyramid_arrays

        levels, mip_count = _level_layout(dem)
        source = self._cuda.to_device(dem.elevation_m)
        mips = np.empty(mip_count, dtype=np.float32)
        threads = (16, 16)
        for level in range(1, len(levels)):
            _, offset, width, height = levels[level]
            destination = self._cuda.device_array((height, width), dtype=np.float32)
            blocks = (
                (int(width) + threads[0] - 1) // threads[0],
                (int(height) + threads[1] - 1) // threads[1],
            )
            self._pyramid_downsample_kernel[blocks, threads](source, destination)
            destination.copy_to_host(
                mips[offset : offset + width * height].reshape(height, width)
            )
            source = destination
        self._cuda.synchronize()
        return _pyramid_arrays(dem, mips, levels)

    def index_mapping(self, pixel_count: int, azimuth_count: int) -> np.ndarray:
        if pixel_count <= 0 or azimuth_count <= 0:
            raise ValueError("mapping dimensions must be positive")
        host = np.full((pixel_count, azimuth_count), -np.inf, dtype=np.float32)
        device = self._cuda.to_device(host)
        threads = (16, 16)
        blocks = (
            (pixel_count + threads[0] - 1) // threads[0],
            (azimuth_count + threads[1] - 1) // threads[1],
        )
        self._mapping_kernel[blocks, threads](device, pixel_count, azimuth_count)
        self._cuda.synchronize()
        device.copy_to_host(host)
        return host

    def helper_diagnostics(self, **arrays) -> np.ndarray:
        count = arrays["segments"].shape[0]
        output = self._cuda.device_array((count, 14), dtype=np.float32)
        arguments = [self._cuda.to_device(np.ascontiguousarray(arrays[name])) for name in (
            "segments", "shifts", "scales", "weights", "distances",
            "planar_distances", "elevation", "sample_coordinates",
            "requested_centers", "dem_sizes", "tile_widths", "subpatch_sizes",
            "pixel_coordinates",
        )]
        threads = 128
        blocks = (count + threads - 1) // threads
        self._helper_kernel[blocks, threads](*arguments, output)
        self._cuda.synchronize()
        return output.copy_to_host()

    def fixed_step_level0(
        self, segments, elevation, observer_z, radius, map_resolution,
        *, step_km: float = 0.0012, trace_capacity: int = 8192,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        segments = np.ascontiguousarray(segments, dtype=np.float32)
        elevation = np.ascontiguousarray(elevation, dtype=np.float32)
        observer_z = np.ascontiguousarray(observer_z, dtype=np.float32)
        radius = np.ascontiguousarray(radius, dtype=np.float32)
        count = len(segments)
        device_segments = self._cuda.to_device(segments)
        device_elevation = self._cuda.to_device(elevation)
        device_observer_z = self._cuda.to_device(observer_z)
        device_radius = self._cuda.to_device(radius)
        maximum = self._cuda.device_array(count, dtype=np.float32)
        traces = self._cuda.device_array((count, trace_capacity, 7), dtype=np.float32)
        trace_counts = self._cuda.device_array(count, dtype=np.int32)
        threads = 128
        blocks = (count + threads - 1) // threads
        self._fixed_step_kernel[blocks, threads](
            device_segments, device_elevation, device_observer_z, device_radius,
            np.float32(map_resolution), np.float32(step_km), maximum, traces,
            trace_counts,
        )
        self._cuda.synchronize()
        return (
            maximum.copy_to_host(), traces.copy_to_host(), trace_counts.copy_to_host()
        )

    def adaptive_level0(
        self, segments, elevation, observer_z, radius, map_resolution,
        *, pass_index: int = 0, trace_capacity: int = 8192,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        segments = np.ascontiguousarray(segments, dtype=np.float32)
        elevation = np.ascontiguousarray(elevation, dtype=np.float32)
        observer_z = np.ascontiguousarray(observer_z, dtype=np.float32)
        radius = np.ascontiguousarray(radius, dtype=np.float32)
        count = len(segments)
        device_segments = self._cuda.to_device(segments)
        device_elevation = self._cuda.to_device(elevation)
        device_observer_z = self._cuda.to_device(observer_z)
        device_radius = self._cuda.to_device(radius)
        maximum = self._cuda.device_array(count, dtype=np.float32)
        traces = self._cuda.device_array((count, trace_capacity, 8), dtype=np.float32)
        trace_counts = self._cuda.device_array(count, dtype=np.int32)
        threads = 128
        blocks = (count + threads - 1) // threads
        self._adaptive_kernel[blocks, threads](
            device_segments, device_elevation, device_observer_z, device_radius,
            np.float32(map_resolution), np.int32(pass_index), maximum, traces,
            trace_counts,
        )
        self._cuda.synchronize()
        return maximum.copy_to_host(), traces.copy_to_host(), trace_counts.copy_to_host()

    def hierarchical(
        self, segments, pyramid, observer_z, radius, map_resolution,
        *, pass_index: int, trace_capacity: int = 16384,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        segments = np.ascontiguousarray(segments, dtype=np.float32)
        observer_z = np.ascontiguousarray(observer_z, dtype=np.float32)
        radius = np.ascontiguousarray(radius, dtype=np.float32)
        count = len(segments)
        maximum = self._cuda.device_array(count, dtype=np.float32)
        traces = self._cuda.device_array((count, trace_capacity, 12), dtype=np.float32)
        trace_counts = self._cuda.device_array(count, dtype=np.int32)
        threads = 128
        blocks = (count + threads - 1) // threads
        self._hierarchy_kernel[blocks, threads](
            self._cuda.to_device(segments), self._cuda.to_device(pyramid.level0),
            self._cuda.to_device(pyramid.mips), self._cuda.to_device(pyramid.levels),
            self._cuda.to_device(observer_z), self._cuda.to_device(radius),
            np.float32(map_resolution), np.int32(pass_index), maximum, traces,
            trace_counts,
        )
        self._cuda.synchronize()
        return maximum.copy_to_host(), traces.copy_to_host(), trace_counts.copy_to_host()

    def subpatch_hierarchical_pass(
        self,
        segment_values,
        primary_pyramid,
        active_pyramid,
        *,
        tile_column: int,
        tile_row: int,
        tile_width: int,
        tile_height: int,
        subpatch_size: int,
        pass_index: int,
        observer_elevation_m: float = 0.0,
        slopes=None,
    ) -> np.ndarray:
        """Run one production-shaped DEM pass and retain slope units."""
        segments = np.ascontiguousarray(segment_values, dtype=np.float32)
        if segments.ndim != 4 or segments.shape[-1] != 18:
            raise ValueError("segment_values must have shape (azimuth, center, DEM, 18)")
        if not 0 <= pass_index < segments.shape[2]:
            raise ValueError("pass_index is outside the segment DEM axis")
        expected_centers = (tile_width // subpatch_size + 2) ** 2
        if segments.shape[1] != expected_centers:
            raise ValueError("segment center count does not match tile/subpatch layout")
        pixel_count = tile_width * tile_height
        output_shape = (pixel_count, segments.shape[0])
        if slopes is None:
            host_output = np.full(output_shape, -np.inf, dtype=np.float32)
        else:
            host_output = np.ascontiguousarray(slopes, dtype=np.float32)
            if host_output.shape != output_shape:
                raise ValueError(f"slopes must have shape {output_shape}")
        device_output = self._cuda.to_device(host_output)
        # Preserve ILGPU's warp organization (32 adjacent pixels for one
        # azimuth). The register-capped kernel benchmarks best with four warps
        # per block while retaining the same within-warp spatial locality.
        threads = _PRODUCTION_THREADS
        total_threads = pixel_count * segments.shape[0]
        blocks = (total_threads + threads - 1) // threads
        self._subpatch_hierarchy_kernel[blocks, threads](
            self._cuda.to_device(segments),
            self._cuda.to_device(primary_pyramid.level0),
            self._cuda.to_device(primary_pyramid.map_parameters),
            self._cuda.to_device(active_pyramid.level0),
            self._cuda.to_device(active_pyramid.mips),
            self._cuda.to_device(active_pyramid.levels),
            self._cuda.to_device(active_pyramid.map_parameters),
            self._cuda.to_device(active_pyramid.projection_parameters),
            np.int32(tile_column), np.int32(tile_row), np.int32(tile_width),
            np.int32(tile_height), np.int32(subpatch_size), np.int32(pass_index),
            np.float32(observer_elevation_m), device_output,
        )
        self._cuda.synchronize()
        return device_output.copy_to_host()

    def subpatch_hierarchical_all_passes(
        self,
        segment_values,
        pyramids,
        *,
        tile_column: int,
        tile_row: int,
        tile_width: int,
        tile_height: int,
        subpatch_size: int,
        observer_elevation_m: float = 0.0,
    ) -> tuple[np.ndarray, list[float]]:
        """Run every DEM pass on one resident slope buffer and synchronize once."""
        segments = np.ascontiguousarray(segment_values, dtype=np.float32)
        if segments.ndim != 4 or segments.shape[-1] != 18:
            raise ValueError("segment_values must have shape (azimuth, center, DEM, 18)")
        if len(pyramids) != segments.shape[2]:
            raise ValueError("pyramid count must match the segment DEM axis")
        expected_centers = (tile_width // subpatch_size + 2) ** 2
        if segments.shape[1] != expected_centers:
            raise ValueError("segment center count does not match tile/subpatch layout")

        pixel_count = tile_width * tile_height
        output_shape = (pixel_count, segments.shape[0])
        device_pyramids = self._prepare_production_pyramids(pyramids)
        device_primary_level0 = device_pyramids[0][0]
        device_primary_map = device_pyramids[0][3]
        slots = self._prepare_production_slots(segments.shape, output_shape)
        slot = slots.get()
        try:
            stream = slot.stream
            upload_started = time.perf_counter()
            if stream is None:
                slot.device_segments.copy_to_device(segments)
            else:
                slot.device_segments.copy_to_device(segments, stream=stream)
            segment_upload_seconds = time.perf_counter() - upload_started
            reset_started = time.perf_counter()
            if stream is None:
                slot.device_output.copy_to_device(slot.output_reset)
            else:
                slot.device_output.copy_to_device(slot.output_reset, stream=stream)
            output_reset_seconds = time.perf_counter() - reset_started
            kernel_started = time.perf_counter()
            self._seed_production_output(slot, device_pyramids, tile_column, tile_row,
                                         tile_width, tile_height, segments.shape[0], observer_elevation_m)
            threads = _PRODUCTION_THREADS
            total_threads = pixel_count * segments.shape[0]
            blocks = (total_threads + threads - 1) // threads
            events = [
                self._cuda.event(timing=True) for _ in range(len(pyramids) + 1)
            ]
            if stream is None:
                events[0].record()
            else:
                events[0].record(stream)
            for pass_index, device_pyramid in enumerate(device_pyramids):
                (
                    active_level0,
                    active_mips,
                    active_levels,
                    active_map,
                    active_projection,
                ) = device_pyramid
                arguments = (
                    slot.device_segments,
                    device_primary_level0,
                    device_primary_map,
                    active_level0,
                    active_mips,
                    active_levels,
                    active_map,
                    active_projection,
                    np.int32(tile_column), np.int32(tile_row), np.int32(tile_width),
                    np.int32(tile_height), np.int32(subpatch_size),
                    np.int32(pass_index), np.float32(observer_elevation_m),
                    slot.device_output,
                )
                self._launch_production_pass(slot, blocks, threads, pass_index, arguments)
                if stream is None:
                    events[pass_index + 1].record()
                else:
                    events[pass_index + 1].record(stream)
                # Synchronize this pass before launching the next so a kernel
                # fault is attributed to the exact DEM pass that raised it
                # instead of surfacing only at the final event with no context.
                try:
                    events[pass_index + 1].synchronize()
                except Exception as error:
                    raise RuntimeError(
                        f"CUDA kernel fault during horizon pass {pass_index} "
                        f"of {len(pyramids)} at tile ({tile_column}, {tile_row})"
                    ) from error
            kernel_wall_seconds = time.perf_counter() - kernel_started
            pass_kernel_seconds = [
                events[index].elapsed_time(events[index + 1]) / 1000.0
                for index in range(len(pyramids))
            ]
            self._record_production_passes(slot, tile_column, tile_row, pass_kernel_seconds)
            copy_started = time.perf_counter()
            if stream is None:
                host_output = slot.device_output.copy_to_host()
            else:
                host_output = slot.device_output.copy_to_host(stream=stream)
                stream.synchronize()
            copy_back_seconds = time.perf_counter() - copy_started
            self._production_timings.value = {
                "segment_upload_seconds": segment_upload_seconds,
                "output_reset_seconds": output_reset_seconds,
                "kernel_wall_seconds": kernel_wall_seconds,
                "copy_back_seconds": copy_back_seconds,
            }
            return host_output, pass_kernel_seconds
        finally:
            slots.put(slot)

    def subpatch_interpolation(
        self, segment_values, primary_pyramid, active_pyramid, *, tile_column,
        tile_row, tile_width, subpatch_size, pass_index, pixels, azimuths,
    ) -> np.ndarray:
        """Return selected device-interpolated segments for diagnostics."""
        segments = np.ascontiguousarray(segment_values, dtype=np.float32)
        pixels = np.ascontiguousarray(pixels, dtype=np.int32)
        azimuths = np.ascontiguousarray(azimuths, dtype=np.int32)
        if pixels.shape != azimuths.shape or pixels.ndim != 1:
            raise ValueError("pixels and azimuths must be equal-length vectors")
        output = self._cuda.device_array((len(pixels), 18), dtype=np.float32)
        threads = 128
        blocks = (len(pixels) + threads - 1) // threads
        self._subpatch_interpolation_kernel[blocks, threads](
            self._cuda.to_device(segments),
            self._cuda.to_device(primary_pyramid.level0),
            self._cuda.to_device(primary_pyramid.map_parameters),
            self._cuda.to_device(active_pyramid.map_parameters),
            np.int32(tile_column), np.int32(tile_row), np.int32(tile_width),
            np.int32(subpatch_size), np.int32(pass_index),
            self._cuda.to_device(pixels), self._cuda.to_device(azimuths), output,
        )
        self._cuda.synchronize()
        return output.copy_to_host()

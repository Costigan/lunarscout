"""CPU traversal controls for fitted horizon-ray experiments."""

import math

import numpy as np
from numba import njit, prange

from lunarscout._numba_horizon import hierarchy, kernel_math

BASELINE, NO_CULL, NEAR_CAP, NEAR_CROSSINGS, TERMINAL, NEAR_CAP_TERMINAL, CELL_CROSSINGS = range(7)
LEGACY, LEGACY_CULL, LEGACY_SLOPE = range(7, 10)
NEAR_CROSSINGS_QUARTER, NEAR_CROSSINGS_EXTENDED = range(10, 12)
ADAPTIVE_TERMINAL = 12

_quartic = njit(inline="always")(kernel_math.evaluate_quartic)
_tangent = njit(inline="always")(kernel_math.evaluate_tangent)
_chord = njit(inline="always")(kernel_math.evaluate_planar_chord)
_cull_distance = njit(inline="always")(hierarchy._cull_bound_distance)
_start_level = njit(inline="always")(hierarchy._start_level)


@njit(inline="always")
def slope(distance, z, radius, terrain):
    inv = np.float32(1) / (radius + z)
    dh = terrain - z
    scale = np.float32(1) + dh * inv
    ratio = distance * inv
    up = dh - (np.float32(.5) * distance * ratio) * scale
    flat = distance * scale * np.sqrt(np.float32(1) - np.float32(.25) * ratio * ratio)
    return up / flat if flat > 0 else np.float32(-1e30)


@njit(inline="always")
def legacy_slope(distance, radius, z, dh, radius_sum):
    squared = distance * distance
    up = (dh * radius_sum - squared) / (np.float32(2) * (radius + z))
    horizontal_sq = squared - up * up
    return up / (np.sqrt(horizontal_sq) if horizontal_sq > 0 else np.float32(1e-6))


@njit(inline="always")
def sample(terrain, x, y):
    if not inside(terrain, x, y):
        return np.float32(-32000)
    ix, iy = int(x), int(y)
    if ix == terrain.shape[1] - 1 or iy == terrain.shape[0] - 1:
        edge_x = min(int(x + np.float32(0.5)), terrain.shape[1] - 1)
        edge_y = min(int(y + np.float32(0.5)), terrain.shape[0] - 1)
        edge = terrain[edge_y, edge_x]
        return edge if np.isfinite(edge) and edge > -20000 else np.float32(-32000)
    a = terrain[iy, ix]
    b = terrain[iy, ix + 1]
    c, d = terrain[iy + 1, ix], terrain[iy + 1, ix + 1]
    if not (a > -20000 and b > -20000 and c > -20000 and d > -20000 and
            np.isfinite(a) and np.isfinite(b) and np.isfinite(c) and np.isfinite(d)):
        return np.float32(-32000)
    tx, ty = np.float32(x - ix), np.float32(y - iy)
    top, bottom = a + tx * (b - a), c + tx * (d - c)
    return top + ty * (bottom - top)


@njit(inline="always")
def xy(segment, s):
    delta = s - segment[12]
    return _quartic(segment[0], segment[4:8], delta), _quartic(segment[1], segment[8:12], delta)


@njit(inline="always")
def range_m(segment, s, x, y, resolution):
    if s < np.float32(.5):
        return s * np.float32(1000)
    px, py = (x - segment[0]) * resolution, (y - segment[1]) * resolution
    return segment[14] * np.float32(1000) + _chord(segment, np.sqrt(px * px + py * py))


@njit(inline="always")
def inside(terrain, x, y):
    return 0 <= x < terrain.shape[1] and 0 <= y < terrain.shape[0]


@njit(inline="always")
def block_exit(x, y, dx, dy, cx, cy, side):
    min_x, min_y = np.float32(cx * side), np.float32(cy * side)
    inverse_x = np.float32(1) / dx if abs(dx) > 1e-8 else np.float32(1e30)
    inverse_y = np.float32(1) / dy if abs(dy) > 1e-8 else np.float32(1e30)
    return min(max((min_x - x) * inverse_x, (min_x + np.float32(side) - x) * inverse_x),
               max((min_y - y) * inverse_y, (min_y + np.float32(side) - y) * inverse_y))


@njit(inline="always")
def bilinear_bound(terrain, mips, levels, level, cx, cy):
    _, offset, width, height = levels[level]
    maximum = np.float32(-32000)
    reads = 0
    for y in range(cy, min(cy + 2, height)):
        for x in range(cx, min(cx + 2, width)):
            value = terrain[y, x] if level == 0 else mips[offset + y * width + x]
            reads += 1
            if np.isfinite(value) and value > -20000:
                maximum = max(maximum, value)
    return maximum, reads


@njit(nogil=True)
def walk(segment, terrain, mips, levels, z, radius, resolution, pass_index, initial, policy, probe_km,
         start_at_km=np.float32(0), stop_at_km=np.float32(np.inf)):
    """Track both work and the action covering an optional diagnostic peak."""
    current = initial
    s = max(np.float32(.001), segment[12], start_at_km)
    stop = min(segment[13], stop_at_km)
    floor = np.float32(.5) * resolution / np.float32(1000)
    primary_far = np.float32(.8) * resolution / np.float32(1000)
    reads, samples, culls, iterations = 0, 0, 0, 0
    peak, responsible, finished = np.float32(-1), -1, 0
    use_terminal = policy in (TERMINAL, NEAR_CAP_TERMINAL, ADAPTIVE_TERMINAL)
    prior_sample = np.float32(-1)
    prior_range = np.float32(0)
    while s <= stop:
        iterations += 1
        if iterations > 1_000_000:
            raise ValueError("CPU traversal step guard")
        x, y = xy(segment, s)
        if not inside(terrain, x, y):
            break
        distance = range_m(segment, s, x, y, resolution)
        dx, dy = _tangent(segment[4:8], segment[8:12], s - segment[12])
        level = _start_level(distance, resolution, len(levels)) if policy != NO_CULL else 0
        advance = floor
        action = -1
        while level >= 0:
            shift = level * 2
            side = 1 << shift
            cx, cy = int(x) >> shift, int(y) >> shift
            _, _, width, height = levels[level]
            if not (0 <= cx < width and 0 <= cy < height):
                return current, reads, samples, culls, peak, responsible, finished
            exit_km = block_exit(x, y, dx, dy, cx, cy, side)
            if policy != NO_CULL:
                maximum, cost = bilinear_bound(terrain, mips, levels, level, cx, cy)
                reads += cost
                exit_distance = exit_km if exit_km > 0 else np.float32(side) * resolution * np.float32(.0005)
                if maximum < -20000:
                    action = 2
                    advance = exit_distance + np.float32(.0001)
                    break
                near = s < np.float32(.5)
                block_m = np.float32(side) * resolution
                if policy == LEGACY or policy == LEGACY_CULL:
                    bound_distance = max(distance - block_m, np.float32(1))
                    dh = maximum - z
                    possible = (dh / bound_distance if near else legacy_slope(
                        bound_distance, radius, z, dh, np.float32(2) * radius + maximum + z))
                else:
                    bound_distance = _cull_distance(distance, block_m, maximum, z, radius, near)
                    possible = (maximum - z) / bound_distance if near else slope(bound_distance, z, radius, maximum)
                if possible <= current:
                    action = 1
                    culls += 1
                    advance = exit_distance + np.float32(.0001)
                    break
            if level == 0:
                value = sample(terrain, x, y)
                samples += 1
                reads += 4
                measured = np.float32(-1e30)
                if value > -20000:
                    if policy == LEGACY or policy == LEGACY_SLOPE:
                        if s < np.float32(.5):
                            measured = (value - z) / distance
                        else:
                            measured = legacy_slope(distance, radius, z, (radius + value) - (radius + z),
                                                    (radius + value) + (radius + z))
                    else:
                        measured = slope(distance, z, radius, value)
                near_horizon = (policy == ADAPTIVE_TERMINAL and measured > -1e29 and
                                math.atan(measured) >= math.atan(current) - math.radians(.1))
                if measured > current:
                    current, peak = measured, s
                if near_horizon and prior_sample >= 0:
                    spacing = max(np.float32(.0005), prior_range * np.float32(.005 / 1000))
                    pieces = max(1, int(math.ceil((s - prior_sample) / spacing - .0001)))
                    if pieces > 200_000:
                        raise ValueError("CPU backward refinement guard")
                    for k in range(1, pieces):
                        back = np.float32(s - (s - prior_sample) * np.float32(k / pieces))
                        bx, by = xy(segment, back)
                        if inside(terrain, bx, by):
                            height = sample(terrain, bx, by)
                            samples += 1
                            reads += 4
                            if height > -20000:
                                refined = slope(range_m(segment, back, bx, by, resolution), z, radius, height)
                                if refined > current:
                                    current, peak = refined, back
                magnitude = np.sqrt(dx * dx + dy * dy)
                pixel_step = np.float32(1) / magnitude if magnitude > 1e-6 else np.float32(.0005)
                margin = current - measured
                margin_step = margin * distance * np.float32(1.732 / 1000) if margin > 0 else np.float32(0)
                advance = max(pixel_step, min(margin_step, distance * np.float32(.00151 / 1000)))
                if s < np.float32(.5):
                    advance *= np.float32(.25)
                advance = max(advance, primary_far if pass_index == 0 and distance >= 100 else floor)
                if (policy == NEAR_CAP or policy == NEAR_CAP_TERMINAL) and distance < 2000:
                    advance = min(advance, resolution * np.float32(.125 / 1000))
                if near_horizon:
                    advance = min(advance, max(np.float32(.0005), distance * np.float32(.005 / 1000)))
                if policy == ADAPTIVE_TERMINAL:
                    prior_sample, prior_range = s, distance
                local_crossings = ((policy == NEAR_CROSSINGS or policy == NEAR_CROSSINGS_QUARTER)
                                   and distance < 2000)
                if policy == CELL_CROSSINGS or local_crossings or (
                        policy == NEAR_CROSSINGS_EXTENDED and distance < 5000):
                    # Tangent intersection plus a float32 position/parameter nudge.
                    advance = min(advance, max(np.float32(.0001), exit_km + np.float32(.0001)))
                    if policy == NEAR_CROSSINGS_QUARTER:
                        advance = min(advance, resolution * np.float32(.25 / 1000))
                action = 4
                break
            level -= 1
        if action != 4:
            prior_sample = np.float32(-1)
        next_s = s + advance
        if next_s <= s:
            raise ValueError("CPU traversal failed to advance")
        if s <= probe_km < next_s:
            responsible = action
        if use_terminal and next_s > stop and s < stop:
            spacing = max(np.float32(.0005), distance * np.float32(.005 / 1000))
            count = max(1, int(np.ceil((stop - s) / spacing))) if action == 4 else 1
            for k in range(1, count + 1):
                endpoint = np.float32(s + (stop - s) * np.float32(k / count))
                ex, ey = xy(segment, endpoint)
                if inside(terrain, ex, ey):
                    height = sample(terrain, ex, ey)
                    reads += 4
                    samples += 1
                    if height > -20000:
                        measured = slope(range_m(segment, endpoint, ex, ey, resolution), z, radius, height)
                        if measured > current:
                            current, peak = measured, endpoint
        s = next_s
    return current, reads, samples, culls, peak, responsible, int(s > stop)


@njit(nogil=True, parallel=True)
def replay(segments, terrains, mips, levels, z, radius, resolutions, policies,
           initial_slopes=None, start_at_km=np.float32(0)):
    count = len(segments)
    angles = np.empty((len(policies), count), np.float32)
    work = np.zeros((len(policies), count, 3), np.int32)
    for task in prange(count):
        for i in range(len(policies)):
            current = np.float32(-1e30) if initial_slopes is None else initial_slopes[task]
            for dem in range(len(terrains)):
                current, reads, samples, culls, _, _, _ = walk(
                    segments[task, dem], terrains[dem], mips[dem], levels[dem], z,
                    radius, resolutions[dem], dem, current, policies[i], np.float32(-1), start_at_km)
                work[i, task, 0] += reads
                work[i, task, 1] += samples
                work[i, task, 2] += culls
            angles[i, task] = min(50, max(-50, math.atan(current) * 180 / math.pi))
    return angles, work

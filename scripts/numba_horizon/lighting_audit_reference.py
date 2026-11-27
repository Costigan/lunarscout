"""CPU direct spherical rays for the statistical lighting audit."""

import math

import numpy as np
from numba import njit, prange

from lunarscout._numba_horizon.geometry import enu_to_moon_matrix, vector_to_lat_lon
from lunarscout._numba_horizon.safe_haven_check import dem_ray_limit_m, TraceSettings, observer_vector


def projection_data(dem):
    p = dem.projection
    basis = enu_to_moon_matrix(p.latitude_origin_rad, p.longitude_origin_rad)
    x0, a, b, y0, c, d = dem.geo_transform
    determinant = a * d - b * c
    inverse = np.array([[d, -b], [-c, a]]) / determinant
    matrix = inverse @ basis[:2] * (2 * p.radius_m * p.scale)
    offsets = inverse @ [p.false_easting_m - x0, p.false_northing_m - y0] - 0.5
    return np.vstack((matrix, basis[2], np.r_[offsets, 0.0]))


@njit(inline="always")
def _position(distance, radius, coefficients):
    norm = math.sqrt(radius * radius + distance * distance)
    divisor = norm + coefficients[2, 0] + distance * coefficients[2, 1]
    x = (coefficients[0, 0] + distance * coefficients[0, 1]) / divisor + coefficients[3, 0]
    y = (coefficients[1, 0] + distance * coefficients[1, 1]) / divisor + coefficients[3, 1]
    return x, y, norm


@njit(inline="always")
def _inside(x, y, terrain, edge_posts=False):
    trim = 0 if edge_posts else 1
    return 0 <= x < terrain.shape[1] - trim and 0 <= y < terrain.shape[0] - trim


@njit(inline="always")
def _slope(x, y, distance, norm, terrain, sphere_radius, height, observer_radius):
    ix, iy = int(x), int(y)
    if ix == terrain.shape[1]-1 or iy == terrain.shape[0]-1:
        target_height = float(terrain[min(int(y + .5), terrain.shape[0]-1),
                                      min(int(x + .5), terrain.shape[1]-1)])
        if not math.isfinite(target_height) or target_height <= -20000:
            return -np.inf
    else:
        a, b = float(terrain[iy, ix]), float(terrain[iy, ix + 1])
        c, d = float(terrain[iy + 1, ix]), float(terrain[iy + 1, ix + 1])
        if not (a > -20000 and b > -20000 and c > -20000 and d > -20000
                and math.isfinite(a + b + c + d)):
            return -np.inf
        dx, dy = x - ix, y - iy
        top, bottom = a + dx * (b - a), c + dx * (d - c)
        target_height = top + dy * (bottom - top)
    target_radius = sphere_radius + target_height
    # The line of sight at zero elevation is tangent to the observer sphere.
    # Stable form of cos(theta) - 1, where tan(theta) = distance / observer_radius.
    up = target_height - height - target_radius * distance**2 / (norm * (norm + observer_radius))
    return up / (target_radius * distance / norm)


@njit(nogil=True)
def _walk(terrain, coefficients, start, limit, resolution, sphere_radius, height, spacing, edge_posts):
    radius = sphere_radius + height
    x, y, _ = _position(start, radius, coefficients)
    if limit < start or not _inside(x, y, terrain, edge_posts):
        return -np.inf, -1.0, start, 0
    best, peak, reached, invalid = -np.inf, -1.0, start, 0
    segment_start = start
    for segment_stop, fraction in ((min(5000.0, limit), 0.05), (limit, 0.25)):
        if segment_stop < segment_start:
            continue
        step = spacing * resolution * fraction
        steps = int(math.ceil((segment_stop - segment_start) / step))
        for index in range(steps + 1):
            distance = min(segment_stop, segment_start + index * step)
            x, y, norm = _position(distance, radius, coefficients)
            crossed = not _inside(x, y, terrain, edge_posts)
            if crossed:
                lo, hi = reached, distance
                for _ in range(32):
                    middle = (lo + hi) * 0.5
                    px, py, _ = _position(middle, radius, coefficients)
                    if _inside(px, py, terrain, edge_posts):
                        lo = middle
                    else:
                        hi = middle
                distance = lo
                x, y, norm = _position(distance, radius, coefficients)
            slope = _slope(x, y, distance, norm, terrain, sphere_radius, height, radius)
            if slope > best:
                best, peak = slope, distance
            if not math.isfinite(slope):
                invalid += 1
            reached = distance
            if crossed:
                return best, peak, hi, invalid
        segment_start = segment_stop
    return best, peak, reached, invalid


@njit(nogil=True, parallel=True)
def _trace(dems, projection, limits, resolutions, radius, height, observer, basis, bins, spacing,
           prefix_only, edge_posts):
    result = np.empty((len(bins), 4 + 3 * len(dems)), np.float64)
    for index in prange(len(bins)):
        azimuth = bins[index] * (math.pi / 720)
        direction = np.sin(azimuth) * basis[0] + np.cos(azimuth) * basis[1]
        direction /= np.sqrt(np.sum(direction * direction))
        start, best, peak, limiting, invalid_total = 1.0, -np.inf, -1.0, -1, 0
        for dem_index in range(len(dems)):
            if prefix_only and start >= limits[dem_index]:
                result[index, 4 + 3 * dem_index] = start
                result[index, 5 + 3 * dem_index] = start
                result[index, 6 + 3 * dem_index] = 0
                continue
            coefficients = np.empty((4, 2), np.float64)
            for component in range(3):
                v = projection[dem_index, component]
                coefficients[component, 0] = np.sum(v * observer)
                coefficients[component, 1] = np.sum(v * direction)
            coefficients[3, 0] = projection[dem_index, 3, 0]
            coefficients[3, 1] = projection[dem_index, 3, 1]
            starts = _position(start, radius + height, coefficients)
            supported = start <= limits[dem_index] and _inside(starts[0], starts[1], dems[dem_index], edge_posts)
            slope, distance, end, invalid = _walk(
                dems[dem_index], coefficients, start, limits[dem_index], resolutions[dem_index],
                radius, height, spacing, edge_posts,
            )
            result[index, 4 + 3 * dem_index] = start
            result[index, 5 + 3 * dem_index] = end
            result[index, 6 + 3 * dem_index] = supported
            if slope > best:
                best, peak, limiting = slope, distance, dem_index
            invalid_total += invalid
            start = end
        result[index, 0] = min(50.0, max(-50.0, math.degrees(math.atan(best))))
        result[index, 1] = peak
        result[index, 2] = limiting
        result[index, 3] = invalid_total
    return result


class DirectReference:
    def __init__(self, dems):
        self.dems = tuple(dems)
        self.terrain = tuple(d.elevation_m for d in dems)
        self.projection = np.asarray([projection_data(d) for d in dems])
        self.limits = np.asarray([dem_ray_limit_m(d, TraceSettings()) for d in dems])
        self.resolutions = np.asarray([d.map_resolution_m for d in dems])
        self.radius = dems[0].projection.radius_m
        if any(d.projection.radius_m != self.radius for d in dems):
            raise ValueError("Direct spherical reference requires a common sphere radius")

    def trace(self, row, column, observer_height, spacing, bins=None, *, prefix_only=False, edge_posts=False):
        dem = self.dems[0]
        observer = observer_vector(dem, row, column, observer_height)
        basis = enu_to_moon_matrix(*vector_to_lat_lon(observer))
        height = float(dem.elevation_m[row, column]) + observer_height
        if bins is None:
            bins = np.arange(1440, dtype=np.int32)
        return _trace(self.terrain, self.projection, self.limits, self.resolutions,
                      self.radius, height, observer, basis, np.asarray(bins, np.int32), spacing,
                      prefix_only, edge_posts)

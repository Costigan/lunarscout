"""Population, probability sampling, and estimates for the CPU lighting audit."""

import numpy as np
from scipy.stats import hypergeom

STRATA = ("outermost_posts", "upper_right_edge", "other_edges", "rugged_interior", "other_interior")
EDGE = 256


def strata_tile(height, tile_y, tile_x, size, resolution):
    """Use actual DEM neighbors, including across patch boundaries."""
    bottom, right = min(tile_y + size, height.shape[0]), min(tile_x + size, height.shape[1])
    tile = height[tile_y:bottom, tile_x:right]
    valid = np.isfinite(tile) & (tile > -20000)
    rows, columns = np.ogrid[tile_y:bottom, tile_x:right]
    north, west = rows == 0, columns == 0
    south, east = rows == height.shape[0] - 1, columns == height.shape[1] - 1
    grade = np.tan(np.deg2rad(20)) * resolution
    rugged = np.zeros(tile.shape, bool)
    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        neighbor = height[(rows + dr).clip(0, height.shape[0] - 1),
                          (columns + dc).clip(0, height.shape[1] - 1)]
        rugged |= np.isfinite(neighbor) & (neighbor > -20000) & (np.abs(tile - neighbor) >= grade)
    return np.select(
        [~valid, north | west | south | east,
         (rows < EDGE) | (columns >= height.shape[1] - EDGE),
         (columns < EDGE) | (rows >= height.shape[0] - EDGE), rugged],
        [-1, 0, 1, 2, 3], default=4,
    )


def build_frame(dem, horizon_keys, light_keys, size):
    """Count valid nodes even on excluded patches to account for coverage."""
    coverage = dict(invalid_dem=0, missing_horizon_only=0, missing_light_only=0, missing_both=0)
    patches, counts = [], []
    for row in range(0, dem.height, size):
        for col in range(0, dem.width, size):
            key = (row, col)
            tile = dem.elevation_m[row:row + size, col:col + size]
            in_horizon, in_light = key in horizon_keys, key in light_keys
            if in_horizon and in_light:
                codes = strata_tile(dem.elevation_m, row, col, size, dem.map_resolution_m)
                histogram = np.bincount(codes.ravel() + 1, minlength=len(STRATA) + 1)
                coverage["invalid_dem"] += int(histogram[0])
                patches.append(key)
                counts.append(histogram[1:])
            else:
                valid = int(np.count_nonzero(np.isfinite(tile) & (tile > -20000)))
                coverage["invalid_dem"] += tile.size - valid
                reason = "missing_light_only" if in_horizon else (
                    "missing_horizon_only" if in_light else "missing_both")
                coverage[reason] += valid
    return patches, np.asarray(counts), coverage


def draw_sites(dem, patches, counts, allocations, size, seed):
    generator = np.random.default_rng(seed)
    sites = []
    for stratum, (population, count) in enumerate(zip(counts.sum(axis=0), allocations, strict=True)):
        if not count:
            continue
        ranks = np.sort(generator.choice(population, count, replace=False))
        cumulative = np.cumsum(counts[:, stratum])
        for index in np.unique(indices := np.searchsorted(cumulative, ranks, side="right")):
            row, col = patches[index]
            codes = strata_tile(dem.elevation_m, row, col, size, dem.map_resolution_m)
            locations = np.flatnonzero(codes == stratum)
            preceding = cumulative[index - 1] if index else 0
            for location in locations[ranks[indices == index] - preceding]:
                dr, dc = divmod(int(location), codes.shape[1])
                sites.append(dict(row=row + dr, column=col + dc, stratum=STRATA[stratum],
                                  inclusion_probability=float(count / population)))
    return sites


def allocate(populations, total, minimum):
    if not 1 <= total <= sum(populations):
        raise ValueError("Sample size must be positive and at most the population")
    counts = np.minimum(np.asarray(populations), minimum)
    if counts.sum() > total:
        raise ValueError("Sample size cannot cover the minimum allocation")
    targets = np.asarray(populations) / sum(populations) * (total - counts.sum()) + counts
    for _ in range(total - counts.sum()):
        index = np.argmax(np.where(counts < populations, targets - counts, -np.inf))
        counts[index] += 1
    if np.any((np.asarray(populations) > 0) & (counts == 0)):
        raise ValueError("Every populated stratum needs a main sample")
    return counts


def exact_interval(hits, count, population, alpha):
    """Invert the two tails of sampling without replacement."""
    def lower_bound(successes):
        lo, hi = successes, population - count + successes
        while lo < hi:
            middle = (lo + hi) // 2
            if hypergeom.sf(successes - 1, population, middle, count) >= alpha / 2:
                hi = middle
            else:
                lo = middle + 1
        return lo / population

    return lower_bound(hits), 1 - lower_bound(count - hits)


def binary_estimate(groups, populations):
    """Combine exact per-stratum bounds with Bonferroni allocation."""
    total = sum(populations.values())
    by_stratum = {}
    estimate = lower = upper = 0.0
    for name, values in groups.items():
        population = populations[name]
        hits, count = int(sum(values)), len(values)
        weight = population / total
        bounds = (hits / count,) * 2 if count == population else None
        lo, hi = bounds or exact_interval(hits, count, population, 0.05 / len(groups))
        estimate += weight * hits / count
        lower += weight * lo
        upper += weight * hi
        by_stratum[name] = dict(hits=hits, sites=count, population=population,
                               interval95=bounds or exact_interval(hits, count, population, 0.05))
    return dict(estimate=estimate, interval95=[lower, upper], by_stratum=by_stratum)


def weighted_ratios(groups, populations, fields, replicates=2000, seed=247):
    """Ratio of estimated totals with a stratified pixel bootstrap."""
    total = sum(populations.values())
    rng = np.random.default_rng(seed)
    draws = np.zeros((replicates, len(fields), 2))
    point = np.zeros((len(fields), 2))
    for name, sites in groups.items():
        weights = populations[name] / total
        values = np.array([[(site[a], site[b] if b else 1) for a, b in fields] for site in sites])
        point += weights * values.mean(axis=0)
        if len(sites) == populations[name]:
            draws += weights * values.mean(axis=0)
        else:
            indices = rng.integers(0, len(sites), size=(replicates, len(sites)))
            draws += weights * values[indices].mean(axis=1)
    output = {}
    for index, (numerator, _) in enumerate(fields):
        a, b = point[index]
        sample = draws[:, index]
        defined = sample[:, 1] > 0
        rates = sample[defined, 0] / sample[defined, 1]
        interval = np.quantile(rates, [0.025, 0.975]).tolist() if len(rates) and np.ptp(rates) else None
        output[numerator] = dict(estimate=float(a / b) if b else None, interval95=interval,
                                 weighted_numerator_per_site=float(a), weighted_denominator_per_site=float(b),
                                 bootstrap_defined=int(defined.sum()))
    return output


def weighted_quantiles(values, weights, quantiles):
    order = np.argsort(values)
    position = np.cumsum(np.asarray(weights)[order])
    return np.asarray(values)[order][np.searchsorted(position, np.asarray(quantiles) * position[-1])].tolist()

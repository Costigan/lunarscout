"""Paired sunlight metrics and sampled replay of existing product reducers."""

import numpy as np

from lunarscout._numba_horizon import lander_sun_duration, safe_haven
from lunarscout._numba_horizon.safe_haven_stage1_store import CLEAR_MARGIN_DEG, PARTIAL_FRACTION


def runs(flags):
    bounds = np.flatnonzero(np.diff(flags, prepend=False, append=False))
    return bounds[::2], bounds[1::2]


def longest(flags):
    start, end = runs(flags)
    return int((end - start).max(initial=0))


def sunlight_metrics(production, reference, hours, operating):
    difference = production.astype(np.float64) - reference
    prod_full, ref_full = production >= operating, reference >= operating
    prod_dark, ref_dark = production == 0, reference == 0
    sensitive = (~prod_dark & ~prod_full) | (~ref_dark & ~ref_full)
    sensitive |= (prod_dark & ref_full) | (ref_dark & prod_full)
    material = np.abs(difference) > 0.05
    relative_fail = np.abs(difference) > 0.05 * reference.astype(np.float64)
    intervals = dict(steps=len(production), sensitive=int(sensitive.sum()), material=int(material.sum()),
                     material_sensitive=int((sensitive & material).sum()),
                     relative_fail=int(relative_fail.sum()),
                     relative_fail_sensitive=int((relative_fail & sensitive).sum()),
                     false_lit=int((ref_dark & ~prod_dark).sum()),
                     false_dark=int((prod_dark & ~ref_dark).sum()),
                     signed_sun_hours=float(difference.sum() * hours),
                     absolute_sun_hours=float(np.abs(difference).sum() * hours),
                     reference_sun_hours=float(reference.sum(dtype=np.float64) * hours),
                     production_sun_hours=float(production.sum(dtype=np.float64) * hours))
    return intervals


def light_store_pixel(directory, row, column, size):
    patch_row, local_row = divmod(row, size)
    patch_col, local_col = divmod(column, size)
    output = np.empty((3, directory.step_count), bool)
    with directory.open_patch(patch_row, patch_col) as patch:
        for offset in range(0, directory.step_count, patch.settings.steps_per_chunk):
            stop = min(offset + patch.settings.steps_per_chunk, directory.step_count)
            words = patch.read_steps(patch.first_step + offset, patch.first_step + stop)
            output[:, offset:stop] = (words[:, :, local_row, local_col // 64] >>
                                       np.uint64(local_col % 64)) & np.uint64(1)
    return output


def lander_monthly(operating, month_of, count):
    # Reuse the production credit rule for each lit run of this one pixel.
    best = np.zeros((count, 1), np.uint16)
    first = np.searchsorted(month_of, np.arange(count))
    starts, ends = runs(operating)
    for start, end in zip(starts, ends, strict=True):
        lander_sun_duration._credit_python(best, month_of, first, 0, start, end, lander_sun_duration.MAX_COUNT)
    return best[:, 0]


def hibernation_monthly(bits, flat, month_of, month_bands, thresholds, hours, merge, degenerate, masked):
    shadow, operating, earth = thresholds
    fractions = np.where(bits[1], 1.0, np.where(bits[0], PARTIAL_FRACTION, 0.0))
    margins = np.where(bits[2], CLEAR_MARGIN_DEG, -CLEAR_MARGIN_DEG)
    result, _, _ = safe_haven.reduce_safe_haven_products_batches(
        [fractions[:, None, None]], [margins[:, None, None]], len(flat), month_bands,
        month_index_of=month_of, sunlight_threshold=shadow, earth_threshold_deg=earth,
        operating_sunlight_fraction=operating, merge_gap_hours=merge, time_step_hours=hours,
        invalid_pixels=np.array([[masked]]), earth_flat_elevation_batches=[flat[:, None, None]],
        degenerate_window_samples=safe_haven.degenerate_window_samples(degenerate, hours),
    )
    return np.asarray(result).ravel()


def encode_hibernation(hours, nodata):
    return np.where(np.isnan(hours), nodata, np.clip(np.ceil(hours / 2), 0, 255)).astype(np.uint8)


def outcome_delta(baseline, reference, hours, thresholds=()):
    a, b = np.asarray(baseline, dtype=np.float64), np.asarray(reference, dtype=np.float64)
    both = np.isfinite(a) & np.isfinite(b)
    changed = (a[both] != b[both]).sum()
    delta = (b[both] - a[both]) * hours
    result = dict(comparable_months=int(both.sum()), changed_hours_months=int(changed),
                  availability_months=int((np.isfinite(a) != np.isfinite(b)).sum()),
                  max_absolute_hours=float(np.abs(delta).max(initial=0)),
                  signed_hours_sum=float(delta.sum()))
    for limit in thresholds:
        qualifies_a = np.isfinite(a) & (a * hours <= limit)
        qualifies_b = np.isfinite(b) & (b * hours <= limit)
        result[f"gained_{limit}h_months"] = int((~qualifies_a & qualifies_b).sum())
        result[f"lost_{limit}h_months"] = int((qualifies_a & ~qualifies_b).sum())
    return result

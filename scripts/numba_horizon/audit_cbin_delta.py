#!/usr/bin/env python3
"""Isolate adjacent-bin clipping and measure an absolute-value escape codec."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
from numba import njit

from audit_lighting_accuracy import ROOT, publish
from benchmark_dem_handoff import AUDIT, lighting_vectors, load_dems
from lighting_audit_reference import DirectReference, _position
from lunarscout._numba_horizon.file_format import (
    AZIMUTH_COUNT, PATCH_SIZE, HorizonTileStore, _ELEVATION_SCALE, _SHORT_SCALE,
    _LEGACY_CBIN_VERSION, _encode_horizons, read_horizon_tile,
)
from lunarscout._numba_horizon.geometry import enu_to_moon_matrix, vector_to_lat_lon
from lunarscout._numba_horizon.lightmap_cpu import LightmapCpuSession
from lunarscout._numba_horizon.safe_haven_check import observer_vector

ESCAPE = 0x3F
HEADER = b"LCB2"


@njit
def encode_escape(degrees):
    """Retain the 16-bit quantizer and escape an out-of-range delta."""
    values = np.empty(degrees.shape, np.int16)
    encoded = np.empty((degrees.shape[0], 3 * degrees.shape[1]), np.uint8)
    lengths = np.empty(degrees.shape[0], np.uint16)
    escapes = 0
    for i in range(len(degrees)):
        offset, previous = 0, 0
        for j in range(degrees.shape[1]):
            value = np.float32(max(-50, min(50, degrees[i, j]))) * _SHORT_SCALE
            current = int(np.floor(value+.5) if value >= 0 else np.ceil(value-.5))
            current = max(-32767, min(32767, current))
            values[i, j] = current
            delta = current-previous
            if j == 0 or not -16384 <= delta <= 16383:
                if j:
                    encoded[i, offset] = ESCAPE
                    offset += 1
                    escapes += 1
                encoded[i, offset] = (current >> 8) & 0xFF
                encoded[i, offset+1] = current & 0xFF
                offset += 2
            elif -64 <= delta < 63:
                encoded[i, offset] = delta & 0x7F
                offset += 1
            else:
                encoded[i, offset] = ((delta >> 8) & 0x7F) | 0x80
                encoded[i, offset+1] = delta & 0xFF
                offset += 2
            previous = current
        lengths[i] = offset
    return values, encoded, lengths, escapes


@njit
def decode_escape(encoded, lengths, count):
    out = np.empty((len(encoded), count), np.int16)
    for i in range(len(encoded)):
        offset, accumulator = 0, 0
        for j in range(count):
            first = int(encoded[i, offset])
            offset += 1
            if j == 0 or first == ESCAPE:
                high = first if j == 0 else int(encoded[i, offset])
                offset += int(j != 0)
                accumulator = (high << 8) | int(encoded[i, offset])
                offset += 1
                if accumulator >= 32768:
                    accumulator -= 65536
            elif first & 0x80:
                delta = ((first & 0x7F) << 8) | int(encoded[i, offset])
                offset += 1
                accumulator += delta - 32768 if delta & 0x4000 else delta
            else:
                accumulator += first - 128 if first & 0x40 else first
            out[i, j] = accumulator
        if offset != lengths[i]:
            raise ValueError("Invalid escape-encoded block")
    return out


def verify_legacy(raw, path):
    encoded, lengths = _encode_horizons(raw, version=_LEGACY_CBIN_VERSION)
    digest = hashlib.sha256()
    for row, length in zip(encoded, lengths, strict=True):
        digest.update(struct.pack("<H", length))
        digest.update(row[:length])
    if digest.digest() != hashlib.sha256(path.read_bytes()).digest():
        raise RuntimeError(f"Raw and compressed inputs did not re-encode identically: {path}")


def count_lighting(session, dem, legacy, fixed, pixels, vectors, hours, origin):
    result = dict(sun_observations_gt_5pp=0, earth_los_changes=0,
                  sun_affected_pixels=0, earth_affected_pixels=0, any_affected_pixels=0,
                  max_sun_fraction_change=0., max_absolute_sun_hours=0.,
                  max_earth_flip_observations_at_pixel=0, examples=[])
    sun, earth = vectors
    for flat in pixels:
        dy, dx = divmod(int(flat), PATCH_SIZE)
        x, y = origin
        col, row = x+dx, y+dy
        kwargs = dict(row=row, column=col)
        old_sun = session.pixel_series(dem, legacy[flat], sun, margin=False, **kwargs)
        new_sun = session.pixel_series(dem, fixed[flat], sun, margin=False, **kwargs)
        old_earth = session.pixel_series(dem, legacy[flat], earth, margin=True, **kwargs)
        new_earth = session.pixel_series(dem, fixed[flat], earth, margin=True, **kwargs)
        sunlight = np.abs(new_sun-old_sun)
        changed_sun = int(np.count_nonzero(sunlight > .05))
        changed_earth = int(np.count_nonzero((old_earth > 0) != (new_earth > 0)))
        result["sun_observations_gt_5pp"] += changed_sun
        result["earth_los_changes"] += changed_earth
        result["sun_affected_pixels"] += bool(changed_sun)
        result["earth_affected_pixels"] += bool(changed_earth)
        result["any_affected_pixels"] += bool(changed_sun or changed_earth)
        max_sun = float(sunlight.max(initial=0))
        absolute_hours = float(sunlight.sum(dtype=np.float64)*hours)
        if (absolute_hours > result["max_absolute_sun_hours"]
                or changed_earth > result["max_earth_flip_observations_at_pixel"]):
            result["examples"].append(dict(row=row, column=col, sun_observations_gt_5pp=changed_sun,
                                           earth_los_changes=changed_earth, absolute_sun_hours=absolute_hours))
        result["max_sun_fraction_change"] = max(result["max_sun_fraction_change"], max_sun)
        result["max_absolute_sun_hours"] = max(result["max_absolute_sun_hours"], absolute_hours)
        result["max_earth_flip_observations_at_pixel"] = max(
            result["max_earth_flip_observations_at_pixel"], changed_earth)
    return result


def inspect_ray(dems, row=20639, col=0, bin_index=438):
    reference = DirectReference(dems)
    ray = reference.trace(row, col, 0, .25, np.array([bin_index], np.int32), edge_posts=True)[0]
    observer = observer_vector(dems[0], row, col)
    basis = enu_to_moon_matrix(*vector_to_lat_lon(observer))
    angle = np.deg2rad(.25*bin_index)
    direction = np.sin(angle)*basis[0] + np.cos(angle)*basis[1]
    coeff = np.vstack((np.column_stack((reference.projection[1, :3] @ observer,
                                      reference.projection[1, :3] @ direction)),
                      reference.projection[1, 3, :2]))
    distance = float(ray[1])
    pos_x, pos_y, _ = _position(distance, np.linalg.norm(observer), coeff)
    outer_height = float(dems[1].elevation(pos_x, pos_y))
    observer_height = float(dems[0].elevation_m[row, col])
    return dict(row=row, column=col, bin=bin_index, terrain_distance_m=distance,
                limiting_dem=int(ray[2]), outer_position=[pos_x, pos_y],
                observer_height_m=observer_height, outer_height_m=outer_height,
                outer_minus_primary_m=outer_height-observer_height,
                nearby_primary_edge_heights_m=dems[0].elevation_m[row-3:row+4, 0].tolist(),
                nearby_primary_next_column_heights_m=dems[0].elevation_m[row-3:row+4, 1].tolist(),
                nearby_outer_heights_m=dems[1].elevation_m[int(pos_y)-1:int(pos_y)+3,
                                                            int(pos_x)-1:int(pos_x)+3].tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--legacy", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose an unused output path")
    source = json.loads((ROOT / "docs/horizon-option-1-production-results.json").read_text())
    inputs = json.loads(AUDIT.read_text())["manifest"]["input"]
    dems = load_dems(inputs)
    vectors, hours = lighting_vectors(inputs)
    session = LightmapCpuSession()
    raw_store, legacy_store = HorizonTileStore(args.raw), HorizonTileStore(args.legacy)
    report = dict(time=inputs["time"], observed_ray=inspect_ray(dems), tiles=[])
    for item in source["comparisons"]:
        descriptor = item["tile"]
        x, y = descriptor["tile_x"], descriptor["tile_y"]
        raw_path = raw_store.find_existing_path(y, x, 0)
        old_path = legacy_store.find_existing_path(y, x, 0)
        raw = read_horizon_tile(raw_path).reshape(-1, AZIMUTH_COUNT)
        old = read_horizon_tile(old_path).reshape(-1, AZIMUTH_COUNT)
        verify_legacy(raw, old_path)
        quantized, encoded, lengths, escapes = encode_escape(raw)
        decoded = decode_escape(encoded, lengths, AZIMUTH_COUNT)
        np.testing.assert_array_equal(decoded, quantized)
        fixed = decoded.astype(np.float32)*_ELEVATION_SCALE
        delta = np.abs(fixed-old)
        pixels = np.flatnonzero((delta > 0).any(axis=1))
        rows = y + pixels // PATCH_SIZE
        columns = x + pixels % PATCH_SIZE
        primary = dems[0]
        on_perimeter = ((rows == 0) | (rows == primary.height-1)
                        | (columns == 0) | (columns == primary.width-1))
        record = dict(tile=descriptor, legacy_bytes=old_path.stat().st_size,
                      escape_bytes=int(lengths.sum())+2*len(lengths)+len(HEADER),
                      escapes=escapes, total_pixels=len(raw), total_bins=raw.size,
                      affected_pixels=len(pixels), affected_bins=int(np.count_nonzero(delta)),
                      affected_dem_perimeter_pixels=int(on_perimeter.sum()),
                      pixels_gt_0_05_deg=int(np.count_nonzero((delta > .05).any(axis=1))),
                      bins_gt_0_05_deg=int(np.count_nonzero(delta > .05)),
                      worst_delta_deg=float(delta.max(initial=0)))
        print(f"Tile ({x}, {y}) has {len(pixels)} pixels with codec errors", flush=True)
        record.update(count_lighting(session, dems[0], old, fixed, pixels, vectors, hours, (x, y)))
        report["tiles"].append(record)
        publish(args.output, report)


if __name__ == "__main__":
    main()

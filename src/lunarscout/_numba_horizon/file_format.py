"""Production horizon tile naming, validation, compression, and staged writes."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import struct
import threading
import time
from typing import BinaryIO
from uuid import uuid4

import numpy as np
import numpy.typing as npt

from ..errors import HorizonFormatError


PATCH_SIZE = 128
AZIMUTH_COUNT = 1440
PIXEL_COUNT = PATCH_SIZE * PATCH_SIZE
TOTAL_SAMPLES = PIXEL_COUNT * AZIMUTH_COUNT
RAW_FILE_BYTES = TOTAL_SAMPLES * np.dtype("<f4").itemsize
_LEGACY_CBIN_VERSION = 1
_ESCAPE_CBIN_VERSION = 2
_CBIN_VERSION = 3
_CBIN_MAGIC = b"LCBN"
_CBIN_HEADER = struct.Struct("<4sHH")
_CBIN_ROW_OFFSET = np.dtype("<u4")
_CBIN_INDEX_BYTES = PATCH_SIZE * _CBIN_ROW_OFFSET.itemsize
_CBIN_INDEXED_HEADER_BYTES = _CBIN_HEADER.size + _CBIN_INDEX_BYTES
_ABSOLUTE_ESCAPE = 0x3F
_LEGACY_MAX_COMPRESSED_BLOCK_BYTES = 2 * AZIMUTH_COUNT
MAX_COMPRESSED_BLOCK_BYTES = 2 + 3 * (AZIMUTH_COUNT - 1)
_MAX_CBIN_FILE_BYTES = 65535 + PIXEL_COUNT * (2 + MAX_COMPRESSED_BLOCK_BYTES)
# Lowest horizon elevation a tile reports; the compressed format cannot store less.
HORIZON_FLOOR_DEG = -50.0
_SHORT_SCALE = np.float32(32767.0) / np.float32(50.0)
_ELEVATION_SCALE = np.float32(50.0) / np.float32(32767.0)
_COMPILED_ENCODER = None
_COMPILED_DECODER = None
_COMPILED_DECODER_LOCK = threading.Lock()

_TILE_FILE_PATTERN = re.compile(r"\Ahorizon_(\d{5})_(\d{5})_(\d{3})\.(cbin|bin)\Z")
_TILE_DIRECTORY_PATTERN = re.compile(r"\A\d{5}\Z")
# Staging names written by HorizonTileStore.write: <tile stem>.<uuid hex>.tmp.<ext>.
_STAGING_FILE_PATTERN = re.compile(
    r"\Ahorizon_\d{5}_\d{5}_\d{3}\.[0-9a-f]{32}\.tmp\.(cbin|bin)\Z"
)


@dataclass(frozen=True, slots=True)
class HorizonReadTimings:
    """Wall-clock boundaries for one complete horizon-tile read."""

    file_read_seconds: float
    decompression_seconds: float


def _encode_horizons_python(
    degrees: npt.NDArray[np.float32],
    version: int = _CBIN_VERSION,
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint16]]:
    """Encode signed 16-bit angles, using absolute escapes in version 2."""
    max_size = (MAX_COMPRESSED_BLOCK_BYTES if version >= _ESCAPE_CBIN_VERSION
                else _LEGACY_MAX_COMPRESSED_BLOCK_BYTES)
    encoded = np.empty((degrees.shape[0], max_size), dtype=np.uint8)
    lengths = np.empty(degrees.shape[0], dtype=np.uint16)
    for horizon_index, horizon in enumerate(degrees):
        output_index = 0
        previous = 0
        for sample_index, raw_value in enumerate(horizon):
            value = float(raw_value)
            value = max(HORIZON_FLOOR_DEG, min(50.0, value))
            scaled = float(np.float32(value) * _SHORT_SCALE)
            quantized = int(np.floor(scaled + 0.5) if scaled >= 0 else np.ceil(scaled - 0.5))
            quantized = max(-32767, min(32767, quantized))
            delta = quantized - previous
            if sample_index == 0 or (version >= _ESCAPE_CBIN_VERSION and not -16384 <= delta <= 16383):
                if sample_index != 0:
                    encoded[horizon_index, output_index] = _ABSOLUTE_ESCAPE
                    output_index += 1
                previous = quantized
                encoded[horizon_index, output_index] = (quantized >> 8) & 0xFF
                encoded[horizon_index, output_index + 1] = quantized & 0xFF
                output_index += 2
                continue
            delta = max(-16384, min(16383, delta))
            previous = ((previous + delta + 32768) % 65536) - 32768
            if 0 <= delta < 63:
                encoded[horizon_index, output_index] = delta
                output_index += 1
            elif -64 <= delta < 0:
                encoded[horizon_index, output_index] = delta & 0x7F
                output_index += 1
            else:
                encoded[horizon_index, output_index] = ((delta >> 8) & 0xFF) | 0x80
                encoded[horizon_index, output_index + 1] = delta & 0xFF
                output_index += 2
        lengths[horizon_index] = output_index
    return encoded, lengths


def _encode_horizons(
    degrees: npt.NDArray[np.float32],
    *,
    version: int = _CBIN_VERSION,
) -> tuple[npt.NDArray[np.uint8], npt.NDArray[np.uint16]]:
    """Encode pixel-major horizons, compiling the CPU loop lazily when available."""
    global _COMPILED_ENCODER
    if _COMPILED_ENCODER is None:
        try:
            from numba import njit
        except ImportError:
            _COMPILED_ENCODER = _encode_horizons_python
        else:
            # Defining this lazily keeps an ordinary ``import lunarscout``
            # independent of Numba while making production compression practical.
            _COMPILED_ENCODER = njit(cache=False)(_encode_horizons_python)
    return _COMPILED_ENCODER(degrees, version)


def _normalize_tile(
    degrees: npt.ArrayLike,
    *,
    valid_width: int = PATCH_SIZE,
    valid_height: int = PATCH_SIZE,
) -> npt.NDArray[np.float32]:
    if not 1 <= valid_width <= PATCH_SIZE or not 1 <= valid_height <= PATCH_SIZE:
        raise ValueError("valid tile dimensions must be between 1 and 128")
    source = np.asarray(degrees, dtype=np.float32)
    expected = (valid_width * valid_height, AZIMUTH_COUNT)
    full_shape = (PIXEL_COUNT, AZIMUTH_COUNT)
    if source.shape not in (expected, full_shape):
        raise ValueError(f"degrees must have shape {expected} or {full_shape}")
    if np.any(np.isnan(source)):
        raise ValueError("degrees must not contain NaN values")
    if valid_width == PATCH_SIZE and valid_height == PATCH_SIZE:
        return np.ascontiguousarray(source)
    # Existing readers require a complete 128x128 tile. Pixels outside the DEM
    # are never addressable and use the compressor's minimum representable angle.
    padded = np.full(
        (PATCH_SIZE, PATCH_SIZE, AZIMUTH_COUNT), HORIZON_FLOOR_DEG, dtype=np.float32
    )
    if source.shape == full_shape:
        valid = source.reshape(PATCH_SIZE, PATCH_SIZE, AZIMUTH_COUNT)[
            :valid_height, :valid_width
        ]
    else:
        valid = source.reshape(valid_height, valid_width, AZIMUTH_COUNT)
    padded[:valid_height, :valid_width] = valid
    return padded.reshape(PIXEL_COUNT, AZIMUTH_COUNT)


def _write_uncompressed(handle: BinaryIO, degrees: npt.NDArray[np.float32]) -> None:
    handle.write(degrees.astype("<f4", copy=False).tobytes(order="C"))


def _write_compressed(handle: BinaryIO, degrees: npt.NDArray[np.float32]) -> None:
    encoded, lengths = _encode_horizons(degrees)
    row_sizes = lengths.reshape(PATCH_SIZE, PATCH_SIZE).sum(axis=1) + 2 * PATCH_SIZE
    row_offsets = np.empty(PATCH_SIZE, dtype=_CBIN_ROW_OFFSET)
    row_offsets[0] = _CBIN_INDEXED_HEADER_BYTES
    row_offsets[1:] = row_sizes[:-1].cumsum() + _CBIN_INDEXED_HEADER_BYTES
    handle.write(_CBIN_HEADER.pack(_CBIN_MAGIC, _CBIN_VERSION, _CBIN_INDEXED_HEADER_BYTES))
    handle.write(row_offsets.tobytes())
    for index, length_value in enumerate(lengths):
        length = int(length_value)
        handle.write(struct.pack("<H", length))
        handle.write(encoded[index, :length].tobytes())


def _parse_cbin_header(prefix: bytes, name: str) -> tuple[int, int]:
    """Return the version and the offset of the first block."""
    if not prefix.startswith(_CBIN_MAGIC):
        match = _TILE_FILE_PATTERN.fullmatch(Path(name).name)
        if (match is not None and match.group(4) == "cbin" and len(prefix) >= 2
                and 2 <= int.from_bytes(prefix[:2], "little") <= _LEGACY_MAX_COMPRESSED_BLOCK_BYTES):
            return _LEGACY_CBIN_VERSION, 0
        raise ValueError("unrecognized compressed horizon header or legacy tile filename/first block length is invalid")
    if len(prefix) < _CBIN_HEADER.size:
        raise ValueError("compressed horizon header is truncated")
    _, version, length = _CBIN_HEADER.unpack_from(prefix)
    if version not in (_ESCAPE_CBIN_VERSION, _CBIN_VERSION):
        raise ValueError(f"unsupported compressed horizon version {version}")
    minimum_length = _CBIN_INDEXED_HEADER_BYTES if version == _CBIN_VERSION else _CBIN_HEADER.size
    if length < minimum_length:
        raise ValueError("compressed horizon header length is invalid")
    return version, length


def _parse_cbin_row_index(data: bytes, start: int) -> npt.NDArray[np.uint32]:
    if len(data) != _CBIN_INDEX_BYTES:
        raise ValueError("compressed horizon row index is truncated")
    offsets = np.frombuffer(data, dtype=_CBIN_ROW_OFFSET)
    if offsets[0] != start or np.any(offsets[1:] <= offsets[:-1]):
        raise ValueError("compressed horizon row offsets are invalid")
    return offsets


def _cbin_payload_layout(payload, name):
    version, start = _parse_cbin_header(payload[:_CBIN_HEADER.size].tobytes(), name)
    if version == _CBIN_VERSION:
        offsets = _parse_cbin_row_index(payload[_CBIN_HEADER.size:_CBIN_INDEXED_HEADER_BYTES].tobytes(), start)
    else:
        offsets = np.empty(0, dtype=_CBIN_ROW_OFFSET)
    return version, start, offsets


def _read_cbin_payload(path: Path) -> npt.NDArray[np.uint8]:
    with path.open("rb") as handle:
        payload = handle.read(_MAX_CBIN_FILE_BYTES + 1)
    if len(payload) > _MAX_CBIN_FILE_BYTES:
        raise ValueError("compressed horizon file exceeds the maximum tile size")
    return np.frombuffer(payload, dtype=np.uint8)


def _decode_compressed_block(payload, offset, block_end, version, output):
    accumulator = (int(payload[offset]) << 8) | int(payload[offset + 1])
    if accumulator >= 32768:
        accumulator -= 65536
    if version >= _ESCAPE_CBIN_VERSION and accumulator == -32768:
        raise ValueError("compressed horizon absolute angle is out of range")
    if output is not None:
        output[0] = np.float32(accumulator) * _ELEVATION_SCALE
    offset += 2
    sample = 1
    while offset < block_end and sample < AZIMUTH_COUNT:
        first = int(payload[offset])
        offset += 1
        if version >= _ESCAPE_CBIN_VERSION and first == _ABSOLUTE_ESCAPE:
            if offset + 2 > block_end:
                raise ValueError("compressed horizon ended inside an absolute angle escape")
            accumulator = (int(payload[offset]) << 8) | int(payload[offset + 1])
            if accumulator >= 32768:
                accumulator -= 65536
            offset += 2
        else:
            if first & 0x80:
                if offset >= block_end:
                    raise ValueError("compressed horizon ended inside a two-byte delta")
                delta = ((first & 0x7F) << 8) | int(payload[offset])
                if delta & 0x4000:
                    delta -= 32768
                offset += 1
            else:
                delta = first - 128 if first & 0x40 else first
            accumulator += delta
            if version == _LEGACY_CBIN_VERSION:
                accumulator = ((accumulator + 32768) % 65536) - 32768
        if version >= _ESCAPE_CBIN_VERSION and not -32767 <= accumulator <= 32767:
            raise ValueError("compressed horizon angle is out of range")
        if output is not None:
            output[sample] = np.float32(accumulator) * _ELEVATION_SCALE
        sample += 1
    if sample != AZIMUTH_COUNT or offset != block_end:
        raise ValueError("compressed horizon block did not decode to 1440 samples")


def _decode_compressed_payload_into_python(payload, offset, version, row_offsets, output):
    """Decode or validate a complete tile without allocating validation output."""
    payload_size = payload.size
    if offset > payload_size:
        raise ValueError("compressed horizon header extends past the end of the file")
    max_size = (MAX_COMPRESSED_BLOCK_BYTES if version >= _ESCAPE_CBIN_VERSION
                else _LEGACY_MAX_COMPRESSED_BLOCK_BYTES)
    for pixel_index in range(PIXEL_COUNT):
        if row_offsets.size and pixel_index % PATCH_SIZE == 0:
            if offset != row_offsets[pixel_index // PATCH_SIZE]:
                raise ValueError("compressed horizon row offset does not match its block")
        if offset + 2 > payload_size:
            raise ValueError("compressed horizon ended while reading a block length")
        length = int(payload[offset]) | (int(payload[offset + 1]) << 8)
        offset += 2
        if not 2 <= length <= max_size:
            raise ValueError("compressed horizon block length is invalid")
        block_end = offset + length
        if block_end > payload_size:
            raise ValueError("compressed horizon ended inside a block")
        _decode_compressed_block(payload, offset, block_end, version,
                                 None if output is None else output[pixel_index])
        offset = block_end
    if offset != payload_size:
        raise ValueError("compressed horizon contains trailing bytes")


def _get_cbin_decoder():
    global _COMPILED_DECODER
    if _COMPILED_DECODER is None:
        with _COMPILED_DECODER_LOCK:
            if _COMPILED_DECODER is None:
                try:
                    from numba import njit
                    from numba.extending import register_jitable
                except ImportError:
                    _COMPILED_DECODER = _decode_compressed_payload_into_python
                else:
                    register_jitable(_decode_compressed_block)
                    # Release the GIL so downstream pipelines can decode ahead.
                    _COMPILED_DECODER = njit(cache=False, nogil=True)(
                        _decode_compressed_payload_into_python
                    )
    return _COMPILED_DECODER


def _decode_compressed_payload_python(payload: npt.NDArray[np.uint8], name: str = "") -> npt.NDArray[np.float32]:
    version, offset, row_offsets = _cbin_payload_layout(payload, name)
    output = np.empty((PIXEL_COUNT, AZIMUTH_COUNT), dtype=np.float32)
    _decode_compressed_payload_into_python(payload, offset, version, row_offsets, output)
    return output


def _decode_compressed_payload(
    payload: npt.NDArray[np.uint8],
    output: npt.NDArray[np.float32] | None = None,
    *,
    name: str = "",
) -> npt.NDArray[np.float32]:
    version, offset, row_offsets = _cbin_payload_layout(payload, name)
    if output is None:
        output = np.empty((PIXEL_COUNT, AZIMUTH_COUNT), dtype=np.float32)
    _get_cbin_decoder()(payload, offset, version, row_offsets, output)
    return output


def read_compressed_horizon(file_handle: BinaryIO, pixel_index: int) -> npt.NDArray[np.float32]:
    """Seek past earlier blocks and decode only the requested pixel's profile."""
    file_handle.seek(0)
    first_pixel = 0
    row_end = None
    try:
        version, offset = _parse_cbin_header(file_handle.read(_CBIN_HEADER.size), str(getattr(file_handle, "name", "")))
        if version == _CBIN_VERSION:
            row = pixel_index // PATCH_SIZE
            offsets = _parse_cbin_row_index(file_handle.read(_CBIN_INDEX_BYTES), offset)
            offset = int(offsets[row])
            first_pixel = row * PATCH_SIZE
            if row + 1 < PATCH_SIZE:
                row_end = int(offsets[row + 1])
    except ValueError as exc:
        raise HorizonFormatError(str(exc), code="horizon_file_read_failed") from exc
    file_handle.seek(offset)
    max_size = (MAX_COMPRESSED_BLOCK_BYTES if version >= _ESCAPE_CBIN_VERSION
                else _LEGACY_MAX_COMPRESSED_BLOCK_BYTES)
    for index in range(first_pixel, pixel_index + 1):
        prefix = file_handle.read(2)
        if len(prefix) != 2:
            raise HorizonFormatError(
                "Compressed horizon file ended while reading a block length.",
                code="horizon_file_read_failed", details={"horizon_index": index},
            )
        length = int.from_bytes(prefix, "little")
        if not 2 <= length <= max_size:
            raise HorizonFormatError(
                "Compressed horizon block length is invalid.",
                code="horizon_file_read_failed",
                details={"horizon_index": index, "encoded_length": length},
            )
        if row_end is not None:
            block_end = file_handle.tell() + length
            if (block_end > row_end or (block_end == row_end) != (index % PATCH_SIZE == PATCH_SIZE - 1)):
                raise HorizonFormatError("Compressed horizon block conflicts with the row index.",
                                         code="horizon_file_read_failed", details={"horizon_index": index})
        if index < pixel_index:
            file_handle.seek(length, os.SEEK_CUR)
            continue
        block = file_handle.read(length)
        if len(block) != length:
            raise HorizonFormatError(
                "Compressed horizon file ended inside a block.",
                code="horizon_file_read_failed", details={"horizon_index": index},
            )
        output = np.empty(AZIMUTH_COUNT, dtype=np.float32)
        try:
            _decode_compressed_block(block, 0, length, version, output)
        except ValueError as exc:
            raise HorizonFormatError(str(exc), code="horizon_block_decode_failed",
                                     details={"horizon_index": index}) from exc
        return output
    raise ValueError("pixel_index must be nonnegative")


def read_horizon_tile_with_timings(
    path: str | Path,
    *,
    output: npt.NDArray[np.float32] | None = None,
) -> tuple[npt.NDArray[np.float32], HorizonReadTimings]:
    """Read one horizon tile and return separate file/decompression timings."""
    if output is not None:
        if (
            output.dtype != np.float32
            or output.shape
            != (PATCH_SIZE, PATCH_SIZE, AZIMUTH_COUNT)
            or not output.flags.c_contiguous
            or not output.flags.writeable
        ):
            raise ValueError(
                "output must be a writable contiguous float32 (128, 128, 1440) array"
            )
        flat_output = output.reshape(PIXEL_COUNT, AZIMUTH_COUNT)
    else:
        flat_output = None
    candidate = Path(path)
    suffix = candidate.suffix.lower()
    read_started = time.perf_counter()
    if suffix == ".bin":
        try:
            size = candidate.stat().st_size
            if size not in (RAW_FILE_BYTES, RAW_FILE_BYTES + 28):
                raise ValueError("uncompressed horizon file size is invalid")
            with candidate.open("rb") as handle:
                payload = handle.read(RAW_FILE_BYTES)
        except OSError as exc:
            raise ValueError(f"unable to read horizon tile: {candidate}") from exc
        file_read_seconds = time.perf_counter() - read_started
        decode_started = time.perf_counter()
        source = np.frombuffer(payload, dtype="<f4", count=TOTAL_SAMPLES)
        if flat_output is None:
            values = source.copy()
        else:
            np.copyto(flat_output.reshape(-1), source)
            values = flat_output
    elif suffix == ".cbin":
        try:
            payload = _read_cbin_payload(candidate)
        except OSError as exc:
            raise ValueError(f"unable to read horizon tile: {candidate}") from exc
        file_read_seconds = time.perf_counter() - read_started
        decode_started = time.perf_counter()
        values = _decode_compressed_payload(payload, flat_output, name=candidate.name)
    else:
        raise ValueError("horizon tile must have a .bin or .cbin extension")
    if suffix == ".bin":
        # Raw tiles store -inf for rays that met no terrain. Products interpolate
        # between azimuth bins, and -inf - (-inf) is NaN, which made such pixels
        # dark (review finding H-D). Apply the compressed format's -50 degree
        # floor so raw and compressed tiles decode alike; NaN (a corrupt tile)
        # is left for the product validation to reject.
        np.maximum(values, np.float32(HORIZON_FLOOR_DEG), out=values)
        # NaN is never a legal horizon value (the writer refuses it), so a raw
        # tile containing one is corrupt. Compressed tiles cannot encode NaN.
        if np.isnan(values).any():
            raise ValueError(f"horizon tile contains NaN values: {candidate}")
    decompression_seconds = time.perf_counter() - decode_started
    result = values.reshape(PATCH_SIZE, PATCH_SIZE, AZIMUTH_COUNT)
    return result, HorizonReadTimings(
        file_read_seconds=file_read_seconds,
        decompression_seconds=decompression_seconds,
    )


def read_horizon_tile(path: str | Path) -> npt.NDArray[np.float32]:
    """Read one complete production horizon tile as ``float32[y, x, azimuth]``."""
    values, _timings = read_horizon_tile_with_timings(path)
    return values


@dataclass(frozen=True, slots=True)
class HorizonTileEntry:
    """Metadata for one horizon tile discovered by a directory walk."""

    tile_y: int
    tile_x: int
    path: Path
    size_bytes: int
    mtime_ns: int


class HorizonTileStore:
    """Private Python equivalent of the production C# ``HorizonTileStore``."""

    def __init__(self, root_directory: str | Path, *, read_legacy_flat_files: bool = True):
        self.root = Path(root_directory)
        if not str(self.root):
            raise ValueError("horizon root directory must be provided")
        self.read_legacy_flat_files = bool(read_legacy_flat_files)

    @staticmethod
    def _elevation_decimeters(observer_elevation_m: float) -> int:
        # int() truncates toward zero, matching the C# float-to-int cast.
        value = int(float(observer_elevation_m) * 10.0)
        if not 0 <= value <= 999:
            raise ValueError("observer elevation must fit the D3 filename field")
        return value

    @staticmethod
    def _coordinate(value: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 99999:
            raise ValueError("horizon tile coordinates must fit the D5 filename field")
        return value

    def build_file_name(
        self, tile_y: int, tile_x: int, observer_elevation_m: float, *, compress: bool
    ) -> str:
        y = self._coordinate(tile_y)
        x = self._coordinate(tile_x)
        elevation = self._elevation_decimeters(observer_elevation_m)
        extension = ".cbin" if compress else ".bin"
        return f"horizon_{y:05d}_{x:05d}_{elevation:03d}{extension}"

    def build_path(
        self, tile_y: int, tile_x: int, observer_elevation_m: float, *, compress: bool
    ) -> Path:
        name = self.build_file_name(
            tile_y, tile_x, observer_elevation_m, compress=compress
        )
        return self.root / f"{tile_y:05d}" / name

    def candidate_paths(
        self, tile_y: int, tile_x: int, observer_elevation_m: float
    ) -> tuple[Path, ...]:
        compressed = self.build_file_name(
            tile_y, tile_x, observer_elevation_m, compress=True
        )
        raw = self.build_file_name(tile_y, tile_x, observer_elevation_m, compress=False)
        candidates = [self.root / f"{tile_y:05d}" / compressed, self.root / f"{tile_y:05d}" / raw]
        if self.read_legacy_flat_files:
            candidates.extend((self.root / compressed, self.root / raw))
        return tuple(candidates)

    @staticmethod
    def is_complete(path: str | Path) -> bool:
        candidate = Path(path)
        try:
            if candidate.suffix.lower() == ".bin":
                # The second size is the legacy payload plus seven metadata floats.
                return candidate.stat().st_size in (RAW_FILE_BYTES, RAW_FILE_BYTES + 28)
            if candidate.suffix.lower() != ".cbin":
                return False
            payload = _read_cbin_payload(candidate)
            version, offset, row_offsets = _cbin_payload_layout(payload, candidate.name)
            _get_cbin_decoder()(payload, offset, version, row_offsets, None)
            return True
        except (OSError, ValueError):
            return False

    def find_existing_path(
        self,
        tile_y: int,
        tile_x: int,
        observer_elevation_m: float,
        *,
        require_complete: bool = True,
    ) -> Path | None:
        for path in self.candidate_paths(tile_y, tile_x, observer_elevation_m):
            if path.is_file() and (not require_complete or self.is_complete(path)):
                return path
        return None

    def inventory_tiles(
        self, observer_elevation_m: float
    ) -> dict[tuple[int, int], HorizonTileEntry]:
        """Enumerate existing horizon tiles with their file metadata.

        Builds the inventory from directory listings rather than per-tile
        ``stat`` probes, so callers that touch every horizon tile (resume
        skips, product inventories, and similar whole-dataset passes) stay
        cheap on latency-sensitive filesystems such as Ceph.  Only files whose
        elevation field matches ``observer_elevation_m`` are returned, and
        structural completeness is not validated here; callers that must
        distinguish complete from corrupt tiles should inspect them separately.

        Precedence mirrors :meth:`find_existing_path`: partitioned tiles win
        over legacy flat files, and compressed ``.cbin`` wins over raw
        ``.bin``.
        """
        elevation = self._elevation_decimeters(observer_elevation_m)
        inventory: dict[tuple[int, int], HorizonTileEntry] = {}
        best_priority: dict[tuple[int, int], int] = {}

        def consider(name: str, base: Path, legacy: bool) -> None:
            match = _TILE_FILE_PATTERN.match(name)
            if match is None or int(match.group(3)) != elevation:
                return
            key = (int(match.group(1)), int(match.group(2)))
            priority = (2 if legacy else 0) + (1 if match.group(4) == "bin" else 0)
            if key in best_priority and best_priority[key] <= priority:
                return
            path = base / name
            try:
                stat = path.stat()
            except OSError:
                return
            best_priority[key] = priority
            inventory[key] = HorizonTileEntry(
                key[0], key[1], path, stat.st_size, stat.st_mtime_ns
            )

        try:
            root_entries = os.scandir(self.root)
        except OSError:
            return inventory
        with root_entries:
            legacy_names: list[str] = []
            subdirectories: list[str] = []
            for entry in root_entries:
                name = entry.name
                if self.read_legacy_flat_files and _TILE_FILE_PATTERN.match(name):
                    legacy_names.append(name)
                elif _TILE_DIRECTORY_PATTERN.match(name):
                    subdirectories.append(name)
        for name in legacy_names:
            consider(name, self.root, legacy=True)
        for directory in subdirectories:
            base = self.root / directory
            try:
                with os.scandir(base) as entries:
                    for entry in entries:
                        consider(entry.name, base, legacy=False)
            except OSError:
                continue
        return inventory

    def remove_stale_staging_files(self, older_than_seconds: float) -> int:
        """Delete staging files left by killed writers; return the count.

        A writer holds its staging file for seconds, so only files whose
        modification time is older than ``older_than_seconds`` are removed;
        a concurrent writer's live staging file is never touched.
        """
        cutoff = time.time() - older_than_seconds
        removed = 0
        directories = [self.root]
        try:
            with os.scandir(self.root) as entries:
                directories += [
                    self.root / entry.name
                    for entry in entries
                    if _TILE_DIRECTORY_PATTERN.match(entry.name)
                ]
        except OSError:
            return 0
        for directory in directories:
            try:
                with os.scandir(directory) as entries:
                    candidates = [
                        entry
                        for entry in entries
                        if _STAGING_FILE_PATTERN.match(entry.name)
                    ]
            except OSError:
                continue
            for entry in candidates:
                try:
                    if entry.stat().st_mtime < cutoff:
                        os.unlink(entry.path)
                        removed += 1
                except FileNotFoundError:
                    continue
        return removed

    def list_existing_tiles(
        self, observer_elevation_m: float
    ) -> set[tuple[int, int]]:
        """Return ``(tile_y, tile_x)`` coordinates for existing horizon files.

        Delegates to :meth:`inventory_tiles` and returns only the coordinates.
        Structural completeness is not validated here.
        """
        return set(self.inventory_tiles(observer_elevation_m))

    def read(
        self, tile_y: int, tile_x: int, observer_elevation_m: float
    ) -> npt.NDArray[np.float32] | None:
        """Read the preferred complete tile, or return ``None`` when absent."""
        path = self.find_existing_path(tile_y, tile_x, observer_elevation_m)
        return None if path is None else read_horizon_tile(path)

    def write(
        self,
        tile_y: int,
        tile_x: int,
        observer_elevation_m: float,
        degrees: npt.ArrayLike,
        *,
        compress: bool,
        valid_width: int = PATCH_SIZE,
        valid_height: int = PATCH_SIZE,
    ) -> Path:
        final_path = self.build_path(
            tile_y, tile_x, observer_elevation_m, compress=compress
        )
        final_path.parent.mkdir(parents=True, exist_ok=True)
        extension = ".cbin" if compress else ".bin"
        staging = final_path.parent / (
            f"{final_path.stem}.{uuid4().hex}.tmp{extension}"
        )
        normalized = _normalize_tile(
            degrees, valid_width=valid_width, valid_height=valid_height
        )
        try:
            with staging.open("wb", buffering=1024 * 1024) as handle:
                if compress:
                    _write_compressed(handle, normalized)
                else:
                    _write_uncompressed(handle, normalized)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(staging, final_path)
        except BaseException:
            try:
                staging.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        # Remove the tile's other-format copy only after the new one is
        # published; readers prefer .cbin, so a stale .cbin would shadow a
        # fresh .bin.
        self.build_path(
            tile_y, tile_x, observer_elevation_m, compress=not compress
        ).unlink(missing_ok=True)
        return final_path


def unreadable_tile_error(
    store: HorizonTileStore,
    tile_y: int,
    tile_x: int,
    observer_elevation_m: float,
    error: BaseException,
) -> HorizonFormatError:
    """Structured error for a horizon tile that exists but cannot be used.

    Product pipelines treat a missing tile as an invalid patch; an existing
    tile that cannot be found unambiguously, read, or decoded is an error,
    not a hole in the product.
    """
    try:
        path = store.find_existing_path(
            tile_y, tile_x, observer_elevation_m, require_complete=False
        )
    except (OSError, ValueError):
        path = None
    return HorizonFormatError(
        "A horizon tile exists but cannot be read.",
        code="horizon_tile_unreadable",
        details={
            "tile_y": int(tile_y),
            "tile_x": int(tile_x),
            "observer_elevation_m": float(observer_elevation_m),
            "path": None if path is None else str(path),
            "error": str(error),
        },
    )


def read_patch_horizons(
    store: HorizonTileStore,
    tile_y: int,
    tile_x: int,
    observer_elevation_m: float,
) -> npt.NDArray[np.float32] | None:
    """Horizons for one product patch, or ``None`` when no tile file exists.

    Any existing tile file is read, complete or not, so a truncated, corrupt,
    or NaN-bearing tile raises :class:`HorizonFormatError` (code
    ``horizon_tile_unreadable``) instead of becoming an invalid patch.
    """
    try:
        path = store.find_existing_path(
            tile_y, tile_x, observer_elevation_m, require_complete=False
        )
        return None if path is None else read_horizon_tile(path)
    except (OSError, ValueError) as exc:
        raise unreadable_tile_error(
            store, tile_y, tile_x, observer_elevation_m, exc
        ) from exc

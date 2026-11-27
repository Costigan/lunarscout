from __future__ import annotations

from io import BytesIO, StringIO
from pathlib import Path
import struct
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from lunarscout._numba_horizon import file_format
from lunarscout._numba_horizon.file_format import (
    AZIMUTH_COUNT,
    HorizonTileStore,
    PIXEL_COUNT,
    RAW_FILE_BYTES,
    _encode_horizons,
    _encode_horizons_python,
    read_horizon_tile,
    read_horizon_tile_with_timings,
)
from lunarscout._numba_horizon.pipeline import (
    HorizonPipelineCancelled,
    enumerate_patches,
    partition_patches,
    run_bounded_pipeline,
)
from lunarscout.errors import HorizonFormatError
from lunarscout.scenario import Scenario


class _FakeStore:
    def __init__(self, existing: set[tuple[int, int]] | None = None) -> None:
        self.existing = existing or set()
        self.writes: list[tuple[int, int, int, int]] = []

    def find_existing_path(self, tile_y, tile_x, _observer):
        if (tile_y, tile_x) in self.existing:
            return Path(f"horizon_{tile_y}_{tile_x}.bin")
        return None

    def list_existing_tiles(self, _observer):
        return set(self.existing)

    def write(
        self,
        tile_y,
        tile_x,
        _observer,
        _degrees,
        *,
        compress,
        valid_width,
        valid_height,
    ):
        self.writes.append((tile_y, tile_x, valid_width, valid_height))
        suffix = ".cbin" if compress else ".bin"
        return Path(f"horizon_{tile_y:05d}_{tile_x:05d}_000{suffix}")


def test_patch_enumeration_matches_csharp_for_aligned_dem() -> None:
    patches = enumerate_patches(256, 128)

    assert [(item.index, item.tile_x, item.tile_y) for item in patches] == [
        (0, 0, 0),
        (1, 128, 0),
    ]
    assert all((item.width, item.height) == (128, 128) for item in patches)


def test_patch_enumeration_retains_partial_right_and_bottom_edges() -> None:
    patches = enumerate_patches(300, 257)

    assert len(patches) == 9
    assert [(item.tile_x, item.width) for item in patches[:3]] == [
        (0, 128),
        (128, 128),
        (256, 44),
    ]
    assert [(item.tile_y, item.height) for item in patches[::3]] == [
        (0, 128),
        (128, 128),
        (256, 1),
    ]
    with pytest.raises(ValueError, match="even multiples"):
        enumerate_patches(300, 257, include_partial_edges=False)


def test_partition_patches_splits_into_disjoint_covering_shares() -> None:
    patches = enumerate_patches(128 * 4, 128)  # indices 0..3

    shares = [
        partition_patches(patches, offset=offset, stride=4) for offset in range(4)
    ]

    assert [p.index for p in shares[0]] == [0]
    assert [p.index for p in shares[1]] == [1]
    assert [p.index for p in shares[2]] == [2]
    assert [p.index for p in shares[3]] == [3]

    assigned = [p.index for share in shares for p in share]
    assert sorted(assigned) == [0, 1, 2, 3]
    assert len(assigned) == len(set(assigned))


def test_partition_patches_strided_over_larger_batch() -> None:
    patches = enumerate_patches(128 * 10, 128)  # indices 0..9

    share = partition_patches(patches, offset=1, stride=3)

    assert [p.index for p in share] == [1, 4, 7]


def test_partition_patches_default_stride_is_identity() -> None:
    patches = enumerate_patches(128 * 3, 128)

    assert partition_patches(patches, offset=0, stride=1) == patches


def test_partition_patches_validates_offset_and_stride() -> None:
    patches = enumerate_patches(128 * 4, 128)

    with pytest.raises(ValueError, match="positive integer"):
        partition_patches(patches, offset=0, stride=0)
    with pytest.raises(ValueError, match="offset in"):
        partition_patches(patches, offset=4, stride=4)
    with pytest.raises(ValueError, match="offset in"):
        partition_patches(patches, offset=-1, stride=4)


def test_list_existing_tiles_uses_directory_listing(tmp_path: Path) -> None:
    store = HorizonTileStore(tmp_path)

    assert store.list_existing_tiles(0.0) == set()

    store.write(
        0, 0, 0.0, np.zeros((1, AZIMUTH_COUNT), dtype=np.float32),
        compress=True, valid_width=1, valid_height=1,
    )
    store.write(
        128, 256, 0.0, np.zeros((1, AZIMUTH_COUNT), dtype=np.float32),
        compress=False, valid_width=1, valid_height=1,
    )
    store.write(
        0, 128, 0.5, np.zeros((1, AZIMUTH_COUNT), dtype=np.float32),
        compress=True, valid_width=1, valid_height=1,
    )
    legacy = tmp_path / store.build_file_name(512, 0, 0.0, compress=True)
    legacy.write_bytes(b"\0")

    assert store.list_existing_tiles(0.0) == {(0, 0), (128, 256), (512, 0)}
    assert store.list_existing_tiles(0.5) == {(0, 128)}
    assert store.list_existing_tiles(1.0) == set()


def test_list_existing_tiles_ignores_staging_and_unrelated_files(tmp_path: Path) -> None:
    store = HorizonTileStore(tmp_path)
    (tmp_path / "00000").mkdir()
    (tmp_path / "00000" / "horizon_00000_00000_000.abcd1234.tmp.cbin").write_bytes(b"partial")
    (tmp_path / "00000" / "notes.txt").write_bytes(b"x")

    assert store.list_existing_tiles(0.0) == set()


def test_list_existing_tiles_includes_incomplete_files(tmp_path: Path) -> None:
    store = HorizonTileStore(tmp_path)
    (tmp_path / "00000").mkdir()
    (tmp_path / "00000" / "horizon_00000_00000_000.cbin").write_bytes(b"incomplete")

    assert store.list_existing_tiles(0.0) == {(0, 0)}


def test_inventory_tiles_returns_file_metadata(tmp_path: Path) -> None:
    store = HorizonTileStore(tmp_path)
    path = store.write(
        0, 0, 0.0, np.zeros((1, AZIMUTH_COUNT), dtype=np.float32),
        compress=True, valid_width=1, valid_height=1,
    )

    inventory = store.inventory_tiles(0.0)

    assert set(inventory) == {(0, 0)}
    entry = inventory[(0, 0)]
    assert entry.tile_y == 0
    assert entry.tile_x == 0
    assert entry.path == path
    assert entry.size_bytes == path.stat().st_size
    assert entry.mtime_ns == path.stat().st_mtime_ns


def test_inventory_tiles_applies_find_existing_path_precedence(
    tmp_path: Path,
) -> None:
    store = HorizonTileStore(tmp_path)
    subdir = tmp_path / "00128"
    subdir.mkdir()
    legacy_cbin = tmp_path / "horizon_00128_00256_000.cbin"
    partitioned_cbin = subdir / "horizon_00128_00256_000.cbin"
    partitioned_bin = subdir / "horizon_00128_00256_000.bin"
    legacy_cbin.write_bytes(b"legacy")
    partitioned_cbin.write_bytes(b"partitioned-cbin")
    partitioned_bin.write_bytes(b"partitioned-bin")

    inventory = store.inventory_tiles(0.0)

    assert set(inventory) == {(128, 256)}
    assert inventory[(128, 256)].path == partitioned_cbin
    assert store.find_existing_path(128, 256, 0.0, require_complete=False) == partitioned_cbin


def test_inventory_tiles_filters_by_elevation_and_ignores_junk(
    tmp_path: Path,
) -> None:
    store = HorizonTileStore(tmp_path)
    (tmp_path / "00000").mkdir()
    (tmp_path / "00000" / "horizon_00000_00000_000.cbin").write_bytes(b"elev0")
    (tmp_path / "00000" / "horizon_00000_00000_005.cbin").write_bytes(b"elev5")
    (tmp_path / "00000" / "horizon_00000_00000_000.abcd1234.tmp.cbin").write_bytes(b"tmp")

    assert set(store.inventory_tiles(0.0)) == {(0, 0)}
    assert set(store.inventory_tiles(0.5)) == {(0, 0)}
    assert set(store.inventory_tiles(1.0)) == set()



def test_store_uses_csharp_naming_precedence_and_structural_completion(tmp_path: Path) -> None:
    store = HorizonTileStore(tmp_path)
    partitioned_raw = store.build_path(128, 256, 0.59, compress=False)
    legacy_compressed = tmp_path / store.build_file_name(128, 256, 0.59, compress=True)
    partitioned_raw.parent.mkdir(parents=True)
    partitioned_raw.write_bytes(b"incomplete")
    legacy_compressed.write_bytes(b"incomplete")

    assert partitioned_raw.name == "horizon_00128_00256_005.bin"
    assert store.find_existing_path(128, 256, 0.59) is None
    assert store.find_existing_path(128, 256, 0.59, require_complete=False) == partitioned_raw

    partitioned_raw.write_bytes(b"\0" * RAW_FILE_BYTES)
    assert store.find_existing_path(128, 256, 0.59) == partitioned_raw


def test_numba_compressor_matches_reference_payload() -> None:
    values = np.linspace(-60.0, 60.0, AZIMUTH_COUNT, dtype=np.float32)[None, :]
    compiled, compiled_lengths = _encode_horizons(values)
    reference, reference_lengths = _encode_horizons_python(values)
    length = int(reference_lengths[0])

    np.testing.assert_array_equal(compiled_lengths, reference_lengths)
    np.testing.assert_array_equal(compiled[0, :length], reference[0, :length])


def test_staged_write_preserves_existing_file_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = HorizonTileStore(tmp_path)
    final_path = store.build_path(0, 0, 0.0, compress=False)
    final_path.parent.mkdir(parents=True)
    final_path.write_bytes(b"completed product")

    def fail_after_partial_write(handle, _degrees):
        handle.write(b"partial")
        raise OSError("simulated disk failure")

    monkeypatch.setattr(file_format, "_write_uncompressed", fail_after_partial_write)
    with pytest.raises(OSError, match="simulated disk failure"):
        store.write(
            0,
            0,
            0.0,
            np.zeros((1, AZIMUTH_COUNT), dtype=np.float32),
            compress=False,
            valid_width=1,
            valid_height=1,
        )

    assert final_path.read_bytes() == b"completed product"
    assert list(final_path.parent.glob("*.tmp.bin")) == []


@pytest.mark.parametrize("first_compress", [True, False])
def test_rewrite_in_other_format_removes_stale_sibling(
    tmp_path: Path, first_compress: bool
) -> None:
    store = HorizonTileStore(tmp_path)
    old = np.full((PIXEL_COUNT, AZIMUTH_COUNT), 5.0, dtype=np.float32)
    new = np.full((PIXEL_COUNT, AZIMUTH_COUNT), 20.0, dtype=np.float32)
    old_path = store.write(0, 0, 0.0, old, compress=first_compress)

    new_path = store.write(0, 0, 0.0, new, compress=not first_compress)

    assert not old_path.exists()
    assert store.find_existing_path(0, 0, 0.0) == new_path
    np.testing.assert_allclose(read_horizon_tile(new_path), 20.0, atol=1e-3)


def test_failed_rewrite_in_other_format_keeps_existing_sibling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = HorizonTileStore(tmp_path)
    degrees = np.full((PIXEL_COUNT, AZIMUTH_COUNT), 5.0, dtype=np.float32)
    existing = store.write(0, 0, 0.0, degrees, compress=True)

    def fail(_handle, _degrees):
        raise OSError("simulated disk failure")

    monkeypatch.setattr(file_format, "_write_uncompressed", fail)
    with pytest.raises(OSError, match="simulated disk failure"):
        store.write(0, 0, 0.0, degrees, compress=False)

    assert store.find_existing_path(0, 0, 0.0) == existing


def test_uncompressed_partial_tile_is_readable_and_padded(tmp_path: Path) -> None:
    store = HorizonTileStore(tmp_path)
    degrees = np.full((PIXEL_COUNT, AZIMUTH_COUNT), 99.0, dtype=np.float32)
    degrees[0] = 1.25
    degrees[1] = 2.5
    path = store.write(
        0, 0, 0.0, degrees, compress=False, valid_width=2, valid_height=1
    )

    assert path.stat().st_size == RAW_FILE_BYTES
    assert store.is_complete(path)
    with path.open("rb") as handle:
        np.testing.assert_array_equal(
            Scenario.horizon_from_open_file(handle, 1, 0), degrees[1]
        )
        np.testing.assert_array_equal(
            Scenario.horizon_from_open_file(handle, 2, 0),
            np.full(AZIMUTH_COUNT, -50.0, dtype=np.float32),
        )


def test_compressed_tile_is_readable_by_existing_scenario_reader(tmp_path: Path) -> None:
    store = HorizonTileStore(tmp_path)
    degrees = np.full((1, AZIMUTH_COUNT), 5.9, dtype=np.float32)
    path = store.write(
        0, 0, 0.0, degrees, compress=True, valid_width=1, valid_height=1
    )

    assert store.is_complete(path)
    assert path.stat().st_size < RAW_FILE_BYTES
    with path.open("rb") as handle:
        actual = Scenario.horizon_from_open_file(handle, 0, 0)
    np.testing.assert_allclose(actual, degrees[0], atol=0.002)


def test_versioned_tile_roundtrips_maximum_size_escape_block(tmp_path: Path) -> None:
    store = HorizonTileStore(tmp_path)
    degrees = np.zeros((2, AZIMUTH_COUNT), dtype=np.float32)
    degrees[1, ::2] = 50.0
    degrees[1, 1::2] = -50.0
    path = store.write(0, 0, 0.0, degrees, compress=True, valid_width=2, valid_height=1)
    assert store.is_complete(path)
    with path.open("rb") as handle:
        assert handle.read(8) == b"LCBN\x03\x00\x08\x02"
        offsets = struct.unpack("<128I", handle.read(512))
        assert offsets[0] == 520
        assert offsets[1] == 520 + 127 * (AZIMUTH_COUNT + 3) + 4321
        first_length = int.from_bytes(handle.read(2), "little")
        handle.seek(first_length, 1)
        assert int.from_bytes(handle.read(2), "little") == 4319
        assert handle.read(8) == b"\x7f\xff\x3f\x80\x01\x3f\x7f\xff"
        spot = Scenario.horizon_from_open_file(handle, 1, 0)
    np.testing.assert_array_equal(spot, degrees[1])
    np.testing.assert_array_equal(read_horizon_tile(path)[0, 1], spot)


def test_scenario_seeks_over_earlier_compressed_blocks():
    length = AZIMUTH_COUNT + 1
    prefix = struct.pack("<H", length)

    class CountingFile(BytesIO):
        name = "test.cbin"

        def __init__(self, data):
            super().__init__(data)
            self.reads = []

        def read(self, n=-1):
            self.reads.append((self.tell(), n))
            return super().read(n)

    header = b"LCBN\x02\x00\x0a\x00xy"
    handle = CountingFile(header + (prefix + bytes(length)) * 2)
    np.testing.assert_array_equal(Scenario.horizon_from_open_file(handle, 1, 0), 0.)
    assert handle.reads == [(0, 8), (10, 2), (12 + length, 2), (14 + length, length)]


def test_legacy_short_delta_with_escape_byte_stays_a_delta(tmp_path: Path) -> None:
    block = b"\x00\x00\x3f" + bytes(AZIMUTH_COUNT - 2)
    path = tmp_path / "horizon_00128_00256_000.cbin"
    path.write_bytes((struct.pack("<H", len(block)) + block) * PIXEL_COUNT)
    assert HorizonTileStore.is_complete(path)
    tile = read_horizon_tile(path)
    with path.open("rb") as handle:
        spot = Scenario.horizon_from_open_file(handle, 127, 127)
    np.testing.assert_array_equal(tile[127, 127], spot)
    assert spot[0] == 0.0
    assert spot[1] == pytest.approx(63 * 50 / 32767)


@pytest.mark.parametrize(("contents", "message"), [
    (b"LCBN\x02", "header is truncated"),
    (b"LCBN\x04\x00\x08\x00", "unsupported compressed horizon version 4"),
    (b"LCBN\x02\x00\x07\x00", "header length is invalid"),
    (b"LCBN\x03\x00\x08\x00", "header length is invalid"),
    (b"LCBN\x03\x00\x08\x02", "row index is truncated"),
    (b"LCBN\x02\x00\x08\x00\x04\x00\x00\x00\x3f\x7f", "inside an absolute angle escape"),
])
def test_malformed_versioned_cbin_rejected_by_both_readers_and_store(tmp_path, contents, message):
    path = tmp_path / "broken.cbin"
    path.write_bytes(contents)
    assert not HorizonTileStore.is_complete(path)
    with pytest.raises(ValueError, match=message):
        read_horizon_tile(path)
    with path.open("rb") as handle, pytest.raises(HorizonFormatError, match=message):
        Scenario.horizon_from_open_file(handle, 0, 0)


def test_v3_scenario_reads_only_selected_row_and_validates_row_boundaries(tmp_path):
    store = HorizonTileStore(tmp_path)
    degrees = np.repeat(np.linspace(-15, 15, 128, dtype=np.float32), AZIMUTH_COUNT).reshape(128, -1)
    path = store.write(0, 0, 0.0, degrees, compress=True, valid_width=1, valid_height=128)
    full = read_horizon_tile(path)
    with path.open("rb") as handle:
        handle.seek(8 + 124 * 4)
        row_offset = int.from_bytes(handle.read(4), "little")
        reads = []

        def read(size):
            reads.append((handle.tell(), size))
            return handle.read(size)

        tracked = SimpleNamespace(name=handle.name, seek=handle.seek, tell=handle.tell, read=read)
        np.testing.assert_array_equal(Scenario.horizon_from_open_file(tracked, 0, 124), full[124, 0])
        assert reads == [(0, 8), (8, 512), (row_offset, 2), (row_offset + 2, AZIMUTH_COUNT + 1)]
        assert handle.tell() == row_offset + AZIMUTH_COUNT + 3
    with path.open("r+b") as handle:
        handle.seek(8 + 124 * 4)
        handle.write(struct.pack("<I", row_offset + 1))
    assert not store.is_complete(path)
    with pytest.raises(ValueError, match="row offset does not match"):
        read_horizon_tile(path)
    with path.open("rb") as handle, pytest.raises(HorizonFormatError):
        Scenario.horizon_from_open_file(handle, 127, 123)


def test_headerless_cbin_recognition_requires_tile_filename(tmp_path):
    contents = struct.pack("<H", AZIMUTH_COUNT + 1) + bytes(AZIMUTH_COUNT + 1)
    path = tmp_path / "horizon_00128_00256_000.cbin"
    path.write_bytes(contents)
    with path.open("rb") as handle:
        np.testing.assert_array_equal(Scenario.horizon_from_open_file(handle, 0, 0), 0.)
    assert not HorizonTileStore.is_complete(path)
    wrong_name = tmp_path / "horizon_128_256_000.cbin"
    path.rename(wrong_name)
    with wrong_name.open("rb") as handle, pytest.raises(HorizonFormatError, match="legacy tile filename"):
        Scenario.horizon_from_open_file(handle, 0, 0)


@pytest.mark.parametrize("compress", [False, True])
def test_full_tile_reader_returns_fixed_pixel_major_cube(
    tmp_path: Path, compress: bool
) -> None:
    store = HorizonTileStore(tmp_path)
    degrees = np.stack(
        (
            np.linspace(-10.0, 10.0, AZIMUTH_COUNT, dtype=np.float32),
            np.linspace(5.0, -5.0, AZIMUTH_COUNT, dtype=np.float32),
        )
    )
    path = store.write(
        0,
        0,
        0.0,
        degrees,
        compress=compress,
        valid_width=2,
        valid_height=1,
    )

    actual = read_horizon_tile(path)

    assert actual.shape == (128, 128, AZIMUTH_COUNT)
    assert actual.dtype == np.float32
    tolerance = 0.002 if compress else 0.0
    np.testing.assert_allclose(actual[0, :2], degrees, atol=tolerance)
    np.testing.assert_allclose(actual[0, 2], -50.0, atol=tolerance)
    np.testing.assert_allclose(actual[1, 0], -50.0, atol=tolerance)
    np.testing.assert_allclose(store.read(0, 0, 0.0), actual)


@pytest.mark.parametrize("compress", [False, True])
def test_full_tile_reader_decodes_into_caller_owned_buffer(
    tmp_path: Path, compress: bool
) -> None:
    store = HorizonTileStore(tmp_path)
    path = store.write(
        0,
        0,
        0.0,
        np.zeros((1, AZIMUTH_COUNT), dtype=np.float32),
        compress=compress,
        valid_width=1,
        valid_height=1,
    )
    destination = np.full(
        (128, 128, AZIMUTH_COUNT), np.nan, dtype=np.float32
    )

    actual, timings = read_horizon_tile_with_timings(path, output=destination)

    assert np.shares_memory(actual, destination)
    assert timings.file_read_seconds >= 0.0
    assert timings.decompression_seconds >= 0.0
    assert actual[0, 0, 0] == pytest.approx(0.0, abs=0.002)
    assert actual[0, 1, 0] == pytest.approx(-50.0, abs=0.002)


def test_full_tile_reader_rejects_trailing_compressed_data(tmp_path: Path) -> None:
    store = HorizonTileStore(tmp_path)
    path = store.write(
        0,
        0,
        0.0,
        np.zeros((1, AZIMUTH_COUNT), dtype=np.float32),
        compress=True,
        valid_width=1,
        valid_height=1,
    )
    with path.open("ab") as handle:
        handle.write(b"trailing")

    with pytest.raises(ValueError, match="trailing bytes"):
        read_horizon_tile(path)


def test_bounded_pipeline_skips_complete_tiles_streams_and_flushes_progress() -> None:
    patches = enumerate_patches(384, 128)
    store = _FakeStore(existing={(0, 128)})
    prepared: list[int] = []
    progress = []
    stream = StringIO()

    def prepare(patch):
        prepared.append(patch.index)
        return patch.index

    def factory(worker_id):
        def process(_patch, payload):
            time.sleep(0.01)
            return np.asarray([[payload + worker_id]], dtype=np.float32)

        return process

    result = run_bounded_pipeline(
        patches,
        store=store,
        prepare_patch=prepare,
        processor_factory=factory,
        skip_existing=True,
        prepared_queue_capacity=1,
        worker_count=1,
        progress_callback=progress.append,
        progress_stream=stream,
    )

    assert prepared == [0, 2]
    assert result.skipped_patches == 1
    assert progress[0].message == (
        "found 1 existing horizon tiles, 2 patches to generate"
    )
    assert result.maximum_prepared_queue_depth <= 1
    assert len(result.producer_enqueue_wait_seconds) == 2
    assert len(result.consumer_dequeue_wait_seconds) == 2
    assert result.writer_enqueue_wait_seconds == ()
    assert store.writes == [(0, 0, 128, 128), (0, 256, 128, 128)]
    assert [item.stage for item in progress] == [
        "prepare_patches",
        "process_patches",
        "process_patches",
        "process_patches",
        "complete",
    ]
    assert progress[-2].file_name == "horizon_00000_00256_000.bin"
    assert stream.getvalue().endswith("Horizons generation complete.\n")


@pytest.mark.parametrize("writer_queue_capacity", [None, 1])
@pytest.mark.parametrize("with_stream", [False, True])
def test_pipeline_timing_output_uses_only_progress_stream(
    capsys, writer_queue_capacity, with_stream,
) -> None:
    stream = StringIO() if with_stream else None
    result = run_bounded_pipeline(
        enumerate_patches(1280, 128),
        store=_FakeStore(),
        prepare_patch=lambda patch: patch.index,
        processor_factory=lambda _worker: lambda _patch, payload: payload,
        writer_queue_capacity=writer_queue_capacity,
        progress_stream=stream,
    )
    assert len(result.output_paths) == 10
    assert capsys.readouterr().out == ""
    if stream is not None:
        lines = stream.getvalue().splitlines()
        timings = [line for line in lines if "mean completed-stage time" in line]
        assert len(timings) == 1
        assert timings[0].count("(n=10)") == 4


def test_pipeline_timing_averages_use_completed_stage_counts(monkeypatch) -> None:
    last_compute_started = threading.Event()
    timing_emitted = threading.Event()
    clock = threading.local()

    def perf_counter():
        clock.value = getattr(clock, "value", 0.0) + 1.0
        return clock.value

    monkeypatch.setattr(time, "perf_counter", perf_counter)

    class Stream(StringIO):
        def write(self, message):
            result = super().write(message)
            if "mean completed-stage time" in message:
                timing_emitted.set()
            return result

    class Store(_FakeStore):
        def write(self, *args, **kwargs):
            # Hold the first write until 11 computations have completed. The
            # twelfth computation waits for the diagnostic at the tenth write.
            assert last_compute_started.wait(timeout=5)
            return super().write(*args, **kwargs)

    def process(patch, payload):
        if patch.index == 11:
            last_compute_started.set()
            assert timing_emitted.wait(timeout=5)
        return payload

    stream = Stream()
    result = run_bounded_pipeline(
        enumerate_patches(1536, 128),
        store=Store(),
        prepare_patch=lambda patch: patch.index,
        processor_factory=lambda _worker: process,
        prepared_queue_capacity=12,
        writer_queue_capacity=12,
        progress_stream=stream,
    )
    assert len(result.output_paths) == 12
    assert (
        "horizons: mean completed-stage time | "
        "build=1.00s (n=12) compute=1.00s (n=11) "
        "finalize=1.00s (n=10) write=1.00s (n=10)\n"
    ) in stream.getvalue()
    assert result.preparation_seconds == 12.0
    assert result.compute_seconds == 12.0
    assert result.finalization_seconds == 12.0
    assert result.write_seconds == 12.0


def test_pipeline_separate_timing_stream_avoids_duplicate_progress(capsys) -> None:
    progress = []
    stream = StringIO()
    run_bounded_pipeline(
        enumerate_patches(1280, 128),
        store=_FakeStore(),
        prepare_patch=lambda patch: patch.index,
        processor_factory=lambda _worker: lambda _patch, payload: payload,
        progress_callback=progress.append,
        timing_stream=stream,
    )
    assert len([item for item in progress if item.processed_patches > 0]) == 11
    assert len(stream.getvalue().splitlines()) == 1
    assert stream.getvalue().startswith("horizons: mean completed-stage time")
    assert capsys.readouterr().out == ""


def test_pipeline_cancellation_after_compute_writes_no_incomplete_product() -> None:
    patch = enumerate_patches(128, 128)
    store = _FakeStore()
    cancelled = threading.Event()

    def factory(_worker_id):
        def process(_patch, _payload):
            cancelled.set()
            return np.zeros((1, 1), dtype=np.float32)

        return process

    with pytest.raises(HorizonPipelineCancelled):
        run_bounded_pipeline(
            patch,
            store=store,
            prepare_patch=lambda item: item.index,
            processor_factory=factory,
            cancellation_requested=cancelled.is_set,
        )

    assert store.writes == []


def test_bounded_writer_queue_finalizes_and_writes_off_compute_thread() -> None:
    patches = enumerate_patches(256, 128)
    store = _FakeStore()
    compute_threads = []
    finalize_threads = []

    def factory(_worker_id):
        def process(_patch, payload):
            compute_threads.append(threading.current_thread().name)
            return payload

        return process

    def finalize(_patch, payload):
        finalize_threads.append(threading.current_thread().name)
        return np.asarray([[payload]], dtype=np.float32)

    result = run_bounded_pipeline(
        patches,
        store=store,
        prepare_patch=lambda item: item.index,
        processor_factory=factory,
        finalize_patch=finalize,
        prepared_queue_capacity=1,
        writer_queue_capacity=1,
    )

    assert compute_threads == ["horizon-gpu-worker-0"] * 2
    assert finalize_threads == ["horizon-output-writer"] * 2
    assert result.maximum_writer_queue_depth <= 1
    assert len(result.writer_enqueue_wait_seconds) == 2
    assert len(result.writer_dequeue_wait_seconds) == 2
    assert len(result.output_paths) == 2


def test_pipeline_worker_failure_drains_bounded_queue_without_writing() -> None:
    patches = enumerate_patches(384, 128)
    store = _FakeStore()

    def factory(_worker_id):
        def process(_patch, _payload):
            raise RuntimeError("simulated CUDA failure")

        return process

    with pytest.raises(RuntimeError, match="simulated CUDA failure"):
        run_bounded_pipeline(
            patches,
            store=store,
            prepare_patch=lambda item: item.index,
            processor_factory=factory,
            prepared_queue_capacity=1,
        )

    assert store.writes == []


def test_pipeline_reports_later_worker_failures_as_notes() -> None:
    patches = enumerate_patches(256, 128)
    both_started = threading.Barrier(2)

    def factory(worker_id):
        def process(_patch, _payload):
            both_started.wait(timeout=5)
            if worker_id == 0:
                raise RuntimeError("illegal address")
            time.sleep(0.05)
            raise RuntimeError("context is poisoned")

        return process

    with pytest.raises(RuntimeError, match="illegal address") as raised:
        run_bounded_pipeline(
            patches,
            store=_FakeStore(),
            prepare_patch=lambda item: item.index,
            processor_factory=factory,
            prepared_queue_capacity=2,
            worker_count=2,
        )

    assert raised.value.__notes__ == [
        "Another pipeline thread also failed: RuntimeError: context is poisoned"
    ]


def test_pipeline_continues_past_patches_the_filter_accepts() -> None:
    patches = enumerate_patches(384, 128)
    store = _FakeStore()

    def factory(_worker_id):
        def process(patch, _payload):
            if patch.tile_x == 128:
                raise ValueError("bad terrain")
            return np.zeros((1, AZIMUTH_COUNT), dtype=np.float32)

        return process

    result = run_bounded_pipeline(
        patches,
        store=store,
        prepare_patch=lambda item: item.index,
        processor_factory=factory,
        finalize_patch=lambda _patch, computed: computed,
        patch_error_filter=lambda error: isinstance(error, ValueError),
    )

    assert [(patch.tile_x, str(error)) for patch, error in result.failed_patches] == [
        (128, "bad terrain")
    ]
    assert sorted(write[1] for write in store.writes) == [0, 256]


def test_pipeline_stops_on_errors_the_filter_rejects() -> None:
    def factory(_worker_id):
        def process(_patch, _payload):
            raise RuntimeError("illegal address")

        return process

    with pytest.raises(RuntimeError, match="illegal address"):
        run_bounded_pipeline(
            enumerate_patches(384, 128),
            store=_FakeStore(),
            prepare_patch=lambda item: item.index,
            processor_factory=factory,
            patch_error_filter=lambda error: isinstance(error, ValueError),
        )


def test_completeness_check_rejects_blocks_the_decoder_rejects(tmp_path: Path) -> None:
    path = tmp_path / "00000" / "horizon_00000_00000_000.cbin"
    path.parent.mkdir()
    # Every block is one byte long: structurally sized, but undecodable.
    path.write_bytes((b"\x01\x00" + b"\x00") * PIXEL_COUNT)

    assert not HorizonTileStore.is_complete(path)
    with pytest.raises(ValueError, match="block length is invalid"):
        read_horizon_tile(path)


def test_keyboard_interrupt_stops_pipeline_threads() -> None:
    import os
    import signal

    started = threading.Event()

    def factory(_worker_id):
        def process(_patch, _payload):
            started.set()
            time.sleep(0.05)
            return np.zeros((1, AZIMUTH_COUNT), dtype=np.float32)

        return process

    def interrupt_when_running() -> None:
        started.wait(timeout=5)
        # A real SIGINT, as from Ctrl-C, interrupts the main thread's join.
        os.kill(os.getpid(), signal.SIGINT)

    threading.Thread(target=interrupt_when_running, daemon=True).start()
    store = _FakeStore()
    with pytest.raises(KeyboardInterrupt):
        run_bounded_pipeline(
            enumerate_patches(128 * 40, 128),
            store=store,
            prepare_patch=lambda item: item.index,
            processor_factory=factory,
            finalize_patch=lambda _patch, computed: computed,
            worker_count=2,
        )

    assert not [t for t in threading.enumerate() if t.name.startswith("horizon-")]
    assert len(store.writes) < 40

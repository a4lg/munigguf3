"""
Tests GGUFFile.load() and the offset checker called inside it (complex cases).
"""

import io
from dataclasses import dataclass

import pytest

from munigguf3 import (
    GGUF_DEFAULT_ALIGNMENT,
    GGUF_MAGIC,
    GGUF_VERSION,
    GGMLQuantizationType,
    GGUFFile,
    GGUFString,
)

from ..llwriter import *
from ..stream import PreservedStreamPosition


@dataclass
class TensorOffsets:
    offset: int  # in blocks
    length: int  # in blocks


@pytest.mark.parametrize(
    'tensors, total_blocks',
    [
        pytest.param(
            [],
            0,
            id='NONE',
        ),
        pytest.param(
            [
                TensorOffsets(0, 0),
                TensorOffsets(0, 0),
            ],
            0,
            id='EMPTY_TENSORS_NO_DATA',
        ),
        pytest.param(
            [
                # 3 blocks are consumed from the head.
                TensorOffsets(0, 1),
                TensorOffsets(1, 1),
                TensorOffsets(2, 1),
            ],
            3,
            id='FWD',
        ),
        pytest.param(
            [
                # 3 blocks are consumed from the tail.
                TensorOffsets(2, 1),
                TensorOffsets(1, 1),
                TensorOffsets(0, 1),
            ],
            3,
            id='BWD',
        ),
        pytest.param(
            [
                # 3 blocks are consumed without making a temporary hole.
                TensorOffsets(0, 1),
                TensorOffsets(2, 1),
                TensorOffsets(1, 1),
            ],
            3,
            id='GRINDING_3_1',
        ),
        pytest.param(
            [
                # 3 blocks are consumed without making a temporary hole.
                TensorOffsets(2, 1),
                TensorOffsets(0, 1),
                TensorOffsets(1, 1),
            ],
            3,
            id='GRINDING_3_2',
        ),
        pytest.param(
            [
                # 3 blocks are consumed while making a temporary hole.
                TensorOffsets(1, 1),
                TensorOffsets(0, 1),
                TensorOffsets(2, 1),
            ],
            3,
            id='SPLITTING_3_1',
        ),
        pytest.param(
            [
                # 3 blocks are consumed while making a temporary hole.
                TensorOffsets(1, 1),
                TensorOffsets(2, 1),
                TensorOffsets(0, 1),
            ],
            3,
            id='SPLITTING_3_2',
        ),
        pytest.param(
            [
                # 7 blocks splitting the empty ranges.
                TensorOffsets(3, 1),  # empty: [0..=2], [4..=6]
                TensorOffsets(1, 1),  # empty: [0], [2], [4..=6]
                TensorOffsets(5, 1),  # empty: [0], [2], [4], [6]
                TensorOffsets(0, 1),
                TensorOffsets(2, 1),
                TensorOffsets(4, 1),
                TensorOffsets(6, 1),
            ],
            7,
            id='SPLITTING_7_1',
        ),
        pytest.param(
            [
                # 7 blocks splitting the empty ranges.
                TensorOffsets(3, 1),  # empty: [0..=2], [4..=6]
                TensorOffsets(1, 1),  # empty: [0], [2], [4..=6]
                TensorOffsets(5, 1),  # empty: [0], [2], [4], [6]
                TensorOffsets(6, 1),
                TensorOffsets(4, 1),
                TensorOffsets(2, 1),
                TensorOffsets(0, 1),
            ],
            7,
            id='SPLITTING_7_2',
        ),
        pytest.param(
            [
                # 7 blocks splitting the empty ranges.
                TensorOffsets(3, 1),  # empty: [0..=2], [4..=6]
                TensorOffsets(1, 1),  # empty: [0], [2], [4..=6]
                TensorOffsets(5, 1),  # empty: [0], [2], [4], [6]
                TensorOffsets(4, 1),
                TensorOffsets(6, 1),
                TensorOffsets(2, 1),
                TensorOffsets(0, 1),
            ],
            7,
            id='SPLITTING_7_3',
        ),
        pytest.param(
            [
                # 6 blocks splitting the empty ranges.
                TensorOffsets(1, 1),  # empty: [0], [2..=5]
                TensorOffsets(4, 1),  # empty: [0], [2..=3], [5]
                TensorOffsets(2, 1),
                TensorOffsets(3, 1),
                TensorOffsets(0, 1),
                TensorOffsets(5, 1),
            ],
            6,
            id='SPLITTING_6_1',
        ),
        pytest.param(
            [
                # 6 blocks splitting the empty ranges.
                TensorOffsets(1, 1),  # empty: [0], [2..=5]
                TensorOffsets(4, 1),  # empty: [0], [2..=3], [5]
                TensorOffsets(0, 1),
                TensorOffsets(5, 1),
                TensorOffsets(2, 1),
                TensorOffsets(3, 1),
            ],
            6,
            id='SPLITTING_6_2',
        ),
        pytest.param(
            [
                # 6 blocks splitting the empty ranges.
                TensorOffsets(1, 1),  # empty: [0], [2..=5]
                TensorOffsets(4, 1),  # empty: [0], [2..=3], [5]
                TensorOffsets(2, 2),
                TensorOffsets(0, 1),
                TensorOffsets(5, 1),
            ],
            6,
            id='SPLITTING_6_3',
        ),
        pytest.param(
            [
                # 6 blocks splitting the empty ranges.
                TensorOffsets(1, 1),  # empty: [0], [2..=5]
                TensorOffsets(4, 1),  # empty: [0], [2..=3], [5]
                TensorOffsets(0, 1),
                TensorOffsets(5, 1),
                TensorOffsets(2, 2),
            ],
            6,
            id='SPLITTING_6_4',
        ),
        pytest.param(
            [
                TensorOffsets(1, 0),  # Empty tensor inside a free range.
                TensorOffsets(0, 3),  # Consume the entire range.
                TensorOffsets(0, 0),  # Empty tensors remain valid after that.
                TensorOffsets(1, 0),
                TensorOffsets(3, 0),  # Exactly at EOF.
            ],
            3,
            id='EMPTY_TENSORS_BEFORE_AND_AFTER_FILL',
        ),
        pytest.param(
            [
                TensorOffsets(3, 2),
                TensorOffsets(12, 2),  # empty: [0..=2], [5..=11], [14..=15]
                TensorOffsets(8, 2),  # Split a range with neighbors on both sides.
                TensorOffsets(6, 2),  # Consume the tail of [5..=7].
                TensorOffsets(10, 1),  # Consume the head of [10..=11].
                TensorOffsets(11, 1),  # Remove an entire middle range.
                TensorOffsets(5, 1),
                TensorOffsets(14, 2),
                TensorOffsets(0, 3),
            ],
            16,
            id='SPLITTING_MIDDLE_RANGE',
        ),
    ],
)
def test_load_filled(tensors: list[TensorOffsets], total_blocks: int) -> None:
    # Write GGUF file with tensors (specified numbers and offsets)
    with PreservedStreamPosition(f := io.BytesIO()):
        f.write(GGUF_MAGIC)
        write_u32(f, GGUF_VERSION)
        write_u64(f, len(tensors))
        write_u64(f, 0)  # metadata_kv_count
        # Tensors
        for i, tensor in enumerate(tensors):
            GGUFString.serialize(f'tensor{i}', f)
            write_u32(f, 2)
            write_u64(f, GGUF_DEFAULT_ALIGNMENT)
            write_u64(f, tensor.length)
            write_u32(f, GGMLQuantizationType.I8)
            write_u64(f, GGUF_DEFAULT_ALIGNMENT * tensor.offset)
        # Padding and tensor data
        write_padding(f, GGUF_DEFAULT_ALIGNMENT)
        f.write(b'\0' * GGUF_DEFAULT_ALIGNMENT * total_blocks)

    gguf = GGUFFile.load(f)
    assert not gguf.orig_file_has_unused_data
    for i in range(len(tensors)):
        assert f'tensor{i}' in gguf.tensors


@pytest.mark.parametrize(
    'tensors, total_blocks',
    [
        pytest.param(
            [],
            1,
            id='NONE',
        ),
        pytest.param(
            [
                TensorOffsets(0, 1),
            ],
            2,
            id='HOLE_HEAD',
        ),
        pytest.param(
            [
                TensorOffsets(1, 1),
            ],
            2,
            id='HOLE_TAIL',
        ),
        pytest.param(
            [
                TensorOffsets(0, 1),
                TensorOffsets(2, 1),
            ],
            3,
            id='HOLE_MIDDLE',
        ),
        pytest.param(
            [
                TensorOffsets(2, 2),
            ],
            6,
            id='HOLES_BOTH_ENDS',
        ),
        pytest.param(
            [
                TensorOffsets(0, 2),
                TensorOffsets(7, 2),
                TensorOffsets(3, 2),  # Only internal holes remain: [2], [5..=6].
            ],
            9,
            id='MULTIPLE_INTERNAL_HOLES',
        ),
        pytest.param(
            [
                TensorOffsets(0, 0),
                TensorOffsets(1, 0),
                TensorOffsets(3, 0),
            ],
            3,
            id='EMPTY_TENSORS_ONLY',
        ),
        pytest.param(
            [
                TensorOffsets(2, 1),  # empty: [0..=1], [3..=4]
                TensorOffsets(1, 0),  # Inside a free range.
                TensorOffsets(0, 0),  # At the start of a free range.
                TensorOffsets(2, 0),  # At the end of a free range (used block).
                TensorOffsets(3, 0),  # At the start of the next free range.
                TensorOffsets(5, 0),  # Exactly at EOF.
            ],
            5,
            id='EMPTY_TENSORS_WITH_HOLES',
        ),
    ],
)
def test_load_with_holes(tensors: list[TensorOffsets], total_blocks: int) -> None:
    # Write GGUF file with tensors (specified numbers and offsets)
    with PreservedStreamPosition(f := io.BytesIO()):
        f.write(GGUF_MAGIC)
        write_u32(f, GGUF_VERSION)
        write_u64(f, len(tensors))
        write_u64(f, 0)  # metadata_kv_count
        # Tensors
        for i, tensor in enumerate(tensors):
            GGUFString.serialize(f'tensor{i}', f)
            write_u32(f, 2)
            write_u64(f, GGUF_DEFAULT_ALIGNMENT)
            write_u64(f, tensor.length)
            write_u32(f, GGMLQuantizationType.I8)
            write_u64(f, GGUF_DEFAULT_ALIGNMENT * tensor.offset)
        # Padding and tensor data
        write_padding(f, GGUF_DEFAULT_ALIGNMENT)
        f.write(b'\0' * GGUF_DEFAULT_ALIGNMENT * total_blocks)

    gguf = GGUFFile.load(f)
    assert gguf.orig_file_has_unused_data
    for i in range(len(tensors)):
        assert f'tensor{i}' in gguf.tensors


@pytest.mark.parametrize(
    'tensors, total_blocks',
    [
        pytest.param(
            [
                TensorOffsets(0, 2),
                TensorOffsets(1, 2),
            ],
            3,
            id='OVERLAY_FWD',
        ),
        pytest.param(
            [
                TensorOffsets(1, 2),
                TensorOffsets(0, 2),
            ],
            3,
            id='OVERLAP_BWD',
        ),
        pytest.param(
            [
                TensorOffsets(0, 3),
                TensorOffsets(0, 3),  # No free ranges remain before this tensor.
            ],
            3,
            id='DUPLICATE_FULL_RANGE',
        ),
        pytest.param(
            [
                TensorOffsets(1, 2),
                TensorOffsets(1, 2),
            ],
            4,
            id='DUPLICATE_WITH_HOLES',
        ),
        pytest.param(
            [
                TensorOffsets(1, 3),
                TensorOffsets(1, 1),
            ],
            5,
            id='SAME_START_SHORTER',
        ),
        pytest.param(
            [
                TensorOffsets(1, 1),
                TensorOffsets(1, 3),
            ],
            5,
            id='SAME_START_LONGER',
        ),
        pytest.param(
            [
                TensorOffsets(1, 3),
                TensorOffsets(3, 1),
            ],
            5,
            id='SAME_END_SHORTER',
        ),
        pytest.param(
            [
                TensorOffsets(3, 1),
                TensorOffsets(1, 3),
            ],
            5,
            id='SAME_END_LONGER',
        ),
        pytest.param(
            [
                TensorOffsets(1, 3),
                TensorOffsets(2, 1),
            ],
            5,
            id='STRICTLY_CONTAINED',
        ),
        pytest.param(
            [
                TensorOffsets(2, 1),
                TensorOffsets(1, 3),
            ],
            5,
            id='STRICTLY_ENCLOSING',
        ),
        pytest.param(
            [
                TensorOffsets(1, 1),
                TensorOffsets(3, 1),
                TensorOffsets(5, 1),  # empty: [0], [2], [4], [6]
                TensorOffsets(2, 3),  # Bridge two free ranges across used block 3.
            ],
            7,
            id='BRIDGE_INTERNAL_HOLES',
        ),
        pytest.param(
            [
                TensorOffsets(3, 1),
                TensorOffsets(1, 1),
                TensorOffsets(5, 1),  # empty: [0], [2], [4], [6]
                TensorOffsets(2, 1),  # Remove an entire middle free range.
                TensorOffsets(2, 1),  # That range must no longer be available.
            ],
            7,
            id='REUSE_REMOVED_MIDDLE_RANGE',
        ),
        pytest.param(
            [
                TensorOffsets(1, 2),
                TensorOffsets(1, 0),  # Empty tensors may share occupied blocks.
                TensorOffsets(2, 0),
                TensorOffsets(1, 1),  # A nonempty tensor may not.
            ],
            4,
            id='OVERLAP_AFTER_EMPTY_TENSORS',
        ),
    ],
)
def test_load_with_overlaps(tensors: list[TensorOffsets], total_blocks: int) -> None:
    # Write GGUF file with tensors (specified numbers and offsets)
    with PreservedStreamPosition(f := io.BytesIO()):
        f.write(GGUF_MAGIC)
        write_u32(f, GGUF_VERSION)
        write_u64(f, len(tensors))
        write_u64(f, 0)  # metadata_kv_count
        # Tensors
        for i, tensor in enumerate(tensors):
            GGUFString.serialize(f'tensor{i}', f)
            write_u32(f, 2)
            write_u64(f, GGUF_DEFAULT_ALIGNMENT)
            write_u64(f, tensor.length)
            write_u32(f, GGMLQuantizationType.I8)
            write_u64(f, GGUF_DEFAULT_ALIGNMENT * tensor.offset)
        # Padding and tensor data
        write_padding(f, GGUF_DEFAULT_ALIGNMENT)
        f.write(b'\0' * GGUF_DEFAULT_ALIGNMENT * total_blocks)

    with pytest.raises(
        ValueError, match=f'^tensor{len(tensors) - 1}: overlaps with another tensor$'
    ):
        _ = GGUFFile.load(f)

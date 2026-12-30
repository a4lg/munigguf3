"""
Tests GGUFFile.load() and the offset checker called inside it (simple cases).
"""

import io

import pytest

from munigguf3 import (
    GGUF_DEFAULT_ALIGNMENT,
    GGUF_HEADER_SIZE,
    GGUF_MAGIC,
    GGUF_VERSION,
    GGMLQuantizationType,
    GGUFFile,
    GGUFString,
)

from ..llwriter import *
from ..stream import PreservedStreamPosition


@pytest.mark.parametrize('unaligned', [True, False])
def test_load_unaligned(unaligned: bool) -> None:
    assert GGUF_DEFAULT_ALIGNMENT > 1

    ## Write GGUF file with two tensors
    with PreservedStreamPosition(f := io.BytesIO()):
        f.write(GGUF_MAGIC)
        write_u32(f, GGUF_VERSION)
        write_u64(f, 2)  # tensor_count
        write_u64(f, 0)  # metadata_kv_count
        assert f.tell() == GGUF_HEADER_SIZE
        # Tensor 1 (aligned)
        GGUFString.serialize('a', f)
        assert f.tell() == GGUF_HEADER_SIZE + (8 + 1)
        write_u32(f, 1)
        write_u64(f, 1)
        write_u32(f, GGMLQuantizationType.I8)
        write_u64(f, 0)
        # Tensor 2 (may not be aligned correctly)
        GGUFString.serialize('b', f)
        write_u32(f, 1)
        write_u64(f, 1)
        write_u32(f, GGMLQuantizationType.I8)
        write_u64(f, 1 if unaligned else GGUF_DEFAULT_ALIGNMENT)
        # Padding and tensor data
        write_padding(f, GGUF_DEFAULT_ALIGNMENT)
        f.write(b'\x01')
        write_padding(f, GGUF_DEFAULT_ALIGNMENT)
        f.write(b'\x02')

    if unaligned:
        # GGUF files with an unaligned offset must be rejected
        with pytest.raises(ValueError, match='^b: unaligned offset$'):
            _ = GGUFFile.load(f)
    else:
        gguf = GGUFFile.load(f)
        assert not gguf.orig_file_has_unused_data  # no unused data
        # Make sure that both tensors are correctly loaded
        assert 'a' in gguf.tensors
        assert 'b' in gguf.tensors
        assert gguf.tensors['a'].tensor_type is GGMLQuantizationType.I8
        assert gguf.tensors['b'].tensor_type is GGMLQuantizationType.I8
        gguf.tensors['a'].serialize_data(f := io.BytesIO())
        assert f.getvalue() == b'\x01'
        gguf.tensors['b'].serialize_data(f := io.BytesIO())
        assert f.getvalue() == b'\x02'


@pytest.mark.parametrize('trailing', [True, False])
def test_load_trailing_warning_0(trailing: bool) -> None:
    # See also: test_load_unaligned
    assert GGUF_DEFAULT_ALIGNMENT > 1

    ## Write GGUF file with two tensors
    with PreservedStreamPosition(f := io.BytesIO()):
        f.write(GGUF_MAGIC)
        write_u32(f, GGUF_VERSION)
        write_u64(f, 2)  # tensor_count
        write_u64(f, 0)  # metadata_kv_count
        assert f.tell() == GGUF_HEADER_SIZE
        # Tensor 1
        GGUFString.serialize('a', f)
        assert f.tell() == GGUF_HEADER_SIZE + (8 + 1)
        write_u32(f, 1)
        write_u64(f, 1)
        write_u32(f, GGMLQuantizationType.I8)
        write_u64(f, 0)
        # Tensor 2
        GGUFString.serialize('b', f)
        write_u32(f, 1)
        write_u64(f, 1)
        write_u32(f, GGMLQuantizationType.I8)
        write_u64(f, GGUF_DEFAULT_ALIGNMENT)
        # Padding and tensor data
        write_padding(f, GGUF_DEFAULT_ALIGNMENT)
        f.write(b'\x01')
        write_padding(f, GGUF_DEFAULT_ALIGNMENT)
        f.write(b'\x02')
        # Pad to the default alignment but nothing more.
        if trailing:
            write_padding(f, GGUF_DEFAULT_ALIGNMENT)

    # As long as "excess" bytes fits within the alignment,
    # it does not trigger orig_file_has_unused_data == True.
    gguf = GGUFFile.load(f)
    assert not gguf.orig_file_has_unused_data


@pytest.mark.parametrize('trailing', [True, False])
def test_load_trailing_warning_1(trailing: bool) -> None:
    assert GGUF_DEFAULT_ALIGNMENT > 1

    ## Write GGUF file with two tensors
    with PreservedStreamPosition(f := io.BytesIO()):
        f.write(GGUF_MAGIC)
        write_u32(f, GGUF_VERSION)
        write_u64(f, 2)  # tensor_count
        write_u64(f, 0)  # metadata_kv_count
        assert f.tell() == GGUF_HEADER_SIZE
        # Tensor 1
        GGUFString.serialize('a', f)
        assert f.tell() == GGUF_HEADER_SIZE + (8 + 1)
        write_u32(f, 1)
        write_u64(f, 1)
        write_u32(f, GGMLQuantizationType.I8)
        write_u64(f, 0)
        # Tensor 2
        GGUFString.serialize('b', f)
        write_u32(f, 1)
        write_u64(f, 1)
        write_u32(f, GGMLQuantizationType.I8)
        write_u64(f, GGUF_DEFAULT_ALIGNMENT)
        # Padding and tensor data
        write_padding(f, GGUF_DEFAULT_ALIGNMENT)
        f.write(b'\x01')
        write_padding(f, GGUF_DEFAULT_ALIGNMENT)
        f.write(b'\x02')
        # Pad to the default alignment with a trailing byte.
        if trailing:
            write_padding(f, GGUF_DEFAULT_ALIGNMENT)
            f.write(b'\x03')

    gguf = GGUFFile.load(f)
    # Trailing bytes (beyond alignment) trigger orig_file_has_unused_data == True.
    assert gguf.orig_file_has_unused_data == trailing
    # Check other data (even we have a warning, all data must be loaded)
    assert 'a' in gguf.tensors
    assert 'b' in gguf.tensors
    assert gguf.tensors['a'].tensor_type is GGMLQuantizationType.I8
    assert gguf.tensors['b'].tensor_type is GGMLQuantizationType.I8
    gguf.tensors['a'].serialize_data(f := io.BytesIO())
    assert f.getvalue() == b'\x01'
    gguf.tensors['b'].serialize_data(f := io.BytesIO())
    assert f.getvalue() == b'\x02'


@pytest.mark.parametrize('overflow', [True, False])
def test_load_overflow(overflow: bool) -> None:
    # See also: test_load_unaligned

    ## Write GGUF file with two tensors
    with PreservedStreamPosition(f := io.BytesIO()):
        f.write(GGUF_MAGIC)
        write_u32(f, GGUF_VERSION)
        write_u64(f, 2)  # tensor_count
        write_u64(f, 0)  # metadata_kv_count
        assert f.tell() == GGUF_HEADER_SIZE
        # Tensor 1
        GGUFString.serialize('a', f)
        assert f.tell() == GGUF_HEADER_SIZE + (8 + 1)
        write_u32(f, 1)
        write_u64(f, 1)
        write_u32(f, GGMLQuantizationType.I8)
        write_u64(f, 0)
        # Tensor 2 (can be invalid depending on the tensor data)
        GGUFString.serialize('b', f)
        write_u32(f, 1)
        write_u64(f, 1)
        write_u32(f, GGMLQuantizationType.I8)
        write_u64(f, GGUF_DEFAULT_ALIGNMENT)
        # Padding and tensor data
        write_padding(f, GGUF_DEFAULT_ALIGNMENT)
        f.write(b'\x01')
        write_padding(f, GGUF_DEFAULT_ALIGNMENT)
        if not overflow:
            f.write(b'\x02')

    if overflow:
        # GGUF files with an overflowing tensor must be rejected
        with pytest.raises(
            ValueError, match='^b: end of tensor exceeds the file size$'
        ):
            _ = GGUFFile.load(f)
    else:
        _ = GGUFFile.load(f)


@pytest.mark.parametrize('overlap', [True, False])
def test_load_overlap_basic(overlap: bool) -> None:
    # See also: test_load_unaligned

    ## Write GGUF file with two tensors
    with PreservedStreamPosition(f := io.BytesIO()):
        f.write(GGUF_MAGIC)
        write_u32(f, GGUF_VERSION)
        write_u64(f, 2)  # tensor_count
        write_u64(f, 0)  # metadata_kv_count
        assert f.tell() == GGUF_HEADER_SIZE
        # Tensor 1
        GGUFString.serialize('a', f)
        assert f.tell() == GGUF_HEADER_SIZE + (8 + 1)
        write_u32(f, 1)
        write_u64(f, 1)
        write_u32(f, GGMLQuantizationType.I8)
        write_u64(f, 0)
        # Tensor 2 (may overlap)
        GGUFString.serialize('b', f)
        write_u32(f, 1)
        write_u64(f, 1)
        write_u32(f, GGMLQuantizationType.I8)
        write_u64(f, 0 if overlap else GGUF_DEFAULT_ALIGNMENT)
        # Padding and tensor data
        write_padding(f, GGUF_DEFAULT_ALIGNMENT)
        f.write(b'\x01')
        write_padding(f, GGUF_DEFAULT_ALIGNMENT)
        f.write(b'\x02')

    if overlap:
        # GGUF files with overlapping tensors must be rejected
        with pytest.raises(ValueError, match='^b: overlaps with another tensor$'):
            _ = GGUFFile.load(f)
    else:
        _ = GGUFFile.load(f)

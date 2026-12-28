"""
Test GGUF file metadata (alignment)
"""

import io

import numpy as np
import pytest

from munigguf3 import (
    GGUF_DEFAULT_ALIGNMENT,
    BytesBackedGGUFTensor,
    GGMLQuantizationType,
    GGUFFile,
    GGUFMetadataValue,
    GGUFTensorInfo,
)
from munigguf3.munigguf3 import Data

from ..stream import PreservedStreamPosition


def test_gguf_file_alignment_1() -> None:
    gguf1 = GGUFFile()
    with PreservedStreamPosition(f := io.BytesIO()):
        gguf1.save(f)
    gguf2 = GGUFFile.load(f)
    assert gguf2.alignment == GGUF_DEFAULT_ALIGNMENT

    # Valid alignment (permissible in the spec)
    gguf1.metadata['general.alignment'] = GGUFMetadataValue(np.uint32(1024))
    with PreservedStreamPosition(f := io.BytesIO()):
        gguf1.save(f)
        data = f.getvalue()
    # GGUF files without tensors are aligned (as per llama-gguf-split).
    assert len(data) == Data.alignup_size(57, 1024)
    # Check loaded alignment and offset members.
    gguf2 = GGUFFile.load(f)
    assert gguf2.alignment == 1024
    assert gguf2.orig_tensor_data_offset == Data.alignup_size(57, 1024)
    assert Data.alignup_size(57, 1024) == 1024
    # Loading without padding (an unaligned GGUF file without tensors) should also succeed.
    gguf3 = GGUFFile.load(io.BytesIO(data[0:57]))
    assert gguf3.alignment == 1024
    assert gguf3.orig_tensor_data_offset == Data.alignup_size(57, 1024)
    # Again, with partial padding.
    gguf4 = GGUFFile.load(io.BytesIO(data[0:61]))
    assert gguf4.alignment == 1024
    assert gguf4.orig_tensor_data_offset == Data.alignup_size(57, 1024)

    # Valid alignment (invalid in the spec but llama.cpp allows)
    gguf1.metadata['general.alignment'] = GGUFMetadataValue(np.uint32(1))
    with PreservedStreamPosition(f := io.BytesIO()):
        gguf1.save(f)
        data = f.getvalue()
    assert len(data) == 57
    gguf2 = GGUFFile.load(f)
    assert gguf2.alignment == 1
    assert gguf2.orig_tensor_data_offset == Data.alignup_size(57, 1)
    assert Data.alignup_size(57, 1) == 57

    # Invalid alignment (type)
    gguf1.metadata['general.alignment'] = GGUFMetadataValue(np.float32(64.0))
    with PreservedStreamPosition(f := io.BytesIO()):
        gguf1.save(f)
        data = f.getvalue()
    with pytest.raises(TypeError, match='^metadata has an invalid type$'):
        _ = GGUFFile.load(f)

    # Invalid alignment (value) - 52 == 13 * 4
    gguf1.metadata['general.alignment'] = GGUFMetadataValue(np.uint32(52))
    with (
        io.BytesIO() as f,
        pytest.raises(
            ValueError, match='^metadata "general\\.alignment" is not a power of two$'
        ),
    ):
        gguf1.save(f)

    # Invalid alignment (value) - 56 == 7 * 8 (spec allows but llama.cpp rejects)
    gguf1.metadata['general.alignment'] = GGUFMetadataValue(np.uint32(56))
    with (
        io.BytesIO() as f,
        pytest.raises(
            ValueError, match='^metadata "general\\.alignment" is not a power of two$'
        ),
    ):
        gguf1.save(f)


def test_gguf_file_alignment_2() -> None:
    gguf1 = GGUFFile()
    gguf1.tensors['testcase1'] = BytesBackedGGUFTensor(
        GGUFTensorInfo(GGMLQuantizationType.I8, shape=[0]), b''
    )

    # Default alignment (32), one tensor but no data
    with PreservedStreamPosition(f := io.BytesIO()):
        with io.BytesIO() as fh:
            gguf1.headers.serialize(fh)
            data_headers = fh.getvalue()
        gguf1.save(f)
        data = f.getvalue()
    gguf2 = GGUFFile.load(f)
    # Check precomputed offsets
    OFF1, OFF2 = 65, 96
    assert len(data_headers) == OFF1
    assert gguf2.orig_headers_size == OFF1
    assert gguf2.orig_tensor_data_offset == OFF2
    assert gguf2.orig_file_size == OFF2
    # Check underlying data
    assert len(data) == OFF2
    assert data[OFF1:OFF2] == b'\0' * (OFF2 - OFF1)

    # Default alignment (32), one tensor with one byte data
    gguf1.tensors['testcase1'] = BytesBackedGGUFTensor(
        GGUFTensorInfo(GGMLQuantizationType.I8, shape=[1]), b'\x01'
    )
    with PreservedStreamPosition(f := io.BytesIO()):
        with io.BytesIO() as fh:
            gguf1.headers.serialize(fh)
            data_headers = fh.getvalue()
        gguf1.save(f)
        data = f.getvalue()
    gguf2 = GGUFFile.load(f)
    # Check precomputed offsets
    OFF1, OFF2 = 65, 96
    assert len(data_headers) == OFF1
    assert gguf2.orig_headers_size == OFF1
    assert gguf2.orig_tensor_data_offset == OFF2
    assert gguf2.orig_file_size == OFF2 + GGUF_DEFAULT_ALIGNMENT
    # Check underlying data
    assert len(data) == OFF2 + GGUF_DEFAULT_ALIGNMENT
    assert data[OFF1:OFF2] == b'\0' * (OFF2 - OFF1)
    assert data[OFF2] == 0x01

    # Default alignment (32), two tensors with one byte data each
    gguf1.tensors['testcase2'] = BytesBackedGGUFTensor(
        GGUFTensorInfo(GGMLQuantizationType.I8, shape=[1]), b'\x03'
    )
    with PreservedStreamPosition(f := io.BytesIO()):
        with io.BytesIO() as fh:
            gguf1.headers.serialize(fh)
            data_headers = fh.getvalue()
        gguf1.save(f)
        data = f.getvalue()
    gguf2 = GGUFFile.load(f)
    # Check precomputed offsets
    OFF1_1, OFF1_2 = 106, 128
    OFF2_1, OFF2_2 = 129, 160
    assert len(data_headers) == OFF1_1
    assert gguf2.orig_headers_size == OFF1_1
    assert gguf2.orig_tensor_data_offset == OFF1_2
    assert gguf2.orig_file_size == OFF2_2 + GGUF_DEFAULT_ALIGNMENT
    # Check underlying data
    assert len(data) == OFF2_2 + GGUF_DEFAULT_ALIGNMENT
    assert data[OFF1_1:OFF1_2] == b'\0' * (OFF1_2 - OFF1_1)
    assert data[OFF2_1:OFF2_2] == b'\0' * (OFF2_2 - OFF2_1)
    assert data[OFF1_2] == 0x01
    assert data[OFF2_2] == 0x03
    del gguf1.tensors['testcase2']

    # Non-default alignment (1024), one tensor but no data
    gguf1.metadata['general.alignment'] = GGUFMetadataValue(np.uint32(1024))
    gguf1.tensors['testcase1'] = BytesBackedGGUFTensor(
        GGUFTensorInfo(GGMLQuantizationType.I8, shape=[0]), b''
    )
    with PreservedStreamPosition(f := io.BytesIO()):
        with io.BytesIO() as fh:
            gguf1.headers.serialize(fh)
            data_headers = fh.getvalue()
        gguf1.save(f)
        data = f.getvalue()
    gguf2 = GGUFFile.load(f)
    # Check precomputed offsets
    OFF1, OFF2 = 98, 1024
    assert len(data_headers) == OFF1
    assert gguf2.orig_headers_size == OFF1
    assert gguf2.orig_tensor_data_offset == OFF2
    assert gguf2.orig_file_size == OFF2
    # Check underlying data
    assert len(data) == OFF2
    assert data[OFF1:OFF2] == b'\0' * (OFF2 - OFF1)

    # Non-default alignment (1024), one tensor with one byte data
    gguf1.tensors['testcase1'] = BytesBackedGGUFTensor(
        GGUFTensorInfo(GGMLQuantizationType.I8, shape=[1]), b'\x02'
    )
    with PreservedStreamPosition(f := io.BytesIO()):
        with io.BytesIO() as fh:
            gguf1.headers.serialize(fh)
            data_headers = fh.getvalue()
        gguf1.save(f)
        data = f.getvalue()
    gguf2 = GGUFFile.load(f)
    # Check precomputed offsets
    OFF1, OFF2 = 98, 1024
    assert len(data_headers) == OFF1
    assert gguf2.orig_headers_size == OFF1
    assert gguf2.orig_tensor_data_offset == OFF2
    assert gguf2.orig_file_size == OFF2 + 1024
    # Check underlying data
    assert len(data) == OFF2 + 1024
    assert data[OFF1:OFF2] == b'\0' * (OFF2 - OFF1)
    assert data[OFF2] == 0x02

    # Non-default alignment (1024), two tensors with one byte data each
    gguf1.tensors['testcase2'] = BytesBackedGGUFTensor(
        GGUFTensorInfo(GGMLQuantizationType.I8, shape=[1]), b'\x04'
    )
    with PreservedStreamPosition(f := io.BytesIO()):
        with io.BytesIO() as fh:
            gguf1.headers.serialize(fh)
            data_headers = fh.getvalue()
        gguf1.save(f)
        data = f.getvalue()
    gguf2 = GGUFFile.load(f)
    # Check precomputed offsets
    OFF1_1, OFF1_2 = 139, 1024
    OFF2_1, OFF2_2 = 1025, 2048
    assert len(data_headers) == OFF1_1
    assert gguf2.orig_headers_size == OFF1_1
    assert gguf2.orig_tensor_data_offset == OFF1_2
    assert gguf2.orig_file_size == OFF2_2 + 1024
    # Check underlying data
    assert len(data) == OFF2_2 + 1024
    assert data[OFF1_1:OFF1_2] == b'\0' * (OFF1_2 - OFF1_1)
    assert data[OFF2_1:OFF2_2] == b'\0' * (OFF2_2 - OFF2_1)
    assert data[OFF1_2] == 0x02
    assert data[OFF2_2] == 0x04
    del gguf1.tensors['testcase2']

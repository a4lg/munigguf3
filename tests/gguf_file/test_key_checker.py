"""
Tests GGUFFile.load() and the key name checker called inside it.
"""

import io

import numpy as np
import pytest

from munigguf3 import (
    GGUF_DEFAULT_ALIGNMENT,
    GGUF_MAGIC,
    GGUF_VERSION,
    GGMLQuantizationType,
    GGUFFile,
    GGUFString,
    GGUFTensorInfo,
)

from ..llwriter import *
from ..stream import PreservedStreamPosition


@pytest.mark.parametrize('dup_metadata', [True, False])
@pytest.mark.parametrize('dup_tensor', [True, False])
def test_load_with_duplicates(dup_metadata: bool, dup_tensor: bool) -> None:
    # Write GGUF file with 2 metadata and 2 tensors
    with PreservedStreamPosition(f := io.BytesIO()):
        f.write(GGUF_MAGIC)
        write_u32(f, GGUF_VERSION)
        write_u64(f, 2)
        write_u64(f, 2)  # metadata_kv_count

        ## Metadata
        # metadata 1 (+32.03125f32)
        GGUFString.serialize('metadata1', f)
        write_u32(f, 6)
        f.write(b'\x00\x20\x00\x42')
        # metadata 2 (3u8)
        GGUFString.serialize('metadata1' if dup_metadata else 'metadata2', f)
        write_u32(f, 0)
        f.write(b'\x03')

        ## Tensors
        # tensor 1
        GGUFString.serialize('tensor1', f)
        write_u32(f, 1)
        write_u64(f, 1)
        write_u32(f, GGMLQuantizationType.I8)
        write_u64(f, GGUF_DEFAULT_ALIGNMENT * 0)
        # tensor 2
        GGUFString.serialize('tensor1' if dup_tensor else 'tensor2', f)
        write_u32(f, 1)
        write_u64(f, 1)
        write_u32(f, GGMLQuantizationType.I16)
        write_u64(f, GGUF_DEFAULT_ALIGNMENT * 1)

        ## Padding and tensor data
        write_padding(f, GGUF_DEFAULT_ALIGNMENT)
        f.write(b'\x01')
        write_padding(f, GGUF_DEFAULT_ALIGNMENT)
        f.write(b'\x02\x03')

    if dup_metadata or dup_tensor:
        msg_match = (
            '^metadata "metadata1" is a duplicate$'
            if dup_metadata
            else '^tensor "tensor1" is a duplicate$'
        )
        with pytest.raises(ValueError, match=msg_match):
            _ = GGUFFile.load(f)
        return

    # Valid case: check a valid GGUF file is written and read.
    g = GGUFFile.load(f)

    # Metadata
    np.testing.assert_array_equal(
        g.metadata['metadata1'].value, np.float32(+32.03125), strict=True
    )
    np.testing.assert_array_equal(
        g.metadata['metadata2'].value, np.uint8(3), strict=True
    )

    # Tensors
    ft = io.BytesIO()
    g.tensors['tensor1'].serialize_data(ft)
    assert g.tensors['tensor1'].tensor_type is GGMLQuantizationType.I8
    assert g.tensors['tensor1'].shape == [1]
    assert ft.getvalue() == b'\x01'
    ft = io.BytesIO()
    g.tensors['tensor2'].serialize_data(ft)
    assert g.tensors['tensor2'].tensor_type is GGMLQuantizationType.I16
    assert g.tensors['tensor2'].shape == [1]
    assert ft.getvalue() == b'\x02\x03'


@pytest.mark.parametrize('long_tensor_name', [True, False])
def test_load_with_long_tensor_names(long_tensor_name: bool) -> None:
    # Write GGUF file with one tensor
    with PreservedStreamPosition(f := io.BytesIO()):
        f.write(GGUF_MAGIC)
        write_u32(f, GGUF_VERSION)
        write_u64(f, 1)
        write_u64(f, 0)  # metadata_kv_count
        # Tensor
        name = (
            ('a' * (GGUFTensorInfo.MAX_KEY_LENGTH + 1))
            if long_tensor_name
            else 'tensor'
        )
        GGUFString.serialize(name, f)
        write_u32(f, 1)
        write_u64(f, 1)
        write_u32(f, GGMLQuantizationType.I8)
        write_u64(f, 0)
        # Padding and tensor data
        write_padding(f, GGUF_DEFAULT_ALIGNMENT)
        f.write(b'\x04')

    if long_tensor_name:
        with pytest.raises(ValueError, match='^string is too long$'):
            _ = GGUFFile.load(f)
        return

    g = GGUFFile.load(f)
    ft = io.BytesIO()
    g.tensors['tensor'].serialize_data(ft)
    assert g.tensors['tensor'].tensor_type is GGMLQuantizationType.I8
    assert g.tensors['tensor'].shape == [1]
    assert ft.getvalue() == b'\x04'

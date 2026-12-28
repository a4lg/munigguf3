"""
Tests GGUFFile.load() and the tensor dimension checker called inside it.
"""

import io

import pytest

from munigguf3 import (
    GGUF_DEFAULT_ALIGNMENT,
    GGUF_MAGIC,
    GGUF_TENSOR_MAX_DIMS,
    GGUF_VERSION,
    GGMLQuantizationType,
    GGUFFile,
    GGUFString,
)

from ..llwriter import *
from ..stream import PreservedStreamPosition


@pytest.mark.parametrize('many_dims', [True, False])
def test_load_with_too_many_dims(many_dims: bool) -> None:
    # Write GGUF file with one tensor
    with PreservedStreamPosition(f := io.BytesIO()):
        f.write(GGUF_MAGIC)
        write_u32(f, GGUF_VERSION)
        write_u64(f, 1)
        write_u64(f, 0)  # metadata_kv_count

        # Tensor
        GGUFString.serialize('tensor', f)
        dims = GGUF_TENSOR_MAX_DIMS + (1 if many_dims else 0)
        write_u32(f, dims)
        for _ in range(dims):
            write_u64(f, 1)
        write_u32(f, GGMLQuantizationType.I8)
        write_u64(f, 0)

        ## Padding and tensor data
        write_padding(f, GGUF_DEFAULT_ALIGNMENT)
        f.write(b'\x05')

    if many_dims:
        with pytest.raises(ValueError, match='^too many dimensions$'):
            _ = GGUFFile.load(f)
        return

    g = GGUFFile.load(f)
    ft = io.BytesIO()
    g.tensors['tensor'].serialize_data(ft)
    assert g.tensors['tensor'].tensor_type == GGMLQuantizationType.I8
    assert g.tensors['tensor'].shape == [1] * dims
    assert ft.getvalue() == b'\x05'

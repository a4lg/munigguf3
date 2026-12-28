"""Check the tensor encodings shared by munigguf3 and GGUFReader."""

from math import prod
from pathlib import Path

import numpy as np
import pytest
from gguf import (
    GGML_QUANT_SIZES,
    GGML_QUANT_VERSION,
    GGUFReader,
    GGUFValueType,
)
from gguf import GGMLQuantizationType as VanillaType

from munigguf3 import (
    BytesBackedGGUFTensor,
    GGMLQuantizationType,
    GGUFFile,
    GGUFTensorInfo,
    NumPyBackedGGUFTensor,
)

from ..tensor_types import RAW_QUANT_TYPES

NUMERIC_DTYPES = {
    VanillaType.F16: '<f2',
    VanillaType.F32: '<f4',
    VanillaType.F64: '<f8',
    VanillaType.I8: 'i1',
    VanillaType.I16: '<i2',
    VanillaType.I32: '<i4',
    VanillaType.I64: '<i8',
}


@pytest.mark.parametrize(
    'qtype', [*NUMERIC_DTYPES, *RAW_QUANT_TYPES], ids=lambda q: q.name
)
def test_tensor_encoding(tmp_path: Path, qtype: VanillaType) -> None:
    model = GGUFFile()
    tensor_type = GGMLQuantizationType[qtype.name]
    block_size, block_bytes = GGML_QUANT_SIZES[qtype]
    if qtype in NUMERIC_DTYPES:
        shape = [2, 3, 4, 5]
        data = np.arange(-60, 60, dtype=NUMERIC_DTYPES[qtype]).reshape(shape)
        model.tensors['weight'] = NumPyBackedGGUFTensor(
            GGUFTensorInfo(tensor_type, shape=shape), data
        )
    else:
        # Two rows of three blocks. GGUFReader exposes BF16 and quantized
        # tensors as bytes, with the last dimension measured in bytes.
        shape = [2, 3 * block_size]
        data = np.arange(6 * block_bytes, dtype=np.uint8).reshape(2, 3 * block_bytes)
        model.tensors['weight'] = BytesBackedGGUFTensor(
            GGUFTensorInfo(tensor_type, shape=shape), data.tobytes()
        )
    path = tmp_path / 'tensor.gguf'
    model.save(path)

    reader = GGUFReader(path)
    version = reader.get_field('general.quantization_version')
    if block_size > 1:
        # Make sure that 'general.quantization_version' is automatically set.
        assert version is not None
        assert version.types == [GGUFValueType.UINT32]
        assert version.contents() == GGML_QUANT_VERSION
    else:
        assert version is None

    (tensor,) = reader.tensors
    assert tensor.name == 'weight'
    assert tensor.tensor_type is qtype
    assert tensor.shape.tolist() == shape[::-1]
    assert tensor.n_elements == prod(shape)
    assert tensor.n_bytes == data.nbytes
    assert tensor.data_offset == reader.data_offset
    np.testing.assert_array_equal(tensor.data, data, strict=True)

"""
Test writer using NumPy-backed tensors.
"""

import io
import math

import numpy as np
import pytest

from munigguf3 import GGMLQuantizationType, GGUFTensorInfo, NumPyBackedGGUFTensor


@pytest.mark.parametrize(
    'quant, dtype_str, array, array_binary',
    [
        pytest.param(
            GGMLQuantizationType.I16,
            '<i2',
            [0x0819, 0x2A3B, 0x4C5D, 0x6E7F],
            b'\x19\x08\x3b\x2a\x5d\x4c\x7f\x6e',
            id='int16',
        ),
        pytest.param(
            GGMLQuantizationType.I32,
            '<i4',
            [0x0819, 0x2A3B, 0x4C5D, 0x6E7F],
            b'\x19\x08\x00\x00\x3b\x2a\x00\x00\x5d\x4c\x00\x00\x7f\x6e\x00\x00',
            id='int32',
        ),
        pytest.param(
            GGMLQuantizationType.F16,
            '<f2',
            [+2.0, +32.03125, +math.inf, -math.inf],
            b'\x00\x40\x01\x50\x00\x7c\x00\xfc',
            id='float16',
        ),
        pytest.param(
            GGMLQuantizationType.F32,
            '<f4',
            [+2.0, +32.03125, +math.inf, -math.inf],
            b'\x00\x00\x00\x40\x00\x20\x00\x42\x00\x00\x80\x7f\x00\x00\x80\xff',
            id='float32',
        ),
    ],
)
def test_save_from_numpy_backed_tensor(
    quant: GGMLQuantizationType,
    dtype_str: str,
    array: list[int] | list[float],
    array_binary: bytes,
) -> None:
    # Set I16 little endian ('<i2') NumPy array to a tensor
    tensor = NumPyBackedGGUFTensor(
        GGUFTensorInfo(quant, shape=[4]),
        np.array(array, dtype=dtype_str),
    )
    # Check that the contents are correctly serialized.
    with io.BytesIO() as f:
        tensor.serialize_data(f)
        assert f.getvalue() == array_binary

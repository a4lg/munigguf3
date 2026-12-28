"""
Tests whether basic information
(such as `block_size` and `get_tensor_size()`) are implemented.
"""

import pytest

from munigguf3 import GGMLQuantizationType, GGMLQuantizationTypeBase
from munigguf3.forks.bonsai import PrismMLQuantizationType
from munigguf3.forks.ik_llama import IkLlamaQuantizationType
from munigguf3.forks.rocmfpx import ROCmFPXQuantizationType


@pytest.mark.parametrize(
    'quant',
    [
        *GGMLQuantizationType,
        *IkLlamaQuantizationType,
        *PrismMLQuantizationType,
        *ROCmFPXQuantizationType,
    ],
)
def test_quant_props_implemented(quant: GGMLQuantizationTypeBase) -> None:
    assert type(quant.is_quantized) is bool
    assert type(quant.block_size) is int
    assert type(quant.bytes_per_block) is int
    assert type(quant.additional_bytes_per_row) is int
    assert type(quant.interleaved_rows) is int
    assert type(quant.additional_bytes_per_tensor) is int
    assert type(quant.bits_per_weight) is float
    assert type(quant.bytes_per_block_matrix) is int


@pytest.mark.parametrize(
    'quant',
    [
        *GGMLQuantizationType,
        *IkLlamaQuantizationType,
        *PrismMLQuantizationType,
        *ROCmFPXQuantizationType,
    ],
)
def test_quant_tensor_size_implemented(quant: GGMLQuantizationTypeBase) -> None:
    assert (
        type(quant.get_tensor_size([quant.interleaved_rows, quant.block_size])) is int
    )

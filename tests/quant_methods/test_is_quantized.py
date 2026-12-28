"""
Tests whether the `is_quantized` matches given list.
It also tests all implemented llama.cpp forks.
"""

import pytest

from munigguf3 import GGMLQuantizationType, GGMLQuantizationTypeBase
from munigguf3.forks.bonsai import PrismMLQuantizationType
from munigguf3.forks.ik_llama import IkLlamaQuantizationType
from munigguf3.forks.rocmfpx import ROCmFPXQuantizationType

NONQUANT_NAMES = {'I8', 'I16', 'I32', 'I64', 'F16', 'F32', 'F64', 'BF16', 'F8_E4M3'}


@pytest.mark.parametrize(
    'quant',
    [
        *GGMLQuantizationType,
        *IkLlamaQuantizationType,
        *PrismMLQuantizationType,
        *ROCmFPXQuantizationType,
    ],
)
def test_is_quantized(quant: GGMLQuantizationTypeBase) -> None:
    assert quant.is_quantized == (quant.name not in NONQUANT_NAMES)

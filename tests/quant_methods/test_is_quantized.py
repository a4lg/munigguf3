"""
Tests whether the `is_quantized` matches given list.
It also tests all implemented llama.cpp forks.
"""

import pytest

from munigguf3 import GGMLQuantizationTypeBase

from .all import ALL_QUANT_TYPES

NONQUANT_NAMES = {'I8', 'I16', 'I32', 'I64', 'F16', 'F32', 'F64', 'BF16', 'F8_E4M3'}


@pytest.mark.parametrize('quant', ALL_QUANT_TYPES)
def test_is_quantized(quant: GGMLQuantizationTypeBase) -> None:
    assert quant.is_quantized == (quant.name not in NONQUANT_NAMES)

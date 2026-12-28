"""
Tests whether ROCmFPX's quantization types don't return non-default values
for certain properties only intended for other llama.cpp forks.
"""

import pytest

from munigguf3.forks.rocmfpx import ROCmFPXQuantizationType


@pytest.mark.parametrize('quant', ROCmFPXQuantizationType)
def test_default_props_for_mainline(quant: ROCmFPXQuantizationType) -> None:
    assert quant.additional_bytes_per_row == 0
    assert quant.additional_bytes_per_tensor == 0
    assert str(quant) == quant.name

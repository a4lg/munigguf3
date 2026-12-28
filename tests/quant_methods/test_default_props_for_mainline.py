"""
Tests whether the mainline (llama.cpp's) quantization types don't
return non-default values for certain properties
only intended for llama.cpp forks.
"""

import pytest

from munigguf3 import GGMLQuantizationType


@pytest.mark.parametrize('quant', GGMLQuantizationType)
def test_default_props_for_mainline(quant: GGMLQuantizationType) -> None:
    assert quant.additional_bytes_per_row == 0
    assert quant.additional_bytes_per_tensor == 0
    assert str(quant) == quant.name

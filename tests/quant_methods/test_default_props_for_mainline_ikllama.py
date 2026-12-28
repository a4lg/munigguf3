"""
Tests whether the mainline (llama.cpp's) quantization types don't
return non-default values for certain properties
only intended for llama.cpp forks.

Test for ik_llama.cpp constants.
"""

import pytest

from munigguf3 import GGMLQuantizationType
from munigguf3.forks.ik_llama import IkLlamaQuantizationType


@pytest.mark.parametrize('quant', IkLlamaQuantizationType)
def test_default_props_for_mainline_ikllama(quant: IkLlamaQuantizationType) -> None:
    if quant.name in GGMLQuantizationType.__members__:
        # We have the same quantization type on the mainline implementation.
        # Those must not have non-mainline data layouts.
        assert quant.additional_bytes_per_row == 0
        assert quant.additional_bytes_per_tensor == 0
    else:
        # Check that __member__ test above works (e.g. Q4_0 must not reach here).
        assert quant.name != 'Q4_0'
    assert str(quant) == quant.name

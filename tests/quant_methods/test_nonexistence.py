"""
Tests non-existence of certain quantization methods.
"""

import pytest

from munigguf3 import GGMLQuantizationType


@pytest.mark.parametrize(
    'quant_name',
    [
        'Q4_2',
        'Q4_3',
        'IQ4_NL_4_8',
        'IQ4_NL_8_8',
    ],
)
def test_nonexistence(quant_name: str) -> None:
    assert quant_name not in GGMLQuantizationType.__members__

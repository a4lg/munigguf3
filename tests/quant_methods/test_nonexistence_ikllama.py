"""
Tests non-existence of certain quantization methods (ik_llama.cpp).
"""

import pytest

from munigguf3.forks.ik_llama import IkLlamaQuantizationType


@pytest.mark.parametrize(
    'quant_name',
    [
        'Q4_2',
        'Q4_3',
        'TQ1_0',
        'TQ2_0',
        'IQ4_NL_4_4',
        'IQ4_NL_4_8',
        'IQ4_NL_8_8',
        'Q1_0',
    ],
)
def test_nonexistence_ikllama(quant_name: str) -> None:
    assert quant_name not in IkLlamaQuantizationType.__members__

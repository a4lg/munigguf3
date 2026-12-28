"""
Tests whether the number of interleaved rows are
completely represented by ik_llama.cpp's quantization method's name.
"""

import re

import pytest

from munigguf3.forks.ik_llama import IkLlamaQuantizationType

# ik_llama.cpp-specific: *_R{n} for {n}-row interleaved quantization methods.
# ik_llama.cpp-specific: no IQ4_NL_4_4.
INTERLEAVED_QUANT_NAME_PAT = re.compile(
    '(Q4_0_(?P<interleave>[0-9]+)_[0-9]+|.*_R(?P<interleave_ik>[0-9]+))'
)


@pytest.mark.parametrize('quant', IkLlamaQuantizationType)
def test_quant_row_interleaves_ikllama(quant: IkLlamaQuantizationType) -> None:
    interleaved = 1
    if match := INTERLEAVED_QUANT_NAME_PAT.fullmatch(quant.name):
        # Row-interleaved
        interleaved = int(match.group('interleave') or match.group('interleave_ik'), 10)
    else:
        # Not row-interleaved
        # (exclude *some* row-interleaved quant types as follows)
        assert quant.name != 'Q4_0_4_4'
        assert quant.name != 'Q4_0_4_8'
        assert quant.name != 'Q4_0_8_8'
        assert quant.name != 'Q4_0_R8'
    assert quant.interleaved_rows == interleaved

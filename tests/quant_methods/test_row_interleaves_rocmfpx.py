"""
Tests whether the number of interleaved rows are
completely represented by quantization method's name.
"""

import re

import pytest

from munigguf3.forks.rocmfpx import ROCmFPXQuantizationType

INTERLEAVED_QUANT_NAME_PAT = re.compile('(Q4_0|IQ4_NL)_(?P<interleave>[0-9]+)_[0-9]+')


@pytest.mark.parametrize('quant', ROCmFPXQuantizationType)
def test_quant_row_interleaves(quant: ROCmFPXQuantizationType) -> None:
    interleaved = 1
    if match := INTERLEAVED_QUANT_NAME_PAT.fullmatch(quant.name):
        # Row-interleaved
        interleaved = int(match.group('interleave'), 10)
    else:
        # Not row-interleaved
        # (exclude row-interleaved quant types as follows)
        assert quant.name != 'IQ4_NL_4_4'
        assert quant.name != 'Q4_0_4_4'
        assert quant.name != 'Q4_0_4_8'
        assert quant.name != 'Q4_0_8_8'
    assert quant.interleaved_rows == interleaved

"""
Tests known BPW (bits per weight) values for certain ROCmFPX
quantization methods.
"""

import pytest

from munigguf3.forks.rocmfpx import ROCmFPXQuantizationType


@pytest.mark.parametrize(
    'quant, bpw',
    [
        # ROCmFPX: bpw values from the comments
        # (format: "[x] bpw")
        (ROCmFPXQuantizationType.TURBO3_0, 3.5),
        (ROCmFPXQuantizationType.TURBO4_0, 4.5),
        (ROCmFPXQuantizationType.Q4_0_ROCMFP4, 4.5),
        (ROCmFPXQuantizationType.Q4_0_ROCMFP4_FAST, 4.25),
        (ROCmFPXQuantizationType.Q2_0_ROCMFPX, 2.5),
        (ROCmFPXQuantizationType.Q2_0_ROCMFPX_LEGACY_AMBIGUOUS, 2.5),
        (ROCmFPXQuantizationType.Q3_0_ROCMFPX, 3.5),
        (ROCmFPXQuantizationType.Q5_0_ROCMFPX, 5.5),
        (ROCmFPXQuantizationType.Q6_0_ROCMFPX, 6.5),
        (ROCmFPXQuantizationType.Q7_0_ROCMFPX, 7.5),
        (ROCmFPXQuantizationType.Q8_0_ROCMFPX, 8.25),
        (ROCmFPXQuantizationType.Q4_0_ROCMI4, 4.25),
    ],
)
def test_quant_known_bpw(quant: ROCmFPXQuantizationType, bpw: float) -> None:
    assert quant.bits_per_weight == bpw

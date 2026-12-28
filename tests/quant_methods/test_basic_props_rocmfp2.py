"""
Tests basic properties between `Q2_0_ROCMFPX` and its legacy counterpart.
"""

from munigguf3.forks.rocmfpx import ROCmFPXQuantizationType


def test_quant_props_rocmfp2() -> None:
    q1 = ROCmFPXQuantizationType.Q2_0_ROCMFPX
    q2 = ROCmFPXQuantizationType.Q2_0_ROCMFPX_LEGACY_AMBIGUOUS
    assert q1.block_size == q2.block_size
    assert q1.bytes_per_block == q2.bytes_per_block

"""
Tests tensor shape matrix properties.
"""

from munigguf3 import GGMLQuantizationType


def test_quant_shape_matrix_q4_k() -> None:
    assert (
        GGMLQuantizationType.Q4_K.bytes_per_block_matrix
        == GGMLQuantizationType.Q4_K.bytes_per_block
    )


def test_quant_shape_matrix_q4_0_4_8() -> None:
    assert (
        GGMLQuantizationType.Q4_0_4_8.bytes_per_block_matrix
        == GGMLQuantizationType.Q4_0_4_8.bytes_per_block * 4
    )

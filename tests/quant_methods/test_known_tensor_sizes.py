"""
Tests some tensor sizes given by GGMLQuantizationType.
"""

import pytest

from munigguf3 import GGMLQuantizationType


@pytest.mark.parametrize(
    'quant, shape, size_in_bytes',
    [
        # Source 1:
        # <https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF>
        # (revision: 83cadfda58d3)
        # file: UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-0000[23]-of-00003.gguf
        (GGMLQuantizationType.IQ3_S, [512, 640, 2560], 0x157C0000),
        (GGMLQuantizationType.IQ4_NL, [320001536, 160], 0x6B49F3C00),
        (GGMLQuantizationType.IQ4_NL, [512, 2560, 640], 0x1C200000),
        (GGMLQuantizationType.IQ4_XS, [512, 640, 2560], 0x1A900000),
        (GGMLQuantizationType.Q6_K, [248320, 2560], 0x1F150800),
        # file: mmproj-BF16.gguf
        (GGMLQuantizationType.F32, [1152, 3, 16, 16], 0x360000),
        # Source 2:
        # <https://huggingface.co/google/gemma-4-31B-it-qat-q4_0-gguf>
        # (revision: 59dde24573e7, file: gemma-4-31B_q4_0-it.gguf)
        (GGMLQuantizationType.F32, [1], 4),
    ],
)
def test_tensor_size_mainline(
    quant: GGMLQuantizationType, shape: list[int], size_in_bytes: int
) -> None:
    # Check real tensor sizes (retrieved from the actual GGUF file)
    assert quant.get_tensor_size(shape) == size_in_bytes

    # Check that we'll get exactly the same BPW
    # Note:
    # Even if we fail, we could use `pytest.approx()`
    # because the exact match is nearly coincidence.
    assert quant.get_average_bits_per_weight(shape) == quant.bits_per_weight

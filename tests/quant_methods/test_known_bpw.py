"""
Tests known BPW (bits per weight) values for certain quantization methods.
"""

import pytest

from munigguf3 import GGMLQuantizationType


@pytest.mark.parametrize(
    'quant, bpw',
    [
        # Scalar types
        (GGMLQuantizationType.I8, 8),
        (GGMLQuantizationType.I16, 16),
        (GGMLQuantizationType.I32, 32),
        (GGMLQuantizationType.I64, 64),
        (GGMLQuantizationType.F16, 16),
        (GGMLQuantizationType.F32, 32),
        (GGMLQuantizationType.F64, 64),
        (GGMLQuantizationType.BF16, 16),
        # Reliable external information can be found
        (GGMLQuantizationType.MXFP4, 4.25),
        (GGMLQuantizationType.NVFP4, 4.5),
        # Considered well-known in llama.cpp (GGML / GGUF)
        (GGMLQuantizationType.Q4_0, 4.5),
        (GGMLQuantizationType.Q8_0, 8.5),
        # llama.cpp: ggml/src/ggml-common.h: bpw values from the comments
        # (format: either "[x] bpw" or "[x] bits per weight")
        (GGMLQuantizationType.TQ1_0, 1.6875),
        (GGMLQuantizationType.TQ2_0, 2.0625),
        (GGMLQuantizationType.Q2_K, 2.625),
        (GGMLQuantizationType.Q3_K, 3.4375),
        (GGMLQuantizationType.Q4_K, 4.5),
        (GGMLQuantizationType.Q5_K, 5.5),
        (GGMLQuantizationType.Q6_K, 6.5625),
        (GGMLQuantizationType.IQ2_XXS, 2.0625),
        (GGMLQuantizationType.IQ2_XS, 2.3125),
        (GGMLQuantizationType.IQ2_S, 2.5625),
        (GGMLQuantizationType.IQ3_XXS, 3.0625),
        (GGMLQuantizationType.IQ3_S, 3.4375),
        (GGMLQuantizationType.IQ1_S, 1.5625),
        (GGMLQuantizationType.IQ1_M, 1.75),
        # llama.cpp: tools/quantize/quantize.cpp (QUANT_OPTIONS): exact bpw values
        # (note: many "bpw" values are rounded and the author extracted exact ones)
        (GGMLQuantizationType.Q1_0, 1.125),
        (GGMLQuantizationType.Q2_0, 2.25),
        (GGMLQuantizationType.IQ4_NL, 4.5),
        (GGMLQuantizationType.IQ4_XS, 4.25),
    ],
)
def test_quant_known_bpw(quant: GGMLQuantizationType, bpw: float) -> None:
    assert quant.bits_per_weight == bpw

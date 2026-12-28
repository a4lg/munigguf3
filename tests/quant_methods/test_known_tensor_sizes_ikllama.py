"""
Tests some tensor sizes given by IkLlamaQuantizationType.
"""

import pytest

from munigguf3.forks.ik_llama import IkLlamaQuantizationType


def test_tensor_sizes_ikllama_i2_s() -> None:
    # Source:
    # <https://huggingface.co/israellaguan/Falcon3-10B-Instruct-1.58bit-i2_s>
    # (revision: 4a2fdd18325f, file: ggml-model-i2_s.gguf)

    # Check real tensor sizes (retrieved from the actual GGUF file)
    assert IkLlamaQuantizationType.I2_S.get_tensor_size([1024, 3072]) == 0xC0020
    assert IkLlamaQuantizationType.I2_S.get_tensor_size([3072, 3072]) == 0x240020
    assert IkLlamaQuantizationType.I2_S.get_tensor_size([23040, 3072]) == 0x10E0020
    assert IkLlamaQuantizationType.I2_S.get_tensor_size([3072, 23040]) == 0x10E0020

    # Check behavior of get_average_bits_per_weight()
    # (giving the shape enables computing the tensor size more accurately)
    assert IkLlamaQuantizationType.I2_S.get_average_bits_per_weight() == 2.0
    assert IkLlamaQuantizationType.I2_S.get_average_bits_per_weight([23040, 3072]) > 2.0
    assert IkLlamaQuantizationType.I2_S.additional_bytes_per_tensor == 0x20
    assert IkLlamaQuantizationType.I2_S.get_average_bits_per_weight(
        [23040, 3072]
    ) == pytest.approx((2.0 * 0x10E0020) / (0x10E0020 - 0x20), abs=1e-8)


def test_tensor_sizes_ikllama_iq_k() -> None:
    # Source:
    # <https://huggingface.co/cHunter789/Qwen3.8-27B-i1-IQ4_KS_KT-GGUF>
    # (revision: e562601d2daf, file: Qwen3.8-27B.i1-IQ4_KT-attn_qkv-IQ4_KS.gguf)

    # Check real tensor sizes (retrieved from the actual GGUF file)
    assert IkLlamaQuantizationType.IQ5_K.get_tensor_size([248320, 5120]) == 0x34198000
    assert IkLlamaQuantizationType.IQ6_K.get_tensor_size([6144, 5120]) == 0x18D8000

    # Check behavior of get_average_bits_per_weight()
    # Notes:
    # IQ*_K is a simple block-level quantization.
    # Even if we fail, we could use `pytest.approx()`
    # because the exact match is nearly coincidence.
    assert (
        IkLlamaQuantizationType.IQ5_K.get_average_bits_per_weight([248320, 5120])
        == IkLlamaQuantizationType.IQ5_K.bits_per_weight
    )
    assert (
        IkLlamaQuantizationType.IQ6_K.get_average_bits_per_weight([6144, 5120])
        == IkLlamaQuantizationType.IQ6_K.bits_per_weight
    )


@pytest.mark.parametrize(
    'quant, shape, size_in_bytes',
    [
        # Source:
        # <https://huggingface.co/cHunter789/Qwen3.8-27B-i1-IQ4_KS_KT-GGUF>
        # (revision: e562601d2daf, file: Qwen3.8-27B.i1-IQ4_KT-attn_qkv-IQ4_KS.gguf)
        (IkLlamaQuantizationType.IQ4_KS, [1024, 5120], 0x2A9000),
        (IkLlamaQuantizationType.IQ4_KS, [6144, 5120], 0xFF6000),
        (IkLlamaQuantizationType.IQ4_KS, [10240, 5120], 0x1A9A000),
        (IkLlamaQuantizationType.IQ4_KS, [12288, 5120], 0x1FEC000),
        (IkLlamaQuantizationType.IQ5_KS, [1024, 5120], 0x349000),
    ],
)
def test_tensor_sizes_ikllama_iq_ks(
    quant: IkLlamaQuantizationType, shape: list[int], size_in_bytes: int
) -> None:
    # Check real tensor sizes (retrieved from the actual GGUF file)
    # Note: IQ*_KS have per-row data
    assert quant.get_tensor_size(shape) == size_in_bytes

    # For IQ*_KS, normal bits-per-weight is only a part of the data.
    assert quant.get_average_bits_per_weight(shape) > quant.bits_per_weight


@pytest.mark.parametrize(
    'quant, shape, size_in_bytes',
    [
        # Source 1:
        # <https://huggingface.co/Thireus/Qwen3.8-27B-THIREUS-IQ2_KT-SPECIAL_SPLIT>
        # (revision: 5cc56d32f9b0)
        # Source 2:
        # <https://huggingface.co/cHunter789/Qwen3.8-27B-i1-IQ4_KS_KT-GGUF>
        # (revision: e562601d2daf, file: Qwen3.8-27B.i1-IQ4_KT-attn_qkv-IQ4_KS.gguf)
        (IkLlamaQuantizationType.IQ2_KT, [48, 5120], 0xFFC0),
        (IkLlamaQuantizationType.IQ2_KT, [1024, 5120], 0x155000),
        (IkLlamaQuantizationType.IQ2_KT, [6144, 5120], 0x7FE000),
        (IkLlamaQuantizationType.IQ2_KT, [10240, 5120], 0xD52000),
        (IkLlamaQuantizationType.IQ2_KT, [12288, 5120], 0xFFC000),
        (IkLlamaQuantizationType.IQ2_KT, [248320, 5120], 0x14304800),
        (IkLlamaQuantizationType.IQ2_KT, [5120, 6144], 0x7FD000),
        (IkLlamaQuantizationType.IQ2_KT, [5120, 17408], 0x1699000),  # (*)
        (IkLlamaQuantizationType.IQ2_KT, [17408, 5120], 0x16A5000),  # (*)
        (IkLlamaQuantizationType.IQ4_KT, [5120, 6144], 0xF05000),
        (IkLlamaQuantizationType.IQ4_KT, [5120, 17408], 0x2A85000),  # (*)
        (IkLlamaQuantizationType.IQ4_KT, [17408, 5120], 0x2A91000),  # (*)
    ],
)
def test_tensor_sizes_ikllama_iq_kt(
    quant: IkLlamaQuantizationType, shape: list[int], size_in_bytes: int
) -> None:
    # Check real tensor sizes (retrieved from the actual GGUF file)
    # Note: IQ*_KT have per-row data
    # (*): T[5120x17408] == [17408x5120] (but quantized size differs because of per-row data)
    assert quant.get_tensor_size(shape) == size_in_bytes

    # For IQ*_KT, normal bits-per-weight is only a part of the data.
    assert quant.get_average_bits_per_weight(shape) > quant.bits_per_weight

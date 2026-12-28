"""
Tests some tensor sizes given by ROCmFPXQuantizationTypepyte.
"""

import pytest

from munigguf3.forks.rocmfpx import ROCmFPXQuantizationType

Q2_0_LEGACY = ROCmFPXQuantizationType.Q2_0_ROCMFPX_LEGACY_AMBIGUOUS


@pytest.mark.parametrize(
    'quant, shape, size_in_bytes',
    [
        # Source 1:
        # <https://huggingface.co/kingjones777/Qwen3.8-27B-ROCmFP4-STRIX-MTP-GGUF>
        # (revision: b64bc9f64f43, file: Qwen3.8-27B-Q4_0_ROCMFP4_STRIX.gguf)
        (ROCmFPXQuantizationType.Q4_0_ROCMFP4, [1024, 5120], 0x2D0000),
        (ROCmFPXQuantizationType.Q4_0_ROCMFP4, [10240, 5120], 0x1C20000),
        (ROCmFPXQuantizationType.Q4_0_ROCMFP4_FAST, [5120, 6144], 0xFF0000),
        (ROCmFPXQuantizationType.Q4_0_ROCMFP4_FAST, [5120, 17408], 0x2D28000),
        (ROCmFPXQuantizationType.Q4_0_ROCMFP4_FAST, [48, 5120], 0x1FE00),
        (ROCmFPXQuantizationType.Q4_0_ROCMFP4_FAST, [6144, 5120], 0xFF0000),
        (ROCmFPXQuantizationType.Q4_0_ROCMFP4_FAST, [12288, 5120], 0x1FE0000),
        (ROCmFPXQuantizationType.Q4_0_ROCMFP4_FAST, [17408, 5120], 0x2D28000),
        (ROCmFPXQuantizationType.Q4_0_ROCMFP4_FAST, [248320, 5120], 0x28424000),
        # Source 2:
        # <https://huggingface.co/rcmorano/ornith-1.0-9B-ROCMFPX>
        # (revision: ceded67c704c)
        # file: ornith-1.0-9b-Q3_0_ROCMFPX.gguf
        (ROCmFPXQuantizationType.Q3_0_ROCMFPX, [32, 4096], 0xE000),
        (ROCmFPXQuantizationType.Q3_0_ROCMFPX, [4096, 4096], 0x700000),
        (ROCmFPXQuantizationType.Q3_0_ROCMFPX, [12288, 4096], 0x1500000),
        (ROCmFPXQuantizationType.Q3_0_ROCMFPX, [4096, 12288], 0x1500000),
        # file: ornith-1.0-9b-Q6_0_ROCMFPX.gguf
        (ROCmFPXQuantizationType.Q6_0_ROCMFPX, [32, 4096], 0x1A000),
        (ROCmFPXQuantizationType.Q6_0_ROCMFPX, [1024, 4096], 0x340000),
        (ROCmFPXQuantizationType.Q6_0_ROCMFPX, [4096, 4096], 0xD00000),
        (ROCmFPXQuantizationType.Q6_0_ROCMFPX, [8192, 4096], 0x1A00000),
        (ROCmFPXQuantizationType.Q6_0_ROCMFPX, [12288, 4096], 0x2700000),
        (ROCmFPXQuantizationType.Q6_0_ROCMFPX, [248320, 4096], 0x31420000),
        (ROCmFPXQuantizationType.Q6_0_ROCMFPX, [4096, 12288], 0x2700000),
        # file: ornith-1.0-9b-Q8_0_ROCMFPX.gguf
        (ROCmFPXQuantizationType.Q8_0_ROCMFPX, [32, 4096], 0x21000),
        (ROCmFPXQuantizationType.Q8_0_ROCMFPX, [1024, 4096], 0x420000),
        (ROCmFPXQuantizationType.Q8_0_ROCMFPX, [4096, 4096], 0x1080000),
        (ROCmFPXQuantizationType.Q8_0_ROCMFPX, [8192, 4096], 0x2100000),
        (ROCmFPXQuantizationType.Q8_0_ROCMFPX, [12288, 4096], 0x3180000),
        (ROCmFPXQuantizationType.Q8_0_ROCMFPX, [248320, 4096], 0x3E850000),
        (ROCmFPXQuantizationType.Q8_0_ROCMFPX, [4096, 12288], 0x3180000),
        # Source 3:
        # <https://huggingface.co/cafonez/Qwen3.8-27B-ROCmI4-MTP-GGUF>
        # (revision: 8db658f44e39, file: Qwen3.8-27B-Q4_0_ROCMI4.gguf)
        (ROCmFPXQuantizationType.Q4_0_ROCMI4, [48, 5120], 0x1FE00),
        (ROCmFPXQuantizationType.Q4_0_ROCMI4, [1024, 5120], 0x2A8000),
        (ROCmFPXQuantizationType.Q4_0_ROCMI4, [6144, 5120], 0xFF0000),
        (ROCmFPXQuantizationType.Q4_0_ROCMI4, [10240, 5120], 0x1A90000),
        (ROCmFPXQuantizationType.Q4_0_ROCMI4, [12288, 5120], 0x1FE0000),
        (ROCmFPXQuantizationType.Q4_0_ROCMI4, [17408, 5120], 0x2D28000),
        (ROCmFPXQuantizationType.Q4_0_ROCMI4, [248320, 5120], 0x28424000),
        (ROCmFPXQuantizationType.Q4_0_ROCMI4, [5120, 6144], 0xFF0000),
        (ROCmFPXQuantizationType.Q4_0_ROCMI4, [5120, 10240], 0x1A90000),
        (ROCmFPXQuantizationType.Q4_0_ROCMI4, [5120, 17408], 0x2D28000),
        # Source 4:
        # <https://huggingface.co/rcmorano/laguna-s-2.1-ROCMFPX>
        # (revision: 9c83394060c2, file: laguna-s-2.1-Q2_0_ROCMFPX.gguf)
        (Q2_0_LEGACY, [48, 3072], 0xB400),
        (Q2_0_LEGACY, [72, 3072], 0x10E00),
        (Q2_0_LEGACY, [1024, 3072], 0xF0000),
        (Q2_0_LEGACY, [6144, 3072], 0x5A0000),
        (Q2_0_LEGACY, [9216, 3072], 0x870000),
        (Q2_0_LEGACY, [12288, 3072], 0xB40000),
        (Q2_0_LEGACY, [100352, 3072], 0x5BE0000),
        (Q2_0_LEGACY, [3072, 1024], 0xF0000),
        (Q2_0_LEGACY, [3072, 6144], 0x5A0000),
        (Q2_0_LEGACY, [3072, 9216], 0x870000),
        (Q2_0_LEGACY, [3072, 12288], 0xB40000),
        (Q2_0_LEGACY, [256, 1024, 3072], 0xF000000),
        (Q2_0_LEGACY, [256, 3072, 1024], 0xF000000),
    ],
)
def test_tensor_size_rocmfpx(
    quant: ROCmFPXQuantizationType, shape: list[int], size_in_bytes: int
) -> None:
    # Check real tensor sizes (retrieved from the actual GGUF file)
    assert quant.get_tensor_size(shape) == size_in_bytes

    # Check that we'll get exactly the same BPW
    # Note:
    # Even if we fail, we could use `pytest.approx()`
    # because the exact match is nearly coincidence.
    assert quant.get_average_bits_per_weight(shape) == quant.bits_per_weight

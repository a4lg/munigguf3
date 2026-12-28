# SPDX-FileCopyrightText: Copyright (C) 2026 Tsukasa OI.
# SPDX-License-Identifier: MIT

"""

Optional Module: ROCmFPX support for munigguf3

This module contains ROCmFPX's quantization types to enable handling
GGUF files for that implementation.

"""

from enum import unique

from munigguf3.munigguf3 import GGMLQuantizationTypeBase

__all__ = [
    'ROCmFPXQuantizationType',
]


@unique
class ROCmFPXQuantizationType(GGMLQuantizationTypeBase):
    """`ggml_type` — on-disk type of a tensor's data."""

    F32 = 0
    F16 = 1
    Q4_0 = 2
    Q4_1 = 3
    # Q4_2 = 4  # support has been removed before GGUFv3
    # Q4_3 = 5  # support has been removed before GGUFv3
    Q5_0 = 6
    Q5_1 = 7
    Q8_0 = 8
    Q8_1 = 9
    Q2_K = 10
    Q3_K = 11
    Q4_K = 12
    Q5_K = 13
    Q6_K = 14
    Q8_K = 15
    IQ2_XXS = 16
    IQ2_XS = 17
    IQ3_XXS = 18
    IQ1_S = 19
    IQ4_NL = 20
    IQ3_S = 21
    IQ2_S = 22
    IQ4_XS = 23
    I8 = 24
    I16 = 25
    I32 = 26
    I64 = 27
    F64 = 28
    IQ1_M = 29
    BF16 = 30
    TQ1_0 = 34
    TQ2_0 = 35
    MXFP4 = 39
    NVFP4 = 40
    Q1_0 = 41
    Q2_0 = 42

    # Not in the GGUFv3 spec, historically supported by llama.cpp
    # (source: gguf-py/gguf/constants.py)
    Q4_0_4_4 = 31
    Q4_0_4_8 = 32
    Q4_0_8_8 = 33
    IQ4_NL_4_4 = 36
    # IQ4_NL_4_8 = 37  # no support history found
    # IQ4_NL_8_8 = 38  # no support history found

    # Not in the GGUFv3 spec but currently supported by ROCmFPX
    # (source: gguf-py/gguf/constants.py and ggml/include/ggml.h)
    Q4_0_ROCMFP4 = 100
    Q4_0_ROCMFP4_FAST = 101
    Q6_0_ROCMFPX = 102
    Q8_0_ROCMFPX = 103
    Q3_0_ROCMFPX = 104
    TURBO3_0 = 105
    TURBO4_0 = 106
    # ROCmFPX's source code says that type 107 had two incompatible 10-byte
    # ROCmFP2 layouts (S40 codebook-based layout and an affine layout) and
    # the support has been removed.
    # Still, having the size means we can handle it for grafting.
    # Also, one of the layouts — the S40-based one can be retagged
    # as Q2_0_ROCMFPX.
    Q2_0_ROCMFPX_LEGACY_AMBIGUOUS = 107
    Q4_0_ROCMI4 = 108
    Q5_0_ROCMFPX = 109
    Q7_0_ROCMFPX = 110
    Q2_0_ROCMFPX = 111

    @classmethod
    def get_matching_quant_version(cls) -> int | None:
        # ROCmFPX doesn't seem to care about "general.quantization_version".
        return None

    @property
    def is_quantized(self) -> bool:
        # HACK: block_size == 1 means non-quantized for now.  Update when necessary.
        return QUANT_SIZES[self][0] != 1

    @property
    def block_size(self) -> int:
        return QUANT_SIZES[self][0]

    @property
    def bytes_per_block(self) -> int:
        return QUANT_SIZES[self][1]

    @property
    def interleaved_rows(self) -> int:
        return QUANT_ROW_INTERLEAVES.get(self, 1)


# Note:
# QUANT_SIZES are written based on the ROCmFPX's source code.

# Items here are (block size, type size per block)
# fmt: off
QUANT_SIZES: dict[ROCmFPXQuantizationType, tuple[int, int]] = {
    ROCmFPXQuantizationType.F32:     (  1, 4),
    ROCmFPXQuantizationType.F16:     (  1, 2),
    ROCmFPXQuantizationType.Q4_0:    ( 32, 2 + 32 // 2),
    ROCmFPXQuantizationType.Q4_1:    ( 32, 2 + 2 + 32 // 2),
    ROCmFPXQuantizationType.Q5_0:    ( 32, 2 + 32 // 8 + 32 // 2),
    ROCmFPXQuantizationType.Q5_1:    ( 32, 2 + 2 + 32 // 8 + 32 // 2),
    ROCmFPXQuantizationType.Q8_0:    ( 32, 2 + 32),
    ROCmFPXQuantizationType.Q8_1:    ( 32, 2 + 2 + 32),
    ROCmFPXQuantizationType.Q2_K:    (256, 256 // 16 + 256 // 4 + 2 + 2),           # 16w/subblock
    ROCmFPXQuantizationType.Q3_K:    (256, 256 // 8 + 256 // 4 + 16 * 6 // 8 + 2),  # 16w/subblock
    ROCmFPXQuantizationType.Q4_K:    (256, 2 + 2 + 12 + 256 // 2),                  # 32w/subblock (8 subblocks)
    ROCmFPXQuantizationType.Q5_K:    (256, 2 + 2 + 12 + 256 // 8 + 256 // 2),       # 32w/subblock (8 subblocks)
    ROCmFPXQuantizationType.Q6_K:    (256, 256 // 2 + 256 // 4 + 256 // 16 + 2),    # 16w/subblock
    ROCmFPXQuantizationType.Q8_K:    (256, 4 + 256 + 2 * 256 // 16),
    ROCmFPXQuantizationType.IQ2_XXS: (256, 2 + 2 * 256 // 8),
    ROCmFPXQuantizationType.IQ2_XS:  (256, 2 + 2 * 256 // 8 + 256 // 16 // 2),
    ROCmFPXQuantizationType.IQ3_XXS: (256, 2 + 1 * 3 * 256 // 8),
    ROCmFPXQuantizationType.IQ1_S:   (256, 2 + 256 // 8 + 2 * 256 // 32),
    ROCmFPXQuantizationType.IQ4_NL:  ( 32, 2 + 32 // 2),
    ROCmFPXQuantizationType.IQ3_S:   (256, 2 + 256 // 4 + 256 // 32 + 256 // 8 + 256 // 64),
    ROCmFPXQuantizationType.IQ2_S:   (256, 2 + 256 // 4 + 256 // 32 + 256 // 32),
    ROCmFPXQuantizationType.IQ4_XS:  (256, 2 + 2 + 256 // 64 + 256 // 2),
    ROCmFPXQuantizationType.I8:      (1, 1),
    ROCmFPXQuantizationType.I16:     (1, 2),
    ROCmFPXQuantizationType.I32:     (1, 4),
    ROCmFPXQuantizationType.I64:     (1, 8),
    ROCmFPXQuantizationType.F64:     (1, 8),
    ROCmFPXQuantizationType.IQ1_M:   (256, 256 // 8 + 256 // 16 + 256 // 32),
    ROCmFPXQuantizationType.BF16:    (1, 2),
    ROCmFPXQuantizationType.TQ1_0:   (256, 240 // 5 + 16 // 4 + 2),  # (240+16)w/block
    ROCmFPXQuantizationType.TQ2_0:   (256, 256 // 4 + 2),
    ROCmFPXQuantizationType.MXFP4:   (32, 1 + 32 // 2),

    # Although row-interleaved quantization types don't have the same memory
    # layout (32 columns * (4 or 8) rows are packed contiguously),
    # they share the column constraints.
    # Values below represent "per-row" ones (same as Q4_0 / IQ4_NL).
    ROCmFPXQuantizationType.Q4_0_4_4:   (32, 2 + 32 // 2),
    ROCmFPXQuantizationType.Q4_0_4_8:   (32, 2 + 32 // 2),
    ROCmFPXQuantizationType.Q4_0_8_8:   (32, 2 + 32 // 2),
    ROCmFPXQuantizationType.IQ4_NL_4_4: (32, 2 + 32 // 2),
    # ROCmFPXQuantizationType.IQ4_NL_4_8: (32, 2 + 32 // 2),
    # ROCmFPXQuantizationType.IQ4_NL_8_8: (32, 2 + 32 // 2),

    # NVFP4-quantized tensor only contains the first level scaling factor
    # (per-block scaling) and the second level scaling factor is stored as
    # separate tensor.
    ROCmFPXQuantizationType.NVFP4: ( 64, 64 // 16 + 64 // 2), # 64w/GGUF-block, 16w/block
    ROCmFPXQuantizationType.Q1_0:  (128, 2 + 128 // 8),
    ROCmFPXQuantizationType.Q2_0:  ( 64, 2 +  64 // 4),

    # TurboQuant:
    # While 1 GGUF TurboQuant block has 32 quantized weights,
    # we need to perform quantization/dequantization per 128 weights
    # (cf. TURBO_HEAD_DIM == 128, 4 GGUF blocks to perform FWHT).
    ROCmFPXQuantizationType.TURBO3_0: (128, (128 // 32) * (2 + 12)),
    ROCmFPXQuantizationType.TURBO4_0: (128, (128 // 32) * (2 + 16)),

    # ROCmFP4 (normal: 2 scales, fast: 1 scale)
    ROCmFPXQuantizationType.Q4_0_ROCMFP4: (32, 32 // 2 + 2),
    ROCmFPXQuantizationType.Q4_0_ROCMFP4_FAST: (32, 32 // 2 + 1),
    # ROCmFPX (2-7: 2 scales)
    ROCmFPXQuantizationType.Q2_0_ROCMFPX: (32, (32 * 2) // 8 + 2),
    ROCmFPXQuantizationType.Q2_0_ROCMFPX_LEGACY_AMBIGUOUS: (32, 10),
    ROCmFPXQuantizationType.Q3_0_ROCMFPX: (32, (32 * 3) // 8 + 2),
    ROCmFPXQuantizationType.Q5_0_ROCMFPX: (32, (32 * 5) // 8 + 2),
    ROCmFPXQuantizationType.Q6_0_ROCMFPX: (32, (32 * 6) // 8 + 2),
    ROCmFPXQuantizationType.Q7_0_ROCMFPX: (32, (32 * 7) // 8 + 2),
    # ROCmFP8 (1 scale)
    ROCmFPXQuantizationType.Q8_0_ROCMFPX: (32, 32 + 1),
    # ROCmI4 (1 scale)
    ROCmFPXQuantizationType.Q4_0_ROCMI4: (32, 32 // 2 + 1),
}
QUANT_ROW_INTERLEAVES: dict[ROCmFPXQuantizationType, int] = {
    # llama.cpp's row-interleaved quantization types (now support removed):
    # They restrict the second to last shape size (i.e. number of rows).
    ROCmFPXQuantizationType.Q4_0_4_4:   4,
    ROCmFPXQuantizationType.Q4_0_4_8:   4,
    ROCmFPXQuantizationType.Q4_0_8_8:   8,
    ROCmFPXQuantizationType.IQ4_NL_4_4: 4,
    # ROCmFPXQuantizationType.IQ4_NL_4_8: 4,
    # ROCmFPXQuantizationType.IQ4_NL_8_8: 8,
}
# fmt: on

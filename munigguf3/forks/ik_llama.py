# SPDX-FileCopyrightText: Copyright (C) 2026 Tsukasa OI.
# SPDX-License-Identifier: MIT

"""

Optional Module: ik_llama.cpp support for munigguf3

This module contains ik_llama.cpp's quantization types to enable handling
GGUF files for that implementation.

Note that, despite that the main module is generalized to support most part of
ik_llama.cpp's tensor handlings, it still needs special handlings for
certain quantization types
(that's why `IkLlamaQuantizationType.get_tensor_size()` is overridden).

Still, it lacks support for Agention's "Gyro" GGUFs (supported in ik_llama.cpp)
because it uses one quantization type number to represent two different
methods (based on the GGUF metadata).  This module only supports classic
ik_llama.cpp quantization methods.

"""

from enum import unique

from munigguf3.munigguf3 import Data, GGMLQuantizationTypeBase

__all__ = [
    'IkLlamaQuantizationType',
]


@unique
class IkLlamaQuantizationType(GGMLQuantizationTypeBase):
    """
    `ggml_type` — on-disk type of a tensor's data.

    Among them, some quantization types need specific handlings:

    *   `Q8_0_X4`, `Q8_1_X4`, `Q8_2_X4`:
        It has different block format on the tail of a row.
    *   `Q8_K`, `Q8_K_R16`:
        It is different block format on the tail of a row.
        Despite that the full block is 256 elements-wide,
        remaining elements (a multiple of 32) are stored in a different format
        (existing quantization format has been extended).
    *   `IQ1_KT`, `IQ2_KT`, `IQ3_KT`, `IQ4_KT`:
        It has different block format on the tail of a row.
        Despite that the full block is 256 elements-wide,
        remaining elements (a multiple of 32) are stored in a different format.
        Also, 4 byte alignment is required.
    *   `IQ3_NT`, `IQ4_NT`:
        It has special format (virtually, one struct per row).
    *   `IQ3_KS_R16`: 16 rows are interleaved but...
        1.  204 bytes (block struct size) is not a multiple of 16.
        2.  must be aligned to 16 bytes per 16 rows.
    """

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
    # TQ1_0 = 34  # not supported by ik_llama.cpp
    # TQ2_0 = 35  # not supported by ik_llama.cpp
    MXFP4 = 39
    NVFP4 = 40
    # Q1_0 = 41   # incompatible name with ik_llama.cpp (see Q1_0_G128 with the same number)
    Q2_0 = 42
    F8_E4M3 = 43

    # In GGUFv3 spec but ik_llama.cpp is incompatible
    # (source: ggml/src/ggml-common.h)
    Q8_K = 15

    # Not in the GGUFv3 spec, historically supported by llama.cpp
    # (source: gguf-py/gguf/constants.py)
    Q4_0_4_4 = 31
    Q4_0_4_8 = 32
    Q4_0_8_8 = 33
    # IQ4_NL_4_4 = 36  # incompatible with ik_llama.cpp (see I2_S with the same number)

    # Not in the GGUFv3 spec but currently supported by llama.cpp
    # (source: gguf-py/gguf/constants.py)
    PTQ1_0 = 143  # historically IQ1_TN on ik_llama.cpp but now adopts upstream

    # Not in the GGUFv3 spec but currently supported by ik_llama.cpp
    # (sources: gguf-py/gguf/constants.py and ggml/include/ggml.h)
    I2_S = 36
    Q1_0_G128 = 41  # not in gguf-py

    # Although Q8_x_X4 quantization types are "supported",
    # they heavily depend on the ik_llama.cpp versions and cannot guarantee
    # safety since Q8_0_X4 was originally 98 and Q8_1_X4 was originally 99
    # before the addition of Q8_2_X4.
    Q8_0_X4 = 97
    Q8_1_X4 = 98
    Q8_2_X4 = 99

    Q6_0 = 133
    IQ1_BN = 134
    IQ2_BN = 135
    Q8_K64 = 136
    IQ2_K = 137
    IQ3_K = 138
    IQ4_K = 139
    IQ5_K = 140
    IQ6_K = 141
    PQ2_0 = 142  # historically IQ2_TN but replaced with PrismML's PQ2_0.
    IQ4_KS = 144
    IQ2_KS = 145
    IQ4_KSS = 146
    Q8_K16 = 147
    Q8_K32 = 148
    Q8_KR8 = 149
    Q8_K128 = 150
    Q8_KV = 151
    IQ5_KS = 152
    IQ2_KT = 153
    IQ3_KT = 154
    IQ4_KT = 155
    IQ3_KS = 156
    IQ2_KL = 157
    IQ1_KT = 158
    Q1_0_G128_R8 = 159  # not in gguf-py
    PQ2_0_R8 = 160
    PTQ1_0_R8 = 161
    # TQK6  = 145  # on-memory 162, Agention trellis-specific, conflicts with IQ2_KS on disk
    # TQK7  = 146  # on-memory 163, Agention trellis-specific, conflicts with IQ4_KSS on disk
    # TQ2_T = 144  # on-memory 164, Agention trellis-specific, conflicts with IQ4_KS on disk
    # TQP5  = 147  # on-memory 165, Agention trellis-specific, conflicts with Q8_K16 on disk
    # TQP6  = 148  # on-memory 166, Agention trellis-specific, conflicts with Q8_K32 on disk
    # TQP7  = 149  # on-memory 167, Agention trellis-specific, conflicts with Q8_KR8 on disk
    NVFP4_KS = 168
    F8_E4M3_KS = 169
    F8_E4M3_B128 = 170
    IQ4_NT = 171
    IQ3_NT = 172

    Q4_0_R8 = 202
    Q5_0_R4 = 206
    Q8_0_R8 = 208
    Q2_K_R4 = 210
    Q3_K_R4 = 211
    Q4_K_R4 = 212
    Q5_K_R4 = 213
    Q6_K_R4 = 214
    IQ2_XXS_R4 = 216
    IQ2_XS_R4 = 217
    IQ3_XXS_R4 = 218
    IQ1_S_R4 = 219
    IQ4_NL_R4 = 220
    IQ3_S_R4 = 221
    IQ2_S_R4 = 222
    IQ4_XS_R8 = 223
    IQ1_M_R4 = 229
    BF16_R16 = 230
    Q6_0_R4 = 233
    IQ2_BN_R4 = 335
    IQ2_K_R4 = 337
    IQ3_K_R4 = 338
    IQ4_K_R4 = 339
    IQ5_K_R4 = 340
    IQ4_KS_R4 = 344
    IQ4_KS_R16 = 345
    IQ3_KS_R16 = 346
    IQ5_KS_R16 = 347
    IQ5_KS_R4 = 352
    MXFP4_R8 = 353  # not in gguf-py
    Q2_0_R8 = 354
    Q8_K128_R16 = 395  # not in gguf-py
    Q8_0_R16 = 396
    Q8_K_R16 = 397  # not in gguf-py
    Q8_KV_R8 = 398
    Q8_K_R8 = 399

    @classmethod
    def get_matching_quant_version(cls) -> int | None:
        # ik_llama.cpp doesn't seem to care about "general.quantization_version".
        return None

    @property
    def is_quantized(self) -> bool:
        # Exception: BF16_R16 / F8_E4M3_KS packings are considered "quantized"
        # as they are not the plain array.
        return (
            QUANT_SIZES[self][0] != 1
            or self == self.BF16_R16
            or self == self.F8_E4M3_KS
        )

    @property
    def block_size(self) -> int:
        return QUANT_SIZES[self][0]

    @property
    def bytes_per_block(self) -> int:
        return QUANT_SIZES[self][1]

    @property
    def interleaved_rows(self) -> int:
        return QUANT_ROW_INTERLEAVES.get(self, 1)

    @property
    def additional_bytes_per_row(self) -> int:
        return QUANT_PER_ROW_DATA_SIZES.get(self, 0)

    @property
    def additional_bytes_per_tensor(self) -> int:
        return QUANT_PER_TENSOR_DATA_SIZES.get(self, 0)

    def get_tensor_size(self, shape: list[int]) -> int:
        if self not in QUANTS_WITH_SPECIAL_SIZE_HANDLINGS:
            return super().get_tensor_size(shape)

        # Special Handlings (reasons to override this method):
        # *   IQ{1..=4}_KT: full block have 256 elements but the entire row is
        #     represented as follows (4 byte alignment is required):
        #     (n * full block [256 elements]) + (trailing block [k * 32 elements])
        # *   IQ{3,4}_NT: stored in a very special way.
        #     Virtually, one struct per one row.
        # *   IQ3_KS_R16: 16 rows are interleaved but...
        #     1.  204 bytes (block struct size) is not a multiple of 16.
        #     2.  must be aligned to 16 bytes per 16 rows.
        # *   Q8_K, Q8_K_R16: extended to allow trailing 32w subblocks.
        #     This is not implemented in gguf-py.

        ##
        ## Partially vendored from GGMLQuantizationType.
        ##
        Data.check_tensor_shape(shape)
        # Note: tentatively supports 0-D tensors
        if len(shape) == 0:
            return 0
        block_size = self.block_size
        bytes_per_block = self.bytes_per_block
        interleaved_rows = self.interleaved_rows
        additional_bytes_per_row = self.additional_bytes_per_row
        inner_dim = shape[-1]
        # IQ{1..=4}_KT:
        # Trailing elements (multiple of 32) are stored in a different format.
        # Note: 32 element constraints for those types are in dequantization functions.
        # Q8_K, Q8_K_R16:
        # Trailing elements (multiple of 32) are stored in a different format.
        # Note: its availability is limited.
        adjusted_block_size = block_size
        if (
            self in QUANTS_WITH_SPECIAL_SIZE_HANDLINGS_KT
            or self in QUANTS_WITH_SPECIAL_SIZE_HANDLINGS_Q8K
        ):
            adjusted_block_size = 32
        if inner_dim % adjusted_block_size != 0:
            raise ValueError(
                f'the innermost dimension ({inner_dim}) is invalid for {self.name}'
            )
        if interleaved_rows > 1:
            if len(shape) < 2:
                raise ValueError(
                    'row-interleaved tensors must have at least two dimensions'
                )
            if shape[-2] % interleaved_rows != 0:
                raise ValueError(
                    f'the second innermost dimension ({shape[-2]}) is invalid for {self.name}'
                )
        if self == self.IQ3_KS_R16:
            # additional_bytes_per_row == 4
            # interleaved_rows == 16
            # block_size == 32
            # 204 bytes per (32, 16)-shape matrix + 16 row scales (each 4 bytes)
            # This special handling is required since 204 is not a multiple of 16.
            nbytes_per_rows = (
                interleaved_rows * additional_bytes_per_row
                + inner_dim // block_size * 204
            )
            # Align to 16 bytes and adjust.
            nbytes_per_row = Data.alignup_size(nbytes_per_rows, 16) // interleaved_rows
        elif self == self.IQ3_NT or self == self.IQ4_NT:
            # additional_bytes_per_row == 6
            nbytes_per_row = (
                Data.alignup_size(additional_bytes_per_row + inner_dim // 128, 4)
                + (4 if self == self.IQ4_NT else 3) * inner_dim // 8
            )
        elif self in QUANTS_WITH_SPECIAL_SIZE_HANDLINGS_Q8K:
            # block_size == 256
            full_blocks = inner_dim // block_size
            trailing_subblocks = (inner_dim % block_size) // 32  # 0..=7
            nbytes_per_row = additional_bytes_per_row + bytes_per_block * full_blocks
            if self == self.Q8_K:
                # Format:
                # 1.  full_blocks * block_q8_K
                # 2.  trailing_subblocks * smaller block_q8_K (for 32w subblock)
                nbytes_per_row += trailing_subblocks * (2 * 4 + 2 * 2 + 32)
            elif trailing_subblocks > 0:
                # self == self.Q8_K_R16
                # Format:
                # 1.  full_blocks * block_q8_k_r16
                # 2.  one smaller block_q8_k_r16 (shrunken for remaining size)
                nbytes_per_row += 4 + 32 * trailing_subblocks
        elif self in QUANTS_WITH_SPECIAL_SIZE_HANDLINGS_KT:
            # block_size == 256
            full_blocks = inner_dim // block_size
            trailing_subblocks = (inner_dim % block_size) // 32  # 0..=7
            nbytes_per_row = additional_bytes_per_row + bytes_per_block * full_blocks
            if self == self.IQ1_KT:
                if trailing_subblocks > 0:
                    nbytes_per_row += (
                        8 + 4 * trailing_subblocks + min(4 * trailing_subblocks, 16)
                    )
            elif self == self.IQ2_KT:
                if trailing_subblocks > 0:
                    nbytes_per_row += 4 + 8 * trailing_subblocks
            elif self == self.IQ3_KT:
                nbytes_per_row += (
                    trailing_subblocks + 1
                ) // 2 + 12 * trailing_subblocks
            else:  # self == self.IQ4_KT
                nbytes_per_row += 16 * trailing_subblocks
            # Apply 4 byte alignment
            nbytes_per_row = Data.alignup_size(nbytes_per_row, 4)
        else:
            raise NotImplementedError
        nbytes = nbytes_per_row * Data.get_tensor_num_elements(shape[:-1], 1)
        return nbytes + self.additional_bytes_per_tensor


# Note:
# QUANT_SIZES are written based on the ik_llama.cpp's source code.

# Items here are (block size, type size per block)
# fmt: off
QUANT_SIZES: dict[IkLlamaQuantizationType, tuple[int, int]] = {
    IkLlamaQuantizationType.F32:     (  1, 4),
    IkLlamaQuantizationType.F16:     (  1, 2),
    IkLlamaQuantizationType.Q4_0:    ( 32, 2 + 32 // 2),
    IkLlamaQuantizationType.Q4_1:    ( 32, 2 + 2 + 32 // 2),
    IkLlamaQuantizationType.Q5_0:    ( 32, 2 + 32 // 8 + 32 // 2),
    IkLlamaQuantizationType.Q5_1:    ( 32, 2 + 2 + 32 // 8 + 32 // 2),
    IkLlamaQuantizationType.Q8_0:    ( 32, 2 + 32),
    IkLlamaQuantizationType.Q8_1:    ( 32, 2 + 2 + 32),
    IkLlamaQuantizationType.Q2_K:    (256, 256 // 16 + 256 // 4 + 2 + 2),           # 16w/subblock
    IkLlamaQuantizationType.Q3_K:    (256, 256 // 8 + 256 // 4 + 16 * 6 // 8 + 2),  # 16w/subblock
    IkLlamaQuantizationType.Q4_K:    (256, 2 + 2 + 12 + 256 // 2),                  # 32w/subblock (8 subblocks)
    IkLlamaQuantizationType.Q5_K:    (256, 2 + 2 + 12 + 256 // 8 + 256 // 2),       # 32w/subblock (8 subblocks)
    IkLlamaQuantizationType.Q6_K:    (256, 256 // 2 + 256 // 4 + 256 // 16 + 2),    # 16w/subblock
    IkLlamaQuantizationType.IQ2_XXS: (256, 2 + 2 * 256 // 8),
    IkLlamaQuantizationType.IQ2_XS:  (256, 2 + 2 * 256 // 8 + 256 // 16 // 2),
    IkLlamaQuantizationType.IQ3_XXS: (256, 2 + 1 * 3 * 256 // 8),
    IkLlamaQuantizationType.IQ1_S:   (256, 2 + 256 // 8 + 2 * 256 // 32),
    IkLlamaQuantizationType.IQ4_NL:  ( 32, 2 + 32 // 2),
    IkLlamaQuantizationType.IQ3_S:   (256, 2 + 256 // 4 + 256 // 32 + 256 // 8 + 256 // 64),
    IkLlamaQuantizationType.IQ2_S:   (256, 2 + 256 // 4 + 256 // 32 + 256 // 32),
    IkLlamaQuantizationType.IQ4_XS:  (256, 2 + 2 + 256 // 64 + 256 // 2),
    IkLlamaQuantizationType.I8:      (1, 1),
    IkLlamaQuantizationType.I16:     (1, 2),
    IkLlamaQuantizationType.I32:     (1, 4),
    IkLlamaQuantizationType.I64:     (1, 8),
    IkLlamaQuantizationType.F64:     (1, 8),
    IkLlamaQuantizationType.IQ1_M:   (256, 256 // 8 + 256 // 16 + 256 // 32),
    IkLlamaQuantizationType.BF16:    (1, 2),
    IkLlamaQuantizationType.MXFP4:   (32, 1 + 32 // 2),

    # ik_llama.cpp: `float sum` is added to the block, making Q8_K
    # incompatible to the upstream llama.cpp.
    # It seems ik_llama.cpp version of gguf-py is incorrect.
    IkLlamaQuantizationType.Q8_K:    (256, 4 + 4 + 256 + 2 * 256 // 16),  # without subblocks

    # NVFP4-quantized tensor only contains the first level scaling factor
    # (per-block scaling) and the second level scaling factor is stored as
    # separate tensor.  NVFP4_KS stores second level, per-row scale.
    IkLlamaQuantizationType.NVFP4:   ( 64, 64 // 16 + 64 // 2), # 64w/GGUF-block, 16w/block
    IkLlamaQuantizationType.Q2_0:    ( 64, 2 +  64 // 4),
    IkLlamaQuantizationType.F8_E4M3: (  1, 1),
    IkLlamaQuantizationType.PTQ1_0:  (128, 2 + 24 + 2),

    IkLlamaQuantizationType.Q4_0_4_4:   (32, 2 + 32 // 2),
    IkLlamaQuantizationType.Q4_0_4_8:   (32, 2 + 32 // 2),
    IkLlamaQuantizationType.Q4_0_8_8:   (32, 2 + 32 // 2),

    # Note for I2_S (2-bit/weight + 32-byte/tensor):
    # Originally (1, 1) (and then adjusted by I2_S-specific hack) in
    # ik_llama.cpp but it requires the innermost dimension to be a multiple of
    # 128 (this library utilizes this fact to reduce the hack).
    IkLlamaQuantizationType.I2_S: (128, 32),

    IkLlamaQuantizationType.Q1_0_G128:    (128, 2 + 16),  # not in gguf-py
    IkLlamaQuantizationType.Q8_0_X4:      ( 32,  34),
    IkLlamaQuantizationType.Q8_1_X4:      ( 32,  36),
    IkLlamaQuantizationType.Q8_2_X4:      ( 32,  36),
    IkLlamaQuantizationType.Q6_0:         ( 32,  26),
    IkLlamaQuantizationType.IQ1_BN:       ( 64,  13),
    IkLlamaQuantizationType.IQ2_BN:       ( 64,  16),
    IkLlamaQuantizationType.Q8_K64:       ( 64,  68),
    IkLlamaQuantizationType.IQ2_K:        (256,  76),
    IkLlamaQuantizationType.IQ3_K:        (256, 110),
    IkLlamaQuantizationType.IQ4_K:        (256, 144),
    IkLlamaQuantizationType.IQ5_K:        (256, 176),
    IkLlamaQuantizationType.IQ6_K:        (256, 212),
    IkLlamaQuantizationType.PQ2_0:        (128,  34),
    IkLlamaQuantizationType.IQ4_KS:       (256, 136),
    IkLlamaQuantizationType.IQ2_KS:       (256,  70),
    IkLlamaQuantizationType.IQ4_KSS:      (256, 128),
    IkLlamaQuantizationType.Q8_K16:       ( 64,  64),
    IkLlamaQuantizationType.Q8_K32:       (256, 292),
    IkLlamaQuantizationType.Q8_KR8:       (256, 292),
    IkLlamaQuantizationType.Q8_K128:      (128, 140),
    IkLlamaQuantizationType.Q8_KV:        ( 32,  32),
    IkLlamaQuantizationType.IQ5_KS:       (256, 168),
    IkLlamaQuantizationType.IQ2_KT:       (256,  68),  # without subblocks
    IkLlamaQuantizationType.IQ3_KT:       (256, 100),  # without subblocks
    IkLlamaQuantizationType.IQ4_KT:       (256, 128),  # without subblocks
    IkLlamaQuantizationType.IQ3_KS:       (256, 102),
    IkLlamaQuantizationType.IQ2_KL:       (256,  86),
    IkLlamaQuantizationType.IQ1_KT:       (256,  56),  # without subblocks
    IkLlamaQuantizationType.Q1_0_G128_R8: (128, 2 + 16),  # not in gguf-py
    IkLlamaQuantizationType.PQ2_0_R8:     (128,  34),
    IkLlamaQuantizationType.PTQ1_0_R8:    (128,  28),
    IkLlamaQuantizationType.NVFP4_KS:     ( 64,  36),
    IkLlamaQuantizationType.F8_E4M3_KS:   (  1,   1),
    IkLlamaQuantizationType.F8_E4M3_B128: (128, 132),
    IkLlamaQuantizationType.IQ4_NT:       (128,  65),  # without quirks
    IkLlamaQuantizationType.IQ3_NT:       (128,  49),  # without quirks
    IkLlamaQuantizationType.Q4_0_R8:      ( 32,  18),
    IkLlamaQuantizationType.Q5_0_R4:      ( 32,  22),
    IkLlamaQuantizationType.Q8_0_R8:      ( 32,  34),
    IkLlamaQuantizationType.Q2_K_R4:      (256,  84),
    IkLlamaQuantizationType.Q3_K_R4:      (256, 110),
    IkLlamaQuantizationType.Q4_K_R4:      (256, 144),
    IkLlamaQuantizationType.Q5_K_R4:      (256, 176),
    IkLlamaQuantizationType.Q6_K_R4:      (256, 210),
    IkLlamaQuantizationType.IQ2_XXS_R4:   (256,  66),
    IkLlamaQuantizationType.IQ2_XS_R4:    (256,  74),
    IkLlamaQuantizationType.IQ3_XXS_R4:   (256,  98),
    IkLlamaQuantizationType.IQ1_S_R4:     ( 32,   6),
    IkLlamaQuantizationType.IQ4_NL_R4:    ( 32,  18),
    IkLlamaQuantizationType.IQ3_S_R4:     (256, 110),
    IkLlamaQuantizationType.IQ2_S_R4:     (256,  82),
    IkLlamaQuantizationType.IQ4_XS_R8:    (256, 136),
    IkLlamaQuantizationType.IQ1_M_R4:     ( 32,   7),
    IkLlamaQuantizationType.BF16_R16:     (  1,   2),
    IkLlamaQuantizationType.Q6_0_R4:      ( 32,  26),
    IkLlamaQuantizationType.IQ2_BN_R4:    ( 64,  16),
    IkLlamaQuantizationType.IQ2_K_R4:     (256,  76),
    IkLlamaQuantizationType.IQ3_K_R4:     (256, 110),
    IkLlamaQuantizationType.IQ4_K_R4:     (256, 144),
    IkLlamaQuantizationType.IQ5_K_R4:     (256, 176),
    IkLlamaQuantizationType.IQ4_KS_R4:    (256, 136),
    IkLlamaQuantizationType.IQ4_KS_R16:   ( 32,  17),
    IkLlamaQuantizationType.IQ3_KS_R16:   ( 32,  13),  # approx.
    IkLlamaQuantizationType.IQ5_KS_R16:   ( 32,  21),
    IkLlamaQuantizationType.IQ5_KS_R4:    (256, 168),
    IkLlamaQuantizationType.MXFP4_R8:     ( 32,  17),
    IkLlamaQuantizationType.Q2_0_R8:      ( 64,  18),
    IkLlamaQuantizationType.Q8_K128_R16:  (128, 132),  # not in gguf-py
    IkLlamaQuantizationType.Q8_0_R16:     ( 32,  36),  # not in gguf-py, not just Q8_0 (scale is FP32 instead of Q8_0's FP16)
    IkLlamaQuantizationType.Q8_K_R16:     (256, 4 + 256 + 256 // 8),  # not in gguf-py
    IkLlamaQuantizationType.Q8_KV_R8:     ( 32,  32),
    IkLlamaQuantizationType.Q8_K_R8:      (256, 258),
}
QUANT_ROW_INTERLEAVES: dict[IkLlamaQuantizationType, int] = {
    # Q8_x_X4 packs 4 Q8_x quantization blocks except the tail (for each row)
    # so row-specific handling should be performed on dequantization.
    # Since we only handle sizes and tails are just Q8_x blocks (not
    # strengthening the shape constraints), we just handle Q8_x_X4 like
    # regular Q8_x despite having different memory layout.
    IkLlamaQuantizationType.Q8_0_X4: 1,
    IkLlamaQuantizationType.Q8_1_X4: 1,
    IkLlamaQuantizationType.Q8_2_X4: 1,

    # llama.cpp's row-interleaved quantization types (now support removed):
    # They restrict the second to last shape size.
    IkLlamaQuantizationType.Q4_0_4_4: 4,
    IkLlamaQuantizationType.Q4_0_4_8: 4,
    IkLlamaQuantizationType.Q4_0_8_8: 8,

    # ik_llama.cpp's row-interleaved quantization types:
    # Although no longer supported in llama.cpp, ik_llama.cpp implements
    # numbers of row-interleaved quantization types.
    # They restrict the second to last shape size (i.e. number of rows).
    IkLlamaQuantizationType.Q1_0_G128_R8:  8,
    IkLlamaQuantizationType.PQ2_0_R8:      8,
    IkLlamaQuantizationType.PTQ1_0_R8:     8,
    IkLlamaQuantizationType.Q4_0_R8:       8,
    IkLlamaQuantizationType.Q5_0_R4:       4,
    IkLlamaQuantizationType.Q8_0_R8:       8,
    IkLlamaQuantizationType.Q2_K_R4:       4,
    IkLlamaQuantizationType.Q3_K_R4:       4,
    IkLlamaQuantizationType.Q4_K_R4:       4,
    IkLlamaQuantizationType.Q5_K_R4:       4,
    IkLlamaQuantizationType.Q6_K_R4:       4,
    IkLlamaQuantizationType.IQ2_XXS_R4:    4,
    IkLlamaQuantizationType.IQ2_XS_R4:     4,
    IkLlamaQuantizationType.IQ3_XXS_R4:    4,
    IkLlamaQuantizationType.IQ1_S_R4:      4,
    IkLlamaQuantizationType.IQ4_NL_R4:     4,
    IkLlamaQuantizationType.IQ3_S_R4:      4,
    IkLlamaQuantizationType.IQ2_S_R4:      4,
    IkLlamaQuantizationType.IQ4_XS_R8:     8,
    IkLlamaQuantizationType.IQ1_M_R4:      4,
    IkLlamaQuantizationType.BF16_R16:     16,
    IkLlamaQuantizationType.Q6_0_R4:       4,
    IkLlamaQuantizationType.IQ2_BN_R4:     4,
    IkLlamaQuantizationType.IQ2_K_R4:      4,
    IkLlamaQuantizationType.IQ3_K_R4:      4,
    IkLlamaQuantizationType.IQ4_K_R4:      4,
    IkLlamaQuantizationType.IQ5_K_R4:      4,
    IkLlamaQuantizationType.IQ4_KS_R4:     4,
    IkLlamaQuantizationType.IQ4_KS_R16:   16,
    IkLlamaQuantizationType.IQ3_KS_R16:   16,
    IkLlamaQuantizationType.IQ5_KS_R16:   16,
    IkLlamaQuantizationType.IQ5_KS_R4:     4,
    IkLlamaQuantizationType.MXFP4_R8:      8,
    IkLlamaQuantizationType.Q2_0_R8:       8,
    IkLlamaQuantizationType.Q8_K128_R16:  16,
    IkLlamaQuantizationType.Q8_0_R16:     16,
    IkLlamaQuantizationType.Q8_K_R16:     16,
    IkLlamaQuantizationType.Q8_KV_R8:      8,
    IkLlamaQuantizationType.Q8_K_R8:       8,
}
# source: gguf-py/gguf/constants.py (GGML_ROW_META_SIZES)
QUANT_PER_ROW_DATA_SIZES: dict[IkLlamaQuantizationType, int] = {
    IkLlamaQuantizationType.IQ1_BN:      2,
    IkLlamaQuantizationType.IQ2_BN:      4,
    IkLlamaQuantizationType.IQ4_KS:      4,
    IkLlamaQuantizationType.IQ2_KS:      2,
    IkLlamaQuantizationType.IQ4_KSS:     4,
    IkLlamaQuantizationType.Q8_K16:     20,
    IkLlamaQuantizationType.Q8_KV:       8,
    IkLlamaQuantizationType.IQ5_KS:      4,
    IkLlamaQuantizationType.IQ2_KT:      4,
    IkLlamaQuantizationType.IQ3_KT:      4,
    IkLlamaQuantizationType.IQ4_KT:      4,
    IkLlamaQuantizationType.IQ3_KS:      2,
    IkLlamaQuantizationType.IQ2_KL:      2,
    IkLlamaQuantizationType.IQ1_KT:      4,
    IkLlamaQuantizationType.NVFP4_KS:    4,
    IkLlamaQuantizationType.F8_E4M3_KS: 16,
    IkLlamaQuantizationType.IQ4_NT:      6,  # differs from 4, the value from ik_llama.cpp's gguf-py (4 for data + 2 for padding on trellis coding)
    IkLlamaQuantizationType.IQ3_NT:      6,  # differs from 4, the value from ik_llama.cpp's gguf-py (4 for data + 2 for padding on trellis coding)
    IkLlamaQuantizationType.IQ1_S_R4:    2,
    IkLlamaQuantizationType.IQ1_M_R4:    2,
    IkLlamaQuantizationType.IQ2_BN_R4:   4,
    IkLlamaQuantizationType.IQ4_KS_R4:   4,
    IkLlamaQuantizationType.IQ4_KS_R16:  4,
    IkLlamaQuantizationType.IQ3_KS_R16:  4,
    IkLlamaQuantizationType.IQ5_KS_R16:  4,
    IkLlamaQuantizationType.IQ5_KS_R4:   4,
    IkLlamaQuantizationType.Q8_KV_R8:    4,
}

# source: ggml/src/ggml.c (ggml_nbytes: hack for I2_S)
QUANT_PER_TENSOR_DATA_SIZES: dict[IkLlamaQuantizationType, int] = {
    # Only 4 bytes (of 32 bytes) are actually used
    # cf. <https://huggingface.co/jpacifico/Tercet-2B-bitnet-dpo-fr-i2_s-v0.1>
    IkLlamaQuantizationType.I2_S: 32,
}
# fmt: on
QUANTS_WITH_SPECIAL_SIZE_HANDLINGS_KT: set[IkLlamaQuantizationType] = {
    IkLlamaQuantizationType.IQ2_KT,
    IkLlamaQuantizationType.IQ3_KT,
    IkLlamaQuantizationType.IQ4_KT,
    IkLlamaQuantizationType.IQ1_KT,
}
QUANTS_WITH_SPECIAL_SIZE_HANDLINGS_Q8K: set[IkLlamaQuantizationType] = {
    IkLlamaQuantizationType.Q8_K,
    IkLlamaQuantizationType.Q8_K_R16,
}
QUANTS_WITH_SPECIAL_SIZE_HANDLINGS: set[IkLlamaQuantizationType] = {
    *QUANTS_WITH_SPECIAL_SIZE_HANDLINGS_KT,
    *QUANTS_WITH_SPECIAL_SIZE_HANDLINGS_Q8K,
    IkLlamaQuantizationType.IQ4_NT,
    IkLlamaQuantizationType.IQ3_NT,
    IkLlamaQuantizationType.IQ3_KS_R16,
}

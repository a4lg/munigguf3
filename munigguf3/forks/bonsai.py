# SPDX-FileCopyrightText: Authored by Tsukasa OI (with LLM assistance) in 2026.
# SPDX-License-Identifier: CC0-1.0

"""

Optional Module: PrismML's llama.cpp support for munigguf3

This module contains PrismML's quantization types to enable handling
GGUF files for that implementation.

It is also an example to show how to use
`DerivedQuantizationTypeBase` and `DerivedQuantizationTypeMeta`.

"""

from enum import unique

from munigguf3.munigguf3 import GGMLQuantizationType
from munigguf3.quants import DerivedQuantizationTypeBase, DerivedQuantizationTypeMeta

__all__ = ['PrismMLQuantizationType']


@unique
class PrismMLQuantizationType(
    DerivedQuantizationTypeBase, metaclass=DerivedQuantizationTypeMeta
):
    """`ggml_type` — on-disk type of a tensor's data."""

    PQ2_0 = 142
    # PTQ1_0 = 143  # Upstream support is merged.
    PQ1_0 = 144
    PQ2_0M = 145

    @property
    def block_size(self) -> int:
        if self.is_vanilla:
            return GGMLQuantizationType(self.value).block_size
        return QUANT_SIZES[self][0]

    @property
    def bytes_per_block(self) -> int:
        if self.is_vanilla:
            return GGMLQuantizationType(self.value).bytes_per_block
        return QUANT_SIZES[self][1]

    @property
    def is_quantized(self) -> bool:
        if self.is_vanilla:
            return GGMLQuantizationType(self.value).is_quantized
        # All new quantization methods are quantized.
        return True

    @property
    def additional_bytes_per_row(self) -> int:
        if self.is_vanilla:
            return GGMLQuantizationType(self.value).additional_bytes_per_row
        # All new quantization methods have zero additional bytes per row.
        return 0

    @property
    def interleaved_rows(self) -> int:
        if self.is_vanilla:
            return GGMLQuantizationType(self.value).interleaved_rows
        # All new quantization methods do not interleave rows.
        return 1

    @property
    def additional_bytes_per_tensor(self) -> int:
        if self.is_vanilla:
            return GGMLQuantizationType(self.value).additional_bytes_per_tensor
        # All new quantization methods have zero additional bytes per tensor.
        return 0

    @classmethod
    def get_matching_quant_version(cls) -> int | None:
        # Don't care about "general.quantization_version".
        return None

    # You may omit this if you don't need to override default "display names".
    def __str__(self) -> str:
        # Just use the default behavior.
        return super().__str__()


# fmt: off
QUANT_SIZES: dict[PrismMLQuantizationType, tuple[int, int]] = {
    # Note: EnumType['NAME'] must be used to make enum accesses mypy-clean.
    # sources: ggml/include/ggml.h and ggml/src/ggml-common.h.
    PrismMLQuantizationType['PQ2_0']:   (128, 2 + 32),      # 34
    PrismMLQuantizationType['PQ1_0']:   ( 64, 2 + 8),       # 10
    PrismMLQuantizationType['PQ2_0M']:  (128, 2 + 2 + 32),  # 36
}
# fmt: on

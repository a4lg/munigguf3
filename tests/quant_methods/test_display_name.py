"""Tests display names (and bahavior when overridden)."""

import pytest

from munigguf3 import (
    DerivedQuantizationTypeBase,
    DerivedQuantizationTypeMeta,
    GGMLQuantizationType,
    GGMLQuantizationTypeBase,
)


class DerivedQuantizationType(
    DerivedQuantizationTypeBase, metaclass=DerivedQuantizationTypeMeta
):
    NAMED = 1000
    UNNAMED = 1001

    @property
    def block_size(self) -> int:
        if self.is_vanilla:
            return GGMLQuantizationType(self.value).block_size
        return 1

    @property
    def bytes_per_block(self) -> int:
        if self.is_vanilla:
            return GGMLQuantizationType(self.value).bytes_per_block
        return 1

    @property
    def is_quantized(self) -> bool:
        if self.is_vanilla:
            return GGMLQuantizationType(self.value).is_quantized
        return True

    @property
    def additional_bytes_per_row(self) -> int:
        if self.is_vanilla:
            return GGMLQuantizationType(self.value).additional_bytes_per_row
        return 0

    @property
    def interleaved_rows(self) -> int:
        if self.is_vanilla:
            return GGMLQuantizationType(self.value).interleaved_rows
        return 1

    @property
    def additional_bytes_per_tensor(self) -> int:
        if self.is_vanilla:
            return GGMLQuantizationType(self.value).additional_bytes_per_tensor
        return 0

    @classmethod
    def get_matching_quant_version(cls) -> int | None:
        return None

    def __str__(self) -> str:
        if self.is_vanilla:
            return str(GGMLQuantizationType(self.value))
        elif self == DerivedQuantizationType.NAMED:
            return 'Named!'
        else:
            return super().__str__()


@pytest.mark.parametrize(
    'quant, name',
    [
        (GGMLQuantizationType.I8, 'I8'),
        (GGMLQuantizationType.Q4_K, 'Q4_K'),
        (DerivedQuantizationType.NAMED, 'Named!'),
        (DerivedQuantizationType.UNNAMED, 'UNNAMED'),
    ],
)
def test_quant_known_bpw(quant: GGMLQuantizationTypeBase, name: str) -> None:
    assert str(quant) == name

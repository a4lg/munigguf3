"""Test fork (derived) member precedence, origin tracking, and enum compatibility."""

from enum import IntEnum, auto, member, nonmember, unique
from typing import Self

import pytest

from munigguf3 import (
    DerivedQuantizationTypeBase,
    DerivedQuantizationTypeMeta,
    GGMLQuantizationType,
    GGMLQuantizationTypeBase,
)

ORIGIN_PROPERTY = 'is_vanilla'


@unique
class AddedFork(DerivedQuantizationTypeBase, metaclass=DerivedQuantizationTypeMeta):
    CUSTOM = 142


@unique
class ConflictingFork(
    DerivedQuantizationTypeBase, metaclass=DerivedQuantizationTypeMeta
):
    Q4_0 = 142  # Name collision only; vanilla value 2 must disappear.
    RENAMED = 0  # Value collision only; vanilla name F32 must disappear.
    Q4_1 = 1  # Collides with Q4_1's name and F16's value.
    Q5_0 = GGMLQuantizationType.Q5_0  # An explicit exact match is still fork-specific.


@pytest.mark.parametrize('quant', GGMLQuantizationType)
def test_added_members(quant: GGMLQuantizationType) -> None:
    added = AddedFork[quant.name]
    assert type(added) is AddedFork
    assert added.value == quant.value
    assert added.is_vanilla
    assert AddedFork(quant.value) is added


def test_added_enum_and_origin_property() -> None:
    assert issubclass(AddedFork, GGMLQuantizationTypeBase)
    assert not issubclass(AddedFork, GGMLQuantizationType)
    assert list(AddedFork.__members__) == ['CUSTOM', *GGMLQuantizationType.__members__]
    assert not AddedFork.CUSTOM.is_vanilla
    assert type(AddedFork.CUSTOM) is AddedFork
    assert isinstance(AddedFork.__dict__['is_vanilla'], property)
    with pytest.raises(AttributeError):
        setattr(AddedFork.CUSTOM, ORIGIN_PROPERTY, True)
    # Building a fork must not mutate vanilla.
    assert 'CUSTOM' not in GGMLQuantizationType.__members__
    assert not hasattr(GGMLQuantizationType.F32, 'is_vanilla')


def test_name_and_value_precedence() -> None:
    explicit = {'Q4_0': 142, 'RENAMED': 0, 'Q4_1': 1, 'Q5_0': 6}
    inherited = {
        name: quant.value
        for name, quant in GGMLQuantizationType.__members__.items()
        if name not in explicit and quant.value not in explicit.values()
    }
    assert {
        name: quant.value for name, quant in ConflictingFork.__members__.items()
    } == explicit | inherited
    for name, quant in ConflictingFork.__members__.items():
        assert type(quant) is ConflictingFork
        assert quant.is_vanilla == (name in inherited)
        assert ConflictingFork(quant.value) is quant
    assert 'F32' not in ConflictingFork.__members__
    assert 'F16' not in ConflictingFork.__members__
    for value in (2, 3):
        with pytest.raises(ValueError):
            _ = ConflictingFork(value)


def test_aliases_auto_and_non_members() -> None:
    class AliasedFork(
        DerivedQuantizationTypeBase, metaclass=DerivedQuantizationTypeMeta
    ):
        _ignore_ = 'scratch'
        scratch = 0
        helper = nonmember(1)
        FIRST = member(142)
        SECOND = auto()
        ALIAS = FIRST
        F32 = FIRST  # Even an alias name suppresses the corresponding vanilla member.

        @property
        def label(self) -> str:
            return f'{self.name}:{self.value}'

    assert AliasedFork.SECOND.value == 142 + 1
    assert AliasedFork['ALIAS'] is AliasedFork.FIRST
    assert AliasedFork['F32'] is AliasedFork.FIRST
    assert not AliasedFork.ALIAS.is_vanilla
    assert not AliasedFork.F32.is_vanilla
    assert AliasedFork.FIRST.label == 'FIRST:142'
    assert AliasedFork(1).is_vanilla
    assert 'scratch' not in AliasedFork.__members__
    assert 'helper' not in AliasedFork.__members__
    with pytest.raises(ValueError):
        _ = AliasedFork(0)


def test_direct_and_indirect_bases() -> None:
    class DirectFork(GGMLQuantizationTypeBase, metaclass=DerivedQuantizationTypeMeta):
        CUSTOM = 142

    class Intermediate(GGMLQuantizationTypeBase):
        @property
        def label(self) -> str:
            return self.name

    class IndirectFork(Intermediate, metaclass=DerivedQuantizationTypeMeta):
        CUSTOM = 143

    for fork in (DirectFork, IndirectFork):
        assert issubclass(fork, GGMLQuantizationTypeBase)
        assert getattr(fork(0), ORIGIN_PROPERTY) is True
        assert getattr(fork['CUSTOM'], ORIGIN_PROPERTY) is False
        assert type(fork(0)) is fork
    assert IndirectFork(0).label == 'F32'


def test_no_explicit_members() -> None:
    class VanillaOnly(
        DerivedQuantizationTypeBase, metaclass=DerivedQuantizationTypeMeta
    ):
        pass

    assert list(VanillaOnly.__members__) == list(GGMLQuantizationType.__members__)
    assert all(quant.is_vanilla for quant in VanillaOnly)


def test_unrelated_base_is_rejected() -> None:
    with pytest.raises(
        TypeError, match='^Unrelated must inherit from GGMLQuantizationTypeBase$'
    ):

        class Unrelated(IntEnum, metaclass=DerivedQuantizationTypeMeta):
            CUSTOM = 142

    with pytest.raises(
        TypeError, match='^NoBase must inherit from GGMLQuantizationTypeBase$'
    ):

        class NoBase(metaclass=DerivedQuantizationTypeMeta):
            CUSTOM = 142


def test_non_integer_values_are_rejected() -> None:
    with pytest.raises(
        TypeError, match='^quantization type CUSTOM must have an integer value$'
    ):

        class NonInteger(
            DerivedQuantizationTypeBase, metaclass=DerivedQuantizationTypeMeta
        ):
            CUSTOM = '142'


def test_custom_constructors_are_rejected() -> None:
    class CustomConstructor(GGMLQuantizationTypeBase):
        def __new__(cls, value: int) -> Self:
            obj = int.__new__(cls, value)
            obj._value_ = value
            return obj

    with pytest.raises(
        TypeError, match='^custom quantization member constructors are not supported$'
    ):

        class InheritedConstructor(
            CustomConstructor, metaclass=DerivedQuantizationTypeMeta
        ):
            CUSTOM = 142

    with pytest.raises(
        TypeError, match='^custom quantization member constructors are not supported$'
    ):

        class ExplicitConstructor(
            DerivedQuantizationTypeBase, metaclass=DerivedQuantizationTypeMeta
        ):
            CUSTOM = 142

            def __new__(cls, value: int) -> Self:
                obj = int.__new__(cls, value)
                obj._value_ = value
                return obj


def test_origin_property_cannot_be_redefined() -> None:
    with pytest.raises(TypeError, match='^is_vanilla is supplied by the metaclass$'):

        class RedefinedOrigin(
            DerivedQuantizationTypeBase, metaclass=DerivedQuantizationTypeMeta
        ):
            CUSTOM = 142

            @property
            def is_vanilla(self) -> bool:
                return True


def test_vanilla_names_cannot_be_non_members() -> None:
    with pytest.raises(
        TypeError, match='^vanilla quant F32 conflicts with a non-member$'
    ):

        class ConflictingProperty(
            DerivedQuantizationTypeBase, metaclass=DerivedQuantizationTypeMeta
        ):
            @property
            def F32(self) -> str:
                return 'helper'

    with pytest.raises(
        TypeError, match='^vanilla quant F32 conflicts with a non-member$'
    ):

        class IgnoredVanillaName(
            DerivedQuantizationTypeBase, metaclass=DerivedQuantizationTypeMeta
        ):
            _ignore_ = 'F32'
            F32 = 999


def test_unique_still_rejects_explicit_aliases() -> None:
    with pytest.raises(ValueError, match='duplicate values found'):

        @unique
        class DuplicateFork(
            DerivedQuantizationTypeBase, metaclass=DerivedQuantizationTypeMeta
        ):
            CUSTOM = 142
            ALIAS = 142

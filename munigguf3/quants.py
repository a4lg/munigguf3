# SPDX-FileCopyrightText: Copyright (C) 2026 Tsukasa OI.
# SPDX-License-Identifier: MIT

"""

Optional Module: Helper to streamline llama.cpp fork support

"""

# Implemented by Codex (GPT-6.1 Sol) with minor human adjustments.

from __future__ import annotations

from enum import EnumDict, EnumType
from typing import Any

from .munigguf3 import GGMLQuantizationType, GGMLQuantizationTypeBase

__all__ = [
    'DerivedQuantizationTypeBase',
    'DerivedQuantizationTypeMeta',
]


class DerivedQuantizationTypeMeta(EnumType):
    """
    Add non-conflicting vanilla members to a fork's quantization enum.

    The enum must inherit from `GGMLQuantizationTypeBase` (possibly
    indirectly). Define fork members with integer values, as in `IntEnum`;
    `auto()` and aliases are supported. Custom member constructors are not
    supported.

    Explicit members take precedence by both name and value, even when they
    match a vanilla member exactly. They appear first, followed by the vanilla
    subset in its original order. All members belong to the new enum.
    `is_vanilla` is a generated, read-only property: it returns
    `False` for explicit (new) members and `True` for the appended subset
    (originally on `GGMLQuantizationType`).

    Other quantization properties must be implemented by the fork. Use
    `DerivedQuantizationTypeBase` for a typed declaration of the generated
    property, and see `munigguf3.forks.bonsai` for property delegation examples.
    """

    def __new__(
        metacls,
        cls: str,
        bases: tuple[type, ...],
        classdict: EnumDict,
        **kwds: Any,
    ) -> DerivedQuantizationTypeMeta:
        if not any(issubclass(base, GGMLQuantizationTypeBase) for base in bases):
            raise TypeError(f'{cls} must inherit from GGMLQuantizationTypeBase')
        if '__new__' in classdict or any(
            '__new_member__' in base.__dict__
            for direct_base in bases
            for base in direct_base.__mro__
        ):
            raise TypeError('custom quantization member constructors are not supported')
        ignored_names = classdict.get('_ignore_', [])
        if 'is_vanilla' in classdict or 'is_vanilla' in ignored_names:
            raise TypeError('is_vanilla is supplied by the metaclass')

        own_names = set(classdict.member_names)
        own_values: set[int] = set()
        for name in own_names:
            value = classdict[name]
            if not isinstance(value, int):
                raise TypeError(f'quantization type {name} must have an integer value')
            own_values.add(value)

        vanilla_values: set[int] = set()
        for name, quant in GGMLQuantizationType.__members__.items():
            if name in own_names or quant.value in own_values:
                continue
            if name in classdict or name in ignored_names:
                raise TypeError(f'vanilla quant {name} conflicts with a non-member')
            classdict[name] = quant.value
            vanilla_values.add(quant.value)

        def is_vanilla(self: GGMLQuantizationTypeBase) -> bool:
            return self.value in vanilla_values

        classdict['is_vanilla'] = property(is_vanilla)
        return super().__new__(metacls, cls, bases, classdict, **kwds)


class DerivedQuantizationTypeBase(GGMLQuantizationTypeBase):
    """
    Memberless, typed base to pair with ``DerivedQuantizationTypeMeta``.

    The main reason why this base class exists is to make this library
    and the user implementation mostly mypy-clean without quirks.
    The `is_vanilla` property is set by `DerivedQuantizationTypeMeta` but
    mypy does not support arbitrary metaclasses.  This class provides the
    skeleton implementation that mypy understands.
    """

    @property
    def is_vanilla(self) -> bool:
        """Implemented by `DerivedQuantizationTypeMeta` on each fork."""
        raise NotImplementedError

"""Check how GGUFMetadataValue stores constructor and setter inputs."""

import struct
from collections.abc import Callable

import numpy as np
import pytest
from numpy.typing import NDArray

from munigguf3 import GGUFMetadataValue, GGUFMetadataValueType

NUMPY_TYPES = [
    np.uint8,
    np.uint16,
    np.uint32,
    np.uint64,
    np.int8,
    np.int16,
    np.int32,
    np.int64,
    np.float32,
    np.float64,
    np.bool_,
]


def test_default_value_is_empty_string() -> None:
    assert GGUFMetadataValue().value == ''
    assert GGUFMetadataValue(None).value == ''


@pytest.mark.parametrize('scalar_type', [*NUMPY_TYPES, str])
def test_immutable_scalar_is_retained(
    scalar_type: Callable[[int], np.generic | str],
) -> None:
    initial = scalar_type(0)
    replacement = scalar_type(1)
    meta = GGUFMetadataValue(initial)
    assert meta.value is initial
    meta.value = replacement
    assert meta.value is replacement


def test_complex_bytes_are_retained() -> None:
    # Complex arrays take raw bytes through the factory and the setter.
    initial = struct.pack('<IQB', GGUFMetadataValueType.UINT8, 1, 0)
    replacement = struct.pack('<IQB', GGUFMetadataValueType.UINT8, 1, 1)
    meta = GGUFMetadataValue.from_partially_read_complex(1, initial)
    assert meta.value is initial
    meta.value = replacement
    assert meta.value is replacement


def store_array(
    source: NDArray[np.generic] | list[str], use_setter: bool
) -> GGUFMetadataValue:
    if not use_setter:
        return GGUFMetadataValue(source)

    # Start with a different length so a skipped assignment cannot pass.
    initial = (
        np.zeros(1, dtype=source.dtype) if isinstance(source, np.ndarray) else ['old']
    )
    meta = GGUFMetadataValue(initial)
    meta.value = source
    return meta


@pytest.mark.parametrize('use_setter', [False, True], ids=['constructor', 'setter'])
@pytest.mark.parametrize('dtype', NUMPY_TYPES)
@pytest.mark.parametrize('items', [(), (0, 1)], ids=['empty', 'nonempty'])
def test_numpy_array_is_copied(
    items: tuple[int, ...], dtype: type[np.generic], use_setter: bool
) -> None:
    source = np.array(items, dtype=dtype)
    meta = store_array(source, use_setter)

    source.fill(1)
    assert meta.value is not source
    assert not np.shares_memory(meta.value, source)
    assert meta.length == len(items)
    np.testing.assert_array_equal(meta.value, np.array(items, dtype=dtype), strict=True)


@pytest.mark.parametrize('use_setter', [False, True], ids=['constructor', 'setter'])
def test_numpy_view_is_copied(use_setter: bool) -> None:
    base = np.array([1, 2, 3], dtype='>i2')
    source = base[::2]
    source.flags.writeable = False
    meta = store_array(source, use_setter)

    base[:] = 0
    assert not np.shares_memory(meta.value, base)
    np.testing.assert_array_equal(
        meta.value, np.array([1, 3], dtype='>i2'), strict=True
    )


@pytest.mark.parametrize('use_setter', [False, True], ids=['constructor', 'setter'])
@pytest.mark.parametrize('items', [(), ('ABC', 'あ')], ids=['empty', 'nonempty'])
def test_string_list_is_copied(items: tuple[str, ...], use_setter: bool) -> None:
    source = list(items)
    meta = store_array(source, use_setter)

    source[:] = ['changed']
    assert meta.value is not source
    assert meta.value == list(items)
    assert meta.length == len(items)

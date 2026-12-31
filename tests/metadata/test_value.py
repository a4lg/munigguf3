"""
Test metadata value (simple)
"""

import io
import math
import re
import typing

import numpy as np
import pytest

from munigguf3.munigguf3 import GGUFMetadataValue, GGUFMetadataValueType

TESTCASES = [
    pytest.param(
        b'\x00\x00\x00\x00\x23',
        np.uint8(0x23),
        'UINT8',
        None,
        id='UINT8',
    ),
    pytest.param(
        b'\x00\x00\x00\x00\x00',
        np.uint8(0x00),
        'UINT8',
        None,
        id='UINT8_MIN',
    ),
    pytest.param(
        b'\x00\x00\x00\x00\xff',
        np.uint8(0xFF),
        'UINT8',
        None,
        id='UINT8_MAX',
    ),
    pytest.param(
        b'\x01\x00\x00\x00\x9f',
        np.int8(-0x80 + 0x1F),
        'INT8',
        None,
        id='INT8',
    ),
    pytest.param(
        b'\x01\x00\x00\x00\x80',
        np.int8(-0x80),
        'INT8',
        None,
        id='INT8_MIN',
    ),
    pytest.param(
        b'\x01\x00\x00\x00\x7f',
        np.int8(+0x7F),
        'INT8',
        None,
        id='INT8_MAX',
    ),
    pytest.param(
        b'\x02\x00\x00\x00\x34\x12',
        np.uint16(0x1234),
        'UINT16',
        None,
        id='UINT16',
    ),
    pytest.param(
        b'\x02\x00\x00\x00\x00\x00',
        np.uint16(0x0000),
        'UINT16',
        None,
        id='UINT16_MIN',
    ),
    pytest.param(
        b'\x02\x00\x00\x00\xff\xff',
        np.uint16(0xFFFF),
        'UINT16',
        None,
        id='UINT16_MAX',
    ),
    pytest.param(
        b'\x03\x00\x00\x00\x8a\x97',
        np.int16(-0x8000 + 0x178A),
        'INT16',
        None,
        id='INT16',
    ),
    pytest.param(
        b'\x03\x00\x00\x00\x00\x80',
        np.int16(-0x8000),
        'INT16',
        None,
        id='INT16_MIN',
    ),
    pytest.param(
        b'\x03\x00\x00\x00\xff\x7f',
        np.int16(+0x7FFF),
        'INT16',
        None,
        id='INT16_MAX',
    ),
    pytest.param(
        b'\x04\x00\x00\x00\x98\xba\xdc\xfe',
        np.uint32(0xFEDCBA98),
        'UINT32',
        None,
        id='UINT32',
    ),
    pytest.param(
        b'\x04\x00\x00\x00\x00\x00\x00\x00',
        np.uint32(0x00000000),
        'UINT32',
        None,
        id='UINT32_MIN',
    ),
    pytest.param(
        b'\x04\x00\x00\x00\xff\xff\xff\xff',
        np.uint32(0xFFFFFFFF),
        'UINT32',
        None,
        id='UINT32_MAX',
    ),
    pytest.param(
        b'\x05\x00\x00\x00\xce\x80\xf4\xe3',
        np.int32(-0x80000000 + 0x63F480CE),
        'INT32',
        None,
        id='INT32',
    ),
    pytest.param(
        b'\x05\x00\x00\x00\x00\x00\x00\x80',
        np.int32(-0x80000000),
        'INT32',
        None,
        id='INT32_MIN',
    ),
    pytest.param(
        b'\x05\x00\x00\x00\xff\xff\xff\x7f',
        np.int32(+0x7FFFFFFF),
        'INT32',
        None,
        id='INT32_MAX',
    ),
    pytest.param(
        b'\x0a\x00\x00\x00\xef\xcd\xab\x89\x67\x45\x23\x01',
        np.uint64(0x0123456789ABCDEF),
        'UINT64',
        None,
        id='UINT64',
    ),
    pytest.param(
        b'\x0a\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00',
        np.uint64(0x0000000000000000),
        'UINT64',
        None,
        id='UINT64_MIN',
    ),
    pytest.param(
        b'\x0a\x00\x00\x00\xff\xff\xff\xff\xff\xff\xff\xff',
        np.uint64(0xFFFFFFFFFFFFFFFF),
        'UINT64',
        None,
        id='UINT64_MAX',
    ),
    pytest.param(
        b'\x0b\x00\x00\x00\x1e\xdb\x7d\x35\x39\x91\x9b\xbc',
        np.int64(-0x8000000000000000 + 0x3C9B9139357DDB1E),
        'INT64',
        None,
        id='INT64',
    ),
    pytest.param(
        b'\x0b\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x80',
        np.int64(-0x8000000000000000),
        'INT64',
        None,
        id='INT64_MIN',
    ),
    pytest.param(
        b'\x0b\x00\x00\x00\xff\xff\xff\xff\xff\xff\xff\x7f',
        np.int64(+0x7FFFFFFFFFFFFFFF),
        'INT64',
        None,
        id='INT64_MAX',
    ),
    pytest.param(
        b'\x07\x00\x00\x00\x00',
        np.bool_(False),
        'BOOL',
        None,
        id='BOOL_0',
    ),
    pytest.param(
        b'\x07\x00\x00\x00\x01',
        np.bool_(True),
        'BOOL',
        None,
        id='BOOL_1',
    ),
    pytest.param(
        b'\x06\x00\x00\x00\x00\x00\x00\x00',
        np.float32(+0.0),
        'FLOAT32',
        None,
        id='FLOAT32_PZERO',
    ),
    pytest.param(
        b'\x06\x00\x00\x00\x00\x00\x00\x80',
        np.float32(-0.0),
        'FLOAT32',
        None,
        id='FLOAT32_NZERO',
    ),
    pytest.param(
        b'\x06\x00\x00\x00\x00\x20\x00\x42',
        np.float32(+32.03125),
        'FLOAT32',
        None,
        id='FLOAT32_FIN',
    ),
    pytest.param(
        b'\x06\x00\x00\x00\x00\x00\x80\xff',
        np.float32(-math.inf),
        'FLOAT32',
        None,
        id='FLOAT32_NINF',
    ),
    pytest.param(
        b'\x0c\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00',
        np.float64(+0.0),
        'FLOAT64',
        None,
        id='FLOAT64_PZERO',
    ),
    pytest.param(
        b'\x0c\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x80',
        np.float64(-0.0),
        'FLOAT64',
        None,
        id='FLOAT64_PZERO',
    ),
    pytest.param(
        b'\x0c\x00\x00\x00\x00\x00\x00\x00\x00\x04\x40\x40',
        np.float64(+32.03125),
        'FLOAT64',
        None,
        id='FLOAT64_FIN',
    ),
    pytest.param(
        b'\x0c\x00\x00\x00\x00\x00\x00\x00\x00\x00\xf0\xff',
        np.float64(-math.inf),
        'FLOAT64',
        None,
        id='FLOAT64_NINF',
    ),
    pytest.param(
        b'\x08\x00\x00\x00\x03\x00\x00\x00\x00\x00\x00\x00ABC',
        'ABC',
        'STRING',
        None,
        id='STRING_1',
    ),
    pytest.param(
        b'\x08\x00\x00\x00\x03\x00\x00\x00\x00\x00\x00\x00\xe3\x81\x82',
        '\u3042',
        'STRING',
        None,
        id='STRING_2',
    ),
    pytest.param(
        # UINT32(ARRAY) + UINT32(TYPE:INT8) + UINT64(4) + data...
        b'\x09\x00\x00\x00\x01\x00\x00\x00\x04\x00\x00\x00\x00\x00\x00\x00'
        + b'\x01\x02\x03\x04',
        np.array([1, 2, 3, 4], dtype=np.int8),
        'INT8[4]',
        4,
        id='ARRAY_INT8',
    ),
    pytest.param(
        # UINT32(ARRAY) + UINT32(TYPE:UINT8) + UINT64(5) + data...
        b'\x09\x00\x00\x00\x00\x00\x00\x00\x05\x00\x00\x00\x00\x00\x00\x00'
        + b'\x01\x02\x03\x04\x05',
        np.array([1, 2, 3, 4, 5], dtype=np.uint8),
        'UINT8[5]',
        5,
        id='ARRAY_UINT8',
    ),
    pytest.param(
        # UINT32(ARRAY) + UINT32(TYPE:UINT16) + UINT64(3) + data...
        b'\x09\x00\x00\x00\x02\x00\x00\x00\x03\x00\x00\x00\x00\x00\x00\x00'
        + b'\x01\x00\x02\x00\x03\x00',
        np.array([1, 2, 3], dtype='>u2'),
        'UINT16[3]',
        3,
        id='ARRAY_UINT16',
    ),
    pytest.param(
        # UINT32(ARRAY) + UINT32(TYPE:STRING) + UINT64(2) + data...
        b'\x09\x00\x00\x00\x08\x00\x00\x00\x02\x00\x00\x00\x00\x00\x00\x00'
        + b'\x03\x00\x00\x00\x00\x00\x00\x00ABC'
        + b'\x03\x00\x00\x00\x00\x00\x00\x00\xe3\x81\x82',
        ['ABC', '\u3042'],
        'STRING[2]',
        2,
        id='ARRAY_STR',
    ),
]


@pytest.mark.parametrize(
    'binary, value',
    [
        (b'\x07\x00\x00\x00\x00', False),
        (b'\x07\x00\x00\x00\x01', True),
    ],
)
def test_valid_bool_deserialize(binary: bytes, value: bool) -> None:
    # Byte value 2 (or greater) is invalid as boolean.
    meta = GGUFMetadataValue.from_raw_value_bytes(binary)
    assert isinstance(meta.value, np.generic)
    assert meta.value.item() == value


@pytest.mark.parametrize(
    'binary',
    [
        b'\x07\x00\x00\x00\x02',  # The first invalid value
        b'\x07\x00\x00\x00\xff',  # The last invalid value
    ],
)
def test_invalid_bool_deserialize(binary: bytes) -> None:
    # Byte value 2 (or greater) is invalid as boolean.
    with pytest.raises(ValueError, match='^boolean metadata has invalid value$'):
        _ = GGUFMetadataValue.from_raw_value_bytes(binary)


@pytest.mark.parametrize(
    'binary, value',
    [
        # Length 2 (last 2 bytes represent boolean values)
        (
            b'\x09\x00\x00\x00\x07\x00\x00\x00\x02\x00\x00\x00\x00\x00\x00\x00\x00\x00',
            [False, False],
        ),
        (
            b'\x09\x00\x00\x00\x07\x00\x00\x00\x02\x00\x00\x00\x00\x00\x00\x00\x00\x01',
            [False, True],
        ),
        (
            b'\x09\x00\x00\x00\x07\x00\x00\x00\x02\x00\x00\x00\x00\x00\x00\x00\x01\x00',
            [True, False],
        ),
        (
            b'\x09\x00\x00\x00\x07\x00\x00\x00\x02\x00\x00\x00\x00\x00\x00\x00\x01\x01',
            [True, True],
        ),
    ],
)
def test_valid_bool_array_deserialize(binary: bytes, value: list[bool]) -> None:
    # Byte value 2 (or greater) is invalid as boolean.
    meta = GGUFMetadataValue.from_raw_value_bytes(binary)
    assert isinstance(meta.value, np.ndarray)
    assert meta.value.tolist() == value


@pytest.mark.parametrize(
    'binary',
    [
        # Last 2 bytes are "boolean" values and one of the elements is invalid.
        b'\x09\x00\x00\x00\x07\x00\x00\x00\x02\x00\x00\x00\x00\x00\x00\x00\x02\x01',
        b'\x09\x00\x00\x00\x07\x00\x00\x00\x02\x00\x00\x00\x00\x00\x00\x00\xff\x01',
        b'\x09\x00\x00\x00\x07\x00\x00\x00\x02\x00\x00\x00\x00\x00\x00\x00\x02\x00',
        b'\x09\x00\x00\x00\x07\x00\x00\x00\x02\x00\x00\x00\x00\x00\x00\x00\xff\x00',
        b'\x09\x00\x00\x00\x07\x00\x00\x00\x02\x00\x00\x00\x00\x00\x00\x00\x00\x02',
        b'\x09\x00\x00\x00\x07\x00\x00\x00\x02\x00\x00\x00\x00\x00\x00\x00\x00\xff',
        b'\x09\x00\x00\x00\x07\x00\x00\x00\x02\x00\x00\x00\x00\x00\x00\x00\x01\x02',
        b'\x09\x00\x00\x00\x07\x00\x00\x00\x02\x00\x00\x00\x00\x00\x00\x00\x01\xff',
    ],
)
def test_invalid_bool_array_deserialize(binary: bytes) -> None:
    # Byte value 2 (or greater) is invalid as boolean.
    with pytest.raises(
        ValueError, match='^boolean array metadata contains an invalid value$'
    ):
        _ = GGUFMetadataValue.from_raw_value_bytes(binary)


@pytest.mark.parametrize('binary, value, tstr, olen', TESTCASES)
def test_value_deserialize(
    binary: bytes, value: typing.Any, tstr: str, olen: int | None
) -> None:
    reader = io.BytesIO(binary)
    meta = GGUFMetadataValue.deserialize_value(reader)
    assert meta.typestr == tstr
    assert meta.length is olen  # 2D+ arrays: None
    assert meta.raw_length is olen  # 2D+ arrays: raw value
    assert meta.is_array == (olen is not None)  # for 1D arrays
    assert not meta.is_complex
    meta_value = meta.value
    if isinstance(value, np.ndarray):
        meta_value = typing.cast(np.ndarray, meta_value)
        # Check dtype (exact match) and all elements
        assert meta_value.dtype == value.dtype.newbyteorder('<')
        assert np.all(meta_value == value)
    else:
        assert meta_value == value
    # Check whether all data are loaded (and the stream position is updated).
    assert reader.tell() == len(binary)
    # If the input data is insufficient, raise an error.
    with pytest.raises(OSError, match='^could not read the exact size from the input'):
        reader = io.BytesIO(binary[:-1])
        _ = GGUFMetadataValue.deserialize_value(reader)


@pytest.mark.parametrize('binary, value, tstr, olen', TESTCASES)
def test_value_from_raw_bytes(
    binary: bytes, value: typing.Any, tstr: str, olen: int | None
) -> None:
    # Vendored from test_value_deserialize.
    meta = GGUFMetadataValue.from_raw_value_bytes(binary)
    assert meta.typestr == tstr
    assert meta.length is olen  # 2D+ arrays: None
    assert meta.raw_length is olen  # 2D+ arrays: raw value
    assert meta.is_array == (olen is not None)  # for 1D arrays
    assert not meta.is_complex
    meta_value = meta.value
    if isinstance(value, np.ndarray):
        meta_value = typing.cast(np.ndarray, meta_value)
        # Check dtype (exact match) and all elements
        assert meta_value.dtype == value.dtype.newbyteorder('<')
        assert np.all(meta_value == value)
    else:
        assert meta_value == value
    # Invalid (excess data)
    with pytest.raises(ValueError, match='^excess bytes after metadata value$'):
        _ = GGUFMetadataValue.from_raw_value_bytes(binary + b'\0')
    # If the input data is insufficient, raise an error.
    with pytest.raises(OSError, match='^could not read the exact size from the input'):
        _ = GGUFMetadataValue.from_raw_value_bytes(binary[:-1])


@pytest.mark.parametrize('binary, value, tstr, olen', TESTCASES)
def test_value_deserialize_skip(
    binary: bytes, value: typing.Any, tstr: str, olen: int | None
) -> None:
    # We skip the exact amount of bytes.
    reader = io.BytesIO(binary)
    GGUFMetadataValue.deserialize_and_skip_value(reader)
    assert reader.tell() == len(binary)
    # If the input data is insufficient, raise an error.
    with pytest.raises(OSError, match='^cannot seek by exact positive offset$'):
        reader = io.BytesIO(binary[:-1])
        GGUFMetadataValue.deserialize_and_skip_value(reader)


@pytest.mark.parametrize('binary, value, tstr, olen', TESTCASES)
def test_value_construct(
    binary: bytes, value: typing.Any, tstr: str, olen: int | None
) -> None:
    meta = GGUFMetadataValue(value)
    assert meta.typestr == tstr
    assert meta.length is olen  # 2D+ arrays: None
    assert meta.raw_length is olen  # 2D+ arrays: raw value
    assert meta.is_array == (olen is not None)  # for 1D arrays
    assert not meta.is_complex


@pytest.mark.parametrize('binary, value, tstr, olen', TESTCASES)
def test_value_serialize(
    binary: bytes, value: typing.Any, tstr: str, olen: int | None
) -> None:
    meta = GGUFMetadataValue(value)
    writer = io.BytesIO()
    meta.serialize(writer)
    assert writer.tell() == len(binary)
    assert writer.getvalue() == binary


def test_value_be_array() -> None:
    INPUT = [0x0819, 0x2A3B, 0x4C5D]
    VALUE_BYTES_BE = b'\x08\x19\x2a\x3b\x4c\x5d'
    VALUE_BYTES_LE = b'\x19\x08\x3b\x2a\x5d\x4c'

    # Big-endian NumPy arrays are accepted by the constructor
    # (byte order is ignored when determining the metadata type).
    value = np.array(INPUT, dtype='>i2')
    assert value.tobytes() == VALUE_BYTES_BE
    meta = GGUFMetadataValue(value)
    assert meta.typestr == 'INT16[3]'

    # Big-endian NumPy arrays are serialized as little-endian data.
    writer = io.BytesIO()
    meta.serialize(writer)
    # UINT32(ARRAY) + UINT32(TYPE:INT16) + UINT64(LEN:3) + LE data...
    assert writer.getvalue() == (
        b'\x09\x00\x00\x00'
        + b'\x03\x00\x00\x00'
        + b'\x03\x00\x00\x00\x00\x00\x00\x00'
        + VALUE_BYTES_LE
    )


@pytest.mark.parametrize('binary, value, tstr, olen', TESTCASES)
def test_value_no_set_raw_length_on_simple(
    binary: bytes, value: typing.Any, tstr: str, olen: int | None
) -> None:
    # set_raw_length() is valid only on complex types.
    meta = GGUFMetadataValue(value)
    with pytest.raises(
        TypeError,
        match='^this operation is only valid for complex types \\(i\\.e\\. 2D\\+ arrays\\)$',
    ):
        meta.set_raw_length(0)


def test_value_as_u32ish_valid() -> None:
    # u32 is expected.
    assert GGUFMetadataValue(np.uint32(0x12345678)).value_as_u32ish == 0x12345678
    assert GGUFMetadataValue(np.uint32(0xFFFFFFFF)).value_as_u32ish == 0xFFFFFFFF
    # Smaller integer types (scalar) are acceptable.
    assert GGUFMetadataValue(np.uint8(0x12)).value_as_u32ish == 0x12
    assert GGUFMetadataValue(np.int8(0x12)).value_as_u32ish == 0x12
    # Larger integer types (scalar) are acceptable as long as the value fits in u32.
    assert GGUFMetadataValue(np.uint64(0x12345678)).value_as_u32ish == 0x12345678
    assert GGUFMetadataValue(np.int64(0x12345678)).value_as_u32ish == 0x12345678
    # 1D arrays are acceptable (extracts the first element).
    assert (
        GGUFMetadataValue(
            np.array([0x12345678, 0xFEDCBA98], dtype=np.uint32)
        ).value_as_u32ish
        == 0x12345678
    )
    assert (
        GGUFMetadataValue(
            np.array([0xFEDCBA98, 0x12345678], dtype=np.int64)
        ).value_as_u32ish
        == 0xFEDCBA98
    )


def test_value_as_u32ish_invalid_scalar() -> None:
    # Cannot extract values from FP.
    with pytest.raises(TypeError, match='^not an integer type or an array thereof$'):
        _ = GGUFMetadataValue(np.float32(1.0)).value_as_u32ish
    # Cannot extract values if overflow occurs.
    with pytest.raises(ValueError, match='^out of range$'):
        _ = GGUFMetadataValue(np.int32(-1)).value_as_u32ish
    with pytest.raises(ValueError, match='^out of range$'):
        _ = GGUFMetadataValue(np.int64(1 << 32)).value_as_u32ish


def test_value_try_as_u32ish_invalid_scalar() -> None:
    # Cannot extract values from FP.
    assert GGUFMetadataValue(np.float32(1.0)).try_get_value_as_u32ish() is None
    # Cannot extract values if overflow occurs.
    assert GGUFMetadataValue(np.int32(-1)).try_get_value_as_u32ish() is None
    assert GGUFMetadataValue(np.int64(1 << 32)).try_get_value_as_u32ish() is None


def test_value_as_u32ish_invalid_array() -> None:
    # Cannot extract values from an empty array.
    with pytest.raises(TypeError, match='^cannot load from an empty array$'):
        _ = GGUFMetadataValue(np.array([], dtype=np.uint32)).value_as_u32ish
    # Cannot extract values from FP array.
    with pytest.raises(TypeError, match='^not an integer type or an array thereof$'):
        _ = GGUFMetadataValue(np.array([1.0, 2.0], dtype=np.float32)).value_as_u32ish
    # Cannot extract values if overflow occurs.
    with pytest.raises(ValueError, match='^out of range$'):
        _ = GGUFMetadataValue(np.array([-1, 2], dtype=np.int32)).value_as_u32ish
    with pytest.raises(ValueError, match='^out of range$'):
        _ = GGUFMetadataValue(np.array([1 << 32, 0], dtype=np.int64)).value_as_u32ish


def test_value_try_as_u32ish_invalid_array() -> None:
    # Cannot extract values from an empty array.
    assert (
        GGUFMetadataValue(np.array([], dtype=np.uint32)).try_get_value_as_u32ish()
        is None
    )
    # Cannot extract values from FP array.
    assert (
        GGUFMetadataValue(
            np.array([1.0, 2.0], dtype=np.float32)
        ).try_get_value_as_u32ish()
        is None
    )
    # Cannot extract values if overflow occurs.
    assert (
        GGUFMetadataValue(np.array([-1, 2], dtype=np.int32)).try_get_value_as_u32ish()
        is None
    )
    assert (
        GGUFMetadataValue(
            np.array([1 << 32, 0], dtype=np.int64)
        ).try_get_value_as_u32ish()
        is None
    )


def test_value_set_type_safety_scalar_np() -> None:
    meta = GGUFMetadataValue(np.uint16(2))
    meta.value = np.uint16(1)
    np.testing.assert_array_equal(meta.value, np.uint16(1), strict=True)
    with pytest.raises(TypeError, match='^cannot change the metadata type$'):
        meta.value = np.uint8(0)  # Needs exact match.
    with pytest.raises(TypeError, match='^cannot change the metadata type$'):
        meta.value = 'A'
    with pytest.raises(TypeError, match='^cannot change the metadata type$'):
        meta.value = np.array([3], dtype=np.uint16)  # Needs exact match.
    with pytest.raises(TypeError, match='^cannot change the metadata type$'):
        meta.value = ['A', 'B', 'C']
    with pytest.raises(TypeError, match='^cannot change the metadata type$'):
        meta.value = b'INVALID_RAW_BYTES'


def test_value_set_type_safety_scalar_str() -> None:
    meta = GGUFMetadataValue('ABC')
    meta.value = '\u3042'
    assert meta.value == '\u3042'
    with pytest.raises(TypeError, match='^cannot change the metadata type$'):
        meta.value = np.int8(0)
    with pytest.raises(TypeError, match='^cannot change the metadata type$'):
        meta.value = np.array([1, 2, 3], dtype=np.uint8)
    with pytest.raises(TypeError, match='^cannot change the metadata type$'):
        meta.value = ['DEF']  # Needs exact match.
    with pytest.raises(TypeError, match='^cannot change the metadata type$'):
        meta.value = b'INVALID_RAW_BYTES'


def test_value_set_type_safety_array_np() -> None:
    meta = GGUFMetadataValue(np.array([4, 5, 6, 7], dtype=np.uint16))
    # As long as the type is preserved, array size can be changed.
    assert meta.length == 4
    meta.value = np.array([1, 2, 3], dtype=np.uint16)
    np.testing.assert_array_equal(
        meta.value, np.array([1, 2, 3], dtype=np.uint16), strict=True
    )
    assert meta.length == 3
    # But we cannot change the type.
    with pytest.raises(TypeError, match='^cannot change the metadata type$'):
        meta.value = np.uint16(0)
    with pytest.raises(TypeError, match='^cannot change the metadata type$'):
        meta.value = 'A'
    with pytest.raises(TypeError, match='^cannot change the metadata type$'):
        meta.value = np.array([1, 2, 3], dtype=np.uint8)  # Needs exact match.
    with pytest.raises(TypeError, match='^cannot change the metadata type$'):
        meta.value = ['A', 'B', 'C']
    with pytest.raises(TypeError, match='^cannot change the metadata type$'):
        meta.value = b'INVALID_RAW_BYTES'


def test_value_set_type_safety_array_str() -> None:
    meta = GGUFMetadataValue(['ABC', '\u3042'])
    # As long as the type is preserved, list size can be changed.
    assert meta.length == 2
    meta.value = ['DEF', '\u3044\u3046', '0']
    assert meta.value == ['DEF', '\u3044\u3046', '0']
    assert meta.length == 3
    # But we cannot change the type.
    with pytest.raises(TypeError, match='^cannot change the metadata type$'):
        meta.value = np.int32(1)
    with pytest.raises(TypeError, match='^cannot change the metadata type$'):
        meta.value = 'A'  # Needs exact match.
    with pytest.raises(TypeError, match='^cannot change the metadata type$'):
        meta.value = np.array([1, 2], dtype=np.int32)
    with pytest.raises(TypeError, match='^cannot change the metadata type$'):
        meta.value = b'INVALID_RAW_BYTES'


@pytest.mark.parametrize(
    'value',
    [
        [1],
        [1.0, 2, 'true'],
        [True, False],
        ['A', 'B', False],
        ['A', True, 'C'],
    ],
)
def test_value_construct_unsupported_array(value: typing.Any) -> None:
    # Array must be list[str].
    with pytest.raises(
        TypeError, match=r'^if `value` is a list, it must be list\[str\]$'
    ):
        _ = GGUFMetadataValue(value)


@pytest.mark.parametrize(
    'fmtstr, dtype, expected',
    [
        ('u1', np.uint8, GGUFMetadataValueType.UINT8),
        ('u2', np.uint16, GGUFMetadataValueType.UINT16),
        ('u4', np.uint32, GGUFMetadataValueType.UINT32),
        ('u8', np.uint64, GGUFMetadataValueType.UINT64),
        ('i1', np.int8, GGUFMetadataValueType.INT8),
        ('i2', np.int16, GGUFMetadataValueType.INT16),
        ('i4', np.int32, GGUFMetadataValueType.INT32),
        ('i8', np.int64, GGUFMetadataValueType.INT64),
        ('f4', np.float32, GGUFMetadataValueType.FLOAT32),
        ('f8', np.float64, GGUFMetadataValueType.FLOAT64),
        ('b1', np.bool_, GGUFMetadataValueType.BOOL),
    ],
)
def test_value_tag_from_dtype(
    fmtstr: str, dtype: type[np.generic], expected: GGUFMetadataValueType
) -> None:
    # Test string dtype and dtype created from string:
    # GGUFMetadataValueType.from_numpy() ignores endianness.
    for s in [fmtstr, f'<{fmtstr}', f'>{fmtstr}']:
        assert GGUFMetadataValueType.try_from_numpy(np.dtype(s)) is expected
        assert GGUFMetadataValueType.from_numpy(np.dtype(s)) == expected
        assert GGUFMetadataValueType.from_numpy(np.array([], dtype=s).dtype) == expected
        assert (
            GGUFMetadataValueType.from_numpy(np.array([], dtype=np.dtype(s)).dtype)
            == expected
        )
    # Test object dtype (scalar / vector).
    assert GGUFMetadataValueType.try_from_numpy(dtype().dtype) is expected
    assert GGUFMetadataValueType.from_numpy(dtype().dtype) == expected
    assert GGUFMetadataValueType.from_numpy(np.array([], dtype=dtype).dtype) == expected


@pytest.mark.parametrize(
    'dstr, value',
    [
        ('float16', np.float16(1.0)),
        ('complex64', np.complex64(1.0)),
        ('complex128', np.complex128(1.0)),
        ('datetime64[D]', np.datetime64('2000-01-01')),
        ('timedelta64[s]', np.timedelta64(1, 's')),
    ],
)
def test_value_construct_unsupported_numpy_scalar(dstr: str, value: typing.Any) -> None:
    # GGUFMetadataValueType.from_numpy() must reject NumPy types
    # not in GGUF_VALUE_INFO_MAP_FIXED (indirectly, via scalar path).
    assert GGUFMetadataValueType.try_from_numpy(value.dtype) is None
    with pytest.raises(
        TypeError,
        match=f'^NumPy type {re.escape(dstr)} is not supported by this library$',
    ):
        _ = GGUFMetadataValue(value)


@pytest.mark.parametrize(
    'dstr, value',
    [
        ('float16', np.array([1.0, 2.0], dtype=np.float16)),
        ('complex64', np.array([1.0, 2.0], dtype=np.complex64)),
        ('complex128', np.array([1.0, 2.0], dtype=np.complex128)),
        ('datetime64[D]', np.array(['2000-01-01'], dtype='datetime64[D]')),
        ('timedelta64[s]', np.array([1], dtype='timedelta64[s]')),
    ],
)
def test_value_construct_unsupported_numpy_array(dstr: str, value: typing.Any) -> None:
    # GGUFMetadataValueType.from_numpy() must reject NumPy types
    # not in GGUF_VALUE_INFO_MAP_FIXED (indirectly, via 1D array path).
    assert GGUFMetadataValueType.try_from_numpy(value.dtype) is None
    with pytest.raises(
        TypeError,
        match=f'^NumPy type {re.escape(dstr)} is not supported by this library$',
    ):
        _ = GGUFMetadataValue(value)

"""
Test metadata value (complex)
"""

import io
import struct

import numpy as np
import pytest

from munigguf3 import GGUFMetadataValue

# Regular 2D matrix (3x3)
# [[0x01, 0x02, 0x03], [0x11, 0x12, 0x13], [0x21, 0x22, 0x23]]
TESTCASE_2D_MATRIX = (
    b'\x09\x00\x00\x00'  # gguf_metadata_kv_t.value_type
    + b'\x09\x00\x00\x00'  # gguf_metadata_kv_t.value.array.type
    + b'\x03\x00\x00\x00\x00\x00\x00\x00'  # gguf_metadata_kv_t.value.array.len
    + b'\x00\x00\x00\x00'  # gguf_metadata_kv_t.value.array.array[0].type (UINT8)
    + b'\x03\x00\x00\x00\x00\x00\x00\x00'  # gguf_metadata_kv_t.value.array.array[0].len
    + b'\x01\x02\x03'  #  gguf_metadata_kv_t.value.array.array[0].array (uint8_t[3])
    + b'\x00\x00\x00\x00'  # gguf_metadata_kv_t.value.array.array[1].type (UINT8)
    + b'\x03\x00\x00\x00\x00\x00\x00\x00'  # gguf_metadata_kv_t.value.array.array[1].len
    + b'\x11\x12\x13'  #  gguf_metadata_kv_t.value.array.array[1].array (uint8_t[3])
    + b'\x00\x00\x00\x00'  # gguf_metadata_kv_t.value.array.array[2].type (UINT8)
    + b'\x03\x00\x00\x00\x00\x00\x00\x00'  # gguf_metadata_kv_t.value.array.array[2].len
    + b'\x21\x22\x23'  #  gguf_metadata_kv_t.value.array.array[2].array (uint8_t[3])
)

# Jagged 2D array (1,2,3)
# [[0x01], [0x11, 0x12], [0x21, 0x22, 0x23]]
TESTCASE_JAGGED = (
    b'\x09\x00\x00\x00'  # gguf_metadata_kv_t.value_type
    + b'\x09\x00\x00\x00'  # gguf_metadata_kv_t.value.array.type
    + b'\x03\x00\x00\x00\x00\x00\x00\x00'  # gguf_metadata_kv_t.value.array.len
    + b'\x02\x00\x00\x00'  # gguf_metadata_kv_t.value.array.array[0].type (UINT16)
    + b'\x01\x00\x00\x00\x00\x00\x00\x00'  # gguf_metadata_kv_t.value.array.array[0].len
    + b'\x01\x00'  #  gguf_metadata_kv_t.value.array.array[0].array (uint16_t[1])
    + b'\x02\x00\x00\x00'  # gguf_metadata_kv_t.value.array.array[1].type (UINT16)
    + b'\x02\x00\x00\x00\x00\x00\x00\x00'  # gguf_metadata_kv_t.value.array.array[1].len
    + b'\x11\x00\x12\x00'  #  gguf_metadata_kv_t.value.array.array[1].array (uint16_t[2])
    + b'\x02\x00\x00\x00'  # gguf_metadata_kv_t.value.array.array[2].type (UINT16)
    + b'\x03\x00\x00\x00\x00\x00\x00\x00'  # gguf_metadata_kv_t.value.array.array[2].len
    + b'\x21\x00\x22\x00\x23\x00'  #  gguf_metadata_kv_t.value.array.array[2].array (uint16_t[3])
)

# Heterogenous 2D array (STRING, INT16)
# [['A', 'BC', '\U04000000'], [0x81, 0x82]]
# Note that, '\U04000000' is invalid per the current Unicode spec.
# But, the complex parser in GGUFMetadataValue does not check its validity.
TESTCASE_HETEROGENOUS = (
    b'\x09\x00\x00\x00'  # gguf_metadata_kv_t.value_type
    + b'\x09\x00\x00\x00'  # gguf_metadata_kv_t.value.array.type
    + b'\x02\x00\x00\x00\x00\x00\x00\x00'  # gguf_metadata_kv_t.value.array.len
    + b'\x08\x00\x00\x00'  # gguf_metadata_kv_t.value.array.array[0].type (STRING)
    + b'\x03\x00\x00\x00\x00\x00\x00\x00'  # gguf_metadata_kv_t.value.array.array[0].len
    + b'\x01\x00\x00\x00\x00\x00\x00\x00A'  #  gguf_metadata_kv_t.value.array.array[0].array[0] (gguf_string_t)
    + b'\x02\x00\x00\x00\x00\x00\x00\x00BC'  #  gguf_metadata_kv_t.value.array.array[0].array[1] (gguf_string_t)
    + b'\x06\x00\x00\x00\x00\x00\x00\x00\xfc\x84\x80\x80\x80\x80'  #  gguf_metadata_kv_t.value.array.array[0].array[2] (gguf_string_t)
    + b'\x03\x00\x00\x00'  # gguf_metadata_kv_t.value.array.array[1].type (INT16)
    + b'\x02\x00\x00\x00\x00\x00\x00\x00'  # gguf_metadata_kv_t.value.array.array[1].len
    + b'\x81\x00\x82\x00'  #  gguf_metadata_kv_t.value.array.array[1].array (int16_t[2])
)

# [
#   [[0x01, 0x02, 0x03], [0x11, 0x12, 0x13], [0x21, 0x22, 0x23]],
#   [[0x01], [0x11, 0x12], [0x21, 0x22, 0x23]],
#   [['A', 'BC', '\U04000000'], [0x81, 0x82]],
# ]
TESTCASE_HETEROGENOUS_3D = (
    b'\x09\x00\x00\x00'  # gguf_metadata_kv_t.value_type
    + b'\x09\x00\x00\x00'  # gguf_metadata_kv_t.value.array.type
    + b'\x03\x00\x00\x00\x00\x00\x00\x00'  # gguf_metadata_kv_t.value.array.len
    # Append 2D_MATRIX case except head value_type (not a part of gguf_metadata_value_t).
    + TESTCASE_2D_MATRIX[4:]  # gguf_metadata_kv_t.value.array.array[0]
    # Append JAGGED case except head value_type (not a part of gguf_metadata_value_t).
    + TESTCASE_JAGGED[4:]  # gguf_metadata_kv_t.value.array.array[1]
    # Append HETEROGENOUS case except head value_type (not a part of gguf_metadata_value_t).
    + TESTCASE_HETEROGENOUS[4:]  # gguf_metadata_kv_t.value.array.array[2]
)

# [[
#   [[0x01, 0x02, 0x03], [0x11, 0x12, 0x13], [0x21, 0x22, 0x23]],
#   [[0x01], [0x11, 0x12], [0x21, 0x22, 0x23]],
#   [['A', 'BC', '\U04000000'], [0x81, 0x82]],
# ]]
TESTCASE_HETEROGENOUS_4D = (
    b'\x09\x00\x00\x00'  # gguf_metadata_kv_t.value_type
    + b'\x09\x00\x00\x00'  # gguf_metadata_kv_t.value.array.type
    + b'\x01\x00\x00\x00\x00\x00\x00\x00'  # gguf_metadata_kv_t.value.array.len
    # Append HETEROGENOUS_3D case except head value_type (not a part of gguf_metadata_value_t).
    + TESTCASE_HETEROGENOUS_3D[4:]  # gguf_metadata_kv_t.value.array.array[0]
)

# [[
#   [[0x01, 0x02, 0x03], [0x11, 0x12, 0x13], [0x21, 0x22, 0x23]],
#   [[0x01], [0x11, 0x12], [0x21, 0x22, 0x23]],
#   [['A', 'BC', '\U04000000'], [0x81, 0x82]],
# ]] * 2
TESTCASE_HETEROGENOUS_4D_2 = (
    b'\x09\x00\x00\x00'  # gguf_metadata_kv_t.value_type
    + b'\x09\x00\x00\x00'  # gguf_metadata_kv_t.value.array.type
    + b'\x02\x00\x00\x00\x00\x00\x00\x00'  # gguf_metadata_kv_t.value.array.len
    # Append HETEROGENOUS_3D case except head value_type (not a part of gguf_metadata_value_t).
    + TESTCASE_HETEROGENOUS_3D[4:] * 2  # gguf_metadata_kv_t.value.array.array[0..=1]
)

TESTCASES = [
    TESTCASE_2D_MATRIX,
    TESTCASE_JAGGED,
    TESTCASE_HETEROGENOUS,
    TESTCASE_HETEROGENOUS_3D,
    TESTCASE_HETEROGENOUS_4D,
    TESTCASE_HETEROGENOUS_4D_2,
]


@pytest.mark.parametrize('binary', TESTCASES)
def test_value_complex_deserialize(binary: bytes) -> None:
    reader = io.BytesIO(binary)
    meta = GGUFMetadataValue.deserialize_value(reader)
    assert meta.typestr == 'COMPLEX'
    assert meta.is_complex
    # Reconstruct head 16 bytes (ARRAY + ARRAY + raw_length) to compare
    assert (
        b'\x09\x00\x00\x00\x09\x00\x00\x00'
        + struct.pack('<Q', meta.raw_length)
        + meta.value
        == binary
    )
    # Check whether all data are loaded (and the stream position is updated).
    assert reader.tell() == len(binary)
    # If the input data is insufficient, raise an error.
    with pytest.raises(OSError, match='^could not read the exact size from the input'):
        reader = io.BytesIO(binary[:-1])
        _ = GGUFMetadataValue.deserialize_value(reader)


@pytest.mark.parametrize('binary', TESTCASES)
def test_value_complex_from_raw_bytes(binary: bytes) -> None:
    # Vendored from test_value_complex_deserialize.
    meta = GGUFMetadataValue.from_raw_value_bytes(binary)
    assert meta.typestr == 'COMPLEX'
    assert meta.is_complex
    # Reconstruct head 16 bytes (ARRAY + ARRAY + raw_length) to compare
    assert (
        b'\x09\x00\x00\x00\x09\x00\x00\x00'
        + struct.pack('<Q', meta.raw_length)
        + meta.value
        == binary
    )
    # Invalid (excess data)
    with pytest.raises(ValueError, match='^excess bytes after metadata value$'):
        _ = GGUFMetadataValue.from_raw_value_bytes(binary + b'\0')
    # If the input data is insufficient, raise an error.
    with pytest.raises(OSError, match='^could not read the exact size from the input'):
        _ = GGUFMetadataValue.from_raw_value_bytes(binary[:-1])


def test_value_complex_deserialize_2() -> None:
    # [[0x01, 0x02, 0x03], [0x11, 0x12, 0x13], [0x21, 0x22, 0x23]]
    meta = GGUFMetadataValue.from_raw_value_bytes(TESTCASE_JAGGED)
    assert meta.raw_length == 3
    # [[0x01], [0x11, 0x12], [0x21, 0x22, 0x23]]
    meta = GGUFMetadataValue.from_raw_value_bytes(TESTCASE_JAGGED)
    assert meta.raw_length == 3
    # [['A', 'BC', '\u3042'], [0x11, 0x12]]
    meta = GGUFMetadataValue.from_raw_value_bytes(TESTCASE_HETEROGENOUS)
    assert meta.raw_length == 2
    # Heterogenous (3D)
    meta = GGUFMetadataValue.from_raw_value_bytes(TESTCASE_HETEROGENOUS_3D)
    assert meta.raw_length == 3
    # Heterogenous (4D)
    meta = GGUFMetadataValue.from_raw_value_bytes(TESTCASE_HETEROGENOUS_4D)
    assert meta.raw_length == 1
    # Heterogenous (4D) double
    meta = GGUFMetadataValue.from_raw_value_bytes(TESTCASE_HETEROGENOUS_4D_2)
    assert meta.raw_length == 2


@pytest.mark.parametrize('binary', TESTCASES)
def test_value_complex_various(binary: bytes) -> None:
    meta = GGUFMetadataValue.from_raw_value_bytes(binary)
    assert meta.length is None
    assert meta.try_get_value_as_u32ish() is None
    with pytest.raises(TypeError, match='^invalid operation for complex type$'):
        _ = meta.value_as_u32ish


@pytest.mark.parametrize('binary', TESTCASES)
def test_value_complex_deserialize_skip(binary: bytes) -> None:
    # We skip the exact amount of bytes.
    reader = io.BytesIO(binary)
    GGUFMetadataValue.deserialize_and_skip_value(reader)
    assert reader.tell() == len(binary)
    # If the input data is insufficient, raise an error.
    with pytest.raises(OSError, match='^cannot seek by exact positive offset$'):
        reader = io.BytesIO(binary[:-1])
        GGUFMetadataValue.deserialize_and_skip_value(reader)


@pytest.mark.parametrize('binary', TESTCASES)
def test_value_complex_cannot_construct(binary: bytes) -> None:
    # Complex values must be "constructed" using deserialization.
    MATCH_STR = r'^type not supported for GGUF metadata \(specify NumPy scalars / 1D arrays for scalar / numeric array metadata\)$'
    with pytest.raises(TypeError, match=MATCH_STR):
        _ = GGUFMetadataValue(binary)
    with pytest.raises(TypeError, match=MATCH_STR):
        _ = GGUFMetadataValue(binary[16:])


@pytest.mark.parametrize('binary', TESTCASES)
def test_value_complex_serialize(binary: bytes) -> None:
    meta = GGUFMetadataValue.from_raw_value_bytes(binary)
    writer = io.BytesIO()
    meta.serialize(writer)
    assert writer.getvalue() == binary


@pytest.mark.parametrize('binary', TESTCASES)
def test_value_complex_set_raw_length(binary: bytes) -> None:
    # set_raw_length() valid on complex types.
    # In this test, we construct a metadata with an invalid length and
    # check that the length is still trusted (even if invalid).
    meta = GGUFMetadataValue.from_raw_value_bytes(binary)
    meta.set_raw_length(0x0123456789ABCDEF)
    writer = io.BytesIO()
    meta.serialize(writer)
    assert (
        writer.getvalue()
        == b'\x09\x00\x00\x00\x09\x00\x00\x00'
        + b'\xef\xcd\xab\x89\x67\x45\x23\x01'
        + binary[16:]
    )
    # Try to deserialize the invalid data and check the error.
    # Note: 0x0123456789ABCDEF > orig_len
    # (it causes a `struct.error` while reading `gguf_metadata_kv_t.value.array.array[orig_len].type`)
    with pytest.raises(struct.error):
        _ = GGUFMetadataValue.from_raw_value_bytes(writer.getvalue())


def test_value_complex_set_type_safety() -> None:
    # raw_length and value are separately managed.
    meta = GGUFMetadataValue.from_raw_value_bytes(TESTCASE_JAGGED)
    assert meta.raw_length == 3
    # Correct serialization requires raw_length == 2 but not updated automatically.
    meta.value = TESTCASE_HETEROGENOUS[16:]
    assert meta.raw_length == 3
    assert meta.value == TESTCASE_HETEROGENOUS[16:]
    meta.set_raw_length(2)
    assert meta.raw_length == 2
    # Also, the value itself is not checked (can be invalid in this class
    # for simplicity; *only* results in a corrupted metadata).
    meta.value = b'INVALID_BYTES_VALUE'
    assert meta.raw_length == 2
    assert meta.value == b'INVALID_BYTES_VALUE'
    # Changing the type is prohibited.
    with pytest.raises(TypeError, match='^cannot change the metadata type$'):
        meta.value = np.uint8(0)
    with pytest.raises(TypeError, match='^cannot change the metadata type$'):
        meta.value = 'A'
    with pytest.raises(TypeError, match='^cannot change the metadata type$'):
        meta.value = np.array([3], dtype=np.uint16)
    with pytest.raises(TypeError, match='^cannot change the metadata type$'):
        meta.value = ['A', 'B', 'C']

"""
Tests internal IO methods in `Data`.
"""

import io

import pytest

from munigguf3.munigguf3 import Data

from ..stream import PreservedStreamPosition

LARGE_BUF_SIZE = 256


def test_data_read_exact() -> None:
    reader = io.BytesIO(b'ABC')

    # From offset 0
    with PreservedStreamPosition(reader):
        assert Data.read_exact(reader, 1) == b'A'
    with PreservedStreamPosition(reader):
        assert Data.read_exact(reader, 2) == b'AB'
    with PreservedStreamPosition(reader):
        assert Data.read_exact(reader, 3) == b'ABC'
    with (
        PreservedStreamPosition(reader),
        pytest.raises(
            OSError, match='^could not read the exact size from the input \\(3 != 4\\)$'
        ),
    ):
        _ = Data.read_exact(reader, 4)
    with (
        PreservedStreamPosition(reader),
        pytest.raises(
            OSError, match='^could not read the exact size from the input \\(3 != 7\\)$'
        ),
    ):
        _ = Data.read_exact(reader, 7)

    # From offset 2
    reader.seek(2, io.SEEK_SET)
    with PreservedStreamPosition(reader):
        assert Data.read_exact(reader, 1) == b'C'
    with (
        PreservedStreamPosition(reader),
        pytest.raises(
            OSError, match='^could not read the exact size from the input \\(1 != 2\\)$'
        ),
    ):
        _ = Data.read_exact(reader, 2)


@pytest.mark.parametrize(
    'value_bytes, value_int',
    [
        (b'\x04\x03\x02\x01', 0x01020304),
        (b'\xef\xcd\xab\x89', 0x89ABCDEF),
    ],
)
def test_data_io_u32(value_bytes: bytes, value_int: int) -> None:
    TYPE_SIZE = 4
    # Test reader alone
    assert Data.read_u32(io.BytesIO(value_bytes)) == value_int
    # Test writer alone
    writer = io.BytesIO(b'\0' * LARGE_BUF_SIZE)
    Data.write_u32(value_int, writer)
    assert writer.tell() == TYPE_SIZE
    value = writer.getvalue()
    assert len(value) == LARGE_BUF_SIZE
    assert value[:TYPE_SIZE] == value_bytes
    assert value[TYPE_SIZE:] == b'\0' * (LARGE_BUF_SIZE - TYPE_SIZE)
    # Test roundtrip 1
    writer = io.BytesIO()
    Data.write_u32(Data.read_u32(io.BytesIO(value_bytes)), writer)
    assert writer.getvalue() == value_bytes
    # Test roundtrip 2
    Data.write_u32(value_int, rw := io.BytesIO())
    assert Data.read_u32(io.BytesIO(rw.getvalue())) == value_int


@pytest.mark.parametrize(
    'value_bytes, value_int',
    [
        (b'\x08\x07\x06\x05\x04\x03\x02\x01', 0x0102030405060708),
        (b'\x67\x45\x23\x01\xef\xcd\xab\x89', 0x89ABCDEF01234567),
    ],
)
def test_data_io_u64(value_bytes: bytes, value_int: int) -> None:
    TYPE_SIZE = 8
    # Test reader alone
    assert Data.read_u64(io.BytesIO(value_bytes)) == value_int
    # Test writer alone
    writer = io.BytesIO(b'\0' * LARGE_BUF_SIZE)
    Data.write_u64(value_int, writer)
    assert writer.tell() == TYPE_SIZE
    value = writer.getvalue()
    assert len(value) == LARGE_BUF_SIZE
    assert value[:TYPE_SIZE] == value_bytes
    assert value[TYPE_SIZE:] == b'\0' * (LARGE_BUF_SIZE - TYPE_SIZE)
    # Test roundtrip 1
    writer = io.BytesIO()
    Data.write_u64(Data.read_u64(io.BytesIO(value_bytes)), writer)
    assert writer.getvalue() == value_bytes
    # Test roundtrip 2
    Data.write_u64(value_int, rw := io.BytesIO())
    assert Data.read_u64(io.BytesIO(rw.getvalue())) == value_int

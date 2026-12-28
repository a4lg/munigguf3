"""
Tests IO methods in `GGUFString`.
"""

import io
import struct

import pytest

from munigguf3 import GGUFString

ASCII_BYTES = b'\x03\x00\x00\x00\x00\x00\x00\x00ABC'
ASCII_STR = 'ABC'
UTF8_BYTES = b'\x03\x00\x00\x00\x00\x00\x00\x00\xe3\x81\x82'
UTF8_STR = '\u3042'


def test_str_io() -> None:
    # ASCII
    assert GGUFString.deserialize(io.BytesIO(ASCII_BYTES)) == ASCII_STR
    # Unicode - UTF-8 (test using U+3042)
    assert GGUFString.deserialize(io.BytesIO(UTF8_BYTES)) == UTF8_STR


def test_str_io_invalid_io() -> None:
    # Ends too early (length)
    with pytest.raises(struct.error):
        _ = GGUFString.deserialize(io.BytesIO(b'\x03'))
    # Ends too early (string)
    with pytest.raises(
        OSError, match='^could not read the exact size from the input \\(2 != 3\\)$'
    ):
        _ = GGUFString.deserialize(
            io.BytesIO(b'\x03\x00\x00\x00\x00\x00\x00\x00\xe3\x81')
        )


@pytest.mark.parametrize(
    's',
    [ASCII_BYTES, UTF8_BYTES],
)
def test_str_io_invalid_length(s: bytes) -> None:
    assert len(s) == 8 + 3
    # Length exceeds the limit
    with pytest.raises(ValueError, match='^string is too long$'):
        _ = GGUFString.deserialize(io.BytesIO(s), 1)
    with pytest.raises(ValueError, match='^string is too long$'):
        _ = GGUFString.deserialize(io.BytesIO(s), 2)
    # Length *does not* exceed
    _ = GGUFString.deserialize(io.BytesIO(s), 3)


def test_str_io_invalid_utf8() -> None:
    # Invalid UTF-8 (formerly valid 6-byte sequence)
    with pytest.raises(UnicodeDecodeError):
        _ = GGUFString.deserialize(
            io.BytesIO(b'\x06\x00\x00\x00\x00\x00\x00\x00\xfc\x84\x80\x80\x80\x80')
        )
    # Invalid UTF-8 (invalid 8-byte sequence)
    with pytest.raises(UnicodeDecodeError):
        _ = GGUFString.deserialize(
            io.BytesIO(
                b'\x08\x00\x00\x00\x00\x00\x00\x00\xff\xa0\x80\x80\x80\x80\x80\x80'
            )
        )
    # Invalid UTF-8 (invalid "second" byte; patched U+3042 test)
    with pytest.raises(UnicodeDecodeError):
        _ = GGUFString.deserialize(
            io.BytesIO(b'\x03\x00\x00\x00\x00\x00\x00\x00\xe3\x00\x82')
        )
    with pytest.raises(UnicodeDecodeError):
        _ = GGUFString.deserialize(
            io.BytesIO(b'\x03\x00\x00\x00\x00\x00\x00\x00\xe3\x81\x00')
        )
    # Invalid UTF-8 (non-terminating; prefix of previously valid U+3042)
    with pytest.raises(UnicodeDecodeError):
        _ = GGUFString.deserialize(
            io.BytesIO(b'\x02\x00\x00\x00\x00\x00\x00\x00\xe3\x81')
        )
    # Invalid UTF-8 (redundant 3-byte U+0000)
    with pytest.raises(UnicodeDecodeError):
        _ = GGUFString.deserialize(
            io.BytesIO(b'\x03\x00\x00\x00\x00\x00\x00\x00\xe0\x80\x80')
        )


@pytest.mark.parametrize(
    's',
    [
        b'\x00\x00\x00\x00\x00\x00\x00\x00',
        b'\x01\x00\x00\x00\x00\x00\x00\x00A',
        b'\x03\x00\x00\x00\x00\x00\x00\x00ABC',
        b'\x03\x00\x00\x00\x00\x00\x00\x00\xe3\x81\x82',
        # Invalid UTF-8 Bytes (but the contents are not checked)
        b'\x06\x00\x00\x00\x00\x00\x00\x00\xfc\x84\x80\x80\x80\x80',
        b'\x08\x00\x00\x00\x00\x00\x00\x00\xff\xa0\x80\x80\x80\x80\x80\x80',
    ],
)
def test_str_io_ignore(s: bytes) -> None:
    reader = io.BytesIO(s)
    GGUFString.read_and_ignore(reader)
    assert reader.tell() == len(s)


@pytest.mark.parametrize(
    's',
    [ASCII_BYTES, UTF8_BYTES],
)
def test_str_io_ignore_invalid_length(s: bytes) -> None:
    assert len(s) == 8 + 3
    # Length exceeds the limit
    with pytest.raises(ValueError, match='^string is too long$'):
        GGUFString.read_and_ignore(io.BytesIO(s), 1)
    with pytest.raises(ValueError, match='^string is too long$'):
        GGUFString.read_and_ignore(io.BytesIO(s), 2)
    # Length *does not* exceed
    GGUFString.read_and_ignore(io.BytesIO(s), 3)


@pytest.mark.parametrize(
    's',
    [ASCII_BYTES, UTF8_BYTES],
)
def test_str_io_ignore_invalid_data(s: bytes) -> None:
    # Strip the last byte to make an invalid data that quit early
    s = s[:-1]
    with pytest.raises(OSError, match='^cannot seek by exact positive offset$'):
        GGUFString.read_and_ignore(io.BytesIO(s))


def test_str_io_output() -> None:
    # ASCII
    writer = io.BytesIO()
    GGUFString.serialize(ASCII_STR, writer)
    assert writer.getvalue() == ASCII_BYTES
    # Unicode - UTF-8 (test using U+3042)
    writer = io.BytesIO()
    GGUFString.serialize(UTF8_STR, writer)
    assert writer.getvalue() == UTF8_BYTES


# Both 3 bytes
@pytest.mark.parametrize(
    's',
    [ASCII_STR, UTF8_STR],
)
def test_str_io_output_invalid_length(s: str) -> None:
    assert len(s.encode('utf-8')) == 3
    # Byte length exceeds the limit
    writer = io.BytesIO()
    with pytest.raises(ValueError, match='^string is too long$'):
        GGUFString.serialize(s, writer, 1)
    writer = io.BytesIO()
    with pytest.raises(ValueError, match='^string is too long$'):
        GGUFString.serialize(s, writer, 2)
    # Length *does not* exceed
    writer = io.BytesIO()
    GGUFString.serialize(s, writer, 3)

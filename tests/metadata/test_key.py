"""
Test metadata key
"""

import io

import pytest

from munigguf3 import GGUFMetadataValue, GGUFString

from ..stream import PreservedStreamPosition


def test_key_length_valid() -> None:
    # 65535 (max key length)
    with PreservedStreamPosition(io.BytesIO()) as b:
        GGUFString.serialize('a' * 65535, b)
    assert GGUFMetadataValue.deserialize_key(b) == 'a' * 65535


def test_key_length_invalid() -> None:
    # 65536 (max key length + 1)
    with PreservedStreamPosition(io.BytesIO()) as b:
        GGUFString.serialize('a' * 65536, b)
    with pytest.raises(ValueError, match='^string is too long$'):
        _ = GGUFMetadataValue.deserialize_key(b)


def test_key_non_ascii() -> None:
    # <= 65535 (fits within the limit) but not ASCII (invalid as metadata key)
    assert len(('\u3042' * (65535 // 3)).encode('utf-8')) <= 65535
    with PreservedStreamPosition(io.BytesIO()) as b:
        GGUFString.serialize('\u3042' * (65535 // 3), b)
    with pytest.raises(UnicodeEncodeError):
        _ = GGUFMetadataValue.deserialize_key(b)

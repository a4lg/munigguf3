"""
Test metadata value tag
"""

import pytest

from munigguf3 import GGUFMetadataValue


def test_tag_invalid_scalar() -> None:
    # Invalid tag as gguf_metadata_kv_t.value_type (scalar path)

    # 0xffffffff
    with pytest.raises(
        ValueError, match='^4294967295 is not a valid GGUFMetadataValueType$'
    ):
        _ = GGUFMetadataValue.from_raw_value_bytes(b'\xff\xff\xff\xff')
    # 13
    with pytest.raises(ValueError, match='^13 is not a valid GGUFMetadataValueType$'):
        _ = GGUFMetadataValue.from_raw_value_bytes(b'\x0d\x00\x00\x00')


def test_tag_invalid_array() -> None:
    # Invalid tag as gguf_metadata_kv_t.value.array.type (array path)
    # Note: 9 is ARRAY.

    # 0xffffffff
    with pytest.raises(
        ValueError, match='^4294967295 is not a valid GGUFMetadataValueType$'
    ):
        _ = GGUFMetadataValue.from_raw_value_bytes(
            b'\x09\x00\x00\x00' + b'\xff\xff\xff\xff'
        )
    # 13
    with pytest.raises(ValueError, match='^13 is not a valid GGUFMetadataValueType$'):
        _ = GGUFMetadataValue.from_raw_value_bytes(
            b'\x09\x00\x00\x00' + b'\x0d\x00\x00\x00'
        )

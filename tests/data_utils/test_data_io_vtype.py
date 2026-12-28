"""
Tests internal `Data.read_metadata_vtype()`.
"""

import io

import pytest

from munigguf3.munigguf3 import Data, GGUFMetadataValueType


def test_data_io_vtype_valid() -> None:
    assert (
        Data.read_metadata_vtype(io.BytesIO(b'\x04\x00\x00\x00'))
        == GGUFMetadataValueType.UINT32
    )
    assert (
        Data.read_metadata_vtype(io.BytesIO(b'\x09\x00\x00\x00'))
        == GGUFMetadataValueType.ARRAY
    )


def test_data_io_vtype_invalid() -> None:
    # Invalid value (0xffffffff)
    with pytest.raises(
        ValueError, match='^4294967295 is not a valid GGUFMetadataValueType$'
    ):
        _ = Data.read_metadata_vtype(io.BytesIO(b'\xff\xff\xff\xff'))
    # Invalid value (13)
    with pytest.raises(ValueError, match='^13 is not a valid GGUFMetadataValueType$'):
        _ = Data.read_metadata_vtype(io.BytesIO(b'\x0d\x00\x00\x00'))

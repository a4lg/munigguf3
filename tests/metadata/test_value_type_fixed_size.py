"""
Tests `GGUFMetadataValueType.has_fixed_size`
"""

from munigguf3 import GGUFMetadataValueType


def test_type_fixed_size() -> None:
    # 11 fixed-size types
    assert GGUFMetadataValueType.UINT8.has_fixed_size
    assert GGUFMetadataValueType.UINT16.has_fixed_size
    assert GGUFMetadataValueType.UINT32.has_fixed_size
    assert GGUFMetadataValueType.UINT64.has_fixed_size
    assert GGUFMetadataValueType.INT8.has_fixed_size
    assert GGUFMetadataValueType.INT16.has_fixed_size
    assert GGUFMetadataValueType.INT32.has_fixed_size
    assert GGUFMetadataValueType.INT64.has_fixed_size
    assert GGUFMetadataValueType.FLOAT32.has_fixed_size
    assert GGUFMetadataValueType.FLOAT64.has_fixed_size
    assert GGUFMetadataValueType.BOOL.has_fixed_size
    # 2 variable-sized types
    assert not GGUFMetadataValueType.STRING.has_fixed_size
    assert not GGUFMetadataValueType.ARRAY.has_fixed_size

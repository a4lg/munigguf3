"""Read metadata produced by munigguf3 with the upstream GGUFReader."""

import struct
from pathlib import Path

import numpy as np
import pytest
from gguf import GGUFReader, GGUFValueType
from numpy.typing import NDArray

from munigguf3 import GGUFFile, GGUFMetadataValue

NUMERIC_VALUES: dict[GGUFValueType, NDArray[np.generic]] = {
    GGUFValueType.UINT8: np.array([255, 0, 1], dtype=np.uint8),
    GGUFValueType.INT8: np.array([-128, 0, 127], dtype=np.int8),
    GGUFValueType.UINT16: np.array([65535, 0x1234], dtype=np.uint16),
    GGUFValueType.INT16: np.array([-32768, 0x1234], dtype=np.int16),
    GGUFValueType.UINT32: np.array([2**32 - 1, 0x12345678], dtype=np.uint32),
    GGUFValueType.INT32: np.array([-(2**31), 0x12345678], dtype=np.int32),
    GGUFValueType.UINT64: np.array([2**64 - 1, 2**32 + 1], dtype=np.uint64),
    GGUFValueType.INT64: np.array([-(2**63), 2**63 - 1], dtype=np.int64),
    GGUFValueType.FLOAT32: np.array([-0.1, 123.5], dtype=np.float32),
    GGUFValueType.FLOAT64: np.array([1 + 2**-40, -3.25], dtype=np.float64),
    GGUFValueType.BOOL: np.array([True, False, True], dtype=np.bool_),
}


@pytest.mark.parametrize('tag', NUMERIC_VALUES, ids=lambda tag: tag.name)
def test_numeric_metadata(tmp_path: Path, tag: GGUFValueType) -> None:
    values = NUMERIC_VALUES[tag]
    model = GGUFFile()
    model.metadata['test.scalar'] = GGUFMetadataValue(values[0])
    model.metadata['test.array'] = GGUFMetadataValue(values)
    path = tmp_path / 'numeric.gguf'
    model.save(path)

    reader = GGUFReader(path)
    scalar = reader.fields['test.scalar']
    assert scalar.types == [tag]
    assert scalar.contents() == values[0].item()
    array = reader.fields['test.array']
    assert array.types == [GGUFValueType.ARRAY, tag]
    assert array.contents() == values.tolist()


def test_strings_and_empty_arrays(tmp_path: Path) -> None:
    model = GGUFFile()
    name = '日本語 🦙'
    tokens = ['<s>', '', 'a\0b', '你好', '👋']
    model.metadata['general.name'] = GGUFMetadataValue(name)
    model.metadata['general.description'] = GGUFMetadataValue('')
    model.metadata['test.labels'] = GGUFMetadataValue([])  # array of strings
    model.metadata['test.ids'] = GGUFMetadataValue(np.array([], dtype=np.uint32))
    model.metadata['tokenizer.ggml.tokens'] = GGUFMetadataValue(tokens)
    path = tmp_path / 'strings.gguf'
    model.save(path)

    reader = GGUFReader(path)
    assert reader.fields['general.name'].types == [GGUFValueType.STRING]
    assert reader.fields['general.name'].contents() == name
    assert reader.fields['general.description'].contents() == ''
    for key, tag in [
        ('test.labels', GGUFValueType.STRING),
        ('test.ids', GGUFValueType.UINT32),
    ]:
        field = reader.fields[key]
        assert field.types[0] == GGUFValueType.ARRAY
        # gguf 0.19 omits the element type from types for an empty array.
        assert field.parts[-2].item() == tag
        assert field.contents() == []
    token_list = reader.fields['tokenizer.ggml.tokens']
    assert token_list.types == [GGUFValueType.ARRAY, GGUFValueType.STRING]
    assert token_list.contents() == tokens


def test_nested_jagged_array(tmp_path: Path) -> None:
    model = GGUFFile()
    # Jagged array: [[-3, 7], [-43]]
    rows = struct.pack('<IQ2h', GGUFValueType.INT16, 2, -3, 7) + struct.pack(
        '<IQh', GGUFValueType.INT16, 1, -43
    )
    model.metadata['test.rows'] = GGUFMetadataValue.from_partially_read_complex(2, rows)
    model.metadata['test.after'] = GGUFMetadataValue('end')
    path = tmp_path / 'rows.gguf'
    model.save(path)

    reader = GGUFReader(path)
    field = reader.fields['test.rows']
    assert field.types == [
        GGUFValueType.ARRAY,
        GGUFValueType.ARRAY,
        GGUFValueType.INT16,
    ]
    # GGUFReader flattens the elements of nested arrays.
    assert field.contents() == [-3, 7, -43]
    assert reader.fields['test.after'].contents() == 'end'


def test_nested_heterogenous_array(tmp_path: Path) -> None:
    model = GGUFFile()
    # Heterogenous array: [['A', 'BC', 'DEF'], [0x81, 0x82]]
    model.metadata['test.rows'] = GGUFMetadataValue.from_raw_value_bytes(
        b'\x09\x00\x00\x00'  # gguf_metadata_kv_t.value_type
        + b'\x09\x00\x00\x00'  # gguf_metadata_kv_t.value.array.type
        + b'\x02\x00\x00\x00\x00\x00\x00\x00'  # gguf_metadata_kv_t.value.array.len
        + b'\x08\x00\x00\x00'  # gguf_metadata_kv_t.value.array.array[0].type (STRING)
        + b'\x03\x00\x00\x00\x00\x00\x00\x00'  # gguf_metadata_kv_t.value.array.array[0].len
        + b'\x01\x00\x00\x00\x00\x00\x00\x00A'  #  gguf_metadata_kv_t.value.array.array[0].array[0] (gguf_string_t)
        + b'\x02\x00\x00\x00\x00\x00\x00\x00BC'  #  gguf_metadata_kv_t.value.array.array[0].array[1] (gguf_string_t)
        + b'\x03\x00\x00\x00\x00\x00\x00\x00DEF'  #  gguf_metadata_kv_t.value.array.array[0].array[2] (gguf_string_t)
        + b'\x03\x00\x00\x00'  # gguf_metadata_kv_t.value.array.array[1].type (INT16)
        + b'\x02\x00\x00\x00\x00\x00\x00\x00'  # gguf_metadata_kv_t.value.array.array[1].len
        # 0x81 is invalid prefix for UTF-8 string.
        + b'\x81\x00\x82\x00'  #  gguf_metadata_kv_t.value.array.array[1].array (int16_t[2])
    )
    model.metadata['test.after'] = GGUFMetadataValue('end')
    path = tmp_path / 'rows.gguf'
    model.save(path)

    # GGUFReader cannot handle heterogenous array (for now).
    reader = GGUFReader(path)
    field = reader.fields['test.rows']
    # The metadata type above is not this simple (handled as str[][] by GGUFReader).
    assert field.types == [
        GGUFValueType.ARRAY,
        GGUFValueType.ARRAY,
        GGUFValueType.STRING,
    ]
    # GGUFReader tries to decode the first INT16 (0x81) as UTF-8.
    with pytest.raises(UnicodeDecodeError):
        _ = field.contents()
        # assert field.contents() == ['A', 'BC', 'DEF', 0x81, 0x82]
    assert reader.fields['test.after'].contents() == 'end'

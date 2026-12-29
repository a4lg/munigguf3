"""Basic GGUFWriter operations and metadata decoding."""

import struct
from collections.abc import Callable
from contextlib import closing
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from gguf import GGUFValueType, GGUFWriter
from numpy.typing import NDArray

from munigguf3 import (
    GGUF_DEFAULT_ALIGNMENT,
    GGUF_HEADER_SIZE,
    GGUFFile,
    GGUFLoader,
    GGUFPreservedMetadata,
)

from .helpers import assert_metadata, check_written_metadata, tensor_bytes, write_gguf


@pytest.mark.parametrize('padded', [False, True])
def test_empty_file(tmp_path: Path, padded: bool) -> None:
    path = tmp_path / 'empty.gguf'
    # Empty strings (including the architecture) and arrays are omitted.
    with closing(GGUFWriter(path, arch='')) as writer:
        writer.add_string('text', '')
        writer.add_array('items', [])
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        if padded:
            writer.write_tensors_to_file()

    with GGUFFile.load(path) as model:
        assert not model.metadata
        assert not model.tensors
        assert model.orig_headers_size == GGUF_HEADER_SIZE
        assert model.orig_file_size == (
            GGUF_DEFAULT_ALIGNMENT if padded else GGUF_HEADER_SIZE
        )
        assert model.alignment == GGUF_DEFAULT_ALIGNMENT
        assert not model.orig_file_has_unused_data


@pytest.mark.parametrize(
    'add_scalar, values, value_type',
    [
        (GGUFWriter.add_uint8, np.array([255, 0], np.uint8), GGUFValueType.UINT8),
        (GGUFWriter.add_int8, np.array([-128, 127], np.int8), GGUFValueType.INT8),
        (
            GGUFWriter.add_uint16,
            np.array([0xFEDC, 0, 65535], np.uint16),
            GGUFValueType.UINT16,
        ),
        (
            GGUFWriter.add_int16,
            np.array([-32768, 32767], np.int16),
            GGUFValueType.INT16,
        ),
        (
            GGUFWriter.add_uint32,
            np.array([2**32 - 1, 0x01234567], np.uint32),
            GGUFValueType.UINT32,
        ),
        (
            GGUFWriter.add_int32,
            np.array([-(2**31), 2**31 - 1], np.int32),
            GGUFValueType.INT32,
        ),
        (
            GGUFWriter.add_uint64,
            np.array([2**64 - 1, 2**53 + 1], np.uint64),
            GGUFValueType.UINT64,
        ),
        (
            GGUFWriter.add_int64,
            np.array([-(2**63), 2**63 - 1], np.int64),
            GGUFValueType.INT64,
        ),
        (
            GGUFWriter.add_float32,
            np.array([-1.25, np.inf, np.nan], np.float32),
            GGUFValueType.FLOAT32,
        ),
        (
            GGUFWriter.add_float64,
            np.array([1 + 2**-40, -np.inf, 1e100], np.float64),
            GGUFValueType.FLOAT64,
        ),
        (GGUFWriter.add_bool, np.array([False, True], np.bool_), GGUFValueType.BOOL),
    ],
)
def test_numeric_types(
    tmp_path: Path,
    add_scalar: Callable[[GGUFWriter, str, Any], None],
    values: NDArray[np.generic],
    value_type: GGUFValueType,
) -> None:
    writer = GGUFWriter(tmp_path / 'numeric.gguf', arch='llama')
    add_scalar(writer, 'scalar', values[0].item())
    # Explicit subtypes cover widths not inferred by add_array.
    writer.add_key_value(
        'vector',
        values.tolist(),
        GGUFValueType.ARRAY,
        sub_type=value_type,
    )
    check_written_metadata(writer, {'scalar': values[0], 'vector': values})


def test_strings_and_inferred_arrays(tmp_path: Path) -> None:
    writer = GGUFWriter(tmp_path / 'arrays.gguf', arch='llama')
    writer.add_int32('text', 42)
    writer.add_string('text', '前\0後')  # Overwrite both the value and its type.
    writer.add_key_value('empty', '', GGUFValueType.STRING)
    writer.add_array('strings', ['日本語', '', '🌏'])
    writer.add_array('integers', [-1, 0, 1])
    writer.add_array('floats', [0.1, -3.5])
    writer.add_array('flags', [True, False])
    writer.add_array('bytes', b'\x00\x7f\xff')
    check_written_metadata(
        writer,
        {
            'text': '前\0後',
            'empty': '',
            'strings': ['日本語', '', '🌏'],
            'integers': np.array([-1, 0, 1], np.int32),
            'floats': np.array([0.1, -3.5], np.float32),
            'flags': np.array([True, False], np.bool_),
            'bytes': np.array([0, 127, 255], np.uint8),
        },
    )


@pytest.mark.parametrize('mode', list(GGUFPreservedMetadata))
def test_nested_arrays_and_metadata_modes(
    tmp_path: Path, mode: GGUFPreservedMetadata
) -> None:
    path = tmp_path / 'nested.gguf'
    writer = GGUFWriter(path, arch='llama')
    writer.add_array('nested', [[-1, 42], ['雪'], [[True, False]]])
    writer.add_array('labels', ['first', 'second'])
    # The parser must reach these fields even when skipping all other metadata.
    writer.add_custom_alignment(64)
    writer.add_quantization_version(2)
    writer.add_uint16('split.count', 1)
    writer.add_tensor('bias', np.array([3, -2], np.int8))
    write_gguf(writer)

    with GGUFLoader.load(BytesIO(path.read_bytes()), metadata=mode) as model:
        assert model.alignment == 64
        assert model.tensors['bias'].shape == [2]
        assert tensor_bytes(model.tensors['bias']) == b'\x03\xfe'
        fields = model.metadata.copy()
        if mode == GGUFPreservedMetadata.Full:
            assert fields.pop('general.architecture').value == 'llama'
            assert fields.pop('labels').value == ['first', 'second']
            nested = fields.pop('nested')
            assert nested.is_complex
            assert nested.raw_length == 3
            assert nested.value == (
                struct.pack('<IQii', GGUFValueType.INT32, 2, -1, 42)
                + struct.pack('<IQQ', GGUFValueType.STRING, 1, 3)
                + '雪'.encode()
                + struct.pack('<IQ', GGUFValueType.ARRAY, 1)
                + struct.pack('<IQ??', GGUFValueType.BOOL, 2, True, False)
            )
        assert_metadata(
            fields,
            {
                'general.alignment': np.uint32(64),
                'general.quantization_version': np.uint32(2),
                'split.count': np.uint16(1),
            },
        )
        skipped = {'general.architecture', 'nested', 'labels'}
        assert model.skipped_metadata_keys == (
            skipped if mode == GGUFPreservedMetadata.KeyOnly else set()
        )

"""Invalid and unsupported inputs produced using GGUFWriter."""

from contextlib import closing
from io import BytesIO
from pathlib import Path

import pytest
from gguf import GGUFEndian, GGUFValueType, GGUFWriter

from munigguf3 import GGUFFile, GGUFPreservedMetadata

from .helpers import assert_metadata, write_gguf


def test_big_endian(tmp_path: Path) -> None:
    path = tmp_path / 'big-endian.gguf'
    write_gguf(GGUFWriter(path, arch='llama', endianess=GGUFEndian.BIG))

    with path.open('rb') as stream, pytest.raises(ValueError, match='big-endian'):
        _ = GGUFFile.load(stream)


@pytest.mark.parametrize(
    'key, tag, value, error, message',
    [
        ('general.alignment', GGUFValueType.UINT32, 0, ValueError, 'power of two'),
        ('general.alignment', GGUFValueType.UINT32, 24, ValueError, 'power of two'),
        ('general.alignment', GGUFValueType.INT32, 32, TypeError, 'invalid type'),
        (
            'general.quantization_version',
            GGUFValueType.UINT32,
            1,
            ValueError,
            'quantization version',
        ),
        (
            'general.quantization_version',
            GGUFValueType.UINT16,
            2,
            TypeError,
            'invalid type',
        ),
        ('split.count', GGUFValueType.UINT32, 2, TypeError, 'invalid type'),
    ],
)
def test_invalid_format_metadata(
    tmp_path: Path,
    key: str,
    tag: GGUFValueType,
    value: int,
    error: type[Exception],
    message: str,
) -> None:
    path = tmp_path / 'invalid.gguf'
    writer = GGUFWriter(path, arch='llama')
    # The generic setter lets us bypass validation by add_custom_alignment.
    writer.add_key_value(key, value, tag)
    write_gguf(writer)
    with path.open('rb') as stream, pytest.raises(error, match=message):
        _ = GGUFFile.load(stream)


@pytest.mark.parametrize(
    'key, error, message',
    [
        ('日本語', UnicodeEncodeError, 'ascii'),
        pytest.param('x' * 65536, ValueError, 'string is too long', id='too-long'),
    ],
)
def test_invalid_key(
    tmp_path: Path, key: str, error: type[Exception], message: str
) -> None:
    path = tmp_path / 'key.gguf'
    writer = GGUFWriter(path, arch='llama')
    writer.add_string(key, 'value')
    write_gguf(writer)
    with path.open('rb') as stream, pytest.raises(error, match=message):
        _ = GGUFFile.load(stream)


def test_invalid_utf8(tmp_path: Path) -> None:
    path = tmp_path / 'utf8.gguf'
    writer = GGUFWriter(path, arch='llama')
    writer.add_array('strings', [b'valid', b'\xff'])
    write_gguf(writer)

    with path.open('rb') as stream, pytest.raises(UnicodeDecodeError):
        _ = GGUFFile.load(stream)
    with GGUFFile.load(path, metadata=GGUFPreservedMetadata.KeyOnly) as info:
        assert info.skipped_metadata_keys == {'general.architecture', 'strings'}


@pytest.mark.parametrize('mode', list(GGUFPreservedMetadata))
def test_truncated_metadata(tmp_path: Path, mode: GGUFPreservedMetadata) -> None:
    path = tmp_path / 'truncated.gguf'
    with closing(GGUFWriter(path, arch='llama')) as writer:
        writer.add_array('scores', [0.5, -1.5])
        writer.write_header_to_file()
        writer.write_kv_data_to_file()  # Stop before padding.

    with BytesIO(path.read_bytes()[:-1]) as stream, pytest.raises(OSError):
        _ = GGUFFile.load(stream, metadata=mode)


def test_out_of_order_writes(tmp_path: Path) -> None:
    path = tmp_path / 'metadata.gguf'
    with closing(GGUFWriter(path, arch='llama')) as writer:
        writer.add_string('text', 'hello')
        with pytest.raises(ValueError, match='header'):
            writer.write_kv_data_to_file()
        writer.write_header_to_file()
        with pytest.raises(ValueError, match='KV data'):
            writer.write_ti_data_to_file()  # ti_data: tensor info data
        writer.write_kv_data_to_file()

    # Failed writes must leave the unpadded metadata-only file readable.
    with GGUFFile.load(path) as model:
        assert_metadata(
            model.metadata, {'general.architecture': 'llama', 'text': 'hello'}
        )
        assert model.orig_headers_size == model.orig_file_size

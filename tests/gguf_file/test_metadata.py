"""
Test GGUF file metadata
"""

import io
import typing

import pytest

from munigguf3 import GGUF_HEADER_SIZE, GGUFFile, GGUFMetadataValue

from ..metadata.test_value import TESTCASES


@pytest.mark.parametrize('binary, value, tstr, olen', TESTCASES)
def test_add_sized_metadata(
    binary: bytes, value: typing.Any, tstr: str, olen: int | None
) -> None:
    gguf = GGUFFile()
    with io.BytesIO() as f:
        gguf.headers.serialize(f)
        data = f.getvalue()
    origl = len(data)
    assert len(data) == GGUF_HEADER_SIZE
    assert len(data) == GGUFFile.load(io.BytesIO(data)).orig_headers_size
    for name in ['a', 'bb', 'ccc']:
        gguf.metadata[name] = GGUFMetadataValue(value)
        with io.BytesIO() as f:
            gguf.headers.serialize(f)
            data = f.getvalue()
        # Check headers size depending on the metadata name
        # (it also checks that we can load an unaligned GGUF file without tensors)
        assert len(data) == origl + 8 + len(name) + len(binary)
        assert len(data) == GGUFFile.load(io.BytesIO(data)).orig_headers_size
        del gguf.metadata[name]

"""
Tests minimal GGUF file and version/endianness-checking logic.
"""

import io
import struct

import pytest

from munigguf3 import (
    GGUF_DEFAULT_ALIGNMENT,
    GGUF_HEADER_SIZE,
    GGUF_MAGIC,
    GGUF_VERSION,
    GGUFFile,
    GGUFHeaders,
)

from ..stream import PreservedStreamPosition


def make_minimal_gguf(endianness: str = '<', version: int = GGUF_VERSION) -> io.BytesIO:
    """Write a pseudo-GGUF file without metadata or tensors into a `io.BytesIO`."""
    with PreservedStreamPosition(io.BytesIO()) as b:
        b.write(GGUF_MAGIC)
        b.write(struct.pack(f'{endianness}IQQ', version, 0, 0))
    return b


def test_make_minimal_gguf_valid() -> None:
    gguf_file = GGUFFile.load(make_minimal_gguf())
    assert gguf_file.is_io_based
    assert gguf_file.orig_header_and_metadata_size == GGUF_HEADER_SIZE
    assert gguf_file.orig_headers_size == GGUF_HEADER_SIZE
    assert gguf_file.orig_file_size == GGUF_HEADER_SIZE
    assert gguf_file.alignment == GGUF_DEFAULT_ALIGNMENT
    assert gguf_file.orig_tensor_data_offset == gguf_file.aligned_offset(
        GGUF_HEADER_SIZE
    )
    assert not gguf_file.orig_file_has_unused_data


def test_make_minimal_gguf_various() -> None:
    # Default GGUF_VERSION == 3
    assert (
        make_minimal_gguf().getvalue()
        == b'GGUF' + b'\x03\0\0\0' + b'\0\0\0\0\0\0\0\0' + b'\0\0\0\0\0\0\0\0'
    )
    assert (
        make_minimal_gguf(endianness='>').getvalue()
        == b'GGUF' + b'\0\0\0\x03' + b'\0\0\0\0\0\0\0\0' + b'\0\0\0\0\0\0\0\0'
    )
    # Custom GGUF version: use 2
    assert (
        make_minimal_gguf(version=2).getvalue()
        == b'GGUF' + b'\x02\0\0\0' + b'\0\0\0\0\0\0\0\0' + b'\0\0\0\0\0\0\0\0'
    )
    assert (
        make_minimal_gguf(endianness='>', version=2).getvalue()
        == b'GGUF' + b'\0\0\0\x02' + b'\0\0\0\0\0\0\0\0' + b'\0\0\0\0\0\0\0\0'
    )


def test_gguf_header_version_detection_ok() -> None:
    GGUFHeaders.deserialize_with_offsets(make_minimal_gguf())
    GGUFFile.load(make_minimal_gguf())


def test_gguf_header_version_detection_fail_1_1() -> None:
    with pytest.raises(ValueError, match='^only GGUFv3 is supported$'):
        _ = GGUFHeaders.deserialize_with_offsets(make_minimal_gguf(version=0))
    with pytest.raises(ValueError, match='^only GGUFv3 is supported$'):
        _ = GGUFFile.load(make_minimal_gguf(version=0))


def test_gguf_header_version_detection_fail_1_2() -> None:
    # As the invalid version specified is zero,
    # big-endian detection logic should not work.
    with pytest.raises(ValueError, match='^only GGUFv3 is supported$'):
        _ = GGUFHeaders.deserialize_with_offsets(
            make_minimal_gguf(endianness='>', version=0)
        )
    with pytest.raises(ValueError, match='^only GGUFv3 is supported$'):
        _ = GGUFFile.load(make_minimal_gguf(endianness='>', version=0))


def test_gguf_header_version_detection_fail_2_1() -> None:
    # Give a big-endian GGUF file (with the supported GGUF version)
    # and test whether the big-endian detection logic works.
    with pytest.raises(
        ValueError,
        match='^only GGUFv3 is supported \\(big-endian GGUF files are not supported\\)$',
    ):
        _ = GGUFHeaders.deserialize_with_offsets(make_minimal_gguf(endianness='>'))
    with pytest.raises(
        ValueError,
        match='^only GGUFv3 is supported \\(big-endian GGUF files are not supported\\)$',
    ):
        _ = GGUFFile.load(make_minimal_gguf(endianness='>'))


def test_gguf_header_version_detection_fail_2_2() -> None:
    # Give a GGUF file with a large version number
    # and test whether the big-endian detection logic works.
    with pytest.raises(
        ValueError,
        match='^only GGUFv3 is supported \\(big-endian GGUF files are not supported\\)$',
    ):
        _ = GGUFHeaders.deserialize_with_offsets(make_minimal_gguf(version=0x10000))
    with pytest.raises(
        ValueError,
        match='^only GGUFv3 is supported \\(big-endian GGUF files are not supported\\)$',
    ):
        _ = GGUFFile.load(make_minimal_gguf(version=0x10000))

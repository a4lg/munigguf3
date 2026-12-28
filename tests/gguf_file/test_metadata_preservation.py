"""
Test GGUF file metadata (preservation by loaders)
"""

import io

import numpy as np

from munigguf3 import (
    GGML_QNT_VERSION,
    GGUFFile,
    GGUFMetadataValue,
    GGUFPreservedMetadata,
)

from ..stream import PreservedStreamPosition


def test_metadata_preservation() -> None:
    gguf1 = GGUFFile()

    # Special metadata
    gguf1.metadata['general.alignment'] = GGUFMetadataValue(np.uint32(8))
    gguf1.metadata['general.quantization_version'] = GGUFMetadataValue(
        np.uint32(GGML_QNT_VERSION)
    )
    gguf1.metadata['split.count'] = GGUFMetadataValue(np.uint16(1))
    # Non-special metadata
    gguf1.metadata['general.architecture'] = GGUFMetadataValue('qwen35')
    gguf1.metadata['general.type'] = GGUFMetadataValue('model')
    gguf1.metadata['split.no'] = GGUFMetadataValue(np.uint16(1))

    def check_preserved_keys(g: GGUFFile) -> None:
        assert g.alignment == 8
        np.testing.assert_array_equal(
            g.metadata['general.alignment'].value, np.uint32(8), strict=True
        )
        np.testing.assert_array_equal(
            g.metadata['general.quantization_version'].value,
            np.uint32(GGML_QNT_VERSION),
            strict=True,
        )
        np.testing.assert_array_equal(
            g.metadata['split.count'].value, np.uint16(1), strict=True
        )

    def check_minimal_metadata(g: GGUFFile) -> None:
        assert set(g.metadata.keys()) == {
            'general.alignment',
            'general.quantization_version',
            'split.count',
        }

    with PreservedStreamPosition(f := io.BytesIO()):
        gguf1.save(f)

    # Minimal (special metadata keys only)
    with PreservedStreamPosition(f):
        gguf = GGUFFile.load(f, metadata=GGUFPreservedMetadata.Minimal)
    check_preserved_keys(gguf)
    check_minimal_metadata(gguf)
    assert len(gguf.headers.skipped_metadata_keys) == 0

    # KeyOnly (Minimal + non-special metadata keys in skipped_metadata_keys)
    with PreservedStreamPosition(f):
        gguf = GGUFFile.load(f, metadata=GGUFPreservedMetadata.KeyOnly)
    check_preserved_keys(gguf)
    check_minimal_metadata(gguf)
    assert gguf.headers.skipped_metadata_keys == {
        'general.architecture',
        'general.type',
        'split.no',
    }

    # Full (all stored in metadata)
    with PreservedStreamPosition(f):
        gguf = GGUFFile.load(f, metadata=GGUFPreservedMetadata.Full)
    check_preserved_keys(gguf)
    assert len(gguf.headers.skipped_metadata_keys) == 0
    assert set(gguf.metadata.keys()) == {
        'general.alignment',
        'general.quantization_version',
        'split.count',
        'general.architecture',
        'general.type',
        'split.no',
    }
    assert gguf.metadata['general.architecture'].value == 'qwen35'
    assert gguf.metadata['general.type'].value == 'model'
    np.testing.assert_array_equal(
        gguf.metadata['split.no'].value, np.uint16(1), strict=True
    )

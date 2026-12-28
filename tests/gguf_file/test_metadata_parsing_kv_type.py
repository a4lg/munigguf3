"""
Test GGUF file metadata (certain format-parsing keys with fixed type)
"""

import io

import numpy as np
import pytest

from munigguf3 import GGUFFile, GGUFMetadataValue
from munigguf3.forks.ik_llama import IkLlamaQuantizationType

from ..stream import PreservedStreamPosition

# See GGUF_FORMAT_PARSING_KEYS for keys to test.
# Note: "general.alignment" is checked on test_metadata_align.py.


def test_gguf_file_base_quant_version() -> None:
    K = 'general.quantization_version'
    # Use IkLlamaQuantizationType (which does not check this metadata)
    gguf1 = GGUFFile[IkLlamaQuantizationType]()

    # "general.quantization_version" requires UINT32
    with PreservedStreamPosition(f := io.BytesIO()):
        gguf1.metadata[K] = GGUFMetadataValue(np.uint32(1))
        gguf1.save(f)
    gguf = GGUFFile.load(f, quant_method=IkLlamaQuantizationType)
    np.testing.assert_array_equal(gguf.metadata[K].value, np.uint32(1), strict=True)

    # Other types cause an error
    with PreservedStreamPosition(f := io.BytesIO()):
        gguf1.metadata[K] = GGUFMetadataValue(np.float32(1.0))
        gguf1.save(f)
    with pytest.raises(TypeError, match='^metadata has an invalid type$'):
        _ = GGUFFile.load(f, quant_method=IkLlamaQuantizationType)


def test_gguf_file_base_split_count() -> None:
    K = 'split.count'
    gguf1 = GGUFFile()

    # "split.count" requires UINT16
    with PreservedStreamPosition(f := io.BytesIO()):
        gguf1.metadata[K] = GGUFMetadataValue(np.uint16(1))
        gguf1.save(f)
    gguf = GGUFFile.load(f)
    np.testing.assert_array_equal(gguf.metadata[K].value, np.uint16(1), strict=True)

    # Other types cause an error
    with PreservedStreamPosition(f := io.BytesIO()):
        gguf1.metadata[K] = GGUFMetadataValue(np.float32(1.0))
        gguf1.save(f)
    with pytest.raises(TypeError, match='^metadata has an invalid type$'):
        _ = GGUFFile.load(f)

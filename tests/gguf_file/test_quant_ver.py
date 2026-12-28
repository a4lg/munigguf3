"""
Tests quantization version handling.
It also tests ik_llama.cpp quantization methods.
"""

import io

import numpy as np
import pytest

from munigguf3 import (
    GGML_QNT_VERSION,
    BytesBackedGGUFTensor,
    GGMLQuantizationType,
    GGUFFile,
    GGUFMetadataValue,
    GGUFTensorInfo,
)
from munigguf3.forks.ik_llama import IkLlamaQuantizationType

from ..stream import PreservedStreamPosition


def test_quant_ver_metadata_0() -> None:
    gguf = GGUFFile()
    with PreservedStreamPosition(f := io.BytesIO()):
        gguf.save(f)

    # Valid (default)
    with PreservedStreamPosition(f):
        _ = GGUFFile.load(f)

    # Valid (valid quant_version)
    with PreservedStreamPosition(f):
        _ = GGUFFile.load(f, quant_version=GGML_QNT_VERSION)

    # Invalid quant_version
    with (
        PreservedStreamPosition(f),
        pytest.raises(
            ValueError,
            match=f'^quantization version \\(124\\) did not match the supported version \\({GGML_QNT_VERSION}\\)$',
        ),
    ):
        _ = GGUFFile.load(f, quant_version=124)


@pytest.mark.parametrize('add_tensor', [True, False])
def test_quant_ver_metadata_1(add_tensor: bool) -> None:
    gguf = GGUFFile()
    if add_tensor:
        gguf.tensors['test'] = BytesBackedGGUFTensor(
            GGUFTensorInfo(GGMLQuantizationType.MXFP4, shape=[32]), b'\0' * 17
        )

    # Invalid (quant version 123)
    gguf.metadata['general.quantization_version'] = GGUFMetadataValue(np.uint32(123))
    with PreservedStreamPosition(f := io.BytesIO()):
        gguf.save(f)
    with (
        PreservedStreamPosition(f),
        pytest.raises(
            ValueError,
            match=f'^quantization version \\(123\\) did not match the supported version \\({GGML_QNT_VERSION}\\)$',
        ),
    ):
        _ = GGUFFile.load(f)
    with (
        PreservedStreamPosition(f),
        pytest.raises(
            ValueError,
            match=f'^quantization version \\(123\\) did not match the supported version \\({GGML_QNT_VERSION}\\)$',
        ),
    ):
        _ = GGUFFile.load(f, quant_version=124)

    # Valid (quant version 2 - explicitly specified)
    gguf.metadata['general.quantization_version'] = GGUFMetadataValue(np.uint32(2))
    with PreservedStreamPosition(f := io.BytesIO()):
        gguf.save(f)
    # It is still valid if invalid quant_version is specified (as ignored).
    with PreservedStreamPosition(f):
        _ = GGUFFile.load(f)
    with PreservedStreamPosition(f):
        _ = GGUFFile.load(f, quant_version=124)


def test_quant_ver_adjustments() -> None:
    gguf = GGUFFile()
    assert 'general.quantization_version' not in gguf.metadata
    gguf.adjust_metadata_by_tensors()
    assert 'general.quantization_version' not in gguf.metadata
    # After adding a quantized tensor then adjusting,
    # we have "general.quantization_version" metadata (currently 2).
    gguf.tensors['test'] = BytesBackedGGUFTensor(
        GGUFTensorInfo(GGMLQuantizationType.MXFP4, shape=[32]), b'\0' * 17
    )
    assert 'general.quantization_version' not in gguf.metadata
    gguf.adjust_metadata_by_tensors()
    assert 'general.quantization_version' in gguf.metadata
    np.testing.assert_array_equal(
        gguf.metadata['general.quantization_version'].value, np.uint32(2), strict=True
    )


def test_quant_ver_ikllama() -> None:
    gguf = GGUFFile[IkLlamaQuantizationType]()
    gguf.tensors['test'] = BytesBackedGGUFTensor(
        GGUFTensorInfo(IkLlamaQuantizationType.MXFP4, shape=[32]), b'\0' * 17
    )

    # general.quantization_version is ignored on ik_llama.cpp.
    gguf.metadata['general.quantization_version'] = GGUFMetadataValue(np.uint32(123))
    with PreservedStreamPosition(f := io.BytesIO()):
        gguf.save(f)
    _ = GGUFFile.load(f, quant_method=IkLlamaQuantizationType)

    # general.quantization_version is ignored on ik_llama.cpp.
    gguf.metadata['general.quantization_version'] = GGUFMetadataValue(np.uint32(2))
    with PreservedStreamPosition(f := io.BytesIO()):
        gguf.save(f)
    _ = GGUFFile.load(f, quant_method=IkLlamaQuantizationType)

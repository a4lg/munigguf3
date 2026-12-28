"""
Tests type handling.
"""

from typing import assert_type

from munigguf3 import (
    GGMLQuantizationType,
    GGUFFile,
    GGUFFileTensorInfoMetadata,
    GGUFHeaders,
    GGUFTensor,
)
from munigguf3.forks.ik_llama import IkLlamaQuantizationType

from ..stream import PreservedStreamPosition
from .test_header_minimal import make_minimal_gguf


def test_generics_type() -> None:
    gguf1 = GGUFFile()
    gguf2 = GGUFFile[GGMLQuantizationType]()
    gguf3 = GGUFFile[IkLlamaQuantizationType]()
    assert_type(gguf1, GGUFFile[GGMLQuantizationType])
    assert_type(gguf2, GGUFFile[GGMLQuantizationType])
    assert_type(gguf3, GGUFFile[IkLlamaQuantizationType])
    assert_type(gguf1.headers, GGUFHeaders[GGMLQuantizationType])
    assert_type(gguf2.headers, GGUFHeaders[GGMLQuantizationType])
    assert_type(gguf3.headers, GGUFHeaders[IkLlamaQuantizationType])
    assert_type(gguf1.tensors, dict[str, GGUFTensor[GGMLQuantizationType]])
    assert_type(gguf2.tensors, dict[str, GGUFTensor[GGMLQuantizationType]])
    assert_type(gguf3.tensors, dict[str, GGUFTensor[IkLlamaQuantizationType]])
    assert_type(
        gguf1.tensor_metadata,
        dict[str, GGUFFileTensorInfoMetadata[GGMLQuantizationType]],
    )
    assert_type(
        gguf2.tensor_metadata,
        dict[str, GGUFFileTensorInfoMetadata[GGMLQuantizationType]],
    )
    assert_type(
        gguf3.tensor_metadata,
        dict[str, GGUFFileTensorInfoMetadata[IkLlamaQuantizationType]],
    )


def test_generics_type_load() -> None:
    f = make_minimal_gguf()

    # GGUFFile
    with PreservedStreamPosition(f):
        gguf11 = GGUFFile.load(f)
    with PreservedStreamPosition(f):
        gguf12 = GGUFFile.load(f, quant_method=GGMLQuantizationType)
    with PreservedStreamPosition(f):
        gguf13 = GGUFFile.load(f, quant_method=IkLlamaQuantizationType)

    # GGUFFile[GGMLQuantizationType]
    with PreservedStreamPosition(f):
        gguf21 = GGUFFile[GGMLQuantizationType].load(f)
    with PreservedStreamPosition(f):
        gguf22 = GGUFFile[GGMLQuantizationType].load(
            f, quant_method=GGMLQuantizationType
        )
    with PreservedStreamPosition(f):
        gguf23 = GGUFFile[GGMLQuantizationType].load(
            f, quant_method=IkLlamaQuantizationType
        )

    # GGUFFile[IkLlamaQuantizationType]
    with PreservedStreamPosition(f):
        gguf31 = GGUFFile[IkLlamaQuantizationType].load(f)
    with PreservedStreamPosition(f):
        gguf32 = GGUFFile[IkLlamaQuantizationType].load(
            f, quant_method=GGMLQuantizationType
        )
    with PreservedStreamPosition(f):
        gguf33 = GGUFFile[IkLlamaQuantizationType].load(
            f, quant_method=IkLlamaQuantizationType
        )

    # For GGUFFile[X].load(), X is ignored (only depends on optional quant_method).
    assert_type(gguf11, GGUFFile[GGMLQuantizationType])
    assert_type(gguf12, GGUFFile[GGMLQuantizationType])
    assert_type(gguf13, GGUFFile[IkLlamaQuantizationType])
    assert_type(gguf21, GGUFFile[GGMLQuantizationType])
    assert_type(gguf22, GGUFFile[GGMLQuantizationType])
    assert_type(gguf23, GGUFFile[IkLlamaQuantizationType])
    assert_type(gguf31, GGUFFile[GGMLQuantizationType])
    assert_type(gguf32, GGUFFile[GGMLQuantizationType])
    assert_type(gguf33, GGUFFile[IkLlamaQuantizationType])

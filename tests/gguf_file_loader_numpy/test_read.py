"""
Test loaders for GGUFFile.load().
"""

import io
import pathlib
import typing

import numpy as np
import pytest

from munigguf3 import (
    GGUF_DEFAULT_ALIGNMENT,
    BinaryIOMappedGGUFTensor,
    BytesBackedGGUFTensor,
    GGMLQuantizationType,
    GGUFFile,
    GGUFMetadataValue,
    GGUFTensorInfo,
    NumPyBackedGGUFTensor,
    NumPyMemMappedGGUFFileLoader,
)


@pytest.mark.parametrize('alignment', [8, GGUF_DEFAULT_ALIGNMENT, None])
@pytest.mark.parametrize(
    'tensor1_data, tensor2_data',
    [
        (b'\x01\x02\x03\x04\x05\x06\x07\x08', b'\x09\x0a\x0b\x0c\x0d\x0e\x0f\x10'),
        (b'\x46\x57\x4b\x6a\x9e\x74\xd9\x32', b'\xfa\xf2\x67\x09\xcc\x4f\x02\xcf'),
    ],
)
def test_load_for_both_loaders(
    tmp_path: pathlib.Path,
    alignment: int | None,
    tensor1_data: bytes,
    tensor2_data: bytes,
) -> None:
    # Save using bytes-backed GGUF tensor
    tmp_file = tmp_path / 'single.gguf'
    gguf = GGUFFile()
    if alignment is not None:
        gguf.metadata['general.alignment'] = GGUFMetadataValue(np.uint32(alignment))
    gguf.tensors['test1'] = BytesBackedGGUFTensor(
        GGUFTensorInfo(GGMLQuantizationType.I16, shape=[4]), tensor1_data
    )
    gguf.tensors['test2'] = BytesBackedGGUFTensor(
        GGUFTensorInfo(GGMLQuantizationType.I16, shape=[4]), tensor2_data
    )
    gguf.save(tmp_file)

    def check_gguf_file(g: GGUFFile) -> None:
        assert g.alignment == alignment or GGUF_DEFAULT_ALIGNMENT
        with io.BytesIO() as f:
            g.tensors['test1'].serialize_data(f)
            assert f.getvalue() == tensor1_data
        with io.BytesIO() as f:
            g.tensors['test2'].serialize_data(f)
            assert f.getvalue() == tensor2_data

    # Load using default loader (GGUFFileLoader)
    gguf = GGUFFile.load(tmp_file)
    check_gguf_file(gguf)
    for tensor in gguf.tensors.values():
        assert isinstance(tensor, BinaryIOMappedGGUFTensor)

    # Load using NumPyMemMappedGGUFFileLoader
    gguf = GGUFFile.load(tmp_file, loader=NumPyMemMappedGGUFFileLoader)
    check_gguf_file(gguf)
    for tensor in gguf.tensors.values():
        assert isinstance(tensor, NumPyBackedGGUFTensor)
        assert typing.cast(NumPyBackedGGUFTensor, tensor).data.dtype == np.uint8

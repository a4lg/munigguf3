"""
Tests tensor actualization in GGUFFile
"""

import io

import pytest

from munigguf3 import (
    GGUF_DEFAULT_ALIGNMENT,
    BytesBackedGGUFTensor,
    GGMLQuantizationType,
    GGUFFile,
    GGUFFileTensorInfoMetadata,
    GGUFTensorInfo,
)

from ..stream import PreservedStreamPosition


def test_actualization_init() -> None:
    # Default: tensors actualized
    gguf = GGUFFile()
    assert gguf.tensor_actualized
    _ = gguf.tensors
    gguf.save(io.BytesIO())

    # Non-default: tensors actualized (explicitly)
    gguf = GGUFFile(tensor_actualized=True)
    assert gguf.tensor_actualized
    _ = gguf.tensors
    gguf.save(io.BytesIO())

    # Non-default: tensors NOT actualized but empty
    gguf = GGUFFile(tensor_actualized=False)
    assert not gguf.tensor_actualized
    assert len(gguf.tensors) == 0
    gguf.save(io.BytesIO())

    # Non-default: tensors NOT actualized but empty (load variant)
    gguf0 = GGUFFile()
    with PreservedStreamPosition(f := io.BytesIO()):
        gguf0.save(f)
    with PreservedStreamPosition(f):
        gguf = GGUFFile.load(f, actualize_tensors=False)
        assert not gguf.tensor_actualized
        assert len(gguf.tensors) == 0
        gguf.save(io.BytesIO())

    # Non-default: tensors NOT actualized and NOT empty
    gguf0 = GGUFFile()
    gguf0.tensors['test'] = BytesBackedGGUFTensor(
        GGUFTensorInfo(GGMLQuantizationType.I8, shape=[1]), b'\0'
    )
    with PreservedStreamPosition(f := io.BytesIO()):
        gguf0.save(f)
    with PreservedStreamPosition(f):
        gguf = GGUFFile.load(f, actualize_tensors=False)
        assert not gguf.tensor_actualized
        with pytest.raises(ValueError, match='^tensor data not actualized$'):
            _ = gguf.tensors
        with pytest.raises(
            ValueError, match='^all tensors must be actualized to serialize$'
        ):
            gguf.save(io.BytesIO())


def test_actualization_tensors_and_metadata() -> None:
    gguf0 = GGUFFile()
    gguf0.tensors['test'] = BytesBackedGGUFTensor(
        GGUFTensorInfo(GGMLQuantizationType.I8, shape=[1]), b'\0'
    )
    with PreservedStreamPosition(f := io.BytesIO()):
        gguf0.save(f)
    with PreservedStreamPosition(f):
        gguf_d = GGUFFile.load(f)  # Default (actualize_tensors=True)
    with PreservedStreamPosition(f):
        gguf_a = GGUFFile.load(f, actualize_tensors=True)
    with PreservedStreamPosition(f):
        gguf_n = GGUFFile.load(f, actualize_tensors=False)

    # Optional actualize_tensors are reflected
    assert gguf_d.tensor_actualized == True
    assert gguf_a.tensor_actualized == True
    assert gguf_n.tensor_actualized == False

    # tensors: must be actualized
    _ = gguf_d.tensors
    _ = gguf_a.tensors
    with pytest.raises(ValueError, match='^tensor data not actualized$'):
        _ = gguf_n.tensors

    # tensor_metadata is available without tensor actualization
    infos: list[GGUFFileTensorInfoMetadata[GGMLQuantizationType]] = []
    infos.append(gguf_d.tensors['test'])
    infos.append(gguf_d.tensor_metadata['test'])
    infos.append(gguf_a.tensors['test'])
    infos.append(gguf_a.tensor_metadata['test'])
    infos.append(gguf_n.tensor_metadata['test'])
    assert gguf_d.orig_tensor_data_offset == gguf_a.orig_tensor_data_offset
    assert gguf_d.orig_tensor_data_offset == gguf_n.orig_tensor_data_offset
    assert (
        gguf_d.orig_file_size == gguf_d.orig_tensor_data_offset + GGUF_DEFAULT_ALIGNMENT
    )
    for info in infos:
        assert info.file_offset == gguf_d.orig_tensor_data_offset
        assert info.offset == 0
        assert info.shape == [1]
        assert info.shard_id == 1
        assert info.tensor_type is GGMLQuantizationType.I8
        assert info.num_elements == 1
        assert info.size == 1

    # save(): must be actualized
    gguf_d.save(io.BytesIO())
    gguf_a.save(io.BytesIO())
    with pytest.raises(
        ValueError, match='^all tensors must be actualized to serialize$'
    ):
        gguf_n.save(io.BytesIO())

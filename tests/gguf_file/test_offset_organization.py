"""
Test offset organization phase of GGUF file saving
"""

import io

import numpy as np
import pytest

from munigguf3 import (
    GGUF_DEFAULT_ALIGNMENT,
    BytesBackedGGUFTensor,
    GGMLQuantizationType,
    GGUFFile,
    GGUFMetadataValue,
    GGUFTensorInfo,
)

from ..stream import PreservedStreamPosition


def test_organize_offsets_update_behavior() -> None:
    NEW_ALIGN = 8
    TEST_TENSOR = BytesBackedGGUFTensor(
        GGUFTensorInfo(GGMLQuantizationType.I8, shape=[1]), b'\x01'
    )
    TEST_TENSOR.shard_id = 5
    TEST_TENSOR.offset = 0x1234
    TEST_TENSOR.file_offset = 0x5678
    gguf = GGUFFile()
    gguf.tensors['test1'] = TEST_TENSOR.clone()
    gguf.tensors['test2'] = TEST_TENSOR.clone()
    for t in gguf.tensors.values():
        # Note: it also tests BytesBackedGGUFTensor.clone().
        assert t.shard_id == 5
        assert t.offset == 0x1234
        assert t.file_offset == 0x5678
        assert t.tensor_type is GGMLQuantizationType.I8
        assert t.shape == [1]
    gguf.organize_tensor_offsets()
    for t in gguf.tensors.values():
        assert t.file_offset == 0x5678
        assert t.tensor_type is GGMLQuantizationType.I8
        assert t.shape == [1]
        # shard_id and offset are updated
        assert t.shard_id == 1
        # TEST_TENSOR and t are no longer the same.
        assert TEST_TENSOR.shard_id != t.shard_id
    assert (
        gguf.tensors['test1'].offset + GGUF_DEFAULT_ALIGNMENT
        == gguf.tensors['test2'].offset
    )
    # Changing the alignment is reflected after organize_tensor_offsets().
    gguf.metadata['general.alignment'] = GGUFMetadataValue(np.uint32(NEW_ALIGN))
    assert (
        gguf.tensors['test1'].offset + GGUF_DEFAULT_ALIGNMENT
        == gguf.tensors['test2'].offset
    )
    gguf.organize_tensor_offsets()
    assert gguf.tensors['test1'].offset + NEW_ALIGN == gguf.tensors['test2'].offset


@pytest.mark.parametrize('explicit_alignment', [True, False])
def test_organize_offsets_on_save(explicit_alignment: bool) -> None:
    # save() internally calls organize_tensor_offsets()
    NEW_ALIGN = 8
    TEST_TENSOR = BytesBackedGGUFTensor(
        GGUFTensorInfo(GGMLQuantizationType.I8, shape=[1]), b'\x01'
    )
    TEST_TENSOR.shard_id = 5
    TEST_TENSOR.offset = 0x1234
    TEST_TENSOR.file_offset = 0x5678
    gguf = GGUFFile()
    gguf.tensors['test1'] = TEST_TENSOR.clone()
    gguf.tensors['test2'] = TEST_TENSOR.clone()
    if explicit_alignment:
        gguf.metadata['general.alignment'] = GGUFMetadataValue(np.uint32(NEW_ALIGN))
    expected_alignment = NEW_ALIGN if explicit_alignment else GGUF_DEFAULT_ALIGNMENT
    for t in gguf.tensors.values():
        # Note: it also tests BytesBackedGGUFTensor.clone().
        assert t.shard_id == 5
        assert t.offset == 0x1234
        assert t.file_offset == 0x5678
        assert t.tensor_type is GGMLQuantizationType.I8
        assert t.shape == [1]
    with PreservedStreamPosition(f := io.BytesIO()):
        gguf.save(f)
    offsets1 = [t.offset for t in gguf.tensors.values()]
    gguf = GGUFFile.load(f)
    assert not gguf.orig_file_has_unused_data
    offsets2 = [t.offset for t in gguf.tensors.values()]
    for t in gguf.tensors.values():
        assert t.tensor_type is GGMLQuantizationType.I8
        assert t.shape == [1]
        # shard_id and offset are updated
        assert t.shard_id == 1
        # file_offset is re-read from the actual stream
        assert t.file_offset == gguf.orig_tensor_data_offset + t.offset
    assert (
        gguf.tensors['test1'].offset + expected_alignment
        == gguf.tensors['test2'].offset
    )
    assert offsets1 == offsets2


def test_organize_offsets_reject_1() -> None:
    TEST_TENSOR = BytesBackedGGUFTensor(
        GGUFTensorInfo(GGMLQuantizationType.I8, shape=[1]), b'\x01'
    )
    gguf = GGUFFile()
    gguf.tensors['test1'] = TEST_TENSOR  # .clone() is required to work
    gguf.tensors['test2'] = TEST_TENSOR  # .clone() is required to work
    with pytest.raises(
        ValueError, match='^the exact same tensor object must not be shared$'
    ):
        gguf.organize_tensor_offsets()


def test_organize_offsets_reject_2() -> None:
    TEST_TENSOR = BytesBackedGGUFTensor(
        GGUFTensorInfo(GGMLQuantizationType.I8, shape=[1]), b'\x01'
    )
    gguf = GGUFFile()
    gguf.tensors['test1'] = TEST_TENSOR  # .clone() is required to work
    gguf.tensors['test2'] = TEST_TENSOR  # .clone() is required to work
    # save() calls organize_tensor_offsets()
    with pytest.raises(
        ValueError, match='^the exact same tensor object must not be shared$'
    ):
        gguf.save(io.BytesIO())

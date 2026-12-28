"""
Test MultiGGUFFiles.merge() for certain properties
"""

import pathlib

import pytest

from munigguf3 import (
    BytesBackedGGUFTensor,
    GGMLQuantizationType,
    GGUFMetadataValue,
    GGUFTensorInfo,
    MultiGGUFFiles,
)

from .test_files_load import make_temp_ggufs, prepare_basic_multi_ggufs


def test_merge_props_copied(tmp_path: pathlib.Path) -> None:
    make_temp_ggufs(tmp_path, prepare_basic_multi_ggufs, 'multi', 3)
    tmp_file = tmp_path / 'multi-00001-of-00003.gguf'
    ggufs = MultiGGUFFiles.load(tmp_file, load_shards=True)
    gguf1 = ggufs.shards[0]
    gguf2 = ggufs.merge()
    # Test that modifying one of them doesn't change another.
    gguf1.headers.metadata['a'] = GGUFMetadataValue('a')
    gguf1.headers.tensors['b'] = BytesBackedGGUFTensor(
        GGUFTensorInfo(GGMLQuantizationType.I8, shape=[1]), b'\x01'
    )
    gguf1.headers.skipped_metadata_keys.add('c')
    assert 'a' in gguf1.headers.metadata
    assert 'b' in gguf1.headers.tensors
    assert 'c' in gguf1.headers.skipped_metadata_keys
    assert 'a' not in gguf2.headers.metadata
    assert 'b' not in gguf2.headers.tensors
    assert 'c' not in gguf2.headers.skipped_metadata_keys


@pytest.mark.parametrize('n', range(3))
def test_merge_props_unused_propagates(tmp_path: pathlib.Path, n: int) -> None:
    make_temp_ggufs(tmp_path, prepare_basic_multi_ggufs, 'multi', 3)
    tmp_file = tmp_path / 'multi-00001-of-00003.gguf'
    ggufs = MultiGGUFFiles.load(tmp_file, load_shards=True)
    # All shards must not have unused data area
    for shard in ggufs.shards:
        assert not shard.orig_file_has_unused_data
    # Make sure that one of the warnings propagates after MultiGGUFFiles.merge()
    ggufs.shards[n].orig_file_has_unused_data = True
    gguf = ggufs.merge()
    assert gguf.orig_file_has_unused_data

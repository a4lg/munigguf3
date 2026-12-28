"""
Test MultiGGUFFiles.merge() for copied properties
"""

import pathlib

from munigguf3 import (
    GGUFFile,
    GGUFMetadataValue,
    GGUFPreservedMetadata,
    MultiGGUFFiles,
)

from .test_files_load import make_temp_ggufs, prepare_basic_multi_ggufs


def prepare_basic_multi_ggufs_plusmeta(gguf: GGUFFile, n: int, total: int) -> None:
    gguf.metadata[f'test.{n}'] = GGUFMetadataValue(str(n))
    gguf.metadata['test.x'] = GGUFMetadataValue(str(n))
    prepare_basic_multi_ggufs(gguf, n, total)


def test_merge_metadata_secondary(tmp_path: pathlib.Path) -> None:
    make_temp_ggufs(tmp_path, prepare_basic_multi_ggufs_plusmeta, 'multi', 3)
    tmp_file = tmp_path / 'multi-00001-of-00003.gguf'
    # Load with full subsequent metadata
    ggufs = MultiGGUFFiles.load(
        tmp_file, load_shards=True, metadata_subsequent=GGUFPreservedMetadata.Full
    )
    # All shards have test metadata
    for i, shard in enumerate(ggufs.shards):
        assert shard.metadata['test.x'].value == str(i + 1)
    assert 'test.1' in ggufs.shards[0].metadata
    assert 'test.2' in ggufs.shards[1].metadata
    assert 'test.3' in ggufs.shards[2].metadata
    gguf = ggufs.merge()
    # ... but only metadata from the first shard is copied
    assert gguf.metadata['test.x'].value == '1'
    assert gguf.metadata['test.1'].value == '1'
    assert 'test.2' not in gguf.metadata
    assert 'test.3' not in gguf.metadata
    # All shards are untouched after MultiGGUFFiles.merge()
    for i, shard in enumerate(ggufs.shards):
        assert shard.metadata['test.x'].value == str(i + 1)
    assert 'test.1' in ggufs.shards[0].metadata
    assert 'test.2' in ggufs.shards[1].metadata
    assert 'test.3' in ggufs.shards[2].metadata


def test_merge_metadata_split(tmp_path: pathlib.Path) -> None:
    SPLIT_META_KEYS = {'split.no', 'split.tensors.count', 'split.count'}
    make_temp_ggufs(tmp_path, prepare_basic_multi_ggufs, 'multi', 3)
    tmp_file = tmp_path / 'multi-00001-of-00003.gguf'
    ggufs = MultiGGUFFiles.load(tmp_file, load_shards=True)
    # The first shard have split-related metadata
    for k in SPLIT_META_KEYS:
        assert k in ggufs.shards[0].metadata
    gguf = ggufs.merge()
    # But removed after merge
    for k in SPLIT_META_KEYS:
        assert k not in gguf.metadata
    # Note that, the original GGUF shard metadata are untouched
    for k in SPLIT_META_KEYS:
        assert k in ggufs.shards[0].metadata


def test_merge_metadata_skipped(tmp_path: pathlib.Path) -> None:
    make_temp_ggufs(tmp_path, prepare_basic_multi_ggufs_plusmeta, 'multi', 3)
    tmp_file = tmp_path / 'multi-00001-of-00003.gguf'
    ggufs = MultiGGUFFiles.load(
        tmp_file, load_shards=True, metadata_subsequent=GGUFPreservedMetadata.KeyOnly
    )
    # Secondary shards have skipped metadata
    assert ggufs.shards[1].skipped_metadata_keys == {
        'split.no',
        'split.tensors.count',
        'test.2',
        'test.x',
    }
    assert ggufs.shards[2].skipped_metadata_keys == {
        'split.no',
        'split.tensors.count',
        'test.3',
        'test.x',
    }
    gguf = ggufs.merge()
    # skipped_metadata_keys are merged (split-related ones are removed)
    assert ggufs.shards[1].skipped_metadata_keys == {
        'split.no',
        'split.tensors.count',
        'test.2',
        'test.x',
    }
    assert ggufs.shards[2].skipped_metadata_keys == {
        'split.no',
        'split.tensors.count',
        'test.3',
        'test.x',
    }
    assert gguf.skipped_metadata_keys == {
        'test.2',
        'test.3',
        'test.x',
    }

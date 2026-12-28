"""
Test MultiGGUFFiles `shard_id`s (with merge)
"""

import pathlib

from munigguf3 import MultiGGUFFiles

from .test_files_load import make_temp_ggufs, prepare_basic_multi_ggufs


def test_merge_shard_ids(tmp_path: pathlib.Path) -> None:
    make_temp_ggufs(tmp_path, prepare_basic_multi_ggufs, 'multi', 3)
    tmp_file = tmp_path / 'multi-00001-of-00003.gguf'
    ggufs = MultiGGUFFiles.load(tmp_file, load_shards=True)
    gguf = ggufs.merge()
    # Test that each `shard_id` preserves the original one.
    assert gguf.tensors['test'].shard_id == 1
    assert gguf.tensors['test1'].shard_id == 1
    assert gguf.tensors['test2'].shard_id == 2
    assert gguf.tensors['test3'].shard_id == 3


def test_merge_shard_ids_mod(tmp_path: pathlib.Path) -> None:
    make_temp_ggufs(tmp_path, prepare_basic_multi_ggufs, 'multi', 3)
    tmp_file = tmp_path / 'multi-00001-of-00003.gguf'
    ggufs = MultiGGUFFiles.load(tmp_file, load_shards=True)
    # Test that each `shard_id` preserves the original one
    # (we patch `shard_id` to test that behavior).
    ggufs.shards[1].tensors['test2'].shard_id = 123
    gguf = ggufs.merge()
    assert gguf.tensors['test'].shard_id == 1
    assert gguf.tensors['test1'].shard_id == 1
    assert gguf.tensors['test2'].shard_id == 123  # !
    assert gguf.tensors['test3'].shard_id == 3

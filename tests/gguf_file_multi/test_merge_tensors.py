"""
Test MultiGGUFFiles.merge() for merged tensors
"""

import pathlib

import pytest

from munigguf3 import GGUFFile, MultiGGUFFiles

from .test_files_load import make_temp_ggufs, prepare_basic_multi_ggufs


def test_merge_tensors_simple(tmp_path: pathlib.Path) -> None:
    make_temp_ggufs(tmp_path, prepare_basic_multi_ggufs, 'multi', 3)
    tmp_file = tmp_path / 'multi-00001-of-00003.gguf'
    ggufs = MultiGGUFFiles.load(tmp_file, load_shards=True)
    # All shards have tensors
    assert 'test' in ggufs.shards[0].tensors
    assert 'test1' in ggufs.shards[0].tensors
    assert 'test2' in ggufs.shards[1].tensors
    assert 'test3' in ggufs.shards[2].tensors
    gguf = ggufs.merge()
    # All shard tensors are merged (with appropriate shard IDs)
    assert gguf.tensors['test'] is ggufs.shards[0].tensors['test']
    assert gguf.tensors['test1'] is ggufs.shards[0].tensors['test1']
    assert gguf.tensors['test2'] is ggufs.shards[1].tensors['test2']
    assert gguf.tensors['test3'] is ggufs.shards[2].tensors['test3']
    assert gguf.tensors['test'].shard_id == 1
    assert gguf.tensors['test1'].shard_id == 1
    assert gguf.tensors['test2'].shard_id == 2
    assert gguf.tensors['test3'].shard_id == 3


@pytest.mark.parametrize('init_actualization', [True, False])
@pytest.mark.parametrize('n', range(3))
def test_merge_tensors_error_actualization(
    tmp_path: pathlib.Path, init_actualization: bool, n: int
) -> None:
    make_temp_ggufs(tmp_path, prepare_basic_multi_ggufs, 'multi', 3)
    tmp_file = tmp_path / 'multi-00001-of-00003.gguf'
    ggufs = MultiGGUFFiles.load(
        tmp_file, load_shards=True, actualize_tensors=init_actualization
    )
    # All shards must have expected tensor_actualized value
    for shard in ggufs.shards:
        assert shard.tensor_actualized == init_actualization
    # Switch one of them and make sure that it causes an error
    ggufs.shards[n].tensor_actualized = not ggufs.shards[n].tensor_actualized
    with pytest.raises(ValueError, match='^different tensor_actualized param$'):
        _ = ggufs.merge()


def test_merge_tensors_error_name_crash(tmp_path: pathlib.Path) -> None:
    def prepare_local(gguf: GGUFFile, n: int, total: int) -> None:
        prepare_basic_multi_ggufs(gguf, n, total)
        if n == 2:
            # Shard 2 will have test3 (already in the shard 3) instead of test2.
            gguf.tensors['test3'] = gguf.tensors['test2']
            del gguf.tensors['test2']

    make_temp_ggufs(tmp_path, prepare_local, 'multi', 3)
    tmp_file = tmp_path / 'multi-00001-of-00003.gguf'
    ggufs = MultiGGUFFiles.load(tmp_file, load_shards=True)
    # All shards have tensors
    assert 'test' in ggufs.shards[0].tensors
    assert 'test1' in ggufs.shards[0].tensors
    assert 'test3' in ggufs.shards[1].tensors  # !
    assert 'test3' in ggufs.shards[2].tensors
    with pytest.raises(ValueError, match='^tensor "test3" is a duplicate$'):
        _ = ggufs.merge()

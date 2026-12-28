"""
Test MultiGGUFFiles `shard_id`s
"""

import pathlib

from munigguf3 import MultiGGUFFiles

from .test_files_load import make_temp_ggufs, prepare_basic_multi_ggufs


def test_load_shard_ids(tmp_path: pathlib.Path) -> None:
    make_temp_ggufs(tmp_path, prepare_basic_multi_ggufs, 'multi', 3)
    tmp_file = tmp_path / 'multi-00001-of-00003.gguf'
    ggufs = MultiGGUFFiles.load(tmp_file, load_shards=True)
    # Using "load shards" mode, we can get `shard_id` values for each shard.
    for i, gguf in enumerate(ggufs.shards):
        i1 = i + 1  # 1-origin shard ID
        for tensor in gguf.tensors.values():
            assert tensor.shard_id == i1

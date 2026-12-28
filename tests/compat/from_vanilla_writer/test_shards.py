"""Read and merge shards produced by GGUFWriter."""

from pathlib import Path

import numpy as np
import pytest
from gguf import GGUFWriter

from munigguf3 import GGUFLoader, GGUFPreservedMetadata, MultiGGUFFiles

from .helpers import assert_metadata, tensor_bytes, write_gguf


@pytest.mark.parametrize(
    'max_tensors, max_size, small_first, shard_ids',
    [
        pytest.param(2, 0, False, [1, 1, 2], id='tensor-count'),
        pytest.param(0, 4, False, [1, 2, 3], id='byte-size'),
        pytest.param(0, 0, True, [2, 2, 2], id='metadata-only-first-shard'),
    ],
)
def test_merge_shards(
    tmp_path: Path,
    max_tensors: int,
    max_size: int,
    small_first: bool,
    shard_ids: list[int],
) -> None:
    writer = GGUFWriter(
        tmp_path / 'model.gguf',
        'llama',
        split_max_tensors=max_tensors,
        split_max_size=max_size,
        small_first_shard=small_first,
    )
    writer.add_name('Split model')
    payloads = {'a': b'head', 'b': b'body', 'c': b'tail'}
    for name, data in payloads.items():
        writer.add_tensor(name, np.frombuffer(data, dtype=np.int8))
    write_gguf(writer)

    count = max(shard_ids)
    first = tmp_path / f'model-00001-of-{count:05d}.gguf'
    general = {'general.architecture': 'llama', 'general.name': 'Split model'}
    with MultiGGUFFiles.load(
        first, load_shards=True, metadata_subsequent=GGUFPreservedMetadata.Full
    ) as files:
        assert len(files.shards) == count
        for index, shard in enumerate(files.shards):
            assert_metadata(
                shard.metadata,
                {
                    **(general if index == 0 else {}),
                    'split.no': np.uint16(index),
                    'split.count': np.uint16(count),
                    'split.tensors.count': np.int32(len(payloads)),
                },
            )
        merged = files.merge()
        assert_metadata(merged.metadata, general)
        assert list(merged.tensors) == list(payloads)
        assert [t.shard_id for t in merged.tensors.values()] == shard_ids
        for name, data in payloads.items():
            assert tensor_bytes(merged.tensors[name]) == data

    with GGUFLoader.load(first, load_shards=True, actualize_tensors=False) as info:
        assert_metadata(info.metadata, general)
        assert list(info.tensor_metadata) == list(payloads)
        assert [t.shard_id for t in info.tensor_metadata.values()] == shard_ids


def test_missing_shard(tmp_path: Path) -> None:
    writer = GGUFWriter(tmp_path / 'model.gguf', 'llama', split_max_tensors=1)
    writer.add_tensor('a', np.array([1], dtype=np.int8))
    writer.add_tensor('b', np.array([2], dtype=np.int8))
    write_gguf(writer)
    first = tmp_path / 'model-00001-of-00002.gguf'
    missing = tmp_path / 'model-00002-of-00002.gguf'
    missing.rename(tmp_path / 'moved.gguf')

    with pytest.raises(FileNotFoundError) as error:
        _ = GGUFLoader.load(first, load_shards=True, actualize_tensors=False)
    assert error.value.filename == str(missing)

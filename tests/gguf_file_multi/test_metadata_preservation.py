"""
Test GGUF file metadata (preservation by loaders) - MultiGGUFFiles
"""

import pathlib

import numpy as np
import pytest

from munigguf3 import (
    GGUFFile,
    GGUFMetadataValue,
    GGUFPreservedMetadata,
    MultiGGUFFiles,
)

from .test_files_load import make_temp_ggufs, prepare_basic_multi_ggufs


def prepare_basic_multi_ggufs_aligned(gguf: GGUFFile, n: int, total: int) -> None:
    gguf.metadata['general.alignment'] = GGUFMetadataValue(np.uint32(8))
    prepare_basic_multi_ggufs(gguf, n, total)


@pytest.mark.parametrize('metadata', GGUFPreservedMetadata)
@pytest.mark.parametrize('metadata_subsequent', GGUFPreservedMetadata)
@pytest.mark.parametrize('load_shards', [True, False])
def test_metadata_preservation_multi(
    tmp_path: pathlib.Path,
    metadata: GGUFPreservedMetadata,
    metadata_subsequent: GGUFPreservedMetadata,
    load_shards: bool,
) -> None:
    N = 3
    make_temp_ggufs(tmp_path, prepare_basic_multi_ggufs_aligned, 'multi', N)
    tmp_file = tmp_path / f'multi-00001-of-{N:05d}.gguf'
    ggufs = MultiGGUFFiles.load(
        tmp_file,
        load_shards=load_shards,
        metadata=metadata,
        metadata_subsequent=metadata_subsequent,
    )
    np.testing.assert_array_equal(
        ggufs.shards[0].metadata['general.alignment'].value, np.uint32(8), strict=True
    )
    np.testing.assert_array_equal(
        ggufs.shards[0].metadata['split.count'].value, np.uint16(N), strict=True
    )

    # Test the first shard
    if metadata == GGUFPreservedMetadata.Full:
        assert set(ggufs.shards[0].metadata.keys()) == {
            'general.alignment',
            'split.count',
            'split.no',
            'split.tensors.count',
        }
        np.testing.assert_array_equal(
            ggufs.shards[0].metadata['split.no'].value, np.uint16(0), strict=True
        )
        np.testing.assert_array_equal(
            ggufs.shards[0].metadata['split.tensors.count'].value,
            np.int32(N + 1),
            strict=True,
        )
    else:
        assert set(ggufs.shards[0].metadata.keys()) == {
            'general.alignment',
            'split.count',
        }
    if metadata == GGUFPreservedMetadata.KeyOnly:
        assert ggufs.shards[0].skipped_metadata_keys == {
            'split.no',
            'split.tensors.count',
        }
    else:
        assert len(ggufs.shards[0].skipped_metadata_keys) == 0

    # Test remaining shards (only in "load shards" mode)
    for i, shard in enumerate(ggufs.shards[1:]):
        assert load_shards
        i1 = i + 1  # 1 for shard 2 and so on
        np.testing.assert_array_equal(
            shard.metadata['general.alignment'].value, np.uint32(8), strict=True
        )
        np.testing.assert_array_equal(
            ggufs.shards[0].metadata['split.count'].value, np.uint16(N), strict=True
        )
        if metadata_subsequent == GGUFPreservedMetadata.Full:
            assert set(shard.metadata.keys()) == {
                'general.alignment',
                'split.count',
                'split.no',
                'split.tensors.count',
            }
            np.testing.assert_array_equal(
                shard.metadata['split.no'].value, np.uint16(i1), strict=True
            )
            np.testing.assert_array_equal(
                shard.metadata['split.tensors.count'].value,
                np.int32(N + 1),
                strict=True,
            )
        else:
            assert set(shard.metadata.keys()) == {
                'general.alignment',
                'split.count',
            }
        if metadata_subsequent == GGUFPreservedMetadata.KeyOnly:
            assert shard.skipped_metadata_keys == {'split.no', 'split.tensors.count'}
        else:
            assert len(shard.skipped_metadata_keys) == 0

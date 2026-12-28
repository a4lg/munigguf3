"""
Test MultiGGUFFiles.load() (basic)
"""

import os
import pathlib
from collections.abc import Callable
from typing import BinaryIO, cast

import numpy as np
import pytest

from munigguf3 import (
    BytesBackedGGUFTensor,
    GGMLQuantizationType,
    GGUFFile,
    GGUFMetadataValue,
    GGUFPreservedMetadata,
    GGUFTensorInfo,
    MultiGGUFFiles,
)


def make_temp_ggufs(
    path: pathlib.Path,
    callback: Callable[[GGUFFile, int, int], None],
    prefix: str,
    n: int,
) -> None:
    # Note: trust prefix as it's only given by our tests.
    assert n > 0
    for i in range(n):
        i1 = i + 1
        p = path / f'{prefix}-{i1:05d}-of-{n:05d}.gguf'
        gguf = GGUFFile()
        gguf.metadata['split.no'] = GGUFMetadataValue(np.uint16(i))  # somehow 0-origin
        gguf.metadata['split.count'] = GGUFMetadataValue(np.uint16(n))
        callback(gguf, i1, n)  # Prepare GGUF file
        with open(p, 'wb') as f:
            gguf.save(f)


TEST_TENSOR = BytesBackedGGUFTensor(
    GGUFTensorInfo(GGMLQuantizationType.I8, shape=[1]), b'\x01'
)


def prepare_basic_multi_ggufs(gguf: GGUFFile, n: int, total: int) -> None:
    if n == 1:
        gguf.tensors['test'] = TEST_TENSOR.clone()
    gguf.tensors[f'test{n}'] = TEST_TENSOR.clone()
    gguf.metadata['split.tensors.count'] = GGUFMetadataValue(np.int32(total + 1))


def assert_single_shard(ggufs: MultiGGUFFiles) -> None:
    # ... with "test" tensors (TEST_TENSOR)
    assert len(ggufs.shards) == 1
    for k in ['test', 'test1']:
        assert ggufs.shards[0].tensors[k].shape == [1]


def test_single_load_types_as_single(tmp_path: pathlib.Path) -> None:
    # Note: tmp_file is a Path object and str(tmp_file) is a str.
    tmp_file = tmp_path / 'single.gguf'
    gguf = GGUFFile()
    gguf.tensors['test'] = TEST_TENSOR.clone()
    gguf.tensors['test1'] = TEST_TENSOR.clone()
    with open(tmp_file, 'wb') as f:
        gguf.save(f)

    # File path
    assert_single_shard(MultiGGUFFiles.load(tmp_file))
    assert_single_shard(MultiGGUFFiles.load(str(tmp_file)))
    # File stream
    with open(tmp_file, 'rb') as f:
        assert_single_shard(MultiGGUFFiles.load(f))
    # File stream + path
    with open(tmp_file, 'rb') as f:
        assert_single_shard(MultiGGUFFiles.load((f, tmp_file)))
    with open(tmp_file, 'rb') as f:
        assert_single_shard(MultiGGUFFiles.load((f, str(tmp_file))))

    # The same test except explicit load_shards=False.
    # File path
    assert_single_shard(MultiGGUFFiles.load(tmp_file, load_shards=False))
    assert_single_shard(MultiGGUFFiles.load(str(tmp_file), load_shards=False))
    # File stream
    with open(tmp_file, 'rb') as f:
        assert_single_shard(MultiGGUFFiles.load(f, load_shards=False))
    # File stream + path
    with open(tmp_file, 'rb') as f:
        assert_single_shard(MultiGGUFFiles.load((f, tmp_file), load_shards=False))
    with open(tmp_file, 'rb') as f:
        assert_single_shard(MultiGGUFFiles.load((f, str(tmp_file)), load_shards=False))


def test_single_load_types_as_multi(tmp_path: pathlib.Path) -> None:
    # Enable "load shards" mode
    # (invalid on file stream but valid on path / path+stream tuple)
    tmp_file = tmp_path / 'single.gguf'
    gguf = GGUFFile()
    gguf.tensors['test'] = TEST_TENSOR.clone()
    gguf.tensors['test1'] = TEST_TENSOR.clone()
    with open(tmp_file, 'wb') as f:
        gguf.save(f)
    # File path
    assert_single_shard(MultiGGUFFiles.load(tmp_file, load_shards=True))
    assert_single_shard(MultiGGUFFiles.load(str(tmp_file), load_shards=True))
    # File stream
    with (
        pytest.raises(
            ValueError,
            match='^"load shards" mode is available only if the file name is specified$',
        ),
        open(tmp_file, 'rb') as f,
    ):
        _ = MultiGGUFFiles.load(f, load_shards=True)
    # File stream + path
    with open(tmp_file, 'rb') as f:
        assert_single_shard(MultiGGUFFiles.load((f, tmp_file), load_shards=True))
    with open(tmp_file, 'rb') as f:
        assert_single_shard(MultiGGUFFiles.load((f, str(tmp_file)), load_shards=True))


def test_multi_load_types_as_single(tmp_path: pathlib.Path) -> None:
    make_temp_ggufs(tmp_path, prepare_basic_multi_ggufs, 'multi', 3)
    tmp_file = tmp_path / 'multi-00001-of-00003.gguf'
    # File path
    assert_single_shard(MultiGGUFFiles.load(tmp_file, load_shards=False))
    assert_single_shard(MultiGGUFFiles.load(str(tmp_file), load_shards=False))
    # File stream
    with open(tmp_file, 'rb') as f:
        assert_single_shard(MultiGGUFFiles.load(f, load_shards=False))
    # File stream + path
    with open(tmp_file, 'rb') as f:
        assert_single_shard(MultiGGUFFiles.load((f, tmp_file), load_shards=False))
    with open(tmp_file, 'rb') as f:
        assert_single_shard(MultiGGUFFiles.load((f, str(tmp_file)), load_shards=False))


def test_multi_load_types_as_multi(tmp_path: pathlib.Path) -> None:
    make_temp_ggufs(tmp_path, prepare_basic_multi_ggufs, 'multi', 3)
    tmp_file = tmp_path / 'multi-00001-of-00003.gguf'

    def assert_multi_shards(ggufs: MultiGGUFFiles) -> None:
        assert len(ggufs.shards) == 3
        for i, gguf in enumerate(ggufs.shards):
            assert len(gguf.tensors) == (2 if i == 0 else 1)
            np.testing.assert_array_equal(
                gguf.metadata['split.count'].value, np.uint16(3), strict=True
            )
            # Note: reading "split.no" requires metadata_subsequent=GGUFPreservedMetadata.Full
            np.testing.assert_array_equal(
                gguf.metadata['split.no'].value, np.uint16(i), strict=True
            )
        assert 'test' in ggufs.shards[0].tensors
        assert ggufs.shards[0].tensors['test'].shape == [1]

    # File path
    assert_multi_shards(
        MultiGGUFFiles.load(
            tmp_file,
            load_shards=True,
            metadata_subsequent=GGUFPreservedMetadata.Full,
        )
    )
    assert_multi_shards(
        MultiGGUFFiles.load(
            str(tmp_file),
            load_shards=True,
            metadata_subsequent=GGUFPreservedMetadata.Full,
        )
    )
    # File stream + path
    with open(tmp_file, 'rb') as f:
        assert_multi_shards(
            MultiGGUFFiles.load(
                (f, tmp_file),
                load_shards=True,
                metadata_subsequent=GGUFPreservedMetadata.Full,
            )
        )
    with open(tmp_file, 'rb') as f:
        assert_multi_shards(
            MultiGGUFFiles.load(
                (f, str(tmp_file)),
                load_shards=True,
                metadata_subsequent=GGUFPreservedMetadata.Full,
            )
        )


@pytest.mark.parametrize(
    'missing_name',
    [
        'multi-00001-of-00003.gguf',
        'multi-00002-of-00003.gguf',
        'multi-00003-of-00003.gguf',
    ],
)
def test_multi_load_types_as_multi_fail(
    tmp_path: pathlib.Path, missing_name: str
) -> None:
    # Make sure that FileNotFoundError is raised when
    # *one of the* shards are unavailable.
    make_temp_ggufs(tmp_path, prepare_basic_multi_ggufs, 'multi', 3)
    tmp_file = tmp_path / 'multi-00001-of-00003.gguf'
    os.remove(tmp_path / missing_name)

    # File path
    with pytest.raises(FileNotFoundError):
        _ = MultiGGUFFiles.load(tmp_file, load_shards=True)
    with pytest.raises(FileNotFoundError):
        _ = MultiGGUFFiles.load(str(tmp_file), load_shards=True)
    # File stream + path
    with pytest.raises(FileNotFoundError), open(tmp_file, 'rb') as f:
        _ = MultiGGUFFiles.load((f, tmp_file), load_shards=True)
    with pytest.raises(FileNotFoundError), open(tmp_file, 'rb') as f:
        _ = MultiGGUFFiles.load((f, str(tmp_file)), load_shards=True)


def test_multi_load_types_as_multi_mid(tmp_path: pathlib.Path) -> None:
    # Open non-first shard of the multi-shard GGUF files.
    make_temp_ggufs(tmp_path, prepare_basic_multi_ggufs, 'multi', 3)
    tmp_file = tmp_path / 'multi-00002-of-00003.gguf'

    def assert_single_shard_mid(ggufs: MultiGGUFFiles) -> None:
        assert len(ggufs.shards) == 1
        assert 'test' not in ggufs.shards[0].tensors
        np.testing.assert_array_equal(
            ggufs.shards[0].metadata['split.count'].value, np.uint16(3), strict=True
        )
        np.testing.assert_array_equal(
            ggufs.shards[0].metadata['split.no'].value, np.uint16(1), strict=True
        )
        # We only loaded shard 2
        assert ggufs.shards[0].tensors['test2'].shape == [1]

    # File path
    assert_single_shard_mid(MultiGGUFFiles.load(tmp_file, load_shards=True))
    assert_single_shard_mid(MultiGGUFFiles.load(str(tmp_file), load_shards=True))
    # File stream + path
    with open(tmp_file, 'rb') as f:
        assert_single_shard_mid(MultiGGUFFiles.load((f, tmp_file), load_shards=True))
    with open(tmp_file, 'rb') as f:
        assert_single_shard_mid(
            MultiGGUFFiles.load((f, str(tmp_file)), load_shards=True)
        )


@pytest.mark.parametrize('actualize', [True, False])
def test_multi_load_scoped(tmp_path: pathlib.Path, actualize: bool) -> None:
    # Scoping the result of `MultiGGUFFiles.load()` with a `with` block
    # closes the backed handles when the `with` block ends.
    # Also, if actualize_tensors is False and the input is purely path-based,
    # the backed files are closed right after the loading.
    #
    # For MultiGGUFFiles, internal GGUFFile objects are *not* automatically
    # updated scoped if underlying MultiGGUFFiles object is closed
    # (it closes underlying handles however).
    make_temp_ggufs(tmp_path, prepare_basic_multi_ggufs, 'multi', 3)
    tmp_file = tmp_path / 'multi-00001-of-00003.gguf'

    # File path
    with MultiGGUFFiles.load(
        tmp_file, load_shards=True, actualize_tensors=actualize
    ) as ggufs:
        assert len(ggufs.shards) == 3
        backed_ios = {g.backed_io for g in ggufs.shards}
        assert all((f is not None) == actualize for f in backed_ios)
        if actualize:
            assert all(not cast(BinaryIO, f).closed for f in backed_ios)
    if actualize:
        assert all(cast(BinaryIO, s.backed_io).closed for s in ggufs.shards)
    else:
        assert all(s.backed_io is None for s in ggufs.shards)

    # Expected use case: File stream + path
    with MultiGGUFFiles.load(
        (open(tmp_file, 'rb'), tmp_file), load_shards=True, actualize_tensors=actualize
    ) as ggufs:
        assert len(ggufs.shards) == 3
        backed_ios = {g.backed_io for g in ggufs.shards}
        assert len(backed_ios) == len(ggufs.shards) if actualize else 2
        assert ggufs.shards[0].backed_io is not None
        assert not ggufs.shards[0].backed_io.closed
        assert all(
            (shard.backed_io is not None) == actualize for shard in ggufs.shards[1:]
        )
        assert not actualize or all(
            not cast(BinaryIO, shard.backed_io).closed for shard in ggufs.shards[1:]
        )
    assert ggufs.shards[0].backed_io.closed
    if actualize:
        assert all(cast(BinaryIO, s.backed_io).closed for s in ggufs.shards[1:])
    else:
        assert all(s.backed_io is None for s in ggufs.shards[1:])

    # Check: File stream + path
    with open(tmp_file, 'rb') as f:
        with MultiGGUFFiles.load(
            (f, tmp_file), load_shards=True, actualize_tensors=actualize
        ) as ggufs:
            assert ggufs.shards[0].backed_io is f
            assert not f.closed
        assert f.closed
    assert ggufs.shards[0].backed_io.closed

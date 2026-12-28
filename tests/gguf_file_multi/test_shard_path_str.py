"""
Test MultiGGUFFiles.format_shard_path()
"""

import pytest

from munigguf3 import MultiGGUFFiles


def test_format_shard_path() -> None:
    # Function to test.
    FN = 'abc-00001-of-00002.gguf'

    # Unchanged (with/without None)
    assert MultiGGUFFiles.format_shard_path(FN) == 'abc-00001-of-00002.gguf'
    assert (
        MultiGGUFFiles.format_shard_path(FN, total=None, index=None)
        == 'abc-00001-of-00002.gguf'
    )

    # Without None
    assert (
        MultiGGUFFiles.format_shard_path(FN, index=12345) == 'abc-12345-of-00002.gguf'
    )
    assert (
        MultiGGUFFiles.format_shard_path(FN, total=12345) == 'abc-00001-of-12345.gguf'
    )
    assert (
        MultiGGUFFiles.format_shard_path(FN, index=12345, total=67890)
        == 'abc-12345-of-67890.gguf'
    )

    # With None
    assert (
        MultiGGUFFiles.format_shard_path(FN, index=12345, total=None)
        == 'abc-12345-of-00002.gguf'
    )
    assert (
        MultiGGUFFiles.format_shard_path(FN, total=12345, index=None)
        == 'abc-00001-of-12345.gguf'
    )

    # Invalid base path (trailing '\n')
    with pytest.raises(
        ValueError, match='^`base_path` must be a path to a GGUF shard file$'
    ):
        _ = MultiGGUFFiles.format_shard_path('abc-00001-of-00002.gguf\n')
    # Invalid base path (not a shard)
    with pytest.raises(
        ValueError, match='^`base_path` must be a path to a GGUF shard file$'
    ):
        _ = MultiGGUFFiles.format_shard_path('abc.gguf')


@pytest.mark.parametrize('n', [-1, 0, 100000])
def test_invalid_update(n: int) -> None:
    FN = 'abc-00001-of-00002.gguf'
    with pytest.raises(ValueError, match='^`index` is out of range$'):
        _ = MultiGGUFFiles.format_shard_path(FN, index=n)
    with pytest.raises(ValueError, match='^`total` is out of range$'):
        _ = MultiGGUFFiles.format_shard_path(FN, total=n)


@pytest.mark.parametrize('n', [1, 2, 99999])
def test_valid_update(n: int) -> None:
    FN = 'abc-00001-of-00002.gguf'
    assert MultiGGUFFiles.format_shard_path(FN, index=n) == f'abc-{n:05d}-of-00002.gguf'
    assert MultiGGUFFiles.format_shard_path(FN, total=n) == f'abc-00001-of-{n:05d}.gguf'


def test_surgerical_editing() -> None:
    assert (
        MultiGGUFFiles.format_shard_path(
            '/path/keep-00003-of-00004.gguf/edit-00001-of-00002.gguf', index=5, total=6
        )
        == '/path/keep-00003-of-00004.gguf/edit-00005-of-00006.gguf'
    )

    # Invalid base path
    with pytest.raises(
        ValueError, match='^`base_path` must be a path to a GGUF shard file$'
    ):
        _ = MultiGGUFFiles.format_shard_path(
            '/path/keep-00003-of-00004.gguf/invalid.gguf'
        )

"""
Tests GGUFFile.load()
"""

import pathlib

import pytest

from munigguf3 import GGUFFile, GGUFFileLoader

from .test_header_minimal import make_minimal_gguf


def test_minimal_load_invalid_multi_file() -> None:
    # GGUFFile (indirect)
    with pytest.raises(
        ValueError,
        match='^`load_shards` must be False as this is the single GGUF file loader$',
    ):
        _ = GGUFFile.load(make_minimal_gguf(), load_shards=True)
    # GGUFFileLoader (direct)
    with pytest.raises(
        ValueError,
        match='^`load_shards` must be False as this is the single GGUF file loader$',
    ):
        _ = GGUFFileLoader.load(make_minimal_gguf(), load_shards=True)


def test_minimal_load_types(tmp_path: pathlib.Path) -> None:
    # Note: tmp_file is a Path object and str(tmp_file) is a str.
    tmp_file = tmp_path / 'min0.gguf'
    tmp_file.write_bytes(make_minimal_gguf().getvalue())
    # File path
    _ = GGUFFile.load(tmp_file)
    _ = GGUFFile.load(str(tmp_file))
    # File stream
    with open(tmp_file, 'rb') as f:
        _ = GGUFFile.load(f)
    # File stream + path
    with open(tmp_file, 'rb') as f:
        _ = GGUFFile.load((f, tmp_file))
    with open(tmp_file, 'rb') as f:
        _ = GGUFFile.load((f, str(tmp_file)))


@pytest.mark.parametrize('actualize', [True, False])
def test_minimal_load_scoped(tmp_path: pathlib.Path, actualize: bool) -> None:
    # Scoping the result of `GGUFFile.load()` with a `with` block
    # closes the backed handle when the `with` block ends.
    # Also, if actualize_tensors is False and the input is purely path-based,
    # the backed file is closed right after the loading.
    tmp_file = tmp_path / 'min1.gguf'
    tmp_file.write_bytes(make_minimal_gguf().getvalue())

    # File path
    with GGUFFile.load(tmp_file, actualize_tensors=actualize) as gguf:
        assert (gguf.backed_io is not None) == actualize
        if gguf.backed_io is not None:
            assert not gguf.backed_io.closed
    assert gguf.backed_io is None

    # Expected use case: File stream
    with GGUFFile.load(open(tmp_file, 'rb'), actualize_tensors=actualize) as gguf:
        assert gguf.backed_io is not None
        assert not gguf.backed_io.closed

    # Check: File stream
    with open(tmp_file, 'rb') as f:
        with GGUFFile.load(f, actualize_tensors=actualize) as gguf:
            assert gguf.backed_io is f
            assert not f.closed
        assert f.closed
    assert gguf.backed_io is None

    # Expected use case: File stream + path
    with GGUFFile.load(
        (open(tmp_file, 'rb'), tmp_file), actualize_tensors=actualize
    ) as gguf:
        assert gguf.backed_io is not None
        assert not gguf.backed_io.closed

    # Check: File stream + path
    with open(tmp_file, 'rb') as f:
        with GGUFFile.load((f, tmp_file), actualize_tensors=actualize) as gguf:
            assert gguf.backed_io is f
            assert not f.closed
        assert f.closed
    assert gguf.backed_io is None

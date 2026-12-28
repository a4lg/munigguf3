"""
Tests GGUFFile.save()
"""

import pathlib

from munigguf3 import GGUFFile


def test_minimal_save_types(tmp_path: pathlib.Path) -> None:
    # Note: tmp_file is a Path object and str(tmp_file) is a str.
    gguf = GGUFFile()
    gguf.save(str(tmp_path / 'out_path_str.gguf'))
    gguf.save(tmp_path / 'out_path.gguf')
    with open(tmp_path / 'out_file.gguf', 'wb') as f:
        gguf.save(f)
    b1 = (tmp_path / 'out_path_str.gguf').read_bytes()
    b2 = (tmp_path / 'out_path.gguf').read_bytes()
    b3 = (tmp_path / 'out_file.gguf').read_bytes()
    assert b1 == b2
    assert b1 == b3

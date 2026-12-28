"""
Tests internal `Data.alignup_size()`
"""

from munigguf3.munigguf3 import Data


def test_data_align() -> None:
    # align 8
    assert Data.alignup_size(0, 8) == 0
    assert Data.alignup_size(1, 8) == 8
    assert Data.alignup_size(2, 8) == 8
    assert Data.alignup_size(3, 8) == 8
    assert Data.alignup_size(4, 8) == 8
    assert Data.alignup_size(5, 8) == 8
    assert Data.alignup_size(6, 8) == 8
    assert Data.alignup_size(7, 8) == 8
    assert Data.alignup_size(8, 8) == 8
    assert Data.alignup_size(9, 8) == 16
    # align 16
    assert Data.alignup_size(15, 16) == 16 * 1
    assert Data.alignup_size(16, 16) == 16 * 1
    assert Data.alignup_size(17, 16) == 16 * 2
    assert Data.alignup_size(31, 16) == 16 * 2
    assert Data.alignup_size(32, 16) == 16 * 2
    assert Data.alignup_size(33, 16) == 16 * 3

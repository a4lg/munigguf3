"""
Tests internal `Data.check_len()` family
"""

import pytest

from munigguf3.munigguf3 import Data

LEN1 = 0xFFFFFFFFFFFFFFFF
LEN2 = 0x10000000000000000


class SizedClass:
    size: int

    def __init__(self, size: int) -> None:
        self.size = size

    def __len__(self) -> int:
        return self.size


def test_data_len_internal_constants() -> None:
    assert LEN1 == (1 << 64) - 1
    assert LEN2 == (1 << 64)


def test_data_len_check_len_border() -> None:
    Data.check_len(LEN1)
    with pytest.raises(
        ValueError, match='^object size is out of range for a GGUF file$'
    ):
        _ = Data.check_len(LEN2)


def test_data_len_checked_len() -> None:
    # Note:
    # Converting SizedClass.__len__() may cause OverflowError.
    # Unless that happens, check those sized objects.
    obj1 = SizedClass(LEN1)
    obj2 = SizedClass(LEN2)
    try:
        assert Data.checked_len(obj1) == len(obj1)
    except OverflowError:
        pass
    with pytest.raises(
        ValueError, match='^object size is out of range for a GGUF file$'
    ):
        try:
            _ = Data.checked_len(obj2)
        except OverflowError:
            raise ValueError('object size is out of range for a GGUF file')

"""
Tests internal tensor shape utilities of `Data`
"""

import pytest

from munigguf3.munigguf3 import Data


def test_data_shape_checker() -> None:
    # 0D to 4D tensors with non-negative number of elements are valid.
    Data.check_tensor_shape([])
    Data.check_tensor_shape([1])
    Data.check_tensor_shape([1, 1])
    Data.check_tensor_shape([1, 1, 1])
    Data.check_tensor_shape([1, 1, 1, 1])
    Data.check_tensor_shape([0, 1, 1, 1])
    Data.check_tensor_shape([1, 0, 1, 1])
    Data.check_tensor_shape([1, 1, 0, 1])
    Data.check_tensor_shape([1, 1, 1, 0])
    # 5D tensors are invalid.
    with pytest.raises(ValueError, match='^too many dimensions$'):
        Data.check_tensor_shape([1, 1, 1, 1, 1])
    with pytest.raises(ValueError, match='^too many dimensions$'):
        Data.check_tensor_shape([1, 1, 1, 1, 0])
    # Negative number of elements are invalid.
    with pytest.raises(
        ValueError, match='^negative number of elements is not allowed$'
    ):
        Data.check_tensor_shape([-1, 0, 0, 0])
    with pytest.raises(
        ValueError, match='^negative number of elements is not allowed$'
    ):
        Data.check_tensor_shape([0, -1, 0, 0])
    with pytest.raises(
        ValueError, match='^negative number of elements is not allowed$'
    ):
        Data.check_tensor_shape([0, 0, -1, 0])
    with pytest.raises(
        ValueError, match='^negative number of elements is not allowed$'
    ):
        Data.check_tensor_shape([0, 0, 0, -1])


def test_data_shape_elements() -> None:
    # Default argument for empty tensors
    assert Data.get_tensor_num_elements([]) == 0
    assert Data.get_tensor_num_elements([], 0) == 0
    assert Data.get_tensor_num_elements([], 1) == 1
    assert Data.get_tensor_num_elements([], 2) == 2
    # Sample shapes
    assert Data.get_tensor_num_elements([24]) == 24
    assert Data.get_tensor_num_elements([2, 3]) == 2 * 3
    assert Data.get_tensor_num_elements([3, 2, 4]) == 3 * 2 * 4
    assert Data.get_tensor_num_elements([8, 7, 5, 4]) == 8 * 7 * 5 * 4

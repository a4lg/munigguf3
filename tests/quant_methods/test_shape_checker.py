"""
Tests tensor shape checker.
"""

import pytest

from munigguf3 import GGMLQuantizationType


@pytest.mark.parametrize(
    'shape',
    [
        [],
        [0],
        [256],
        [1, 256],
        [0, 0],
        [0, 256],
        [256, 256],
        [1, 512],
        [1, 768],
        [1, 1024],
        [1, 1, 1024],
        [1, 1, 1, 1024],
        [0, 1, 1, 1024],
        [1, 0, 1, 1024],
        [1, 1, 0, 1024],
    ],
)
def test_quant_shape_checker_q4_k_valid(shape: list[int]) -> None:
    _ = GGMLQuantizationType.Q4_K.get_tensor_size(shape)


@pytest.mark.parametrize('shape', [[-256], [0, -256], [-256, 0]])
def test_quant_shape_checker_q4_k_neg_elems(shape: list[int]) -> None:
    with pytest.raises(
        ValueError, match='^negative number of elements is not allowed$'
    ):
        _ = GGMLQuantizationType.Q4_K.get_tensor_size(shape)


def test_quant_shape_checker_q4_k() -> None:
    # Q4_K: block size 256
    # While [1, 256] is valid, T[1, 256] == [256, 1] is not.
    with pytest.raises(
        ValueError, match='^the innermost dimension \\(1\\) is invalid for Q4_K$'
    ):
        _ = GGMLQuantizationType.Q4_K.get_tensor_size([256, 1])
    # The same applies even if the final tensor will be empty.
    with pytest.raises(
        ValueError, match='^the innermost dimension \\(1\\) is invalid for Q4_K$'
    ):
        _ = GGMLQuantizationType.Q4_K.get_tensor_size([0, 256, 1])
    # 5D tensors are invalid.
    with pytest.raises(ValueError, match='^too many dimensions$'):
        _ = GGMLQuantizationType.Q4_K.get_tensor_size([1, 1, 1, 1, 1024])


def test_quant_shape_checker_q4_0_4_8() -> None:
    # Q4_0_4_8: block size 32x4
    _ = GGMLQuantizationType.Q4_0_4_8.get_tensor_size([])
    _ = GGMLQuantizationType.Q4_0_4_8.get_tensor_size([4, 32])
    _ = GGMLQuantizationType.Q4_0_4_8.get_tensor_size([1, 4, 32])
    _ = GGMLQuantizationType.Q4_0_4_8.get_tensor_size([1, 1, 4, 32])
    _ = GGMLQuantizationType.Q4_0_4_8.get_tensor_size([0, 1, 4, 32])
    _ = GGMLQuantizationType.Q4_0_4_8.get_tensor_size([1, 0, 4, 32])
    # 1D tensors are invalid.
    for size in [1, 31, 33]:
        with pytest.raises(
            ValueError,
            match=f'^the innermost dimension \\({size}\\) is invalid for Q4_0_4_8$',
        ):
            _ = GGMLQuantizationType.Q4_0_4_8.get_tensor_size([size])
        with pytest.raises(
            ValueError,
            match=f'^the innermost dimension \\({size}\\) is invalid for Q4_0_4_8$',
        ):
            _ = GGMLQuantizationType.Q4_0_4_8.get_tensor_size([0, size])
    for size in [32, 256]:
        with pytest.raises(
            ValueError,
            match='^row-interleaved tensors must have at least two dimensions$',
        ):
            _ = GGMLQuantizationType.Q4_0_4_8.get_tensor_size([size])
    # While [4, 32] is valid, T[4, 32] == [32, 4] is not.
    with pytest.raises(
        ValueError,
        match='^the innermost dimension \\(4\\) is invalid for Q4_0_4_8$',
    ):
        _ = GGMLQuantizationType.Q4_0_4_8.get_tensor_size([32, 4])
    # The same applies even if the final tensor will be empty.
    with pytest.raises(
        ValueError,
        match='^the innermost dimension \\(4\\) is invalid for Q4_0_4_8$',
    ):
        _ = GGMLQuantizationType.Q4_0_4_8.get_tensor_size([0, 32, 4])
    # Interleaved rows are checked.
    with pytest.raises(
        ValueError,
        match='^the second innermost dimension \\(1\\) is invalid for Q4_0_4_8$',
    ):
        _ = GGMLQuantizationType.Q4_0_4_8.get_tensor_size([1, 32])
    # 5D tensors are invalid.
    with pytest.raises(ValueError, match='^too many dimensions$'):
        _ = GGMLQuantizationType.Q4_0_4_8.get_tensor_size([1, 1, 1, 4, 32])

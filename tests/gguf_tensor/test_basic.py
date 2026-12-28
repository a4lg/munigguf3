"""Tests basic properties of `GGUFTensor`."""

from munigguf3 import GGMLQuantizationType, GGUFTensorInfo


def test_shape_cloning() -> None:
    shape = [1]
    info = GGUFTensorInfo(GGMLQuantizationType.I8, shape=shape)
    assert id(info.shape) != id(shape)
    shape.append(2)
    assert info.shape == [1]

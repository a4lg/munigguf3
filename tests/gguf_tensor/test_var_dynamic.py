"""Tests delayed data generation and write amount checks of `DynamicGGUFTensor`."""

from __future__ import annotations

import io
from typing import TYPE_CHECKING, BinaryIO

import numpy as np
import pytest

from munigguf3 import (
    DynamicGGUFTensor,
    GGMLQuantizationType,
    GGUFTensorInfo,
    NumPyBackedGGUFTensor,
)
from munigguf3.tensors import WriteAmountCheckedBinaryIO

if TYPE_CHECKING:
    from _typeshed import ReadableBuffer


class GeneratedTensor(DynamicGGUFTensor):
    def __init__(
        self,
        info: GGUFTensorInfo,
        file_offset: int = 0,
        shard_id: int = 1,
        *,
        chunk_size: int = 17,
        size_delta: int = 0,
    ) -> None:
        super().__init__(info, file_offset, shard_id)
        self.chunk_size = chunk_size
        self.size_delta = size_delta
        self.serializations = 0

    def _serialize_data(self, writer: BinaryIO) -> None:
        self.serializations += 1
        size = self.size + self.size_delta
        writer.write(b'')
        for start in range(0, size, self.chunk_size):
            end = min(start + self.chunk_size, size)
            writer.write(bytes(i % 256 for i in range(start, end)))
        writer.write(b'')


class Float32Tensor(DynamicGGUFTensor):
    def __init__(self, source: NumPyBackedGGUFTensor) -> None:
        super().__init__(GGUFTensorInfo(GGMLQuantizationType.F32, shape=source.shape))
        self.source = source

    def _serialize_data(self, writer: BinaryIO) -> None:
        writer.write(self.source.data.astype('<f4'))


class PartialWriter(io.BytesIO):
    def __init__(self, limit: int) -> None:
        super().__init__()
        self.limit = limit

    def write(self, data: ReadableBuffer) -> int:
        return super().write(memoryview(data).cast('B')[: self.limit])


def test_abstract() -> None:
    info = GGUFTensorInfo(GGMLQuantizationType.I8, shape=[1])
    with pytest.raises(TypeError, match='_serialize_data'):
        _ = DynamicGGUFTensor(info)  # type: ignore[abstract]


@pytest.mark.parametrize('file_offset,shard_id', [(0, 1), (123, 3)])
def test_properties(file_offset: int, shard_id: int) -> None:
    OFFSET = 17
    info = GGUFTensorInfo(GGMLQuantizationType.I8, shape=[2, 3], offset=OFFSET)
    tensor = GeneratedTensor(info, file_offset, shard_id)
    assert tensor.tensor_type is GGMLQuantizationType.I8
    assert tensor.shape == [2, 3]
    assert tensor.offset == OFFSET
    assert tensor.file_offset == file_offset
    assert tensor.shard_id == shard_id
    assert tensor.size == 6
    assert tensor.num_elements == 6
    assert tensor.serializations == 0


@pytest.mark.parametrize('chunk_size', [1, 17, 512])
@pytest.mark.parametrize(
    'tensor_type,shape,expected_size',
    [
        (GGMLQuantizationType.I8, [0], 0),
        (GGMLQuantizationType.I8, [1], 1),
        (GGMLQuantizationType.I8, [2, 3], 6),
        (GGMLQuantizationType.F32, [2, 3], 24),
        (GGMLQuantizationType.Q4_0, [2, 32], 36),
        (GGMLQuantizationType.Q8_0, [2, 32], 68),
        (GGMLQuantizationType.I8, [257], 257),
    ],
)
def test_serialize_generated_data(
    tensor_type: GGMLQuantizationType,
    shape: list[int],
    expected_size: int,
    chunk_size: int,
) -> None:
    tensor = GeneratedTensor(
        GGUFTensorInfo(tensor_type, shape=shape), chunk_size=chunk_size
    )
    writer = io.BytesIO()
    assert tensor.serializations == 0
    assert tensor.size == expected_size
    tensor.serialize_data(writer)
    assert tensor.serializations == 1
    assert writer.getvalue() == (bytes(range(256)) * 2)[:expected_size]


def test_repeated_serialization_with_existing_data() -> None:
    tensor = GeneratedTensor(GGUFTensorInfo(GGMLQuantizationType.I8, shape=[4]))
    writer = io.BytesIO()
    writer.write(b'prefix')
    tensor.serialize_data(writer)
    tensor.serialize_data(writer)
    assert tensor.serializations == 2
    assert writer.getvalue() == b'prefix' + b'\x00\x01\x02\x03' * 2


@pytest.mark.parametrize('chunk_size', [1, 17, 512])
@pytest.mark.parametrize('size_delta', [-1, 1])
@pytest.mark.parametrize(
    'tensor_type,shape',
    [
        (GGMLQuantizationType.I8, [6]),
        (GGMLQuantizationType.F32, [2, 3]),
        (GGMLQuantizationType.Q8_0, [2, 32]),
    ],
)
def test_incorrect_write_amount(
    tensor_type: GGMLQuantizationType,
    shape: list[int],
    size_delta: int,
    chunk_size: int,
) -> None:
    tensor = GeneratedTensor(
        GGUFTensorInfo(tensor_type, shape=shape),
        chunk_size=chunk_size,
        size_delta=size_delta,
    )
    with pytest.raises(ValueError, match='^incorrect amount of data written$'):
        tensor.serialize_data(io.BytesIO())


def test_no_data_written_for_nonempty_tensor() -> None:
    tensor = GeneratedTensor(
        GGUFTensorInfo(GGMLQuantizationType.I8, shape=[6]), size_delta=-6
    )
    with pytest.raises(ValueError, match='^incorrect amount of data written$'):
        tensor.serialize_data(io.BytesIO())


@pytest.mark.parametrize('limit', [0, 3])
def test_partial_write_with_incorrect_amount(limit: int) -> None:
    tensor = GeneratedTensor(GGUFTensorInfo(GGMLQuantizationType.I8, shape=[6]))
    base = PartialWriter(limit)
    writer = WriteAmountCheckedBinaryIO(base)
    with pytest.raises(ValueError, match='^incorrect amount of data written$'):
        tensor.serialize_data(writer)
    assert writer.amount == len(base.getvalue())
    assert base.getvalue() == bytes(range(limit))


def test_partial_write_with_correct_amount() -> None:
    tensor = GeneratedTensor(
        GGUFTensorInfo(GGMLQuantizationType.I8, shape=[6]), size_delta=2
    )
    base = PartialWriter(6)
    writer = WriteAmountCheckedBinaryIO(base)
    tensor.serialize_data(writer)
    assert writer.amount == len(base.getvalue())
    assert base.getvalue() == b'\x00\x01\x02\x03\x04\x05'


def test_partial_write_retried_using_return_value() -> None:
    class RetryingTensor(DynamicGGUFTensor):
        def _serialize_data(self, writer: BinaryIO) -> None:
            data = b'\x00\x01\x02\x03\x04\x05'
            while data:
                # Retry until all data are written.
                amount = writer.write(data)
                assert amount > 0
                data = data[amount:]

    tensor = RetryingTensor(GGUFTensorInfo(GGMLQuantizationType.I8, shape=[6]))
    writer = PartialWriter(2)
    tensor.serialize_data(writer)
    assert writer.getvalue() == b'\x00\x01\x02\x03\x04\x05'


def test_conversion_generated_at_each_serialization() -> None:
    source = NumPyBackedGGUFTensor(
        GGUFTensorInfo(GGMLQuantizationType.F16, shape=[2, 3]),
        np.array([[1, -2, 3.5], [0, 4, -5]], dtype='<f2'),
    )
    tensor = Float32Tensor(source)
    assert tensor.tensor_type is GGMLQuantizationType.F32
    assert tensor.shape == source.shape
    assert tensor.size == 24
    assert source.size == 12
    for value in (2.5, 7.5):
        source.data[0, 0] = value
        writer = io.BytesIO()
        tensor.serialize_data(writer)
        assert writer.getvalue() == source.data.astype('<f4').tobytes()
    assert source.tensor_type is GGMLQuantizationType.F16
    assert source.data.dtype == np.dtype('<f2')

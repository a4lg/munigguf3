"""Tests callback serialization and write amount checks of `CallbackBasedGGUFTensor`."""

import io
from typing import BinaryIO

import pytest

from munigguf3 import CallbackBasedGGUFTensor, GGMLQuantizationType, GGUFTensorInfo


def test_serialize_callback_data() -> None:
    def serialize(writer: BinaryIO) -> None:
        writer.write(b'\x00\x01\xfe\xff')

    tensor = CallbackBasedGGUFTensor(
        serialize, GGUFTensorInfo(GGMLQuantizationType.I8, shape=[4])
    )
    writer = io.BytesIO()
    tensor.serialize_data(writer)
    assert writer.getvalue() == b'\x00\x01\xfe\xff'


def test_incorrect_write_amount() -> None:
    def serialize(writer: BinaryIO) -> None:
        writer.write(b'\x00\x01\x02')

    tensor = CallbackBasedGGUFTensor(
        serialize, GGUFTensorInfo(GGMLQuantizationType.I8, shape=[4])
    )
    with pytest.raises(ValueError, match='^incorrect amount of data written$'):
        tensor.serialize_data(io.BytesIO())

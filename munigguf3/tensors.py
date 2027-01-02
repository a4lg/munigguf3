# SPDX-FileCopyrightText: Copyright (C) 2026 Tsukasa OI.
# SPDX-License-Identifier: MIT

"""

Optional Module: Extra tensors

This module contains other kinds of tensors (not a tensor from a GGUF file):

1.  `BytesBackedGGUFTensor`: backed by a `bytes` object
2.  `NumPyBackedGGUFTensor`: backed by a `np.ndarray` object
3.  `DynamicGGUFTensor`: abstract class to create a tensor with delayed evaluation
4.  `CallbackBasedGGUFTensor`: a basic subclass of `DynamicGGUFTensor`
    that accepts a callback for serialization.

"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING, BinaryIO, Self, final

import numpy as np

from .munigguf3 import (
    Data,
    GGMLQuantizationType,
    GGMLQuantizationTypeBase,
    GGUFTensor,
    GGUFTensorInfo,
    MockBinaryIO,
)

if TYPE_CHECKING:
    from _typeshed import ReadableBuffer

__all__ = [
    'BytesBackedGGUFTensor',
    'CallbackBasedGGUFTensor',
    'DynamicGGUFTensor',
    'NumPyBackedGGUFTensor',
]


class BytesBackedGGUFTensor[Q: GGMLQuantizationTypeBase = GGMLQuantizationType](
    GGUFTensor[Q]
):
    __data: bytes

    def __init__(
        self,
        info: GGUFTensorInfo[Q],
        data: bytes,
        file_offset: int = 0,
        shard_id: int = 1,
    ) -> None:
        Data.check_tensor_shape(info.shape)
        if info.tensor_type.get_tensor_size(info.shape) != len(data):
            raise ValueError('the data must have valid length')
        super().__init__(info, file_offset, shard_id)
        self.__data = data

    def clone(self) -> Self:
        obj = self.__class__(self, self.__data, self.file_offset, self.shard_id)
        return obj

    def serialize_data(self, writer: BinaryIO) -> None:
        writer.write(self.__data)


class NumPyBackedGGUFTensor[Q: GGMLQuantizationTypeBase = GGMLQuantizationType](
    GGUFTensor[Q]
):
    data: np.ndarray

    def __init__(
        self,
        info: GGUFTensorInfo[Q],
        data: np.ndarray,
        file_offset: int = 0,
        shard_id: int = 1,
    ) -> None:
        Data.check_tensor_shape(info.shape)
        if info.tensor_type.get_tensor_size(info.shape) != data.nbytes:
            raise ValueError('the data must have valid length')
        super().__init__(info, file_offset, shard_id)
        self.data = data

    def clone(self) -> Self:
        return self.__class__(self, self.data, self.file_offset, self.shard_id)

    def serialize_data(self, writer: BinaryIO) -> None:
        if self.tensor_type.get_tensor_size(self.shape) != self.data.nbytes:
            raise ValueError('the data must have valid length')
        writer.write(self.data)


@final
class WriteAmountCheckedBinaryIO(MockBinaryIO):
    __orig: BinaryIO
    amount: int

    def __init__(self, orig: BinaryIO) -> None:
        super().__init__()
        self.__orig = orig
        self.amount = 0

    def writable(self) -> bool:
        if not self.__orig.writable():
            raise ValueError('the original IO object must be writable')
        return True

    def write(self, s: ReadableBuffer) -> int:
        l = self.__orig.write(s)
        self.amount += l
        return l


class DynamicGGUFTensor[Q: GGMLQuantizationTypeBase = GGMLQuantizationType](
    GGUFTensor[Q], ABC
):
    def __init__(
        self, info: GGUFTensorInfo[Q], file_offset: int = 0, shard_id: int = 1
    ) -> None:
        super().__init__(info, file_offset, shard_id)

    @abstractmethod
    def _serialize_data(self, writer: BinaryIO) -> None:
        """
        Serialize the tensor data.
        """

    def serialize_data(self, writer: BinaryIO) -> None:
        """
        Reserved for safe handling of a `DynamicGGUFTensor` object.
        Override `_serialize_data()` instead.
        """
        writer = WriteAmountCheckedBinaryIO(writer)
        self._serialize_data(writer)
        if writer.amount != self.size:
            raise ValueError('incorrect amount of data written')


class CallbackBasedGGUFTensor[Q: GGMLQuantizationTypeBase = GGMLQuantizationType](
    DynamicGGUFTensor[Q]
):
    __callback: Callable[[BinaryIO], None]

    def __init__(
        self,
        callback: Callable[[BinaryIO], None],
        info: GGUFTensorInfo[Q],
        file_offset: int = 0,
        shard_id: int = 1,
    ) -> None:
        super().__init__(info, file_offset, shard_id)
        self.__callback = callback

    def _serialize_data(self, writer: BinaryIO) -> None:
        self.__callback(writer)

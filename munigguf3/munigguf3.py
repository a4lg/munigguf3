# SPDX-FileCopyrightText: Copyright (C) 2026 Tsukasa OI.
# SPDX-License-Identifier: MIT

"""

munigguf3: a small yet unified, purpose-built GGUF library

This is a *small* GGUF implementation, intentionally scoped to two jobs on
existing GGUF files:

*   **Patch KV values** — change metadata (e.g. the `general.*` / `<arch>.*` /
    `tokenizer.*` key-value pairs) then create a patched GGUF file.
*   **Graft tensors** — transplant some tensors into another GGUF file.

It is *not* a full GGUF implementation and does not aim to be.
For instance, it does not help manipulating values *inside* a tensor.
The main part of the library is contained in a single file (`munigguf3.py`)
so that it can be easily vendored.

This library supports little-endian only; endianness conversion is complex
(as each quantization method has a different layout) and removing BE support
strips such complexity without sacrificing the ability to handle real-world GGUF
files (almost all real-world GGUF files are little-endian).

"""

from __future__ import annotations

import io
import logging
import os.path
import pathlib
import re
import shutil
import struct
import tempfile
from abc import ABC, abstractmethod
from bisect import bisect
from collections.abc import Iterable, Iterator, Sized
from dataclasses import dataclass
from enum import IntEnum, auto, unique
from functools import lru_cache, reduce
from types import TracebackType
from typing import TYPE_CHECKING, Any, BinaryIO, ClassVar, Self, cast, overload

import numpy as np

if TYPE_CHECKING:
    from _typeshed import ReadableBuffer, StrPath

__all__ = [
    'GGML_QNT_VERSION',
    'GGUF_ALIGNMENT_KEY',
    'GGUF_DEFAULT_ALIGNMENT',
    'GGUF_HEADER_SIZE',
    'GGUF_MAGIC',
    'GGUF_QUANTIZATION_VERSION_KEY',
    'GGUF_TENSOR_MAX_DIMS',
    'GGUF_VERSION',
    'BinaryIOMappedGGUFTensor',
    'GGMLQuantizationType',
    'GGMLQuantizationTypeBase',
    'GGUFFile',
    'GGUFFileLoader',
    'GGUFFileTensorInfoMetadata',
    'GGUFHeaders',
    'GGUFLoader',
    'GGUFMetadataValue',
    'GGUFMetadataValueType',
    'GGUFPreservedMetadata',
    'GGUFString',
    'GGUFTensor',
    'GGUFTensorInfo',
    'MultiGGUFFiles',
]


GGUF_MAGIC: bytes = b'GGUF'
"""Magic at the start of the GGUF file."""

GGUF_HEADER_SIZE: int = 24
"""Fixed-size GGUF file header size (gguf_header_t except metadata_kv)."""

GGUF_VERSION: int = 3
"""Format version this library targets (GGUFv3)."""

GGML_QNT_VERSION: int = 2
"""Currently supported quantization version (for llama.cpp)."""

GGUF_ALIGNMENT_KEY: str = 'general.alignment'
GGUF_DEFAULT_ALIGNMENT: int = 32

GGUF_QUANTIZATION_VERSION_KEY: str = 'general.quantization_version'

GGUF_TENSOR_MAX_DIMS: int = 4
"""Maximum number of tensor dimensions."""


class GGMLQuantizationTypeBase(IntEnum):
    """Base class for GGML quantization type enumerations."""

    # Note:
    # Simply making basic properties below
    # `@abstractmethod`s won't work and the workaround is really messy.
    # Instead, we just make them placeholders to override.

    @property
    def is_quantized(self) -> bool:
        """
        Returns `False` only if a tensor using this "quantization" type
        is a plain C-style array of a byte-based scalar type *and*
        considered "not quantized" by the implementation.
        """
        raise NotImplementedError

    @property
    def block_size(self) -> int:
        """
        Returns the *block size* (this is always the number of elements
        per block per row).
        """
        raise NotImplementedError

    @property
    def bytes_per_block(self) -> int:
        """
        Returns *effective* block size (in bytes), per row.

        This value can be inaccurate on some cases and the *actual* tensor
        size is always determined by `self.get_tensor_size()`.
        """
        raise NotImplementedError

    @property
    def additional_bytes_per_row(self) -> int:
        return 0

    @property
    def interleaved_rows(self) -> int:
        return 1

    @property
    def additional_bytes_per_tensor(self) -> int:
        return 0

    @property
    def bits_per_weight(self) -> float:
        return 8.0 * self.bytes_per_block / self.block_size

    @property
    def bytes_per_block_matrix(self) -> int:
        """
        Returns *effective* block size (in bytes) per interleaved rows.

        This value sometimes gives a better estimate for actual tensor size
        than `self.bytes_per_block`.  Note that however, the *actual* tensor
        size is always determined by `self.get_tensor_size()`.
        """
        return self.bytes_per_block * self.interleaved_rows

    @classmethod
    def get_matching_quant_version(cls) -> int | None:
        """
        Returns matching "general.quantization_version" if any.

        Restriction of `munigguf3`: single quantization method type
        only supports up to one quantization version.
        """
        return None

    def get_tensor_size(self, shape: list[int]) -> int:
        """
        Returns the *actual* size of a tensor (in bytes).
        """
        Data.check_tensor_shape(shape)
        # Note: tentatively supports 0-D tensors
        if len(shape) == 0:
            return 0
        block_size = self.block_size
        bytes_per_block = self.bytes_per_block
        interleaved_rows = self.interleaved_rows
        inner_dim = shape[-1]
        if inner_dim % block_size != 0:
            raise ValueError(
                f'the innermost dimension ({inner_dim}) is invalid for {self.name}'
            )
        if interleaved_rows > 1:
            if len(shape) < 2:
                raise ValueError(
                    'row-interleaved tensors must have at least two dimensions'
                )
            if shape[-2] % interleaved_rows != 0:
                raise ValueError(
                    f'the second innermost dimension ({shape[-2]}) is invalid for {self.name}'
                )
        nbytes = (
            inner_dim // block_size * bytes_per_block + self.additional_bytes_per_row
        ) * Data.get_tensor_num_elements(shape[:-1], 1)
        return nbytes + self.additional_bytes_per_tensor

    def get_average_bits_per_weight(self, shape: list[int] | None = None) -> float:
        if shape is None:
            return self.bits_per_weight
        nelems = Data.get_tensor_num_elements(shape)
        return 8.0 * self.get_tensor_size(shape) / nelems

    def __str__(self) -> str:
        """Returns its **display name**, suitable for interoperability with other tools."""
        return self.name


@unique
class GGMLQuantizationType(GGMLQuantizationTypeBase):
    """`ggml_type` — on-disk type of a tensor's data."""

    F32 = 0
    F16 = 1
    Q4_0 = 2
    Q4_1 = 3
    # Q4_2 = 4  # support has been removed before GGUFv3
    # Q4_3 = 5  # support has been removed before GGUFv3
    Q5_0 = 6
    Q5_1 = 7
    Q8_0 = 8
    Q8_1 = 9
    Q2_K = 10
    Q3_K = 11
    Q4_K = 12
    Q5_K = 13
    Q6_K = 14
    Q8_K = 15
    IQ2_XXS = 16
    IQ2_XS = 17
    IQ3_XXS = 18
    IQ1_S = 19
    IQ4_NL = 20
    IQ3_S = 21
    IQ2_S = 22
    IQ4_XS = 23
    I8 = 24
    I16 = 25
    I32 = 26
    I64 = 27
    F64 = 28
    IQ1_M = 29
    BF16 = 30
    TQ1_0 = 34
    TQ2_0 = 35
    MXFP4 = 39
    NVFP4 = 40
    Q1_0 = 41
    Q2_0 = 42
    F8_E4M3 = 43

    # Not in the GGUFv3 spec, historically supported by llama.cpp
    # (source: gguf-py/gguf/constants.py)
    Q4_0_4_4 = 31
    Q4_0_4_8 = 32
    Q4_0_8_8 = 33
    IQ4_NL_4_4 = 36
    # IQ4_NL_4_8 = 37  # no support history found
    # IQ4_NL_8_8 = 38  # no support history found

    # Not in the GGUFv3 spec but currently supported by llama.cpp
    # (source: gguf-py/gguf/constants.py)
    PTQ1_0 = 143

    @property
    def is_quantized(self) -> bool:
        # HACK: block_size == 1 means non-quantized for now.  Update when necessary.
        return GGML_QUANT_SIZES[self][0] != 1

    @property
    def block_size(self) -> int:
        return GGML_QUANT_SIZES[self][0]

    @property
    def bytes_per_block(self) -> int:
        return GGML_QUANT_SIZES[self][1]

    @property
    def interleaved_rows(self) -> int:
        return GGML_ROW_INTERLEAVES.get(self, 1)

    @classmethod
    def get_matching_quant_version(cls) -> int | None:
        return GGML_QNT_VERSION


# Items here are (block size, type size per block)
# fmt: off
GGML_QUANT_SIZES: dict[GGMLQuantizationType, tuple[int, int]] = {
    GGMLQuantizationType.F32:     (  1, 4),
    GGMLQuantizationType.F16:     (  1, 2),
    GGMLQuantizationType.Q4_0:    ( 32, 2 + 32 // 2),
    GGMLQuantizationType.Q4_1:    ( 32, 2 + 2 + 32 // 2),
    GGMLQuantizationType.Q5_0:    ( 32, 2 + 32 // 8 + 32 // 2),
    GGMLQuantizationType.Q5_1:    ( 32, 2 + 2 + 32 // 8 + 32 // 2),
    GGMLQuantizationType.Q8_0:    ( 32, 2 + 32),
    GGMLQuantizationType.Q8_1:    ( 32, 2 + 2 + 32),
    GGMLQuantizationType.Q2_K:    (256, 256 // 16 + 256 // 4 + 2 + 2),           # 16w/subblock
    GGMLQuantizationType.Q3_K:    (256, 256 // 8 + 256 // 4 + 16 * 6 // 8 + 2),  # 16w/subblock
    GGMLQuantizationType.Q4_K:    (256, 2 + 2 + 12 + 256 // 2),                  # 32w/subblock (8 subblocks)
    GGMLQuantizationType.Q5_K:    (256, 2 + 2 + 12 + 256 // 8 + 256 // 2),       # 32w/subblock (8 subblocks)
    GGMLQuantizationType.Q6_K:    (256, 256 // 2 + 256 // 4 + 256 // 16 + 2),    # 16w/subblock
    GGMLQuantizationType.Q8_K:    (256, 4 + 256 + 2 * 256 // 16),
    GGMLQuantizationType.IQ2_XXS: (256, 2 + 2 * 256 // 8),
    GGMLQuantizationType.IQ2_XS:  (256, 2 + 2 * 256 // 8 + 256 // 16 // 2),
    GGMLQuantizationType.IQ3_XXS: (256, 2 + 1 * 3 * 256 // 8),
    GGMLQuantizationType.IQ1_S:   (256, 2 + 256 // 8 + 2 * 256 // 32),
    GGMLQuantizationType.IQ4_NL:  ( 32, 2 + 32 // 2),
    GGMLQuantizationType.IQ3_S:   (256, 2 + 256 // 4 + 256 // 32 + 256 // 8 + 256 // 64),
    GGMLQuantizationType.IQ2_S:   (256, 2 + 256 // 4 + 256 // 32 + 256 // 32),
    GGMLQuantizationType.IQ4_XS:  (256, 2 + 2 + 256 // 64 + 256 // 2),
    GGMLQuantizationType.I8:      (1, 1),
    GGMLQuantizationType.I16:     (1, 2),
    GGMLQuantizationType.I32:     (1, 4),
    GGMLQuantizationType.I64:     (1, 8),
    GGMLQuantizationType.F64:     (1, 8),
    GGMLQuantizationType.IQ1_M:   (256, 256 // 8 + 256 // 16 + 256 // 32),
    GGMLQuantizationType.BF16:    (1, 2),
    GGMLQuantizationType.TQ1_0:   (256, 240 // 5 + 16 // 4 + 2),  # (240+16)w/block
    GGMLQuantizationType.TQ2_0:   (256, 256 // 4 + 2),
    GGMLQuantizationType.MXFP4:   (32, 1 + 32 // 2),

    # Although row-interleaved quantization types don't have the same memory
    # layout (32 columns * (4 or 8) rows are packed contiguously),
    # they share the column constraints.
    # Values below represent "per-row" ones (same as Q4_0 / IQ4_NL).
    GGMLQuantizationType.Q4_0_4_4:   (32, 2 + 32 // 2),
    GGMLQuantizationType.Q4_0_4_8:   (32, 2 + 32 // 2),
    GGMLQuantizationType.Q4_0_8_8:   (32, 2 + 32 // 2),
    GGMLQuantizationType.IQ4_NL_4_4: (32, 2 + 32 // 2),
    # GGMLQuantizationType.IQ4_NL_4_8: (32, 2 + 32 // 2),
    # GGMLQuantizationType.IQ4_NL_8_8: (32, 2 + 32 // 2),

    # NVFP4-quantized tensor only contains the first level scaling factor
    # (per-block scaling) and the second level scaling factor is stored as
    # separate tensor.
    GGMLQuantizationType.NVFP4:   ( 64, 64 // 16 + 64 // 2), # 64w/GGUF-block, 16w/block
    GGMLQuantizationType.Q1_0:    (128, 2 + 128 // 8),
    GGMLQuantizationType.Q2_0:    ( 64, 2 +  64 // 4),
    GGMLQuantizationType.F8_E4M3: (  1, 1),
    GGMLQuantizationType.PTQ1_0:  (128, 2 + 24 + 2),  # 28
}
GGML_ROW_INTERLEAVES: dict[GGMLQuantizationType, int] = {
    # llama.cpp's row-interleaved quantization types (now support removed):
    # They restrict the second to last shape size (i.e. number of rows).
    GGMLQuantizationType.Q4_0_4_4:   4,
    GGMLQuantizationType.Q4_0_4_8:   4,
    GGMLQuantizationType.Q4_0_8_8:   8,
    GGMLQuantizationType.IQ4_NL_4_4: 4,
    # GGMLQuantizationType.IQ4_NL_4_8: 4,
    # GGMLQuantizationType.IQ4_NL_8_8: 8,
}
# fmt: on


class GGUFMetadataValueType(IntEnum):
    """`gguf_metadata_value_type` — the tag of a metadata value union."""

    UINT8 = 0
    INT8 = 1
    UINT16 = 2
    INT16 = 3
    UINT32 = 4
    INT32 = 5
    FLOAT32 = 6
    BOOL = 7
    STRING = 8
    ARRAY = 9
    UINT64 = 10
    INT64 = 11
    FLOAT64 = 12

    @property
    def has_fixed_size(self) -> bool:
        return (
            self != GGUFMetadataValueType.STRING and self != GGUFMetadataValueType.ARRAY
        )

    @lru_cache(maxsize=256)
    @staticmethod
    def try_from_numpy(dtype: np.dtype) -> GGUFMetadataValueType | None:
        for k, v in GGUF_VALUE_INFO_MAP_FIXED.items():
            if np.isdtype(dtype, v.dtype):
                return k
        return None

    @classmethod
    def from_numpy(cls, dtype: np.dtype) -> GGUFMetadataValueType:
        if (value := cls.try_from_numpy(dtype)) is None:
            raise TypeError(f'NumPy type {dtype} is not supported by this library')
        return value


@dataclass
class GGUFScalarTypeInfo:
    dtype: type[np.generic]
    dformat: str
    size: int


# fmt: off
GGUF_VALUE_INFO_MAP_FIXED: dict[GGUFMetadataValueType, GGUFScalarTypeInfo] = {
    GGUFMetadataValueType.UINT8:   GGUFScalarTypeInfo(np.uint8,   '<u1', 1),
    GGUFMetadataValueType.UINT16:  GGUFScalarTypeInfo(np.uint16,  '<u2', 2),
    GGUFMetadataValueType.UINT32:  GGUFScalarTypeInfo(np.uint32,  '<u4', 4),
    GGUFMetadataValueType.UINT64:  GGUFScalarTypeInfo(np.uint64,  '<u8', 8),
    GGUFMetadataValueType.INT8:    GGUFScalarTypeInfo(np.int8,    '<i1', 1),
    GGUFMetadataValueType.INT16:   GGUFScalarTypeInfo(np.int16,   '<i2', 2),
    GGUFMetadataValueType.INT32:   GGUFScalarTypeInfo(np.int32,   '<i4', 4),
    GGUFMetadataValueType.INT64:   GGUFScalarTypeInfo(np.int64,   '<i8', 8),
    GGUFMetadataValueType.FLOAT32: GGUFScalarTypeInfo(np.float32, '<f4', 4),
    GGUFMetadataValueType.FLOAT64: GGUFScalarTypeInfo(np.float64, '<f8', 8),
    GGUFMetadataValueType.BOOL:    GGUFScalarTypeInfo(np.bool_,   '<b1', 1),
}
# fmt: on


GGUF_FORMAT_PARSING_KEYS: dict[str, GGUFMetadataValueType] = {
    GGUF_ALIGNMENT_KEY: GGUFMetadataValueType.UINT32,
    GGUF_QUANTIZATION_VERSION_KEY: GGUFMetadataValueType.UINT32,
    # Note: llama.cpp is permissive (allows all u32ish)
    # but always writes "split.count" as u16.
    'split.count': GGUFMetadataValueType.UINT16,
}


class Data:
    LEN_LIMIT: ClassVar[int] = (1 << 64) - 1

    @staticmethod
    def read_exact(reader: BinaryIO, n: int) -> bytes:
        data = reader.read(n)
        if len(data) != n:
            raise OSError(
                f'could not read the exact size from the input ({len(data)} != {n})'
            )
        return data

    @classmethod
    def check_len(cls, size: int) -> int:
        if size < 0 or size > cls.LEN_LIMIT:
            raise ValueError('object size is out of range for a GGUF file')
        return size

    @classmethod
    def checked_len(cls, sized: Sized) -> int:
        """Similar to `len(x)` but also performs the length check (`check_len`)."""
        len_value = len(sized)
        return cls.check_len(len_value)

    @staticmethod
    def alignup_size(size: int, alignment: int) -> int:
        """Aligns size (or offset) up to the next multiple of alignment."""
        return size + (-size) % alignment

    @staticmethod
    def check_metadata_key(key: str) -> None:
        # Not checked by this method: whether the key is hierarchical.
        if len(key) > GGUFMetadataValue.MAX_KEY_LENGTH:
            raise ValueError('metadata key name is too long')
        _ = key.encode('ascii')

    @staticmethod
    def check_tensor_shape(shape: list[int]) -> None:
        # Note: tentatively supports 0-D tensors.
        if len(shape) == 0:
            return
        if len(shape) > GGUF_TENSOR_MAX_DIMS:
            raise ValueError('too many dimensions')
        if any(v < 0 for v in shape):
            raise ValueError('negative number of elements is not allowed')

    @staticmethod
    def get_tensor_num_elements(shape: list[int], default: int = 0) -> int:
        if len(shape) == 0:
            return default
        return reduce(lambda x, y: x * y, shape, 1)

    @staticmethod
    def read_u32(reader: BinaryIO) -> int:
        return cast(int, struct.unpack('<I', reader.read(4))[0])

    @staticmethod
    def read_u64(reader: BinaryIO) -> int:
        return cast(int, struct.unpack('<Q', reader.read(8))[0])

    @staticmethod
    def write_u32(value: int, writer: BinaryIO) -> None:
        writer.write(struct.pack('<I', value))

    @staticmethod
    def write_u64(value: int, writer: BinaryIO) -> None:
        writer.write(struct.pack('<Q', value))

    @classmethod
    def read_metadata_vtype(cls, reader: BinaryIO) -> GGUFMetadataValueType:
        return GGUFMetadataValueType(cls.read_u32(reader))

    @staticmethod
    def numpy_value_as_le(x: np.generic | np.ndarray) -> np.ndarray:
        return np.asarray(x).astype(x.dtype.newbyteorder('<'), copy=False)


# fmt: off
class MockBinaryIO(BinaryIO):
    def close(self) -> None:
        pass
    def fileno(self) -> int:
        raise NotImplementedError
    def flush(self) -> None:
        pass
    def isatty(self) -> bool:
        return False
    def read(self, n: int = -1) -> bytes:
        raise NotImplementedError
    def readable(self) -> bool:
        return False
    def readline(self, limit: int = -1) -> bytes:
        raise NotImplementedError
    def readlines(self, hint: int = -1) -> list[bytes]:
        raise NotImplementedError
    def seek(self, offset: int, whence: int = 0) -> int:
        raise NotImplementedError
    def seekable(self) -> bool:
        return False
    def tell(self) -> int:
        raise NotImplementedError
    def truncate(self, size: int | None = None) -> int:
        raise NotImplementedError
    def writable(self) -> bool:
        return False
    def write(self, s: ReadableBuffer) -> int:
        raise NotImplementedError
    def writelines(self, lines: Iterable[ReadableBuffer]) -> None:
        raise NotImplementedError
    def __enter__(self) -> BinaryIO:
        return self
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        pass
    def __iter__(self) -> Iterator[bytes]:
        raise NotImplementedError
    def __next__(self) -> bytes:
        raise NotImplementedError
# fmt: on


class SeekCheckedBinaryIO(MockBinaryIO):
    __orig: BinaryIO

    def __init__(self, orig: BinaryIO) -> None:
        super().__init__()
        self.__orig = orig

    def readable(self) -> bool:
        if not self.__orig.readable():
            raise ValueError('the original IO object must be readable')
        return True

    def read(self, n: int = -1) -> bytes:
        return self.__orig.read(n)

    def seekable(self) -> bool:
        if not self.__orig.seekable():
            raise ValueError('the original IO object must be seekable')
        return True

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == io.SEEK_CUR and offset > 0:
            # Relative seek with positive offset: check that
            # the last byte can be read.
            val = self.__orig.seek(offset - 1, io.SEEK_CUR)
            if len(self.__orig.read(1)) != 1:
                raise OSError('cannot seek by exact positive offset')
            return val + 1
        else:
            return self.__orig.seek(offset, whence)

    def tell(self) -> int:
        return self.__orig.tell()


class GGUFString:
    """A utility class to read/write GGUF strings (`gguf_string_t`)."""

    @staticmethod
    def deserialize(reader: BinaryIO, max_bytes: int = -1) -> str:
        datalen = Data.read_u64(reader)
        if max_bytes >= 0 and datalen > max_bytes:
            raise ValueError('string is too long')
        return Data.read_exact(reader, datalen).decode('utf-8')

    @staticmethod
    def read_and_ignore(reader: BinaryIO, max_bytes: int = -1) -> None:
        datalen = Data.read_u64(reader)
        if max_bytes >= 0 and datalen > max_bytes:
            raise ValueError('string is too long')
        SeekCheckedBinaryIO(reader).seek(datalen, io.SEEK_CUR)

    @staticmethod
    def serialize(s: str | bytes, writer: BinaryIO, max_bytes: int = -1) -> None:
        if isinstance(s, str):
            s = s.encode('utf-8')
        datalen = Data.checked_len(s)
        if max_bytes >= 0 and datalen > max_bytes:
            raise ValueError('string is too long')
        Data.write_u64(datalen, writer)
        writer.write(s)


# from NumPy documentation
type NPVector[S: np.generic] = np.ndarray[tuple[int], np.dtype[S]]

type NonComplexMetadataValueType = (
    np.uint8
    | np.uint16
    | np.uint32
    | np.uint64
    | np.int8
    | np.int16
    | np.int32
    | np.int64
    | np.float32
    | np.float64
    | np.bool_
    | str
    | NPVector[np.uint8]
    | NPVector[np.uint16]
    | NPVector[np.uint32]
    | NPVector[np.uint64]
    | NPVector[np.int8]
    | NPVector[np.int16]
    | NPVector[np.int32]
    | NPVector[np.int64]
    | NPVector[np.float32]
    | NPVector[np.float64]
    | NPVector[np.bool_]
    | list[str]
)
"""Scalar / vector types that `GGUFMetadataValue` supports as simple types."""

type MetadataValueType = NonComplexMetadataValueType | bytes
"""All types that `GGUFMetadataValue` supports."""


class GGUFMetadataValue:
    """`gguf_metadata_value_t` — metadata KV value object (union)."""

    MAX_KEY_LENGTH: ClassVar[int] = (1 << 16) - 1
    """The maximum key length."""

    """
    Encoding:

    Metadata Value Type   | major tag | minor tag         | length                       | type of the value
    --------------------- | --------- | ----------------- | ---------------------------- | --------------------------------
    Scalar                | `_tag`    | N/A               | N/A                          | `np.DATA | str`
    Array (1D)            | `ARRAY`   | `_tag != ARRAY`   | `_len`                       | `NPVector[np.DATA] | list[str]`
    Array (2D+) - complex | `ARRAY`   | `_tag == ARRAY`   | `_len` (outermost dimension) | `bytes`

    An array is encoded using `_len >= 0`
    while a scalar value is encoded using `_len == -1`.

    Note that `_len` on an 1D array is NOT trusted
    (the correct length is (re)computed on serialization).
    """
    _tag: GGUFMetadataValueType
    _len: int
    _val: MetadataValueType

    def __init__(self, value: Any | None = None, clone: bool = True) -> None:
        """
        Initializes the GGUF metadata value object.

        Its default value is an empty string.
        """
        if value is None:
            self._tag = GGUFMetadataValueType.STRING
            self._len = -1
            self._val = ''
        elif isinstance(value, str):
            self._tag = GGUFMetadataValueType.STRING
            self._len = -1
            self._val = value
        elif isinstance(value, np.generic):
            self._tag = GGUFMetadataValueType.from_numpy(value.dtype)
            self._len = -1
            self._val = cast(MetadataValueType, value)  # checked when setting _tag
        elif isinstance(value, np.ndarray):
            if len(value.shape) != 1:
                # 0-D arrays (effective scalars) are not valid
                raise TypeError('non-1D arrays are not supported for metadata values')
            self._tag = GGUFMetadataValueType.from_numpy(value.dtype)
            self._len = Data.check_len(value.shape[0])
            self._val = value.copy() if clone else value
        elif isinstance(value, list):
            if not all(isinstance(s, str) for s in value):
                raise TypeError('if `value` is a list, it must be list[str]')
            self._tag = GGUFMetadataValueType.STRING
            self._len = Data.checked_len(value)
            self._val = list(value) if clone else value
        else:
            """
            Note for users:
            Plain integers, floats and bool must be first converted into NumPy scalars.
            Likewise, an 1D numeric list must be an 1D np.ndarray
            (e.g. created by `np.array([...], dtype=...)`).
            """
            raise TypeError(
                'type not supported for GGUF metadata (specify NumPy scalars / 1D arrays for scalar / numeric array metadata)'
            )

    @staticmethod
    def from_partially_read_complex(length: int, raw_data: bytes) -> GGUFMetadataValue:
        """
        Initializes a complex GGUF metadata value (a 2D+ array)
        from raw data and length (the outermost dimension).
        """
        value = GGUFMetadataValue()
        value._tag = GGUFMetadataValueType.ARRAY
        value._len = Data.check_len(length)
        value._val = raw_data
        return value

    @classmethod
    def from_raw_value_bytes(
        cls,
        raw_data: bytes,
        expected_type: GGUFMetadataValueType | None = None,
    ) -> GGUFMetadataValue:
        buffer = io.BytesIO(raw_data)
        obj = cls.deserialize_value(buffer, expected_type=expected_type)
        if buffer.tell() != len(raw_data):
            raise ValueError('excess bytes after metadata value')
        return obj

    @property
    def tag(self) -> GGUFMetadataValueType:
        return self._tag

    @property
    def is_array(self) -> bool:
        return self._len >= 0

    @property
    def is_complex(self) -> bool:
        return isinstance(self._val, bytes)

    @property
    def typetag(self) -> tuple[bool, GGUFMetadataValueType] | None:
        if self.is_complex:
            return None
        return (self.is_array, self.tag)

    @property
    def typestr(self) -> str:
        """
        Returns a string representing the type of this metadata.

        Returns `'COMPLEX'` on complex types.
        """
        if self.is_complex:
            return 'COMPLEX'
        elif self.is_array:
            return f'{self._tag.name}[{self._len}]'
        else:
            return f'{self._tag.name}'

    @property
    def raw_length(self) -> int | None:
        """
        Returns the raw length parameter on array metadata.

        Returns `None` on scalars.
        """
        return None if not self.is_array else self._len

    @property
    def length(self) -> int | None:
        """
        Returns the length of a (1D) array metadata.

        Returns `None` otherwise.
        """
        return None if self.is_complex else self.raw_length

    def set_raw_length(self, size: int) -> None:
        """
        Directly sets the "array length" parameter used on serialization.

        This is only valid on a metadata value with a complex type
        (whose correct length cannot be inferred from full type information).
        """
        if not self.is_complex:
            raise TypeError(
                'this operation is only valid for complex types (i.e. 2D+ arrays)'
            )
        self._len = Data.check_len(size)

    @property
    def value_as_u32ish(self) -> int:
        """
        Loads the metadata value as `uint32_t`.

        llama.cpp attempts to load `uint32_t` from non-`UINT32` metadata.
        While this is not fully compatible with llama.cpp's behavior,
        it mimics some of its principles:

        1.  Attempts to load the first element of an array (not just from scalars)
        2.  Attempts to cast from other integer types
        """
        if self.is_complex:
            raise TypeError('invalid operation for complex type')
        elif self.is_array:
            if self._len == 0:
                raise TypeError('cannot load from an empty array')
            npvalue = cast(NPVector[np.generic], self._val)[0]
        else:
            npvalue = cast(np.generic, self._val)
        value = npvalue.item()
        if not isinstance(value, int):
            raise TypeError('not an integer type or an array thereof')
        if value < 0 or value >= (1 << 32):
            raise ValueError('out of range')
        return value

    def try_get_value_as_u32ish(self) -> int | None:
        """
        Attempts to load the metadata value as `uint32_t`.

        Returns `None` if it fails.
        """
        try:
            return self.value_as_u32ish
        except (TypeError, ValueError) as _:
            return None

    @property
    def value(self) -> Any:
        return self._val

    @value.setter
    def value(self, value: Any) -> None:
        # `GGUFMetadataValue` does not allow updating the value type,
        # making the `value` setter type-safe.
        ok: bool = False
        newlen: int = self._len
        if self.is_array:
            # Array
            if self._tag == GGUFMetadataValueType.ARRAY:
                ok = isinstance(value, bytes)
                # WARNING: it does not check whether the contents of the data are valid.
                # nlen = ...  (cannot infer)
            elif self._tag == GGUFMetadataValueType.STRING:
                if isinstance(value, list):
                    ok = all(isinstance(s, str) for s in value)
                    newlen = Data.checked_len(value)
                    if ok:
                        value = list(value)
            elif isinstance(value, np.ndarray):
                dtype = GGUF_VALUE_INFO_MAP_FIXED[self._tag].dtype
                ok = np.isdtype(value.dtype, dtype) and len(value.shape) == 1
                if ok:
                    newlen = Data.check_len(value.shape[0])
                    value = value.copy()
        else:
            if self._tag == GGUFMetadataValueType.STRING:
                ok = isinstance(value, str)
            elif isinstance(value, np.generic):
                dtype = GGUF_VALUE_INFO_MAP_FIXED[self._tag].dtype
                ok = np.isdtype(value.dtype, dtype)
        if not ok:
            raise TypeError('cannot change the metadata type')
        self._val = value
        self._len = newlen

    def serialize(self, writer: BinaryIO) -> None:
        if self.is_array:
            Data.write_u32(GGUFMetadataValueType.ARRAY, writer)
            Data.write_u32(self._tag, writer)
            if self._tag == GGUFMetadataValueType.ARRAY:
                # Complex
                Data.write_u64(self._len, writer)
                writer.write(cast(bytes, self._val))
            elif self._tag == GGUFMetadataValueType.STRING:
                values = cast(list[str], self._val)
                Data.write_u64(len(values), writer)
                for s in values:
                    GGUFString.serialize(s, writer)
            else:
                vector = cast(np.ndarray, self._val)
                Data.write_u64(vector.shape[0], writer)
                writer.write(Data.numpy_value_as_le(vector).tobytes())
        else:
            Data.write_u32(self._tag, writer)
            if self._tag == GGUFMetadataValueType.STRING:
                GGUFString.serialize(cast(str, self._val), writer)
            else:
                scalar = cast(np.generic, self._val)
                writer.write(Data.numpy_value_as_le(scalar).tobytes())

    @staticmethod
    def read_value_bytes_and_copy(
        vtype: GGUFMetadataValueType,
        reader: BinaryIO,
        writer: BinaryIO | None,
    ) -> None:
        """Copy one raw `gguf_metadata_value_t` of type `vtype` from `reader` to `writer`."""
        # Stack entries are (type of the value to process next, number of elements left to process);
        # an entry means "copy that many values of that type".
        stack: list[tuple[GGUFMetadataValueType, int]] = [(vtype, 1)]
        while stack:
            next_type, remaining = stack.pop()
            if next_type == GGUFMetadataValueType.ARRAY:
                elem_type = Data.read_metadata_vtype(reader)
                elem_len = Data.read_u64(reader)
                if writer is not None:
                    Data.write_u32(elem_type, writer)
                    Data.write_u64(elem_len, writer)
                if remaining > 1:
                    stack.append((next_type, remaining - 1))
                if elem_type.has_fixed_size:
                    size = GGUF_VALUE_INFO_MAP_FIXED[elem_type].size * elem_len
                    if writer is not None:
                        writer.write(Data.read_exact(reader, size))
                    else:
                        reader.seek(size, io.SEEK_CUR)
                elif elem_len > 0:
                    stack.append((elem_type, elem_len))
            elif next_type == GGUFMetadataValueType.STRING:
                datalen = Data.read_u64(reader)
                if writer is not None:
                    Data.write_u64(datalen, writer)
                    writer.write(Data.read_exact(reader, datalen))
                else:
                    reader.seek(datalen, io.SEEK_CUR)
                if remaining > 1:
                    stack.append((next_type, remaining - 1))
            else:
                size = GGUF_VALUE_INFO_MAP_FIXED[next_type].size
                if writer is not None:
                    writer.write(Data.read_exact(reader, size))
                else:
                    reader.seek(size, io.SEEK_CUR)
                assert remaining == 1  # root only

    @classmethod
    def read_value_bytes_and_ignore(
        cls, vtype: GGUFMetadataValueType, reader: BinaryIO
    ) -> None:
        cls.read_value_bytes_and_copy(vtype, SeekCheckedBinaryIO(reader), None)

    @classmethod
    def deserialize_key(cls, reader: BinaryIO) -> str:
        """
        Deserializes `gguf_metadata_kv_t` (only the leading key part).

        Use `GGUFString.serialize()` for serialization.
        """
        key = GGUFString.deserialize(reader, cls.MAX_KEY_LENGTH)
        Data.check_metadata_key(key)
        return key

    @classmethod
    def deserialize_value(
        cls,
        reader: BinaryIO,
        expected_type: GGUFMetadataValueType | None = None,
    ) -> GGUFMetadataValue:
        """Deserializes `gguf_metadata_kv_t` except the key."""
        value = GGUFMetadataValue()
        value._tag = Data.read_metadata_vtype(reader)
        if expected_type is not None and value._tag != expected_type:
            raise TypeError('metadata has an invalid type')
        if value._tag == GGUFMetadataValueType.ARRAY:
            value._tag = Data.read_metadata_vtype(reader)
            value._len = Data.read_u64(reader)
            if value._tag == GGUFMetadataValueType.ARRAY:
                # Complex type (may be jagged or heterogeneous):
                # Keep 2nd-level (and below) values as raw bytes.
                # Note that no UTF-8 / Boolean validity checks are performed.
                buffer = io.BytesIO()
                for _ in range(value._len):
                    cls.read_value_bytes_and_copy(
                        GGUFMetadataValueType.ARRAY, reader, buffer
                    )
                value._val = buffer.getvalue()
            elif value._tag == GGUFMetadataValueType.STRING:
                value._val = [GGUFString.deserialize(reader) for _ in range(value._len)]
            else:
                nptype = GGUF_VALUE_INFO_MAP_FIXED[value._tag]
                data = Data.read_exact(reader, value._len * nptype.size)
                if value._tag == GGUFMetadataValueType.BOOL and any(
                    x > 1 for x in data
                ):
                    raise ValueError('boolean array metadata contains an invalid value')
                value._val = np.frombuffer(data, nptype.dformat)
        else:
            value._len = -1
            if value._tag == GGUFMetadataValueType.STRING:
                value._val = GGUFString.deserialize(reader)
            else:
                nptype = GGUF_VALUE_INFO_MAP_FIXED[value._tag]
                data = Data.read_exact(reader, nptype.size)
                if value._tag == GGUFMetadataValueType.BOOL and data[0] > 1:
                    raise ValueError('boolean metadata has invalid value')
                value._val = np.frombuffer(data, nptype.dformat)[0]
        return value

    @classmethod
    def deserialize_and_skip_value(cls, reader: BinaryIO) -> None:
        """Deserializes `gguf_metadata_kv_t` except the key (ignoring the data)."""
        reader = SeekCheckedBinaryIO(reader)
        tag = Data.read_metadata_vtype(reader)
        if tag == GGUFMetadataValueType.ARRAY:
            tag = Data.read_metadata_vtype(reader)
            lln = Data.read_u64(reader)
            if tag == GGUFMetadataValueType.ARRAY:
                # Complex type (may be jagged or heterogeneous):
                # Keep 2nd-level (and below) values as raw bytes.
                # Note that no UTF-8 / Boolean validity checks are performed.
                for _ in range(lln):
                    cls.read_value_bytes_and_ignore(GGUFMetadataValueType.ARRAY, reader)
            elif tag == GGUFMetadataValueType.STRING:
                for _ in range(lln):
                    GGUFString.read_and_ignore(reader)
            else:
                reader.seek(lln * GGUF_VALUE_INFO_MAP_FIXED[tag].size, io.SEEK_CUR)
        else:
            if tag == GGUFMetadataValueType.STRING:
                GGUFString.read_and_ignore(reader)
            else:
                reader.seek(GGUF_VALUE_INFO_MAP_FIXED[tag].size, io.SEEK_CUR)


class GGUFTensorInfo[Q: GGMLQuantizationTypeBase = GGMLQuantizationType]:
    MAX_KEY_LENGTH: ClassVar[int] = 64

    shape: list[int]
    tensor_type: Q
    offset: int

    def __init__(
        self, tensor_type: Q, *, shape: list[int] | None = None, offset: int = 0
    ) -> None:
        if offset < 0:
            raise ValueError('negative offset is not allowed')
        self.shape = list(shape or [0])
        Data.check_tensor_shape(self.shape)
        self.tensor_type = tensor_type
        self.offset = offset

    @overload
    def tensor_info[QT: GGMLQuantizationTypeBase](
        self,
        *,
        with_tensor_type: QT,
        with_shape: list[int] | None = None,
        with_offset: int | None = None,
    ) -> GGUFTensorInfo[QT]: ...

    @overload
    def tensor_info(
        self,
        *,
        with_shape: list[int] | None = None,
        with_offset: int | None = None,
    ) -> GGUFTensorInfo[Q]: ...

    def tensor_info(
        self,
        *,
        with_tensor_type: GGMLQuantizationTypeBase | None = None,
        with_shape: list[int] | None = None,
        with_offset: int | None = None,
    ) -> object:
        """
        Returns a clone of the tensor information
        (while modifying some of them using `with_*` arguments).
        """
        tensor_type = self.tensor_type if with_tensor_type is None else with_tensor_type
        shape = self.shape if with_shape is None else with_shape
        offset = self.offset if with_offset is None else with_offset
        return GGUFTensorInfo(tensor_type, shape=shape, offset=offset)

    @property
    def size(self) -> int:
        return self.tensor_type.get_tensor_size(self.shape)

    def get_aligned_size(self, alignment: int) -> int:
        return Data.alignup_size(self.size, alignment)

    @property
    def num_elements(self) -> int:
        return Data.get_tensor_num_elements(self.shape)

    @property
    def average_bits_per_weight(self) -> float:
        return self.tensor_type.get_average_bits_per_weight(self.shape)

    def serialize_info(self, writer: BinaryIO) -> None:
        Data.write_u32(len(self.shape), writer)
        for dim in reversed(self.shape):
            Data.write_u64(dim, writer)
        Data.write_u32(self.tensor_type, writer)
        Data.write_u64(self.offset, writer)

    @overload
    @staticmethod
    def deserialize_with_name(
        reader: BinaryIO,
        *,
        quant_method: type[GGMLQuantizationType] = GGMLQuantizationType,
    ) -> tuple[str, GGUFTensorInfo[GGMLQuantizationType]]: ...

    @overload
    @staticmethod
    def deserialize_with_name[QT: GGMLQuantizationTypeBase](
        reader: BinaryIO, *, quant_method: type[QT]
    ) -> tuple[str, GGUFTensorInfo[QT]]: ...

    @staticmethod
    def deserialize_with_name(
        reader: BinaryIO,
        *,
        quant_method: type[GGMLQuantizationTypeBase] = GGMLQuantizationType,
    ) -> tuple[str, object]:
        """Deserializes `gguf_tensor_info_t` as a name-value pair."""
        name = GGUFString.deserialize(reader, GGUFTensorInfo.MAX_KEY_LENGTH)
        n_dimensions = Data.read_u32(reader)
        if n_dimensions > GGUF_TENSOR_MAX_DIMS:
            raise ValueError('too many dimensions')
        """
        *   GGUF file format: the innermost dimension first (dimensions)
        *   This type:        the outermost dimension first (shape)
        """
        shape = list(reversed([Data.read_u64(reader) for _ in range(n_dimensions)]))
        Data.check_tensor_shape(shape)
        value = GGUFTensorInfo(
            tensor_type=quant_method(Data.read_u32(reader)),
            shape=shape,
            offset=Data.read_u64(reader),
        )
        return (name, value)


class GGUFFileTensorInfoMetadata[Q: GGMLQuantizationTypeBase = GGMLQuantizationType](
    GGUFTensorInfo[Q]
):
    shard_id: int
    file_offset: int

    def __init__(
        self, info: GGUFTensorInfo[Q], file_offset: int = 0, shard_id: int = 1
    ) -> None:
        super().__init__(info.tensor_type, shape=info.shape, offset=info.offset)
        if shard_id <= 0:
            raise ValueError('shard ID must be a positive integer')
        self.shard_id = shard_id
        self.file_offset = file_offset


class GGUFTensor[Q: GGMLQuantizationTypeBase = GGMLQuantizationType](
    GGUFFileTensorInfoMetadata[Q], ABC
):
    """GGUF tensor with data (`GGUFFileTensorInfoMetadata` accompanied by real data)."""

    def __init__(
        self, info: GGUFTensorInfo[Q], file_offset: int = 0, shard_id: int = 1
    ) -> None:
        super().__init__(info, file_offset, shard_id)

    @abstractmethod
    def serialize_data(self, writer: BinaryIO) -> None: ...


class BinaryIOMappedGGUFTensor[Q: GGMLQuantizationTypeBase = GGMLQuantizationType](
    GGUFTensor[Q]
):
    BUFFER_SIZE: ClassVar[int] = 1048576

    __file: BinaryIO

    def __init__(
        self,
        info: GGUFTensorInfo[Q],
        file: BinaryIO,
        file_offset: int,
        shard_id: int = 1,
    ) -> None:
        super().__init__(info, file_offset, shard_id)
        self.__file = file

    def serialize_data(self, writer: BinaryIO) -> None:
        left = self.size
        self.__file.seek(self.file_offset, io.SEEK_SET)
        while left > 0:
            chunk_size = min(self.BUFFER_SIZE, left)
            writer.write(data := self.__file.read(chunk_size))
            if not data:
                raise OSError('cannot serialize the tensor')
            left -= len(data)


@unique
class GGUFPreservedMetadata(IntEnum):
    Minimal = auto()
    KeyOnly = auto()
    Full = auto()


class GGUFHeaders[Q: GGMLQuantizationTypeBase = GGMLQuantizationType]:
    """
    GGUF Headers — GGUF file contents except tensor data part
    (and the padding between headers and tensor data).

    1.  `gguf_header_t` (pure header)
        — Contains basic header and entire metadata (KV pairs)
    2.  `gguf_tensor_info_t[header.tensor_count]` (tensor info)
        — Contains entire tensor metadata
    """

    metadata: dict[str, GGUFMetadataValue]
    skipped_metadata_keys: set[str]
    tensors: dict[str, GGUFTensorInfo[Q]]

    def __init__(self) -> None:
        self.metadata = {}
        self.skipped_metadata_keys = set()
        self.tensors = {}

    @overload
    @classmethod
    def deserialize_with_offsets(
        cls,
        reader: BinaryIO,
        *,
        metadata: GGUFPreservedMetadata = GGUFPreservedMetadata.Full,
        quant_method: type[GGMLQuantizationType] = GGMLQuantizationType,
    ) -> tuple[GGUFHeaders[GGMLQuantizationType], int, int]: ...

    @overload
    @classmethod
    def deserialize_with_offsets[QT: GGMLQuantizationTypeBase](
        cls,
        reader: BinaryIO,
        *,
        metadata: GGUFPreservedMetadata = GGUFPreservedMetadata.Full,
        quant_version: int | None = None,
        quant_method: type[QT],
    ) -> tuple[GGUFHeaders[QT], int, int]: ...

    @classmethod
    def deserialize_with_offsets(
        cls,
        reader: BinaryIO,
        *,
        metadata: GGUFPreservedMetadata = GGUFPreservedMetadata.Full,
        quant_version: int | None = None,
        quant_method: type[GGMLQuantizationTypeBase] = GGMLQuantizationType,
    ) -> tuple[object, int, int]:
        """
        Loads the entire GGUF headers and returns it along with certain offsets.

        1.  The `GGUFHeaders` object
        2.  Offset: fixed-size header + metadata
        3.  Offset: fixed-size header + metadata + tensor info
        """
        return cls._deserialize_with_offsets(
            reader,
            metadata=metadata,
            quant_version=quant_version,
            quant_method=quant_method,
        )

    @staticmethod
    def _deserialize_with_offsets[QT: GGMLQuantizationTypeBase](
        reader: BinaryIO,
        *,
        metadata: GGUFPreservedMetadata,
        quant_version: int | None,
        quant_method: type[QT],
    ) -> tuple[GGUFHeaders[QT], int, int]:
        off: int = reader.tell()
        obj = GGUFHeaders[QT]()
        magic = reader.read(4)
        (version, tensor_count, metadata_kv_count) = cast(
            tuple[int, int, int],
            struct.unpack('<IQQ', reader.read(GGUF_HEADER_SIZE - 4)),
        )
        # Confirm that the reader pointer advances by reading.
        assert reader.tell() - off == GGUF_HEADER_SIZE
        # Check header values
        if magic != GGUF_MAGIC:
            raise ValueError('invalid GGUF file magic')
        if version != GGUF_VERSION:
            # Detect possible big-endian GGUF files (similar to llama.cpp).
            raise ValueError(
                f'only GGUFv{GGUF_VERSION} is supported{
                    ""
                    if version < 0x10000
                    else " (big-endian GGUF files are not supported)"
                }'
            )
        # Load metadata
        obj.metadata = {}
        for _ in range(metadata_kv_count):
            key = GGUFMetadataValue.deserialize_key(reader)
            if (
                metadata == GGUFPreservedMetadata.Full
                or key in GGUF_FORMAT_PARSING_KEYS
            ):
                meta = GGUFMetadataValue.deserialize_value(
                    reader, expected_type=GGUF_FORMAT_PARSING_KEYS.get(key, None)
                )
                if key in obj.metadata:
                    raise ValueError(f'metadata "{key}" is a duplicate')
                obj.metadata[key] = meta
            else:
                _ = GGUFMetadataValue.deserialize_and_skip_value(reader)
                if metadata == GGUFPreservedMetadata.KeyOnly:
                    obj.skipped_metadata_keys.add(key)
        off1 = reader.tell() - off
        # Check quantization version
        """
        Despite that "general.quantization_version" is a very special key,
        llama-split does not store "general.quantization_version" to
        non-first shards.  Along with the fact that llama.cpp does not
        actually check this metadata, the author decided the behavior:

        1.  Per-file "general.quantization_version" is preferred.
        2.  Otherwise, `quant_version` from outside is used.
            It is set to "general.quantization_version" of the first shard
            when called through `MultiGGUFFiles.load()`.

        Note that, "general.alignment" is always handled per-file as per
        the llama.cpp's implementation (cf. `llama_model_loader::llama_model_loader`
        and `gguf_init_from_file`, which is called from it).
        """
        ver = (
            obj.metadata[GGUF_QUANTIZATION_VERSION_KEY].try_get_value_as_u32ish()
            if GGUF_QUANTIZATION_VERSION_KEY in obj.metadata
            else quant_version
        )
        expected = quant_method.get_matching_quant_version()
        if ver is not None and expected is not None and ver != expected:
            # Currently, no two or more quantization versions are supported.
            raise ValueError(
                f'quantization version ({ver}) did not match the supported version ({expected})'
            )
        # Load tensor info
        obj.tensors = {}
        for _ in range(tensor_count):
            (name, tensor_info) = GGUFTensorInfo.deserialize_with_name(
                reader, quant_method=quant_method
            )
            if name in obj.tensors:
                raise ValueError(f'tensor "{name}" is a duplicate')
            obj.tensors[name] = tensor_info
        off2 = reader.tell() - off
        return (obj, off1, off2)

    def serialize(self, writer: BinaryIO) -> None:
        writer.write(GGUF_MAGIC)
        Data.write_u32(GGUF_VERSION, writer)
        Data.write_u64(Data.checked_len(self.tensors), writer)
        Data.write_u64(Data.checked_len(self.metadata), writer)
        for key, meta in self.metadata.items():
            GGUFString.serialize(key, writer, GGUFMetadataValue.MAX_KEY_LENGTH)
            meta.serialize(writer)
        for name, tensor_info in self.tensors.items():
            GGUFString.serialize(name, writer, GGUFTensorInfo.MAX_KEY_LENGTH)
            tensor_info.serialize_info(writer)

    @staticmethod
    def get_alignment(metadata: dict[str, GGUFMetadataValue]) -> int:
        """
        Note (COMPATIBILITY):
        *   GGUFv3 spec:           a multiple of 8
        *   llama.cpp / munigguf3: a power of two (can be less than 8)
        """
        if GGUF_ALIGNMENT_KEY not in metadata:
            return GGUF_DEFAULT_ALIGNMENT
        alignment = metadata[GGUF_ALIGNMENT_KEY].try_get_value_as_u32ish()
        if alignment is None:
            # Normally unreachable.
            return GGUF_DEFAULT_ALIGNMENT
        if alignment.bit_count() != 1:
            raise ValueError(f'metadata "{GGUF_ALIGNMENT_KEY}" is not a power of two')
        return alignment

    @property
    def alignment(self) -> int:
        return self.get_alignment(self.metadata)


# See GGUFFile below for details.
class GGUFFileLoader:
    def __init__(self) -> None:
        pass

    @classmethod
    def _is_tensors_io_based(cls) -> bool:
        return True

    def _actualize_tensor[Q: GGMLQuantizationTypeBase](
        self,
        file: GGUFFile[Q],
        info: GGUFTensorInfo[Q],
        file_offset: int,
        shard_id: int,
    ) -> GGUFTensor[Q]:
        return BinaryIOMappedGGUFTensor(
            info, cast(BinaryIO, file.backed_io), file_offset, shard_id
        )

    @overload
    @classmethod
    def load(
        cls,
        file: BinaryIO | StrPath | tuple[BinaryIO, StrPath],
        *,
        actualize_tensors: bool = True,
        load_shards: bool = False,
        metadata: GGUFPreservedMetadata = GGUFPreservedMetadata.Full,
        shard_id: int = 1,
        quant_version: int | None = None,
        quant_method: type[GGMLQuantizationType] = GGMLQuantizationType,
    ) -> GGUFFile[GGMLQuantizationType]: ...

    @overload
    @classmethod
    def load[QT: GGMLQuantizationTypeBase](
        cls,
        file: BinaryIO | StrPath | tuple[BinaryIO, StrPath],
        *,
        actualize_tensors: bool = True,
        load_shards: bool = False,
        metadata: GGUFPreservedMetadata = GGUFPreservedMetadata.Full,
        shard_id: int = 1,
        quant_version: int | None = None,
        quant_method: type[QT],
    ) -> GGUFFile[QT]: ...

    @classmethod
    def load(
        cls,
        file: BinaryIO | StrPath | tuple[BinaryIO, StrPath],
        *,
        actualize_tensors: bool = True,
        load_shards: bool = False,
        metadata: GGUFPreservedMetadata = GGUFPreservedMetadata.Full,
        shard_id: int = 1,
        quant_version: int | None = None,
        quant_method: type[GGMLQuantizationTypeBase] = GGMLQuantizationType,
    ) -> object:
        """
        Loads a "file" into a `GGUFFile` object corresponding to a
        complete GGUF file (by default).
        """
        if load_shards:
            raise ValueError(
                '`load_shards` must be False as this is the single GGUF file loader'
            )
        with cls() as loader:
            return loader._load(
                file,
                metadata=metadata,
                quant_method=quant_method,
                actualize_tensors=actualize_tensors,
                shard_id=shard_id,
                quant_version=quant_version,
            )

    def _load[QT: GGMLQuantizationTypeBase](
        self,
        file: BinaryIO | StrPath | tuple[BinaryIO, StrPath],
        *,
        metadata: GGUFPreservedMetadata,
        quant_method: type[QT],
        actualize_tensors: bool,
        shard_id: int,
        quant_version: int | None,
    ) -> GGUFFile[QT]:
        obj = GGUFFile[QT](tensor_actualized=False)
        obj.shard_id = shard_id

        if isinstance(file, tuple):
            is_io_local = False
            obj.orig_path = pathlib.Path(file[1])
            obj.backed_io = file[0]
        elif is_io_local := isinstance(file, (str, os.PathLike)):
            # `isinstance` above depends on StrPath contents (stable).
            obj.orig_path = pathlib.Path(os.fspath(file))
            obj.backed_io = open(obj.orig_path, 'rb')  # noqa: SIM115
        else:
            obj.backed_io = file
            assert obj.backed_io.tell() == 0
        (obj.headers, obj.orig_header_and_metadata_size, obj.orig_headers_size) = (
            GGUFHeaders.deserialize_with_offsets(
                obj.backed_io,
                metadata=metadata,
                quant_method=quant_method,
                quant_version=quant_version,
            )
        )

        # Save sizes while "preserving" the reader offset
        obj.orig_file_size = obj.backed_io.seek(0, io.SEEK_END)
        obj.backed_io.seek(obj.orig_headers_size, io.SEEK_SET)

        # Map tensor data (each an instance of GGUFFileTensorInfoMetadata[QT]).
        offset_tensor_data = obj.orig_tensor_data_offset
        for name, tensor_info in obj.headers.tensors.items():
            real_offset = tensor_info.offset + offset_tensor_data
            # Note: metadata "split.no" is intentionally ignored.
            obj.headers.tensors[name] = (
                self._actualize_tensor(obj, tensor_info, real_offset, shard_id)
                if actualize_tensors
                else GGUFFileTensorInfoMetadata(tensor_info, real_offset, shard_id)
            )

        # Check offsets
        # (orig_file_has_unused_data may be also a sign of incorrect loading process)
        obj.orig_file_has_unused_data = obj.check_tensor_offsets()

        # Tensor actualization requires that the handle is open.
        obj.tensor_actualized = actualize_tensors
        if not (actualize_tensors and self._is_tensors_io_based()) and is_io_local:
            obj.backed_io.close()
            obj.backed_io = None

        return obj

    def __enter__(self) -> Self:
        # A subclass may override it.
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        # A subclass may override it.
        pass


class GGUFFile[Q: GGMLQuantizationTypeBase = GGMLQuantizationType]:
    orig_path: pathlib.Path | None
    orig_file_size: int
    orig_header_and_metadata_size: int  # Fixed-size header + metadata
    orig_headers_size: int  # Fixed-size header + metadata + tensor_infos
    orig_file_has_unused_data: bool
    """
    Whether the GGUF file contains unused gaps (holes) within or after the
    tensor data that are at least the size of the file's alignment.

    This is a signal for either:

    1.  GGUF file loaded with an incorrect quantization method,
    2.  corrupted GGUF file, or
    3.  maliciously crafted GGUF file.

    Beware that `False` does not guarantee that this GGUF file is safe.
    Still, `True` means something is clearly wrong and should be handled
    as a soft error.
    """
    shard_id: int
    headers: GGUFHeaders[Q]
    backed_io: BinaryIO | None
    tensor_actualized: bool
    __scoped: bool
    """Whether this object should be handled as scoped (valid within a `with` block)."""

    """
    GGUF File Structure and Offsets
    ================================
    ```
    +-------------------------------------+  <-- 0
    |  gguf_header_t                      |
    |  (fixed size - except metadata_kv)  |
    +-------------------------------------+  <-- GGUF_HEADER_SIZE
    |  [variable-sized]                   |
    |  gguf_header_t.metadata_kv[]        |
    |  (Metadata KV pairs)                |
    +-------------------------------------+  <-- self.orig_header_and_metadata_size
    |  [variable-sized]                   |
    |  gguf_tensor_info_t[]               |
    |  (Tensor metadata)                  |
    +-------------------------------------+  <-- self.orig_headers_size
    |  [variable-sized]                   |
    |  [optional when no tensors follow]  |
    |  Padding                            |
    +-------------------------------------+  <-- self.orig_tensor_data_offset
    |  [variable-sized]                   |
    |  [padding optional on the tail]     |
    |  Tensor Data and Trailing Padding   |
    |  ...                                |
    +-------------------------------------+  <-- self.orig_file_size
    ```
    With one exception: if there are no tensors inside a GGUF file,
    `self.orig_tensor_data_offset` can be larger than `self.orig_file_size`.
    """

    def __init__(self, *, tensor_actualized: bool = True, shard_id: int = 1) -> None:
        self.orig_path = None
        self.orig_file_size = 0
        self.orig_header_and_metadata_size = 0
        self.orig_headers_size = 0
        self.orig_file_has_unused_data = False
        self.shard_id = shard_id
        self.headers = GGUFHeaders[Q]()
        self.backed_io = None
        self.tensor_actualized = tensor_actualized
        self.__scoped = False

    @property
    def metadata(self) -> dict[str, GGUFMetadataValue]:
        """
        Returns the metadata of this GGUF file.

        If you want to manipulate the metadata object, you may use
        `self.headers.metadata` (raw member) instead.
        """
        return self.headers.metadata

    @property
    def skipped_metadata_keys(self) -> set[str]:
        return self.headers.skipped_metadata_keys

    @property
    def tensors(self) -> dict[str, GGUFTensor[Q]]:
        if not self.tensor_actualized and len(self.headers.tensors) != 0:
            raise ValueError('tensor data not actualized')
        return cast(dict[str, GGUFTensor[Q]], self.headers.tensors)

    @property
    def tensor_metadata(self) -> dict[str, GGUFFileTensorInfoMetadata[Q]]:
        return cast(dict[str, GGUFFileTensorInfoMetadata[Q]], self.headers.tensors)

    @property
    def alignment(self) -> int:
        return self.headers.alignment

    def aligned_offset(self, offset: int) -> int:
        return Data.alignup_size(offset, self.alignment)

    @property
    def orig_tensor_data_offset(self) -> int:
        return self.aligned_offset(self.orig_headers_size)

    @property
    def is_io_based(self) -> bool:
        # Note: don't use `backed_io`.  As long as this is I/O-based,
        # the handle may be closed (e.g. when `actualize_tensors=False`).
        return self.orig_file_size > 0

    def check_tensor_offsets(self) -> bool:
        """
        Assuming that this object is loaded from *a* GGUF file,
        check whether all tensor offset and size values are valid.

        Returns whether a truly "unused" data part exists (either gap or trailing data).
        """
        alignment = self.alignment
        off0 = self.orig_tensor_data_offset
        off1 = Data.alignup_size(self.orig_file_size, alignment)
        ranges = [(off0, off1)] if off0 != off1 else []
        for key, tensor in self.headers.tensors.items():
            sz = tensor.size
            sz2 = Data.alignup_size(sz, alignment)
            toff0 = off0 + tensor.offset
            toff1 = toff0 + sz2
            if toff0 % alignment != 0:
                raise ValueError(f'{key}: unaligned offset')
            if toff0 + sz > self.orig_file_size:
                raise ValueError(f'{key}: end of tensor exceeds the file size')
            if toff0 == toff1:
                continue  # Skip empty tensors
            # Keep track of all "unused" data ranges
            i = bisect(ranges, toff0, key=lambda x: x[0]) - 1
            if i < 0 or toff1 > ranges[i][1]:
                raise ValueError(f'{key}: overlaps with another tensor')
            subrange = ranges[i]  # the rightmost range where toff0 >= start
            # Update "unused" data ranges
            if toff0 == subrange[0] and toff1 == subrange[1]:
                # Covers entire "unused" range (remove range)
                ranges.pop(i)
            elif toff0 == subrange[0]:
                # Covers head of the "unused" range
                ranges[i] = (toff1, subrange[1])
            elif toff1 == subrange[1]:
                # Covers tail of the "unused" range
                ranges[i] = (subrange[0], toff0)
            else:
                # Covers middle of the "unused" range (split range)
                new1 = (ranges[i][0], toff0)
                new2 = (toff1, ranges[i][1])
                ranges[i] = new2
                ranges.insert(i, new1)
        return len(ranges) > 0

    def adjust_metadata_by_tensors(self) -> None:
        if GGUF_QUANTIZATION_VERSION_KEY in self.headers.metadata:
            return
        if any(x.tensor_type.is_quantized for x in self.headers.tensors.values()):
            ti = next(iter(self.headers.tensors.values()))  # at least one tensor
            qver = type(ti.tensor_type).get_matching_quant_version()
            if qver is not None:
                self.headers.metadata[GGUF_QUANTIZATION_VERSION_KEY] = (
                    GGUFMetadataValue(np.uint32(qver))
                )

    def organize_tensor_offsets(self) -> None:
        """
        Rewrites all tensor offset values to make a packed and clean GGUF file.

        WARNING:
        *   `offset` and `shard_id` members of each tensor are overwritten.
        """
        next_offset = 0
        alignment = self.alignment
        processed = set[int]()
        for tensor in self.tensors.values():
            tensor.offset = next_offset
            tensor.shard_id = self.shard_id
            if (tensor_id := id(tensor)) in processed:
                raise ValueError('the exact same tensor object must not be shared')
            processed.add(tensor_id)
            next_offset = Data.alignup_size(tensor.offset + tensor.size, alignment)

    def save(self, writer: BinaryIO | StrPath, *, inplace: bool = False) -> None:
        """
        Writes this `GGUFFile` object into "writer".

        `writer` accepts either a file name or a binary stream (`BinaryIO`).

        If `writer` is a path and `inplace` is `True`, *virtual* in-place
        writing mode is enabled (this is disabled by default as it creates a
        temporary file only for this purpose).
        """
        if not self.tensor_actualized and len(self.headers.tensors) != 0:
            raise ValueError('all tensors must be actualized to serialize')
        output: BinaryIO
        if isinstance(writer, (str, os.PathLike)):
            # `isinstance` above depends on StrPath contents (stable).
            scoped = True
            if inplace:
                destpath = writer
                output = cast(
                    BinaryIO,
                    tempfile.NamedTemporaryFile(  # noqa: SIM115
                        'w+b',
                        dir=os.path.dirname(destpath),
                        delete=False,
                        delete_on_close=False,
                    ),
                )
            else:
                output = open(writer, 'wb')  # noqa: SIM115
        else:
            if inplace:
                raise ValueError('in-place mode is available when a path is specified')
            scoped = False
            output = writer
        ok = False
        try:
            self.organize_tensor_offsets()  # tensor offsets are part of headers.
            self.adjust_metadata_by_tensors()
            self.headers.serialize(output)
            self.serialize_tensors(output)
            ok = True
        finally:
            if scoped:
                if inplace:
                    logger = logging.getLogger(__name__)
                    try:
                        output.close()
                        if ok:
                            try:
                                shutil.copystat(destpath, output.name)
                                p = pathlib.Path(output.name)
                                p.touch(p.stat().st_mode, True)
                            except FileNotFoundError:
                                # We just don't need to copy the stat or the temporary file is
                                # already removed (that would make subsequent `os.replace()` to fail).
                                pass
                            except OSError:
                                logger.exception('While finising the final file')
                            os.replace(output.name, destpath)
                        else:
                            os.remove(output.name)
                    except BaseException:
                        exc_printed = False
                        try:
                            os.remove(output.name)
                        except FileNotFoundError:
                            pass  # We don't have to remove (somehow).
                        except BaseException:
                            # Print 2 or 3 nested exceptions
                            logger.exception('While removing temporary file')
                            exc_printed = True
                        # Raise new exception only if the first `try` succeeded.
                        if ok:
                            raise
                        elif not exc_printed:
                            # Print 2 nested exceptions
                            logger.exception('While cancelling in-place save')
                            exc_printed = True
                else:
                    output.close()

    def serialize_tensors(self, writer: BinaryIO) -> None:
        """
        Writes the tensor data part of this `GGUFFile` object into the writer.

        Padding is added when necessary
        (if the current position of the writer is not aligned).
        """
        alignment: int = self.alignment
        curr: int = writer.tell()
        new_offset: int = Data.alignup_size(curr, alignment)
        padding: int = new_offset - curr
        # Padding behavior is matched to `llama-gguf-split` by default.
        for tensor in self.tensors.values():
            writer.write(b'\0' * padding)
            tensor.serialize_data(writer)
            curr = writer.tell()
            new_offset = Data.alignup_size(curr, alignment)
            padding = new_offset - curr
        writer.write(b'\0' * padding)

    def __enter__(self) -> Self:
        self.__scoped = True
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self.__scoped:
            if self.backed_io:
                if not self.backed_io.closed:
                    self.backed_io.close()
                self.backed_io = None
            self.__scoped = False

    @overload
    @classmethod
    def load(
        cls,
        file: BinaryIO | StrPath | tuple[BinaryIO, StrPath],
        *,
        actualize_tensors: bool = True,
        load_shards: bool = False,
        metadata: GGUFPreservedMetadata = GGUFPreservedMetadata.Full,
        shard_id: int = 1,
        quant_version: int | None = None,
        quant_method: type[GGMLQuantizationType] = GGMLQuantizationType,
        loader: type[GGUFFileLoader] = GGUFFileLoader,
    ) -> GGUFFile[GGMLQuantizationType]: ...

    @overload
    @classmethod
    def load[QT: GGMLQuantizationTypeBase](
        cls,
        file: BinaryIO | StrPath | tuple[BinaryIO, StrPath],
        *,
        actualize_tensors: bool = True,
        load_shards: bool = False,
        metadata: GGUFPreservedMetadata = GGUFPreservedMetadata.Full,
        shard_id: int = 1,
        quant_version: int | None = None,
        quant_method: type[QT],
        loader: type[GGUFFileLoader] = GGUFFileLoader,
    ) -> GGUFFile[QT]: ...

    @classmethod
    def load(
        cls,
        file: BinaryIO | StrPath | tuple[BinaryIO, StrPath],
        *,
        actualize_tensors: bool = True,
        load_shards: bool = False,
        metadata: GGUFPreservedMetadata = GGUFPreservedMetadata.Full,
        shard_id: int = 1,
        quant_version: int | None = None,
        quant_method: type[GGMLQuantizationTypeBase] = GGMLQuantizationType,
        loader: type[GGUFFileLoader] = GGUFFileLoader,
    ) -> object:
        """
        Loads a "file" into a `GGUFFile` object corresponding to a
        complete GGUF file (by default).
        """
        if load_shards:
            raise ValueError(
                '`load_shards` must be False as this is the single GGUF file loader'
            )
        return loader.load(
            file,
            metadata=metadata,
            quant_method=quant_method,
            actualize_tensors=actualize_tensors,
            shard_id=shard_id,
            quant_version=quant_version,
        )


class MultiGGUFFiles[Q: GGMLQuantizationTypeBase = GGMLQuantizationType]:
    SHARD_PATH_PATTERN: ClassVar[re.Pattern[str]] = re.compile(
        r'(?P<prefix>.*)-(?P<index>[0-9]{5})-of-(?P<total>[0-9]{5})\.gguf'
    )

    shards: list[GGUFFile[Q]]
    """Shards inside this multi-GGUF files object."""

    is_loaded_from_multi_shards: bool
    """`True` if loaded from *multiple* GGUF shards."""

    __scoped: bool
    __shard_files: list[BinaryIO]  # immutable after load()

    def __init__(self) -> None:
        self.shards = []
        self.is_loaded_from_multi_shards = False
        self.__scoped = False
        self.__shard_files = []

    @classmethod
    def format_shard_path(
        cls, base_path: str, *, index: int | None = None, total: int | None = None
    ) -> str:
        """Parses `base_path` then creates a path for another shard (for `index` of `total`)."""
        if (match := cls.SHARD_PATH_PATTERN.fullmatch(base_path)) is None:
            raise ValueError('`base_path` must be a path to a GGUF shard file')
        new_index = match.group('index')
        new_total = match.group('total')
        if index is not None:
            if index <= 0 or index > 99999:
                raise ValueError('`index` is out of range')
            new_index = f'{index:05d}'
        if total is not None:
            if total <= 0 or total > 99999:
                raise ValueError('`total` is out of range')
            new_total = f'{total:05d}'
        return f'{match.group("prefix")}-{new_index}-of-{new_total}.gguf'

    @classmethod
    def get_subsequent_shards(
        cls, metadata: dict[str, GGUFMetadataValue], path: str
    ) -> tuple[int, list[str]] | None:
        dirname = os.path.dirname(path)
        basename = os.path.basename(path)
        if (match := cls.SHARD_PATH_PATTERN.fullmatch(basename)) is None:
            return None
        # Must be the first shard.
        if match.group('index') != '00001':
            return None

        # Test existence of shards strictly.
        num_shards: int = int(match.group('total'), 10)
        if 'split.count' not in metadata:
            return None
        num_shards_2: int | None = metadata['split.count'].try_get_value_as_u32ish()
        # Return if inconsistency exists (either filename or metadata is unreliable).
        if num_shards != num_shards_2:
            return None
        # '00001-of-00000' is invalid.
        if num_shards == 0:
            return None

        # Note: may return `[]` if multi-GGUF "files" consist of
        # single GGUF file (e.g. `00001-of-00001`).
        # If not, returns second and later shard paths.
        prefix = match.group('prefix')
        s_num_shards = f'{num_shards:05d}'
        return (
            num_shards,
            [
                os.path.join(dirname, f'{prefix}-{i:05d}-of-{s_num_shards}.gguf')
                for i in range(2, num_shards + 1)
            ],
        )

    @overload
    @classmethod
    def load(
        cls,
        file: BinaryIO | StrPath | tuple[BinaryIO, StrPath],
        *,
        actualize_tensors: bool = True,
        load_shards: bool = False,
        metadata: GGUFPreservedMetadata = GGUFPreservedMetadata.Full,
        metadata_subsequent: GGUFPreservedMetadata = GGUFPreservedMetadata.Minimal,
        quant_method: type[GGMLQuantizationType] = GGMLQuantizationType,
        loader: type[GGUFFileLoader] = GGUFFileLoader,
    ) -> MultiGGUFFiles[GGMLQuantizationType]: ...

    @overload
    @classmethod
    def load[QT: GGMLQuantizationTypeBase](
        cls,
        file: BinaryIO | StrPath | tuple[BinaryIO, StrPath],
        *,
        actualize_tensors: bool = True,
        load_shards: bool = False,
        metadata: GGUFPreservedMetadata = GGUFPreservedMetadata.Full,
        metadata_subsequent: GGUFPreservedMetadata = GGUFPreservedMetadata.Minimal,
        quant_method: type[QT],
        loader: type[GGUFFileLoader] = GGUFFileLoader,
    ) -> MultiGGUFFiles[QT]: ...

    @classmethod
    def load(
        cls,
        file: BinaryIO | StrPath | tuple[BinaryIO, StrPath],
        *,
        actualize_tensors: bool = True,
        load_shards: bool = False,
        metadata: GGUFPreservedMetadata = GGUFPreservedMetadata.Full,
        metadata_subsequent: GGUFPreservedMetadata = GGUFPreservedMetadata.Minimal,
        quant_method: type[GGMLQuantizationTypeBase] = GGMLQuantizationType,
        loader: type[GGUFFileLoader] = GGUFFileLoader,
    ) -> object:
        """
        Loads a "file" into a `GGUFFile` object corresponding to a
        complete GGUF file (by default).

        All arguments except `file` (can be positional) should be passed as
        keyword arguments (i.e. via `name=value` syntax).
        """
        return cls._load(
            file,
            metadata=metadata,
            metadata_subsequent=metadata_subsequent,
            quant_method=quant_method,
            actualize_tensors=actualize_tensors,
            load_shards=load_shards,
            shard_id=1,
            loader=loader,
        )

    @classmethod
    def _load[QT: GGMLQuantizationTypeBase](
        cls,
        file: BinaryIO | StrPath | tuple[BinaryIO, StrPath],
        *,
        metadata: GGUFPreservedMetadata,
        metadata_subsequent: GGUFPreservedMetadata,
        quant_method: type[QT],
        actualize_tensors: bool,
        load_shards: bool,
        shard_id: int,
        loader: type[GGUFFileLoader],
    ) -> MultiGGUFFiles[QT]:
        obj = MultiGGUFFiles[QT]()
        if ispath := isinstance(file, (str, os.PathLike)):
            # `isinstance` above depends on StrPath contents (stable).
            path = file = os.fspath(file)
        elif ispath := isinstance(file, tuple):
            path = os.fspath(file[1])
            file = (file[0], path)
        elif load_shards:
            raise ValueError(
                '"load shards" mode is available only if the file name is specified'
            )
        head = loader.load(
            file,
            actualize_tensors=actualize_tensors,
            metadata=metadata,
            shard_id=shard_id,
            quant_method=quant_method,
        )
        if head.backed_io is not None:
            obj.__shard_files.append(head.backed_io)
        obj.shards.append(head)
        if ispath and load_shards:
            (num_shards, subsequent_shards) = cls.get_subsequent_shards(
                head.metadata, path
            ) or (0, [])
            if len(subsequent_shards) > 0:
                """
                As we identified that this is the first shard of multi-GGUF
                files, load the remaining shards without silently giving up.
                """
                obj.is_loaded_from_multi_shards = True
                quant_version = None
                if GGUF_QUANTIZATION_VERSION_KEY in head.headers.metadata:
                    quant_version = head.headers.metadata[
                        GGUF_QUANTIZATION_VERSION_KEY
                    ].try_get_value_as_u32ish()
                shard_id = 2
                for shard_path in subsequent_shards:
                    # Note: metadata "split.no" of the shard is intentionally ignored.
                    shard = loader.load(
                        shard_path,
                        actualize_tensors=actualize_tensors,
                        metadata=metadata_subsequent,
                        shard_id=shard_id,
                        quant_version=quant_version,
                        quant_method=quant_method,
                    )
                    obj.shards.append(shard)
                    if shard.backed_io is not None:
                        obj.__shard_files.append(shard.backed_io)
                    shard_id += 1
                assert num_shards == len(obj.shards)
        return obj

    def merge(self) -> GGUFFile[Q]:
        """
        Merges multi-GGUF shards and returns the "single" GGUF file object.

        Note that tensor offsets are *not* updated so that it is easier to
        view the result as a collection of each shard.
        """
        obj = GGUFFile[Q]()
        if len(self.shards) == 0:
            return obj
        head = self.shards[0]
        # Clone header dictionaries and other parameters
        obj.headers.metadata = dict(head.headers.metadata)
        obj.headers.tensors = dict(head.headers.tensors)
        obj.headers.skipped_metadata_keys = set(head.headers.skipped_metadata_keys)
        obj.tensor_actualized = head.tensor_actualized
        obj.orig_file_has_unused_data = any(
            shard.orig_file_has_unused_data for shard in self.shards
        )
        # Copy file-backed data if no subsequent shards
        if len(self.shards) == 1:
            obj.backed_io = head.backed_io
            obj.orig_file_size = head.orig_file_size
            obj.orig_header_and_metadata_size = head.orig_header_and_metadata_size
            obj.orig_headers_size = head.orig_headers_size
        else:
            # Merge tensors from subsequent shards
            for shard in self.shards[1:]:
                if obj.tensor_actualized != shard.tensor_actualized:
                    raise ValueError('different tensor_actualized param')
                for name, tensor in shard.headers.tensors.items():
                    if name in obj.headers.tensors:
                        raise ValueError(f'tensor "{name}" is a duplicate')
                    obj.headers.tensors[name] = tensor
                obj.headers.skipped_metadata_keys.update(
                    shard.headers.skipped_metadata_keys
                )
            # Remove split-related metadata
            for key in ['split.no', 'split.tensors.count', 'split.count']:
                if key in obj.headers.metadata:
                    del obj.headers.metadata[key]
                if key in obj.headers.skipped_metadata_keys:
                    obj.headers.skipped_metadata_keys.remove(key)
        return obj

    def __enter__(self) -> Self:
        self.__scoped = True
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self.__scoped:
            for file in self.__shard_files:
                if not file.closed:
                    file.close()
            self.__shard_files.clear()
            self.__scoped = False


class GGUFLoader:
    @overload
    @classmethod
    def load(
        cls,
        file: BinaryIO | StrPath | tuple[BinaryIO, StrPath],
        *,
        actualize_tensors: bool = True,
        load_shards: bool = False,
        metadata: GGUFPreservedMetadata = GGUFPreservedMetadata.Full,
        quant_method: type[GGMLQuantizationType] = GGMLQuantizationType,
        loader: type[GGUFFileLoader] = GGUFFileLoader,
    ) -> GGUFFile[GGMLQuantizationType]: ...

    @overload
    @classmethod
    def load[QT: GGMLQuantizationTypeBase](
        cls,
        file: BinaryIO | StrPath | tuple[BinaryIO, StrPath],
        *,
        actualize_tensors: bool = True,
        load_shards: bool = False,
        metadata: GGUFPreservedMetadata = GGUFPreservedMetadata.Full,
        quant_method: type[QT],
        loader: type[GGUFFileLoader] = GGUFFileLoader,
    ) -> GGUFFile[QT]: ...

    @classmethod
    def load(
        cls,
        file: BinaryIO | StrPath | tuple[BinaryIO, StrPath],
        *,
        actualize_tensors: bool = True,
        load_shards: bool = False,
        metadata: GGUFPreservedMetadata = GGUFPreservedMetadata.Full,
        quant_method: type[GGMLQuantizationTypeBase] = GGMLQuantizationType,
        loader: type[GGUFFileLoader] = GGUFFileLoader,
    ) -> object:
        """
        Loads a "file" into a `GGUFFile` object corresponding to a
        complete GGUF file (by default).

        `file` accepts a file name (`str` or `PathLike[str]`), a binary stream
        (`BinaryIO`) or a tuple of both (`tuple[BinaryIO, str | PathLike[str]]`).
        In the last case, the first element of the tuple is a binary stream
        opened using the file name — the second element.

        Metadata is loaded eagerly while tensor data is lazily mapped onto the
        source, so the source must remain available while the resulting object
        is in use.

        `actualize_tensors=False` enables the "tensor metadata only" mode that
        skips loading / actualizing tensor data (but metadata are available).
        If `file` is a file name, it also closes the handle to that GGUF file
        after loading the headers.

        `load_shards=True` enables the "load shards" mode (available if `file`
        is not a binary stream).  In this mode, when both the file name
        (e.g. `model-00001-of-00003.gguf`) and the metadata (`split.count`)
        consistently indicate that the file is the first shard of multi-GGUF
        files, the remaining shards are also loaded: their tensors are
        appended to the resulting object (metadata of subsequent shards are
        not merged) and split-related metadata (`split.*`) are removed.
        Otherwise, it silently falls back to loading only the given file.

        `metadata` (default: `GGUFPreservedMetadata.Full`) specifies how this
        method reads and stores the metadata.

        *   `GGUFPreservedMetadata.Full`:
            All metadata and its keys are preserved at `obj.metadata`
            (or `obj.headers.metadata`).
        *   `GGUFPreservedMetadata.KeyOnly`:
            All metadata keys are preserved at `obj.skipped_metadata_keys`
            (or `obj.headers.skipped_metadata_keys`) except minimal data.
        *   `GGUFPreservedMetadata.Minimal`:
            No metadata are preserved and skipped except minimal data.

        `quant_method` (default: `GGMLQuantizationType`) specifies the type
        to determine quantization methods and tensor sizes.
        It can be useful if you need to support llama.cpp forks.

        Custom `loader` argument overrides how the GGUF file is loaded and
        tensors are handled.  For instance, if you specify the path +
        `loader=NumPyMemMappedGGUFFileLoader`, you will get a `GGUFFile`
        object with each tensor having `NumPyBackedGGUFTensor` (i.e. each tensor
        is memory-mapped through NumPy's `numpy.memmap`).

        Note that a file name must be a `StrPath` (not `bytes`-based paths)
        because the "load shards" mode performs string manipulation
        on the file name.
        """
        return cls._load(
            file,
            metadata=metadata,
            quant_method=quant_method,
            actualize_tensors=actualize_tensors,
            load_shards=load_shards,
            loader=loader,
        )

    @classmethod
    def _load[QT: GGMLQuantizationTypeBase](
        cls,
        file: BinaryIO | StrPath | tuple[BinaryIO, StrPath],
        *,
        metadata: GGUFPreservedMetadata,
        quant_method: type[QT],
        actualize_tensors: bool,
        load_shards: bool,
        loader: type[GGUFFileLoader],
    ) -> GGUFFile[QT]:
        return MultiGGUFFiles.load(
            file,
            actualize_tensors=actualize_tensors,
            load_shards=load_shards,
            metadata=metadata,
            metadata_subsequent=GGUFPreservedMetadata.Minimal,
            quant_method=quant_method,
            loader=loader,
        ).merge()

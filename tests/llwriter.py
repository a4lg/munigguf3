"""
Low level writer utility to make arbitrary data
(including invalid GGUF structure).
"""

import struct
from typing import BinaryIO

from munigguf3.munigguf3 import Data

__all__ = [
    'write_f32',
    'write_f64',
    'write_padding',
    'write_str',
    'write_u32',
    'write_u64',
]


def write_u32(writer: BinaryIO, value: int) -> None:
    writer.write(struct.pack('<I', value))


def write_u64(writer: BinaryIO, value: int) -> None:
    writer.write(struct.pack('<Q', value))


def write_f32(writer: BinaryIO, value: float) -> None:
    writer.write(struct.pack('<f', value))


def write_f64(writer: BinaryIO, value: float) -> None:
    writer.write(struct.pack('<d', value))


def write_str(writer: BinaryIO, value: str) -> None:
    data = value.encode('utf-8')
    write_u64(writer, len(data))
    writer.write(data)


def write_padding(writer: BinaryIO, alignment: int, offset: int = 0) -> None:
    sz = writer.tell() + offset
    sz = Data.alignup_size(sz, alignment) - sz
    writer.write(b'\0' * sz)

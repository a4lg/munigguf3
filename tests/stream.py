"""
Stream utility
"""

import io
from types import TracebackType
from typing import BinaryIO


class PreservedStreamPosition[T: BinaryIO]:
    __stream: T
    pos: int

    def __init__(self, stream: T) -> None:
        if not stream.seekable():
            raise ValueError('the stream must be seekable')
        self.__stream = stream

    def __enter__(self) -> T:
        self.pos = self.__stream.tell()
        return self.__stream

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.__stream.seek(self.pos, io.SEEK_SET)

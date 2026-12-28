# SPDX-FileCopyrightText: Copyright (C) 2026 Tsukasa OI.
# SPDX-License-Identifier: MIT

"""

Optional Module: Loaders

This module contains extra loaders (currently, the NumPy memmap-based one).

"""

from types import TracebackType

import numpy as np

from .munigguf3 import (
    GGMLQuantizationTypeBase,
    GGUFFile,
    GGUFFileLoader,
    GGUFTensor,
    GGUFTensorInfo,
)
from .tensors import NumPyBackedGGUFTensor

__all__ = ['NumPyMemMappedGGUFFileLoader']


class NumPyMemMappedGGUFFileLoader(GGUFFileLoader):
    """
    An alternative GGUF file loader to actualize tensors using NumPy
    (`numpy.memmap`).

    Relevant `load` methods accept the optional `loader` argument:

    ```python
    gguf = GGUFLoader.load(path, loader=NumPyMemMappedGGUFFileLoader)
    ```
    """

    __mmap: np.memmap | None

    def __init__(self) -> None:
        super().__init__()
        self.__mmap = None

    @classmethod
    def _is_tensors_io_based(cls) -> bool:
        return False

    def _actualize_tensor[Q: GGMLQuantizationTypeBase](
        self,
        file: GGUFFile[Q],
        orig: GGUFTensorInfo[Q],
        file_offset: int,
        shard_id: int,
    ) -> GGUFTensor[Q]:
        if self.__mmap is None:
            if file.orig_path is None:
                raise ValueError('must be loaded using a path')
            self.__mmap = np.memmap(
                file.orig_path,
                dtype=np.uint8,
                mode='r',
                offset=0,
                shape=file.orig_file_size,
            )
        nbytes = orig.tensor_type.get_tensor_size(orig.shape)
        return NumPyBackedGGUFTensor(
            orig,
            self.__mmap[file_offset : file_offset + nbytes],
            file_offset,
            shard_id,
        )

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        super().__exit__(exc_type, exc, tb)
        self.__mmap = None

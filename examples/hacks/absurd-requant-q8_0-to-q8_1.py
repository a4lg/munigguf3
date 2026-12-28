#! /usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (C) 2026 Tsukasa OI.
# SPDX-License-Identifier: MIT

# Short example:
#
# Copy a GGUF file into another while converting `Q8_0` tensors into
# **`Q8_1`** tensors (this is absurd and in many cases, llama.cpp cannot handle
# `Q8_1` tensors correctly).
# While it's an example for llama.cpp debugging and this library itself does not
# have a feature to help direct tensor data manipulation, it's not that
# difficult in this case.  This example shows how to do that without loading
# *everything* into memory at once
# (using NumPyBackedGGUFTensor and CallbackBasedGGUFTensor).
#
# Expected model: Qwen3.5-9B
# Input:  Qwen3.5-9B-Q8_0.gguf
# Output: Qwen3.5-9B-Q8_1.gguf

from collections.abc import Callable
from typing import BinaryIO, cast

import numpy as np

from munigguf3 import (
    CallbackBasedGGUFTensor,
    GGMLQuantizationType,
    GGUFFile,
    NumPyBackedGGUFTensor,
    NumPyMemMappedGGUFFileLoader,
)

# llama.cpp quantization block type: Q8_0
DT_Q8_0 = np.dtype(
    [
        ('d', '<f2'),
        ('qs', 'i1', (32,)),
    ],
    align=False,
)

# llama.cpp quantization block type: Q8_1
# s == sum([d * value for i in qs])
DT_Q8_1 = np.dtype(
    [
        ('d', '<f2'),
        ('s', '<f2'),
        ('qs', 'i1', (32,)),
    ],
    align=False,
)


def convert_q8_0_to_q8_1(src_raw: NumPyBackedGGUFTensor) -> Callable[[BinaryIO], None]:
    # It captures specified `src_raw` for internal `serialize_data` function.
    assert src_raw.data.nbytes % DT_Q8_0.itemsize == 0

    def serialize_data(writer: BinaryIO) -> None:
        # In upstream llama.cpp, all quantization types have
        # plain "array of struct" layout (with no additional data / per-row padding).
        # That's why we can handle raw buffer as an array of `Q8_0` blocks.
        src = src_raw.data.view(DT_Q8_0)
        dst = np.empty(src.shape, dtype=DT_Q8_1)
        dst['d'] = src['d']
        dst['qs'] = src['qs']
        # Make `s` from `qs` and `d`.
        s = src['d'].astype(np.float32) * src['qs'].sum(axis=1, dtype=np.int16)
        dst['s'] = s.astype('<f2')
        writer.write(dst.tobytes())

    return serialize_data


gguf = GGUFFile.load('Qwen3.5-9B-Q8_0.gguf', loader=NumPyMemMappedGGUFFileLoader)

for name, tensor in gguf.tensors.items():
    if tensor.tensor_type != GGMLQuantizationType.Q8_0:
        continue
    # Because we used NumPyMemMappedGGUFFileLoader,
    # all loaded tensors have the type NumPyBackedGGUFTensor.
    gguf.tensors[name] = CallbackBasedGGUFTensor(
        convert_q8_0_to_q8_1(cast(NumPyBackedGGUFTensor, tensor)),
        tensor.tensor_info(with_tensor_type=GGMLQuantizationType.Q8_1),
    )

gguf.save('Qwen3.5-9B-Q8_1.gguf')

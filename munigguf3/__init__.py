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

from . import forks  # noqa: F401
from .loaders import *
from .munigguf3 import *
from .quants import *
from .tensors import *

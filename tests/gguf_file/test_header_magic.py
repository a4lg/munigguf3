"""
Tests GGUF magic value (`GGUF_MAGIC`).
"""

import io
import struct

from munigguf3.munigguf3 import GGUF_MAGIC, Data


def test_header_magic() -> None:
    # Constant (as in the GGUF specification) — GGUF_MAGIC_LE
    # <https://github.com/ggml-org/ggml/blob/36da57138425487184aa1da2eee2cde155909c6f/docs/gguf.md>
    GGUF_MAGIC_LE = 0x46554747
    assert GGUF_MAGIC == struct.pack('<I', GGUF_MAGIC_LE)
    assert Data.read_u32(io.BytesIO(b'GGUF')) == GGUF_MAGIC_LE
    assert Data.read_u32(io.BytesIO(GGUF_MAGIC)) == GGUF_MAGIC_LE

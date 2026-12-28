"""
Test some (generic) binary encodings.
"""

import math
import struct


def test_binary_values_base_f16() -> None:
    assert struct.pack('<e', +0.0) == b'\x00\x00'
    assert struct.pack('<e', -0.0) == b'\x00\x80'
    assert struct.pack('<e', +0.5) == b'\x00\x38'
    assert struct.pack('<e', +1.0) == b'\x00\x3c'
    assert struct.pack('<e', +1.5) == b'\x00\x3e'
    assert struct.pack('<e', +2.0) == b'\x00\x40'
    assert struct.pack('<e', +32.03125) == b'\x01\x50'
    assert struct.pack('<e', +math.inf) == b'\x00\x7c'
    assert struct.pack('<e', -math.inf) == b'\x00\xfc'


def test_binary_values_base_f32() -> None:
    assert struct.pack('<f', +0.0) == b'\x00\x00\x00\x00'
    assert struct.pack('<f', -0.0) == b'\x00\x00\x00\x80'
    assert struct.pack('<f', +0.5) == b'\x00\x00\x00\x3f'
    assert struct.pack('<f', +1.0) == b'\x00\x00\x80\x3f'
    assert struct.pack('<f', +1.5) == b'\x00\x00\xc0\x3f'
    assert struct.pack('<f', +2.0) == b'\x00\x00\x00\x40'
    assert struct.pack('<f', +32.03125) == b'\x00\x20\x00\x42'
    assert struct.pack('<f', +math.inf) == b'\x00\x00\x80\x7f'
    assert struct.pack('<f', -math.inf) == b'\x00\x00\x80\xff'


def test_binary_values_base_f64() -> None:
    assert struct.pack('<d', +0.0) == b'\x00\x00\x00\x00\x00\x00\x00\x00'
    assert struct.pack('<d', -0.0) == b'\x00\x00\x00\x00\x00\x00\x00\x80'
    assert struct.pack('<d', +0.5) == b'\x00\x00\x00\x00\x00\x00\xe0\x3f'
    assert struct.pack('<d', +1.0) == b'\x00\x00\x00\x00\x00\x00\xf0\x3f'
    assert struct.pack('<d', +1.5) == b'\x00\x00\x00\x00\x00\x00\xf8\x3f'
    assert struct.pack('<d', +2.0) == b'\x00\x00\x00\x00\x00\x00\x00\x40'
    assert struct.pack('<d', +32.03125) == b'\x00\x00\x00\x00\x00\x04\x40\x40'
    assert struct.pack('<d', +math.inf) == b'\x00\x00\x00\x00\x00\x00\xf0\x7f'
    assert struct.pack('<d', -math.inf) == b'\x00\x00\x00\x00\x00\x00\xf0\xff'

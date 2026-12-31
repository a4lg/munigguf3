#! /usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (C) 2026 Tsukasa OI.
# SPDX-License-Identifier: MIT

"""
Dump metadata information from GGUF files to the standard output.

This is an advanced example to dump GGUF metadata that supports:

*   Trimming the output depending on the terminal width
*   Clean console output (robust to escape characters)
*   Output with colors
*   Dumping the entire metadata as a JSON text

The full functionality requires external libraries `wcwidth`, `termcolor`,
and `natsort` but this script can work without them.
"""

import argparse
import base64
import io
import json
import math
import pathlib
import re
import shutil
import sys
import typing
from collections.abc import Callable, Generator, Iterable

import numpy as np

from munigguf3 import GGUFLoader, GGUFMetadataValue, GGUFMetadataValueType

type NumPyScalarValueType = (
    np.bool_
    | np.int8
    | np.int16
    | np.int32
    | np.int64
    | np.uint8
    | np.uint16
    | np.uint32
    | np.uint64
    | np.float32
    | np.float64
)

META_VALUE_TYPE_REPR = {
    GGUFMetadataValueType.BOOL: 'bool',
    GGUFMetadataValueType.STRING: 'str',
    GGUFMetadataValueType.INT8: 'i8',
    GGUFMetadataValueType.INT16: 'i16',
    GGUFMetadataValueType.INT32: 'i32',
    GGUFMetadataValueType.INT64: 'i64',
    GGUFMetadataValueType.UINT8: 'u8',
    GGUFMetadataValueType.UINT16: 'u16',
    GGUFMetadataValueType.UINT32: 'u32',
    GGUFMetadataValueType.UINT64: 'u64',
    GGUFMetadataValueType.FLOAT32: 'f32',
    GGUFMetadataValueType.FLOAT64: 'f64',
}


def get_type_decl(meta: GGUFMetadataValue, *, display_length: bool = True) -> str:
    if meta.is_complex:
        return 'complex'
    elif meta.is_array:
        return f'{META_VALUE_TYPE_REPR[meta.tag]}[{str(meta.length) if display_length else ""}]'
    else:
        return META_VALUE_TYPE_REPR[meta.tag]


# ±2**53 are not safe integers but are precise in FP64.
PRECISE_INT_ABS_MAX = 2**53


def format_scalar_for_json(value: NumPyScalarValueType) -> str | bool | float | int:
    if isinstance(value, np.bool_):
        # bool: convert to Python boolean (later converted to JSON boolean)
        return bool(value)
    elif isinstance(value, (np.float32, np.float64)):
        # f32 / f64: return NaN and infinities as str (as per the JSON spec)
        # Note: assume that Python float is f64 (almost true).
        fpvalue = value.item()
        if math.isnan(fpvalue):
            return 'NaN'
        elif math.isinf(fpvalue):
            return 'Infinity' if fpvalue > 0 else '-Infinity'
        return fpvalue
    elif isinstance(value, (np.int64, np.uint64)):
        # i64 / u64: return str if numeric precision cannot be guaranteed.
        ivalue: int = value.item()
        if abs(ivalue) <= PRECISE_INT_ABS_MAX:
            return ivalue
        else:
            return str(ivalue)
    else:
        # Other integral: return the integral value as Python int
        ivalue = value.item()
        return ivalue


def format_scalar_for_stdout(x: NumPyScalarValueType) -> str:
    if np.isdtype(x.dtype, np.bool_):
        return 'true' if bool(x) else 'false'
    return str(x.item())


# Extracted from UnicodeData.txt (version 18.0.0)
ESCAPE_CHAR_PAT = re.compile(
    r'['
    # 1. General_Category=={Cc,Cf,Zl,Zp}
    r'\u0000-\u001f\u007f-\u009f\u00ad'
    r'\u0600-\u0605\u061c\u06dd\u070f\u0890\u0891\u08e2\u180e'
    r'\u200b-\u200f\u2028-\u202e\u2060-\u2064\u2066-\u206f'
    r'\ufeff\ufff9-\ufffb\U000110bd\U000110cd'
    r'\U00013430-\U0001343f\U0001bca0-\U0001bca3\U0001d173-\U0001d17a'
    r'\U000e0001\U000e0020-\U000e007f'
    # 2. Character is '\\' or '"'
    r'\\"'
    # 3. General_Category==Co
    r'\ue000-\uf8ff\U000f0000-\U000ffffd\U00100000-\U0010fffd'
    # .
    r']'
)

ESCAPE_CHAR_SHORT = {
    '\0': '\\0',
    '\r': '\\r',
    '\n': '\\n',
    '\t': '\\t',
    '\b': '\\b',
    '\f': '\\f',
    '\\': '\\\\',
    '"': '\\"',
}


def escape_string(s: str) -> str:
    def escape_char(m: re.Match[str]) -> str:
        if (s := m.group(0)) in ESCAPE_CHAR_SHORT:
            return ESCAPE_CHAR_SHORT[s]
        o = ord(s)
        return f'\\u{o:04x}' if o < 0x10000 else f'\\U{o:08x}'

    return re.sub(ESCAPE_CHAR_PAT, escape_char, s)


# TTY columns: at least 40 (for margins)
TTY_COLS = max(shutil.get_terminal_size().columns, 40)
TTY_COLS_HALF = TTY_COLS // 2


try:
    from wcwidth import wcstwidth

    # Fallback only on wcswidth failure (when a negative width is returned)
    def get_wcswidth(s: str) -> int:
        # Conservative measurements (wider estimate)
        w = wcstwidth(s, ambiguous_width=2)
        return len(s) if w < 0 else w
except ImportError:
    # Fallback implementation (assuming all characters have 1-width)
    def get_wcswidth(s: str) -> int:
        return len(s)


def print_value_as_line(gen: Generator[str], trim_inside: bool) -> None:
    # Note that, this isn't the perfect implementation but a best-effort one.
    # Handling every cases involving Unicode strings are out of the scope and
    # the author only prevented easy efforts for maximum disruption.
    w1 = TTY_COLS - 5  # left indent + one right margin
    w2 = TTY_COLS - 8  # w1 margins + '...'
    s1 = ''
    s2 = s1
    trailing_dots = False
    for token in gen:
        while (l := len(token)) > 0:
            s = s1
            if trim_inside:
                l = min(l, w1)
            chunk = token[:l]
            token = token[l:]
            slen = len(s2)
            s += chunk
            w = get_wcswidth(s)
            if w <= w2:
                s2 = s
            if w > w1:
                trailing_dots = True
                if trim_inside:
                    while len(s) > slen:
                        s = s[:-1]
                        if get_wcswidth(s) <= w2:
                            s1 = s
                            break
                else:
                    s1 = s2
                break
            else:
                s1 = s
        if trailing_dots:
            break
    print('    ', end='')
    print(s1, end=('...\n' if trailing_dots else '\n'))


def gen_array_of_str(v: list[str]) -> Generator[str]:
    yield '['
    first = True
    for s in v:
        if first:
            first = False
        else:
            yield ', '
        yield '"'
        yield escape_string(s)
        yield '"'
    yield ']'


def gen_str(s: str) -> Generator[str]:
    yield '"'
    yield escape_string(s)
    yield '"'


def gen_lit(s: str) -> Generator[str]:
    yield s


def gen_array_of_scalar(v: np.ndarray) -> Generator[str]:
    yield '['
    first = True
    for x in v.flat:
        if first:
            first = False
        else:
            yield ', '
        yield format_scalar_for_stdout(typing.cast(NumPyScalarValueType, x))
    yield ']'


try:
    from termcolor import cprint

    def print_metadata_header(color_output: bool, name: str, typedecl: str) -> None:
        name = escape_string(name)
        if not color_output:
            print(f'"{name}" ({typedecl}):')
        else:
            cprint('"', 'magenta', end='')
            cprint(name, 'green', attrs=['bold'], end='')
            cprint('"', 'magenta', end='')
            print(' (', end='')
            cprint(typedecl, 'yellow', end='')
            print('):')

except ImportError:

    def print_metadata_header(color_output: bool, name: str, typedecl: str) -> None:
        print(f'"{escape_string(name)}" ({typedecl}):')


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Dump metadata information from GGUF files to the standard output.',
    )
    parser.add_argument(
        '--json',
        dest='json',
        action='store_true',
        default=False,
        help='output metadata as JSON',
    )
    parser.add_argument(
        '--sort',
        dest='sort_names',
        action='store_true',
        default=False,
        help='sort metadata names before printing',
    )
    parser.add_argument(
        '--no-sort',
        dest='sort_names',
        action='store_false',
        help='print metadata in the GGUF file(s) order (default)',
    )
    parser.add_argument(
        '--no-colors',
        dest='color_output',
        action='store_false',
        default=True,
        help='disable output with colors',
    )
    parser.add_argument(
        'filename',
        metavar='FILENAME',
        help='input GGUF file',
        type=pathlib.Path,
    )
    args = parser.parse_args()
    color_output: bool = args.color_output
    is_json: bool = args.json
    display_length = not is_json

    key_filter: Callable[[Iterable[str]], Iterable[str]] = lambda x: x
    if args.sort_names:
        key_filter = lambda x: sorted(x)
        try:
            # Prefer natural sort when available.
            from natsort import natsorted

            key_filter = lambda x: natsorted(x)
        except ImportError:
            pass

    with GGUFLoader.load(args.filename, actualize_tensors=False) as gguf:
        data = {}
        for k in key_filter(gguf.metadata.keys()):
            v = gguf.metadata[k]
            typedecl = get_type_decl(v, display_length=display_length)
            value = v.value

            def get_databytes(v: GGUFMetadataValue) -> bytes:
                v.serialize(writer := io.BytesIO())
                return writer.getvalue()

            if is_json:
                obj: dict[str, typing.Any] = {}
                data[k] = obj
                obj['type'] = typedecl
                if isinstance(value, bytes):
                    # complex (reconstruct full metadata bytes and convert to a Base64 URI)
                    b64 = base64.b64encode(get_databytes(v)).decode('ASCII')
                    obj['data'] = 'data:application/octet-stream;base64,' + b64
                elif isinstance(value, (str, list)):
                    # str or [str]
                    obj['data'] = value
                elif isinstance(value, np.ndarray):
                    # NumPy array
                    obj['data'] = [
                        format_scalar_for_json(typing.cast(NumPyScalarValueType, x))
                        for x in value.flat
                    ]
                else:
                    # NumPy scalar
                    obj['data'] = format_scalar_for_json(
                        typing.cast(NumPyScalarValueType, value)
                    )
            else:
                print_metadata_header(color_output, k, typedecl)
                if isinstance(value, bytes):
                    # complex (reconstruct full metadata bytes and hexdump)
                    databytes = get_databytes(v)
                    if len(databytes) > TTY_COLS_HALF:
                        # Just in case where TTY column width got wider than expected,
                        # append '...' here (avoids confusion between chopped and full dumps).
                        s = (
                            ''.join(f'{x:02x}' for x in databytes[:TTY_COLS_HALF])
                            + '...'
                        )
                    else:
                        s = ''.join(f'{x:02x}' for x in databytes)
                    print_value_as_line(gen_lit(s), trim_inside=True)
                elif isinstance(value, str):
                    print_value_as_line(gen_str(value), trim_inside=True)
                elif isinstance(value, list):
                    print_value_as_line(gen_array_of_str(value), trim_inside=True)
                elif isinstance(value, np.ndarray):
                    print_value_as_line(gen_array_of_scalar(value), trim_inside=False)
                else:
                    s = format_scalar_for_stdout(
                        typing.cast(NumPyScalarValueType, value)
                    )
                    print_value_as_line(gen_lit(s), trim_inside=False)
        if is_json:
            json.dump(data, sys.stdout, indent='  ', ensure_ascii=False)
            print()


if __name__ == '__main__':
    main()

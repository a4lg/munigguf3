#! /usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (C) 2026 Tsukasa OI.
# SPDX-License-Identifier: MIT

"""
Dump tensor types to create a quantization recipe,
compatible with `llama-quantize --tensor-type-file`.

Compared to `dump-metadata-info.py`, it is not *that* robust (i.e. vulnerable
to abnormal tensor names).  Instead, this script is optimized to output concise
information while supporting multiple llama.cpp forks.

This utility prints a *tensor recipe*, suitable for `llama-quantize`'s
`--tensor-type-file` option.
"""

import argparse
import pathlib
import sys
from collections.abc import Callable, Iterable
from typing import cast

import munigguf3


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Dump tensor types to create a quantization recipe, compatible with llama-quantize --tensor-type-file.',
    )

    TARGETS = {
        'llama.cpp': munigguf3.GGMLQuantizationType,
        'ik_llama.cpp': munigguf3.forks.ik_llama.IkLlamaQuantizationType,
        'rocmfpx': munigguf3.forks.rocmfpx.ROCmFPXQuantizationType,
        'bonsai': munigguf3.forks.bonsai.PrismMLQuantizationType,
    }
    SORTING_METHODS: dict[str, Callable[[Iterable[str]], Iterable[str]]] = {
        'dictionary': lambda x: sorted(x),
    }
    SORT_BY_DEFAULT = False
    DEFAULT_SORTING_METHOD = 'dictionary'
    try:
        # Prefer natural sort when available
        # (otherwise, do not sort by default).
        from natsort import natsorted

        SORTING_METHODS['natural'] = lambda x: natsorted(x)
        SORT_BY_DEFAULT = True
        DEFAULT_SORTING_METHOD = 'natural'
    except ImportError:
        pass

    def arg_mapper_target(x: str) -> type[munigguf3.GGMLQuantizationTypeBase]:
        if x not in TARGETS:
            raise argparse.ArgumentTypeError(
                f'invalid choice: "{x}" (valid: {", ".join(TARGETS)})'
            )
        return TARGETS[x]

    def arg_premapper_sorting_method(x: str) -> str:
        if x not in SORTING_METHODS:
            raise argparse.ArgumentTypeError(
                f'invalid choice: "{x}" (valid: {", ".join(SORTING_METHODS)})'
            )
        return x

    parser.add_argument(
        '--target',
        help=f'set target for the GGUF file (one of: {", ".join(TARGETS)})',
        default='llama.cpp',
        type=arg_mapper_target,
    )
    parser.add_argument(
        '--shards',
        dest='load_shards',
        action='store_true',
        default=True,
        help='load remaining shards on multi-GGUF files (default)',
    )
    parser.add_argument(
        '--no-shards',
        dest='load_shards',
        action='store_false',
        help='load only given GGUF file and no shards',
    )
    parser.add_argument(
        '--sort',
        dest='sort_names',
        action='store_true',
        default=SORT_BY_DEFAULT,
        help=f'sort tensor names before printing{" (default)" if SORT_BY_DEFAULT else ""}',
    )
    parser.add_argument(
        '--no-sort',
        dest='sort_names',
        action='store_false',
        help=f'print tensor names in the GGUF file(s) order{"" if SORT_BY_DEFAULT else " (default)"}',
    )
    parser.add_argument(
        '--sorting-method',
        metavar='METHOD',
        help=f'set sorting method for tensor names (one of: {", ".join(f"[{k}]" if k == DEFAULT_SORTING_METHOD else k for k in SORTING_METHODS)})',
        default=DEFAULT_SORTING_METHOD,
        type=arg_premapper_sorting_method,
    )
    parser.add_argument(
        '-o',
        '--output',
        metavar='OUTPUT',
        help='output path to write tensor recipe (default: stdout)',
        default=None,
    )
    parser.add_argument(
        'filename',
        metavar='FILENAME',
        help='input GGUF file (or the first shard of multi-GGUF files)',
        type=pathlib.Path,
    )
    args = parser.parse_args()
    scoped = False
    if args.output is None:
        out_file = sys.stdout
    else:
        out_file = open(args.output, 'w')  # noqa: SIM115

    quant_method = cast(type[munigguf3.GGMLQuantizationTypeBase], args.target)
    with munigguf3.GGUFLoader.load(
        args.filename,
        load_shards=args.load_shards,
        actualize_tensors=False,
        metadata=munigguf3.GGUFPreservedMetadata.Minimal,
        quant_method=quant_method,
    ) as gguf:
        if args.sort_names:
            tensor_types = {
                k: str(t.tensor_type) for k, t in gguf.tensor_metadata.items()
            }
            for k in SORTING_METHODS[args.sorting_method](tensor_types.keys()):
                print(f'{k}={tensor_types[k]}', file=out_file)
        else:
            for k, t in gguf.tensor_metadata.items():
                print(f'{k}={t.tensor_type}', file=out_file)

        out_file.flush()
        if scoped:
            out_file.close()

        if gguf.orig_file_has_unused_data:
            print(
                'warning: Original file(s) has unused data.  Check whether you chose a valid target.',
                file=sys.stderr,
            )


if __name__ == '__main__':
    main()

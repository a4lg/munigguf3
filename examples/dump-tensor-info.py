#! /usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (C) 2026 Tsukasa OI.
# SPDX-License-Identifier: MIT

"""
Display GGUF tensor information in a tabular format.

Compared to `dump-metadata-info.py`, it is not *that* robust (i.e. vulnerable
to abnormal tensor names).  Instead, this script is optimized to output detailed
information while supporting multiple llama.cpp forks.
"""

import argparse
import pathlib
import sys
import typing

import munigguf3


# Formats like 12345678 -> '12.346M' (English locale)
# with pure integer arithmetic and rounding half up.
def format_large_number(n: int) -> str:
    from dataclasses import dataclass

    @dataclass
    class ApproxPrefix:
        prefix: str
        unit: int

    approx_prefixes: list[ApproxPrefix] = [
        ApproxPrefix('', 0),
        # From here, e[i+1].unit must be e[i].unit * 1000
        # (e.g. 'k' can be omitted but 'M' cannot without omitting 'k')
        ApproxPrefix('k', 1_000),
        ApproxPrefix('M', 1_000_000),
        ApproxPrefix('B', 1_000_000_000),
        ApproxPrefix('T', 1_000_000_000_000),
        ApproxPrefix('Qa', 1_000_000_000_000_000),
    ]

    if n < approx_prefixes[1].unit:
        return f'{n:d}'
    approx_prefix_idx = 1
    for i in range(2, len(approx_prefixes)):
        if n >= approx_prefixes[i].unit:
            approx_prefix_idx = i
        else:
            break
    approx_prefix = approx_prefixes[approx_prefix_idx]

    p1, rem = divmod(n, approx_prefix.unit)
    p2, rem = divmod(rem, approx_prefix.unit // 1000)
    if approx_prefix.unit >= 1_000_000 and rem >= approx_prefix.unit // 2000:
        p2 += 1
        if p2 == 1000:
            p1, p2 = p1 + 1, 0
            if p1 == 1000 and approx_prefix_idx + 1 < len(approx_prefixes):
                approx_prefix_idx += 1
                p1, p2 = 1, 0

    return f'{p1:d}.{p2:03d}{approx_prefixes[approx_prefix_idx].prefix}'


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Display GGUF tensor information in a tabular format.',
    )

    TARGETS = {
        'llama.cpp': munigguf3.GGMLQuantizationType,
        'ik_llama.cpp': munigguf3.forks.ik_llama.IkLlamaQuantizationType,
        'rocmfpx': munigguf3.forks.rocmfpx.ROCmFPXQuantizationType,
        'bonsai': munigguf3.forks.bonsai.PrismMLQuantizationType,
    }
    AVAILABLE_COLUMNS = [
        'name',
        'type',
        'shape',
        'shard',
        'offset',
        'size',
        'size_aligned',
        'end',
        'next_offset',
    ]

    def arg_mapper_target(x: str) -> type[munigguf3.GGMLQuantizationTypeBase]:
        if x not in TARGETS:
            raise argparse.ArgumentTypeError(
                f'invalid choice: "{x}" (valid: {", ".join(TARGETS)})'
            )
        return TARGETS[x]

    def arg_mapper_columns(x: str | None) -> list[str] | None:
        # None (defualt) is handled later.
        if x is None:
            return None
        l = x.split(',')
        if len(l) == 0:
            raise argparse.ArgumentTypeError('--columns must not be empty')
        for c in l:
            if c not in AVAILABLE_COLUMNS:
                raise argparse.ArgumentTypeError(
                    f'invalid column: "{c}" (see help for available options)'
                )
        return l

    parser.add_argument(
        '--target',
        help=f'set target for the GGUF file (one of: {", ".join(TARGETS)})',
        default='llama.cpp',
        type=arg_mapper_target,
    )
    parser.add_argument(
        '--columns',
        help=f'set columns to display (column-separated list of: {", ".join(AVAILABLE_COLUMNS)})',
        default=None,
        type=arg_mapper_columns,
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
        '--total-params',
        dest='show_total_params',
        action='store_true',
        default=False,
        help='display total number of parameters',
    )
    parser.add_argument(
        'filename',
        metavar='FILENAME',
        help='input GGUF file (or the first shard of multi-GGUF files)',
        type=pathlib.Path,
    )
    args = parser.parse_args()

    quant_method = typing.cast(type[munigguf3.GGMLQuantizationTypeBase], args.target)
    with munigguf3.GGUFLoader.load(
        args.filename,
        load_shards=args.load_shards,
        actualize_tensors=False,
        metadata=munigguf3.GGUFPreservedMetadata.Minimal,
        quant_method=quant_method,
    ) as gguf:
        total_params = 0
        tensors = gguf.tensor_metadata
        print(f'Path: {args.filename}')
        print()
        print('Tensor Info:')
        print()
        if len(tensors) == 0:
            print('(empty)')
            return
        W_NAME = max(len('Name'), max([len(k) for k in tensors]))
        W_QUANT = max(
            len('Type'), max([len(str(t.tensor_type)) for t in tensors.values()])
        )
        W_SHAPE_MAXDIM = max([len(t.shape) for t in tensors.values()])
        W_SHAPE_BASE = [0] * W_SHAPE_MAXDIM
        for t in tensors.values():
            for i, d in enumerate(reversed(t.shape)):
                W_SHAPE_BASE[i] = max(W_SHAPE_BASE[i], len(str(d)))
        W_SHAPE_SPACES = [' ' * n for n in W_SHAPE_BASE]
        L_SHAPE = 'Shape (O->I)'
        W_SHAPE = max(len(L_SHAPE), sum(W_SHAPE_BASE) + (W_SHAPE_MAXDIM - 1) * 1)
        W_SHARD = max(
            len('Shard'), max([len(str(t.shard_id)) for t in tensors.values()])
        )
        W_OFF_HEX = len(f'{max([t.file_offset for t in tensors.values()]):x}')
        W_OFF = max(len('Offset'), W_OFF_HEX + 2)
        W_END_HEX = len(f'{max([t.file_offset + t.size for t in tensors.values()]):x}')
        W_END = max(len('End'), W_END_HEX + 2)
        W_END2_HEX = len(
            f'{max([t.file_offset + t.get_aligned_size(gguf.alignment) for t in tensors.values()]):x}'
        )
        W_END2 = max(len('Next Off.'), W_END2_HEX + 2)
        W_SZ_HEX = len(f'{max([t.size for t in tensors.values()]):x}')
        W_SZ = max(len('Size'), W_SZ_HEX + 2)
        W_SZ2_HEX = len(
            f'{max([t.get_aligned_size(gguf.alignment) for t in tensors.values()]):x}'
        )
        W_SZ2 = max(len('Size+pad'), W_SZ2_HEX + 2)
        cols = {
            # (column name, width to display that column)
            'name': ('Name', W_NAME),
            'type': ('Type', W_QUANT),
            'shape': (L_SHAPE, W_SHAPE),
            'shard': ('Shard', W_SHARD),
            'offset': ('Offset', W_OFF),
            'size': ('Size', W_SZ),
            'size_aligned': ('Size+pad', W_SZ2),
            'end': ('End', W_END),
            'next_offset': ('Next Off.', W_END2),
        }
        if args.columns is not None:
            COLUMNS = typing.cast(list[str], args.columns)
        else:
            COLUMNS = list(AVAILABLE_COLUMNS)
            if not args.load_shards:
                COLUMNS.remove('shard')
        print(
            '| ' + ' | '.join([f'{cols[c][0]:{cols[c][1]}s}' for c in COLUMNS]) + ' |'
        )
        print('| ' + ' | '.join(['-' * cols[c][1] for c in COLUMNS]) + ' |')
        for k, t in tensors.items():
            total_params += t.num_elements
            info = {
                'name': f'{k:{W_NAME}s}',
                'type': f'{t.tensor_type!s:{W_QUANT}s}',
                'shape': f'{
                    (
                        " ".join(
                            reversed(
                                [
                                    W_SHAPE_SPACES[i]
                                    if i >= len(t.shape)
                                    else f"{t.shape[-i - 1]:{W_SHAPE_BASE[i]}d}"
                                    for i in range(W_SHAPE_MAXDIM)
                                ]
                            )
                        )
                    ):>{W_SHAPE}s}',
                'shard': f'{t.shard_id:{W_SHARD}d}',
                # Offsets and sizes: format numbers as hex then align.
                'offset': f'{f"0x{t.file_offset:0{W_OFF_HEX}x}":>{W_OFF}s}',
                'size': f'{f"0x{t.size:0{W_SZ_HEX}x}":>{W_SZ}s}',
                'size_aligned': f'{f"0x{t.get_aligned_size(gguf.alignment):0{W_SZ2_HEX}x}":>{W_SZ2}s}',
                'end': f'{f"0x{t.file_offset + t.size:0{W_END_HEX}x}":>{W_END}s}',
                'next_offset': f'{f"0x{t.file_offset + t.get_aligned_size(gguf.alignment):0{W_END2_HEX}x}":>{W_END2}s}',
            }
            print('| ' + ' | '.join([info[c] for c in COLUMNS]) + ' |')

        print()
        if args.show_total_params:
            print(
                f'Total parameters: {total_params} ({format_large_number(total_params)})'
            )
        if 'shape' in COLUMNS:
            print('Note: for the "Shape" column, the outermost dimension comes first.')
        sys.stdout.flush()
        if gguf.orig_file_has_unused_data:
            print(
                'warning: Original file(s) has unused data.  Check whether you chose a valid target.',
                file=sys.stderr,
            )


if __name__ == '__main__':
    main()

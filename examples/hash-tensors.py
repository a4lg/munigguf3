#! /usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (C) 2026 Tsukasa OI.
# SPDX-License-Identifier: MIT

"""
Create verification hashes (per-tensor and global),
providing functionality roughly equivalent to `llama-gguf-hash`.
"""

from __future__ import annotations

import argparse
import hashlib
import pathlib
import sys
from collections.abc import Callable, Iterable, Iterator
from types import TracebackType
from typing import TYPE_CHECKING, BinaryIO, cast

if TYPE_CHECKING:
    from hashlib import _Hash

    from _typeshed import ReadableBuffer

import munigguf3


# fmt: off
class MockBinaryIO(BinaryIO):
    def close(self) -> None:
        pass
    def fileno(self) -> int:
        raise NotImplementedError
    def flush(self) -> None:
        pass
    def isatty(self) -> bool:
        return False
    def read(self, n: int = -1) -> bytes:
        raise NotImplementedError
    def readable(self) -> bool:
        return False
    def readline(self, limit: int = -1) -> bytes:
        raise NotImplementedError
    def readlines(self, hint: int = -1) -> list[bytes]:
        raise NotImplementedError
    def seek(self, offset: int, whence: int = 0) -> int:
        raise NotImplementedError
    def seekable(self) -> bool:
        return False
    def tell(self) -> int:
        raise NotImplementedError
    def truncate(self, size: int | None = None) -> int:
        raise NotImplementedError
    def writable(self) -> bool:
        return False
    def write(self, s: ReadableBuffer) -> int:
        raise NotImplementedError
    def writelines(self, lines: Iterable[ReadableBuffer]) -> None:
        raise NotImplementedError
    def __enter__(self) -> BinaryIO:
        return self
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        pass
    def __iter__(self) -> Iterator[bytes]:
        raise NotImplementedError
    def __next__(self) -> bytes:
        raise NotImplementedError
# fmt: on


class BinaryIOWithHasher(MockBinaryIO):
    __hasher: hashlib._Hash

    def __init__(self, hasher: hashlib._Hash) -> None:
        super().__init__()
        self.__hasher = hasher

    def writable(self) -> bool:
        return True

    def write(self, s: ReadableBuffer) -> int:
        if not isinstance(s, bytes):
            raise TypeError('only a bytes object can be written to it')
        self.__hasher.update(s)
        return len(s)


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Create verification hashes (per-tensor and global), providing functionality roughly equivalent to `llama-gguf-hash`.',
    )

    TARGETS = {
        'llama.cpp': munigguf3.GGMLQuantizationType,
        'ik_llama.cpp': munigguf3.forks.ik_llama.IkLlamaQuantizationType,
        'rocmfpx': munigguf3.forks.rocmfpx.ROCmFPXQuantizationType,
        'bonsai': munigguf3.forks.bonsai.PrismMLQuantizationType,
    }
    HASHES: dict[str, Callable[[], _Hash]] = {
        # usedforsecurity=False as we only need the hash value
        # (no need to take account for side channel attacks for example).
        # Note: 'md5', 'sha512' and 'sha3-*' are incompatible to llama-gguf-hash.
        'md5': lambda: hashlib.md5(usedforsecurity=False),
        'sha1': lambda: hashlib.sha1(usedforsecurity=False),
        'sha256': lambda: hashlib.sha256(usedforsecurity=False),
        'sha512': lambda: hashlib.sha512(usedforsecurity=False),
        'sha3-256': lambda: hashlib.sha3_256(usedforsecurity=False),
        'sha3-512': lambda: hashlib.sha3_512(usedforsecurity=False),
    }
    DEFAULT_HASH = 'sha256'
    try:
        # If xxhash is available, default to its xxh64 (just like llama-gguf-hash).
        from xxhash import xxh64

        # While xxhash.xxh64 does not implement hashlib._Hash,
        # it's almost completely compatible.
        HASHES = {'xxh64': lambda: cast('_Hash', xxh64()), **HASHES}
        DEFAULT_HASH = 'xxh64'
    except ImportError:
        pass

    def arg_mapper_target(x: str) -> type[munigguf3.GGMLQuantizationTypeBase]:
        if x not in TARGETS:
            raise argparse.ArgumentTypeError(
                f'invalid choice: "{x}" (valid: {", ".join(TARGETS)})'
            )
        return TARGETS[x]

    def arg_premapper_hash(x: str) -> str:
        if x not in HASHES:
            raise argparse.ArgumentTypeError(
                f'invalid choice: "{x}" (valid: {", ".join(HASHES)})'
            )
        return x

    parser.add_argument(
        '--target',
        help=f'set target for the GGUF file (one of: {", ".join(TARGETS)})',
        default='llama.cpp',
        type=arg_mapper_target,
    )
    parser.add_argument(
        '--hash',
        help=f'set hash algorithm (one of: {", ".join(f"[{k}]" if k == DEFAULT_HASH else k for k in HASHES)})',
        default=DEFAULT_HASH,
        type=arg_premapper_hash,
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
        '-o',
        '--output',
        metavar='OUTPUT',
        help='output path to write hashes (default: stdout)',
        default=None,
    )
    parser.add_argument(
        'filenames',
        metavar='FILENAME',
        nargs='+',
        help='input GGUF file(s)',
        type=pathlib.Path,
    )
    args = parser.parse_args()
    scoped = False
    if args.output is None:
        out_file = sys.stdout
    else:
        out_file = open(args.output, 'w')  # noqa: SIM115

    quant_method = cast(type[munigguf3.GGMLQuantizationTypeBase], args.target)
    filename: pathlib.Path
    for filename in args.filenames:
        with munigguf3.MultiGGUFFiles.load(
            filename,
            load_shards=args.load_shards,
            actualize_tensors=True,
            quant_method=quant_method,
        ) as ggufs:
            for gguf in ggufs.shards:
                if ggufs.is_loaded_from_multi_shards:
                    shard_filename = munigguf3.MultiGGUFFiles.format_shard_path(
                        filename.name, index=gguf.shard_id
                    )
                else:
                    shard_filename = filename.name
                if gguf.orig_file_has_unused_data:
                    print(
                        f'warning: Original file ({shard_filename}) has unused data.  Check whether you chose a valid target.',
                        file=sys.stderr,
                    )

                tensors = gguf.tensors
                with BinaryIOWithHasher(hasher_all := HASHES[args.hash]()) as fall:
                    for name, tensor in tensors.items():
                        with BinaryIOWithHasher(hasher := HASHES[args.hash]()) as f:
                            # Update per-layer hash
                            tensor.serialize_data(f)
                            # Update file hash (not entire file contents but all layers concatenated)
                            tensor.serialize_data(fall)
                        # Print per-layer hash
                        print(
                            f'{args.hash:8}  {hasher.hexdigest()}  {shard_filename}:{name}',
                            file=out_file,
                        )
                    # Print file hash (all layers concatenated)
                    print(
                        f'{args.hash:8}  {hasher_all.hexdigest()}  {shard_filename}',
                        file=out_file,
                    )

    if scoped:
        out_file.close()


if __name__ == '__main__':
    main()

#! /usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (C) 2026 Tsukasa OI.
# SPDX-License-Identifier: MIT

"""
Patches mmproj-BF16.gguf for use in earlier versions of Gufo by adding
supported "general.basename" metadata.

This is no longer required in the latest version of Gufo
but kept here for educational purposes.  It reflects the last state before
Gufo stopped checking "general.basename" with:

1.  "Qwen3.8-27B"        (where clip.vision.projection_dim == 5120)
2.  "Qwen3.8-Flash-Next" (where clip.vision.projection_dim == 2560)
"""

import argparse
import pathlib
import struct
import sys
import typing

import numpy as np

import munigguf3

# 1e-6 (considered "exact match", matching the Unsloth's quant)
EXACT_LAYER_NORM_EPSILON = struct.unpack('>f', b'\x35\x86\x37\xbd')[0]


class MetadataTestError(BaseException):
    msg: str

    def __init__(self, msg: str) -> None:
        super().__init__()
        self.msg = msg


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Adds proper "general.basename" for loading by Gufo (only valid on Qwen models supported by Gufo)',
    )
    parser.add_argument(
        'filename_in',
        metavar='IN',
        help='input GGUF file (mmproj)',
        type=pathlib.Path,
    )
    parser.add_argument(
        'filename_out',
        metavar='OUT',
        help='output GGUF file (mmproj)',
        type=pathlib.Path,
    )
    args = parser.parse_args()

    try:
        gguf = munigguf3.GGUFLoader.load(args.filename_in)
        meta = gguf.metadata
        for k in (
            'general.type',
            'general.architecture',
            'clip.vision.projection_dim',
            'clip.vision.patch_size',
            'clip.vision.embedding_length',
            'clip.vision.feed_forward_length',
            'clip.vision.block_count',
            'clip.vision.attention.head_count',
            'clip.vision.spatial_merge_size',
            'clip.vision.image_size',
            'clip.vision.attention.layer_norm_epsilon',
            'clip.has_vision_encoder',
            'clip.use_gelu',
            'clip.projector_type',
        ):
            if k not in meta:
                raise MetadataTestError(f'metadata key "{k}" not found')
        if meta['general.type'].value != 'mmproj':
            raise MetadataTestError('metadata "general.type" must be "mmproj"')
        if meta['general.architecture'].value != 'clip':
            raise MetadataTestError('metadata "general.architecture" must be "clip"')
        if meta['clip.projector_type'].value != 'mmproj':
            raise MetadataTestError(
                'metadata "clip.projector_type" must be "qwen3vl_merger"'
            )
        vpdim = meta['clip.vision.projection_dim'].value
        if vpdim != np.uint32(2560) and vpdim != np.uint32(5120):
            raise MetadataTestError(
                'metadata "clip.vision.projection_dim" must be either 2560 (Qwen3.8-Flash-Next) or 5120 (Qwen3.8-27B)'
            )
        # EDUCATIONAL:
        # Comparison between an (usually) UINT32-typed metadata value and np.uint64 is valid
        # (an integral promotion is automatically performed).
        if meta['clip.vision.patch_size'].value != np.uint64(16):
            raise MetadataTestError('metadata "clip.vision.patch_size" must be 16')
        if meta['clip.vision.block_count'].value != np.uint64(27):
            raise MetadataTestError('metadata "clip.vision.block_count" must be 27')
        if meta['clip.vision.spatial_merge_size'].value != np.uint64(2):
            raise MetadataTestError(
                'metadata "clip.vision.spatial_merge_size" must be 2'
            )
        if not bool(meta['clip.has_vision_encoder'].value):
            raise MetadataTestError('metadata "clip.has_vision_encoder" must be true')
        if not bool(meta['clip.use_gelu'].value):
            raise MetadataTestError('metadata "clip.use_gelu" must be true')
        if not np.isclose(
            typing.cast(
                np.float32, meta['clip.vision.attention.layer_norm_epsilon'].value
            ),
            np.float32(EXACT_LAYER_NORM_EPSILON),
        ):
            raise MetadataTestError(
                'metadata "clip.vision.attention.layer_norm_epsilon" is far from 1e-6'
            )
        # Checked by Gufo but not by this script:
        # 1.  clip.vision.embedding_length
        # 2.  clip.vision.feed_forward_length
        # 3.  clip.vision.attention.head_count

        # Overwrite "clip.vision.attention.layer_norm_epsilon" with the exact value
        # (for numerical safety; usually not required).
        meta['clip.vision.attention.layer_norm_epsilon'].value = np.float32(
            EXACT_LAYER_NORM_EPSILON
        )
        # Overwrite "general.basename" to match the Unsloth's quant
        # (the original purpose of this script).
        if vpdim == np.uint32(5120):
            meta['general.basename'] = munigguf3.GGUFMetadataValue('Qwen3.8-27B')
        else:
            meta['general.basename'] = munigguf3.GGUFMetadataValue('Qwen3.8-Flash-Next')

        # Save the output (use inplace mode only when IN and OUT are the same).
        gguf.save(args.filename_out, inplace=(args.filename_in == args.filename_out))
    except MetadataTestError as err:
        print(f'error: {err.msg}.', file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()

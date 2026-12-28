#! /usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (C) 2026 Tsukasa OI.
# SPDX-License-Identifier: MIT

# Short example:
#
# Patch "general.name" metadata
# (usually, a blunt name is set by convert_hf_to_gguf.py),
# assuming that the input is not multi-shard GGUF files.
#
# Input:  sys.argv[1]
# Output: sys.argv[2]
# Name:   sys.argv[3]

import sys

import munigguf3

gguf = munigguf3.GGUFLoader.load(sys.argv[1])
gguf.metadata['general.name'] = munigguf3.GGUFMetadataValue(sys.argv[3])
gguf.save(sys.argv[2])

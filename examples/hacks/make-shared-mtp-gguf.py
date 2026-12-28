#! /usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (C) 2026 Tsukasa OI.
# SPDX-License-Identifier: MIT

# Short example:
#
# Make Unsloth-style shared tensor MTP sidecar model from the regular one.
#
# Expected model: Qwen3.8-Flash-Next
# Input:  mtp-Qwen3.8-Flash-Next-BF16.gguf
# Output: mtp-Qwen3.8-Flash-Next-shared-BF16.gguf

import munigguf3

gguf = munigguf3.GGUFLoader.load('mtp-Qwen3.8-Flash-Next-BF16.gguf')
del gguf.tensors['token_embd.weight']
del gguf.tensors['output.weight']
gguf.save('mtp-Qwen3.8-Flash-Next-shared-BF16.gguf')

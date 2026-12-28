"""Types that gguf reads and writes as raw bytes, including BF16."""

from gguf import GGML_QUANT_SIZES, GGMLQuantizationType

# `gguf` 0.19.0's Q8_1 has an incorrect value.
# TODO: `Q8_1` value is fixed on <https://github.com/ggml-org/llama.cpp/issues/29036>
#       (if upstream `gguf` is updated, remove `Q8_1` exclusion below).
# TODO: If upstream `gguf` library is updated, add `F8_E4M3`
#       (also byte-based "non-quantizatized" type).
RAW_QUANT_TYPES = [
    qtype
    for qtype, (block_size, block_bytes) in GGML_QUANT_SIZES.items()
    if (block_size > 1 or qtype == GGMLQuantizationType.BF16)
    and not (qtype == GGMLQuantizationType.Q8_1 and block_bytes != 36)
]

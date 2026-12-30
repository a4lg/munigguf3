"""Patch metadata and graft a quantized tensor between upstream files."""

from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType, GGUFReader, GGUFWriter, dequantize, quantize

from munigguf3 import GGUFLoader, GGUFMetadataValue

from ..from_vanilla_writer.helpers import write_gguf


def test_patch_and_graft(tmp_path: Path) -> None:
    base_path = tmp_path / 'base.gguf'
    donor_path = tmp_path / 'donor.gguf'
    result = tmp_path / 'patched.gguf'

    bias = np.array([-1.5, 2.25], dtype=np.float32)
    base = GGUFWriter(base_path, arch='llama')
    base.add_name('Original')
    base.add_description('Obsolete')
    base.add_token_list(['hello', 'عَالَم'])  # ar: "world"
    base.add_tensor('output.bias', bias)
    write_gguf(base)

    # The maximum magnitude in each row is 127, so Q8_0 represents these
    # integers exactly with a scale of 1.
    weights = np.arange(-32, 32, dtype=np.float32).reshape(2, 32)
    weights[:, 0] = [-127, 127]
    qtype = GGMLQuantizationType.Q8_0
    packed = quantize(weights, qtype)
    donor = GGUFWriter(donor_path, arch='llama')
    donor.add_tensor('token_embd.weight', packed, raw_dtype=qtype)
    write_gguf(donor)

    with GGUFLoader.load(base_path) as gguf, GGUFLoader.load(donor_path) as source:
        gguf.metadata['general.name'].value = 'パッチ済みモデル'  # ja: "Patched Model"
        del gguf.metadata['general.description']
        gguf.metadata['general.alignment'] = GGUFMetadataValue(np.uint32(128))
        gguf.tensors['output.weight'] = source.tensors['token_embd.weight']
        gguf.save(result)

    reader = GGUFReader(result)
    assert reader.fields['general.name'].contents() == 'パッチ済みモデル'
    assert 'general.description' not in reader.fields
    assert reader.fields['tokenizer.ggml.tokens'].contents() == ['hello', 'عَالَم']
    assert reader.fields['general.quantization_version'].contents() == 2
    assert reader.alignment == 128
    original, grafted = reader.tensors
    assert original.name == 'output.bias'
    np.testing.assert_array_equal(original.data, bias, strict=True)
    assert grafted.name == 'output.weight'
    assert grafted.data_offset == reader.data_offset + 128
    assert grafted.tensor_type is qtype
    np.testing.assert_array_equal(grafted.data, packed, strict=True)
    restored = dequantize(grafted.data, grafted.tensor_type)
    np.testing.assert_array_equal(restored, weights, strict=True)

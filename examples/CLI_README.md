munigguf3-cli: CLI utilities to handle/inspect GGUF files
==========================================================

This package is [available at PyPI](https://pypi.org/project/munigguf3-cli/).

This package provides general-purpose CLI commands utilizing
[`munigguf3`](https://pypi.org/project/munigguf3/), a small yet unified,
purpose-built GGUF library.

*   `gguf-dump-metadata-info`  
    Dump metadata information from GGUF files to the standard output.
*   `gguf-dump-tensor-info`  
    Display GGUF tensor information in a tabular format.
*   `gguf-make-tensor-recipe`  
    Dump tensor types to create a quantization recipe,
    compatible with `llama-quantize --tensor-type-file`.
*   `gguf-hash-tensors`  
    Create verification hashes (per-tensor and global),
    providing functionality roughly equivalent to `llama-gguf-hash`.


`gguf-dump-metadata-info`
--------------------------

Dump metadata information from GGUF files to the standard output
(usually with colors on the real console).

```
$ gguf-dump-metadata-info Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf

"general.architecture" (str):
    "muse-glimmer"
"general.type" (str):
    "model"
"general.sampling.top_k" (i32):
    64
"general.sampling.top_p" (f32):
    0.949999988079071
"general.sampling.temp" (f32):
    1.0
"general.size_label" (str):
    "28B"
"muse-glimmer.block_count" (u32):
    52
"muse-glimmer.context_length" (u32):
    1048576
"muse-glimmer.embedding_length" (u32):
    6656
"muse-glimmer.feed_forward_length" (u32):
    19968
"muse-glimmer.attention.head_count" (u32):
    32
"muse-glimmer.attention.head_count_kv" (u32):
    2
"muse-glimmer.rope.freq_base" (f32):
    500000.0
"muse-glimmer.attention.layer_norm_rms_epsilon" (f32):
    9.999999747378752e-06
"muse-glimmer.attention.key_length" (u32):
    128
"muse-glimmer.attention.value_length" (u32):
    128
"muse-glimmer.final_logit_softcapping" (f32):
    20.0
"muse-glimmer.logit_scale" (f32):
    0.1961161345243454
"muse-glimmer.attention.sliding_window" (u32):
    2048
"muse-glimmer.attention.sliding_window_pattern" (bool[52]):
    [true, true, true, false, true, true, true, false, true, true, ...
"general.quantization_version" (u32):
    2
"tokenizer.ggml.model" (str):
    "gpt2"
"tokenizer.ggml.tokens" (str[202048]):
    ["À", "Á", "õ", "ö", "÷", "ø", "ù", "ú", "û", "ü", "ý", "þ      ...
"tokenizer.ggml.token_type" (i32[202048]):
    [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, ...
"tokenizer.ggml.merges" (str[439802]):
    ["Ġ Ġ", "Ġ ĠĠĠ", "ĠĠ ĠĠ", "ĠĠĠ Ġ", "e r", "i n", "Ġ t", "o n", "...
"tokenizer.ggml.bos_token_id" (u32):
    200000
"tokenizer.ggml.eos_token_id" (u32):
    200001
"tokenizer.ggml.padding_token_id" (u32):
    200018
"tokenizer.ggml.add_bos_token" (bool):
    true
"tokenizer.ggml.add_sep_token" (bool):
    false
"tokenizer.chat_template" (str):
    "{%- set tools = tools | default(none) -%}\n{%- set add_generati...
"tokenizer.ggml.eot_token_id" (u32):
    200008
"general.file_type" (u32):
    14
"general.name" (str):
    "Muse-Glimmer-1.5-30B"
"tokenizer.ggml.pre" (str):
    "inkling2"

$
```

You may also get JSON output:

```sh
gguf-dump-metadata-info --json Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
    > metadata-info.json
```

The output `metadata-info.json` would look like:

```javascript
{
  "general.architecture": {
    "type": "str",
    "data": "muse-glimmer"
  },
  "general.type": {
    "type": "str",
    "data": "model"
  },
  "general.sampling.top_k": {
    "type": "i32",
    "data": 64
  },
  "general.sampling.top_p": {
    "type": "f32",
    "data": 0.949999988079071
  },
  // ...
}
```


`gguf-dump-tensor-info`
------------------------

Display GGUF tensor information in a tabular format.

```
$ gguf-dump-tensor-info \
    --total-params \
    --columns=name,type,shape,offset,size \
    Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf

Path: Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf

Tensor Info:

| Name                              | Type | Shape (O->I) | Offset      | Size       |
| --------------------------------- | ---- | ------------ | ----------- | ---------- |
| output.weight                     | Q4_K | 202048  6656 | 0x000c84060 | 0x2d16c800 |
| token_embd.weight                 | Q4_K | 202048  6656 | 0x02ddf0860 | 0x2d16c800 |
| blk.0.attn_norm.weight            | F32  |         6656 | 0x05af5d060 | 0x00006800 |
| blk.0.ffn_down.weight             | Q4_K |   6656 19968 | 0x05af63860 | 0x0474c000 |
| blk.0.ffn_gate.weight             | Q4_K |  19968  6656 | 0x05f6af860 | 0x0474c000 |
| blk.0.ffn_up.weight               | Q4_K |  19968  6656 | 0x063dfb860 | 0x0474c000 |
| blk.0.post_attention_norm.weight  | F32  |         6656 | 0x068547860 | 0x00006800 |
| blk.0.post_ffw_norm.weight        | F32  |         6656 | 0x06854e060 | 0x00006800 |
| blk.0.ffn_norm.weight             | F32  |         6656 | 0x068554860 | 0x00006800 |
| blk.0.attn_gate.weight            | Q4_K |   4096  6656 | 0x06855b060 | 0x00ea0000 |
| blk.0.attn_k.weight               | Q4_K |    256  6656 | 0x0693fb060 | 0x000ea000 |
| blk.0.attn_output.weight          | Q4_K |   6656  4096 | 0x0694e5060 | 0x00ea0000 |
| blk.0.attn_q_norm.weight          | F32  |          128 | 0x06a385060 | 0x00000200 |
| blk.0.attn_k_norm.weight          | F32  |          128 | 0x06a385260 | 0x00000200 |
| blk.0.attn_q.weight               | Q4_K |   4096  6656 | 0x06a385460 | 0x00ea0000 |
| blk.0.attn_v.weight               | Q4_K |    256  6656 | 0x06b225460 | 0x000ea000 |
| blk.1.attn_norm.weight            | F32  |         6656 | 0x06b30f460 | 0x00006800 |
...
| blk.9.attn_v.weight               | Q4_K |    256  6656 | 0x3a6ea8060 | 0x000ea000 |
| output_norm.weight                | F32  |         6656 | 0x3a6f92060 | 0x00006800 |

Total parameters: 27854794240 (27.855B)
Note: for the "Shape" column, the outermost dimension comes first.

$
```


`gguf-make-tensor-recipe`
--------------------------

Dump tensor types to create a quantization recipe,
compatible with `llama-quantize --tensor-type-file`.

For instance, if your fast LLM runtime that supports *certain* GGUF files (a
limited set of models and quants) and you have a non-quantized, fine-tune model
based on a supported model, cloning the recipe may be the way to run your
fine-tune on your fast LLM runtime.

Assuming that your fast LLM runtime supports Muse Glimmer 1.5 30B (Unsloth's
UD-Q4_K_XL quant) GGUF, you may first extract the recipe from existing
Unsloth's quant:

```sh
gguf-make-tensor-recipe -o recipe-unsloth-UD-Q4_K_XL.txt Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf
```

Now we have a recipe: `recipe-unsloth-UD-Q4_K_XL.txt`.

Then we can use this recipe to quantize your fine-tune (mimicking per-tensor
quantization types of Unsloth's UD-Q4_K_XL).

```sh
llama-quantize \
    --imatrix imatrix.gguf \
    --tensor-type-file recipe-unsloth-UD-Q4_K_XL.txt \
    Muse-Glimmer-1.5-30B-finetune-BF16.gguf \
    Muse-Glimmer-1.5-30B-finetune-UD-Q4_K_XL.gguf \
    Q4_K_M
```

**Note:**
If you haven't downloaded Unsloth's quant from Hugging Face, you may use
Hugging Face's remote GGUF library ([`@huggingface/gguf`](https://www.npmjs.com/package/@huggingface/gguf))
to retrieve the same information without downloading the entire GGUF files
but that's out of the scope of this CLI utility.


`gguf-hash-tensors`
--------------------

Create verification hashes (per-tensor and global),
providing functionality roughly equivalent to `llama-gguf-hash`.

### Generating Hashes

```
$ gguf-hash-tensors Qwen3.5-9B-BF16.gguf

xxh64     eabe3ad1644cd731  Qwen3.5-9B-BF16.gguf:output.weight
xxh64     db6402b35fb52d8f  Qwen3.5-9B-BF16.gguf:token_embd.weight
...
xxh64     e944c742aeb5ed54  Qwen3.5-9B-BF16.gguf:blk.32.nextn.enorm.weight
xxh64     fd1dcc59b299a5fd  Qwen3.5-9B-BF16.gguf:blk.32.nextn.hnorm.weight
xxh64     79503757ad0d761d  Qwen3.5-9B-BF16.gguf

$
```

### Verification using `llama-gguf-hash`

```
$ gguf-hash-tensors -o Qwen3.5-9B-BF16.gguf.manifest Qwen3.5-9B-BF16.gguf

$ llama-gguf-hash --check Qwen3.5-9B-BF16.gguf.manifest Qwen3.5-9B-BF16.gguf

manifest  Qwen3.5-9B-BF16.gguf.manifest  xxh64
xxh64     eabe3ad1644cd731  Qwen3.5-9B-BF16.gguf:output.weight  -  Ok
xxh64     db6402b35fb52d8f  Qwen3.5-9B-BF16.gguf:token_embd.weight  -  Ok
...
xxh64     e944c742aeb5ed54  Qwen3.5-9B-BF16.gguf:blk.32.nextn.enorm.weight  -  Ok
xxh64     fd1dcc59b299a5fd  Qwen3.5-9B-BF16.gguf:blk.32.nextn.hnorm.weight  -  Ok
xxh64     79503757ad0d761d  Qwen3.5-9B-BF16.gguf  -  Ok

Verification results for Qwen3.5-9B-BF16.gguf.manifest - Success

$
```


Other Examples
---------------

The source repository contains other minor examples of munigguf3 (neither
distributed as wheel nor `sdist`) for more focused and/or more absurd purposes.


License
--------

MIT License.

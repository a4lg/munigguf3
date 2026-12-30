munigguf3: a small yet unified, purpose-built GGUF library
===========================================================

This package is [available at PyPI](https://pypi.org/project/munigguf3/).

This is a *small* GGUF implementation, intentionally scoped to two jobs on
existing GGUF files:

*   **Patch KV values** — change metadata (e.g. the `general.*` / `<arch>.*` /
    `tokenizer.*` key-value pairs) then create a patched GGUF file.
*   **Graft tensors** — transplant some tensors into another GGUF file.

It is *not* a full GGUF implementation and does not aim to be.
For instance, it does not help manipulating values *inside* a tensor.
The main part of the library is contained in a single file (`munigguf3.py`)
so that it can be easily vendored.

Still, this library is flexible enough to process GGUF files for several
llama.cpp forks (ik_llama.cpp and ROCmFPX in particular) and designed to be
relatively easy to use compared to the official `gguf` library
(at least, for expected use cases).

This ease of use is also reflected in its unified API for reading and writing.
There are no separate reader and writer APIs to learn.  Just `load()` a GGUF
file, make your changes, and `save()` the result to a different path (or use
`save(<any path>, inplace=True)` with minor security/reliability caveats).

This library only supports little-endian files; endianness conversion is complex
(as each quantization method has a different layout) and removing BE support
strips such complexity without sacrificing the ability to handle real-world GGUF
files (almost all real-world GGUF files are little-endian).


Additional: CLI Utilities
--------------------------

Generic utilities built upon this library (`munigguf3`) is available
[as the package `munigguf3-cli`](https://pypi.org/project/munigguf3-cli/).

### Available Utilities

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


### Installation

```sh
# 1. This library + CLI extra
pip install 'munigguf3[cli]'
# 2. CLI first (this library for dependency only)
pip install munigguf3-cli
```


Extending (supporting new llama.cpp forks)
-------------------------------------------

You can create a quantization method enum (a subclass of
`GGMLQuantizationTypeBase`) to add support for a llama.cpp fork.

To streamline this process, `DerivedQuantizationTypeBase` and
`DerivedQuantizationTypeMeta` provide vanilla llama.cpp quantization type
delegation (i.e. *virtual* subtyping from the default `GGMLQuantizationType`).

Two categories of examples are provided:

*   The source code of `munigguf3.forks.bonsai`
    for streamlined definition of the quantization type using
    `DerivedQuantizationTypeBase` and `DerivedQuantizationTypeMeta`.
*   The source code of `munigguf3.forks.rocmfpx` and `munigguf3.forks.ik_llama`
    for a less ergonomic but more robust implementation.
    *   Support for ik_llama.cpp provides more advanced example
        because of many quantization types with various custom layouts
        (that would need specific handlings).

Then, you can use your new quantization type (e.g. `NewQuantType`):

1.  As a type hint  
    (e.g. `new_gguf_from_scratch = GGUFFile[NewQuantType]()`)
2.  Or as the `quant_method` parameter  
    (e.g. `gguf = GGUFLoader.load('model.gguf', quant_method=NewQuantType)`)


Security
---------

As this library is designed for small utilities run in a trusted environment,
security measures for *truly hostile* environments are not implemented.

Considering the use cases of this library, the lack of such measures is unlikely
to harm you (and the author designed the library *not* to cause the worst kind
of consequences such as arbitrary code execution).  But please be aware
that this library has some weaknesses by design.

Still, this library is designed to be relatively robust to prevent writing
corrupted GGUF files.  As a result, it may reject some *technically* valid
GGUF files that normal GGUF writers will *not* produce.

See [SECURITY.md](https://github.com/a4lg/munigguf3/blob/116734bc19f98a799da1b07a0cb5fae5c6f4c63a/docs/SECURITY.md) for details.


License
--------

MIT License.


Versioning Rules
-----------------

Roughly complies with [Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html).

However, please expect that modules for llama.cpp forks (`munigguf3.forks.*`)
are always experimental (even after the version 1.0.0).
So, breaking changes to those modules are *not* considered breaking
(the major version will *not* be incremented).


References
-----------

1.  [GGUF](https://github.com/ggml-org/ggml/blob/cd6d2b75f5d3e4b2f3fe8e8fbc6c8b84ac80e74a/docs/gguf.md) (the specification, 2026-11-08)  
    The official specification of the GGUF file format (version 3).
    Note that there are some differences between this specification and
    the official parser implemented in llama.cpp.
2.  [llama.cpp](https://github.com/ggml-org/llama.cpp)  
    This library is designed to be *almost* compatible with llama.cpp.
    Still, it doesn't have the exact same behavior as the author did not
    want to copy the implementation of llama.cpp.  
    c.f. commit: `96585a55b40f7262bffabb0093e13ed3de24f4e7` (SHA-1, 2026-12-28)
3.  [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp)  
    A fork of llama.cpp.
    This library has an extra module `munigguf3.forks.ik_llama`
    to support GGUF files for ik_llama.cpp (except support for Agention's "Gyro"
    GGUFs that reuse the same quantization type number for different methods).  
    c.f. commit: `2bdaeff87b60f04b25577d7fc27b01fe4124243b` (SHA-1, 2026-12-27)
4.  [ROCmFPX](https://github.com/ROCmFPX/ROCmFPX)  
    A fork of llama.cpp.
    This library has an extra module `munigguf3.forks.rocmfpx`
    to support GGUF files for ROCmFPX.  
    c.f. commit: `120141f1f9da0a82bb109135c82cd173107fac25` (SHA-1, 2026-10-17)
5.  [PrismML's fork of llama.cpp](https://github.com/PrismML-Eng/llama.cpp)  
    A fork of llama.cpp.
    This library has an extra module `munigguf3.forks.bonsai`
    to support GGUF files for this fork.  
    c.f. commit: `30256a29ac568755d53fc5ee2eea3facd0a780a9` (SHA-1, 2026-12-24)

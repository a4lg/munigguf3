munigguf3: Security Considerations
===================================

As this library is designed for small utilities run in a trusted environment,
security measures for *truly hostile* environments are not implemented.

Considering the use cases of this library, the lack of such measures is unlikely
to harm you (and the author designed the library *not* to cause the worst kind
of consequences such as arbitrary code execution).  But please be aware
that this library has some weaknesses by design.


Direct Denial of Service (Out of Memory)
-----------------------------------------

This library can easily cause OOM by processing maliciously-crafted GGUF files.
Fortunately, there's little amplification effect (so the GGUF files to cause DoS
must be large).  Unfortunately, many legitimate GGUF files are large already.

Malicious GGUF files include those with:

*   a large amount of metadata,
*   a large number of tensors, or
*   irregularly arranged tensors.

Note that, this library won't normally allocate so much memory
(see below for main memory allocations to consider):

*   Various Python objects
*   Metadata (entire key-value data)
*   Tensor info (entire metadata; no tensor data by default)
*   Ranges of "unused" tensor data (to detect overlapping tensors while loading)
*   Temporary buffer while serializing a tensor

If you *need* to process untrusted files and still want to use this library,
the author recommends using external measures to limit process memory usage
(e.g. using `systemd-run` + `MemoryMax` + optional `MemoryHigh`).


Indirect Denial of Service (Too Many Open Files)
-------------------------------------------------

When `GGUFLoader.load()` (or `MultiGGUFFiles.load()`) with `load_shards=True`
(not default) and `actualize_tensors=True` (default) is called, all shard files
are opened at the same time.  For instance, if `model-00001-of-00100.gguf` is
opened along with remaining shards, all 100 files
(`model-{00001...00100}-of-00100.gguf`) are opened and handles are preserved.

If there are too many shards (e.g. `model-00001-of-12345.gguf`), it will cause
"Too many open files" error (`EMFILE`) that would indirectly cause Denial of
Service (depending on the implementation of your program).

Implementing an additional measure to prevent this error should be easy
(but it is not part of this library because an effective measure heavily
depends on your use case).


Time-of-Check to Time-of-Use (TOCTOU) / `NumPyMemMappedGGUFFileLoader`
-----------------------------------------------------------------------

`NumPyMemMappedGGUFFileLoader` opens a GGUF file by path to read its header
and metadata, then opens the same path again with `np.memmap` to back tensor
data.  If the file at that path is replaced between these opens, the metadata
and tensor data may come from different files.

The default loader keeps a single file handle for both metadata and tensor
data, avoiding this particular replacement race and reducing the attack
surface.  It is not a complete solution: with either loader, another process
can modify the opened file itself during loading or later tensor reads,
causing inconsistent data or errors.

As a workaround, ensure that hostile users or processes cannot modify the
GGUF files you open or change what their paths resolve to throughout loading
and subsequent use of tensor data.  For example, restrict write access to
both the files themselves and the directories containing them.


Time-of-Check to Time-of-Use (TOCTOU) / `GGUFFile.save()`
----------------------------------------------------------

If `GGUFFile.save()` is used with `inplace=True`, some TOCTOU timings exist.
By default, this option is not enabled (instead, we *cannot* load a GGUF file
and then save to the same path without closing the first loaded one).

There's no plan to make this behavior default (not to mention security concerns,
path substitution is generally hard and this library only handles *general*
circumstances).

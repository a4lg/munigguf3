# AGENTS.md

This file provides guidance to coding agents working in this repository.

## Purpose

This repository builds two distributions for release.

1. **`munigguf3`** is a small library scoped to **patching KV values
   (metadata)** and **grafting tensors** in existing `.gguf` files. Keep the
   core in a single file (`munigguf3/munigguf3.py`) so it can be vendored on
   its own. It supports **little-endian GGUFv3 files only**. Endianness
   conversion would require handling each quantization layout separately.
2. **`munigguf3-cli`** is an optional CLI package built from four standalone
   scripts under `examples/`. The commands inspect metadata and tensors,
   compute tensor hashes, and generate quantization recipes.

The historical examples in `examples/historical/` and one-off utilities in
`examples/hacks/` are excluded from both distributions.

The base library's only runtime dependency outside the standard library is
**`numpy`**. The upstream `gguf` package is a dev-only reference for the
reader and writer compatibility tests in `tests/compat/`. Do not import
or wrap it from `munigguf3`.

## Library structure

- `munigguf3/munigguf3.py` contains the core constants, enums, metadata and
  tensor abstractions, and the read/patch/write pipeline.
- `munigguf3/tensors.py` provides `BytesBackedGGUFTensor` and
  `NumPyBackedGGUFTensor` for existing data, plus `DynamicGGUFTensor` and
  `CallbackBasedGGUFTensor` for generating data during serialization.
- `munigguf3/loaders.py` provides `NumPyMemMappedGGUFFileLoader`, which uses
  `numpy.memmap` to access tensor data by file path.
- `munigguf3/quants.py` provides a metaclass `DerivedQuantizationTypeMeta` and
  an auxiliary base class `DerivedQuantizationTypeBase` to streamline support
  for llama.cpp forks.
- `munigguf3/forks/` provides experimental quantization enums for llama.cpp
  forks. Pass the enum as `quant_method` when loading. See `README.md` for
  examples and the versioning policy.
- `munigguf3/__init__.py` re-exports the core, tensor, loader and quantization
  APIs and exposes the `forks` package.

`GGUFLoader.load()` returns a `GGUFFile`. By default it reads metadata eagerly
and maps tensors lazily. Keep the source streams open until the last tensor
read or save, including the sources of grafted tensors.

- With `actualize_tensors=False`, use `.metadata` and `.tensor_metadata`.
  Accessing `.tensors` or calling `.save()` raises `ValueError`.
- With `load_shards=True`, the first shard's filename and `split.count` must
  agree for automatic discovery. `GGUFLoader.load()` merges the tensors and
  keeps the first shard's metadata with the split keys removed. Use
  `MultiGGUFFiles.load(..., load_shards=True)` to access individual shards.
- `GGUFFile.save()` recalculates offsets and padding and adjusts tensor-related
  metadata. Save to a new path by default. With `inplace=True`, it writes to
  a temporary file in the destination directory before replacing the target.
  See `docs/SECURITY.md` for file access and resource limits.

## Workspace and packaging

The root `pyproject.toml` defines the `munigguf3` project and lists
`examples` (`munigguf3-cli`) in `[tool.uv.workspace]`. Both projects share
the root `.venv` and the committed `uv.lock`. Each project's
`[tool.uv.sources]` sets `{ workspace = true }` for the other package so uv
uses local sources during development.

The library uses `uv_build` with `module-root = ""`. Its wheel ships
`munigguf3/` as its only Python package, including `py.typed`. Installing
`munigguf3` alone must not install any of this project's CLI commands.

The library's `cli` extra depends on `munigguf3-cli`. The CLI depends on
the base library without enabling the `cli` extra again.

### CLI commands

`examples/pyproject.toml` uses Hatchling to package the scripts under the
`munigguf3_cli` namespace. The wheel uses underscores in place of the
hyphens in the source filenames. Keep each distributed script directly
executable from `examples/` with a zero-argument `main()` and an
`if __name__ == '__main__'` guard.

| Source file under `examples/` | Installed command         |
| ----------------------------- | ------------------------- |
| `dump-metadata-info.py`       | `gguf-dump-metadata-info` |
| `dump-tensor-info.py`         | `gguf-dump-tensor-info`   |
| `hash-tensors.py`             | `gguf-hash-tensors`       |
| `make-tensor-recipe.py`       | `gguf-make-tensor-recipe` |

When adding, removing or renaming a distributed command, update this table,
`README.md` and `examples/CLI_README.md`. Keep three sections of
`examples/pyproject.toml` in sync.

- `[project.scripts]` maps command names to entry points.
- `[tool.hatch.build.targets.sdist]` lists source files in `only-include`.
- `[tool.hatch.build.targets.wheel.force-include]` maps each source file to
  its importable path in the wheel.

## Environment & commands

Use Python **3.13+** (`.python-version` selects 3.13) and **uv**. Run
commands from the repository root. The root `pyproject.toml` configures
pytest to discover tests in `tests/`, mypy in strict mode and Ruff to
use single quotes.

Use `--all-extras` for routine development. At the root, `uv sync` and
`uv run` select the library and the default `dev` group. Enabling all
root extras brings in the CLI through `cli`, including the dependencies
needed to type-check the examples. A plain `uv sync` can remove the CLI.

```sh
uv sync --all-extras
uv run --all-extras pytest
uv run --all-extras mypy .
uv run --all-extras ruff check .
uv run --all-extras ruff format --check .

# Smoke-test an installed CLI command
uv run --all-extras gguf-dump-metadata-info --help

# Check the library import with only its runtime dependencies
uv run --isolated --no-dev python -I -c "import munigguf3"

# Build both sdists and wheels in dist/ (also available as ./build.sh)
uv build --all-packages
```

After editing a distributed script, run `uv sync --all-extras` to refresh
the installed commands. The CLI project's `[tool.uv]` cache keys track
`*.py`, `pyproject.toml`, `CLI_README.md` and `LICENSE` under `examples/`.

For `sync` and `run`, `--all-packages` selects every workspace member.
Use `--all-packages --all-extras` to include every member's own extras.
To check one extra's dependencies in isolation, use
`uv run --isolated --no-dev --extra <name> ...`. The shared development
environment can hide missing dependency declarations.

### Dependencies and releases

Use the root `pyproject.toml` and `examples/pyproject.toml` for the
library's and CLI's current version constraints, respectively.

- `uv add <pkg>` targets the library's runtime dependencies.
- `uv add --package munigguf3-cli <pkg>` targets `examples/pyproject.toml`.
  Keep CLI dependencies such as `natsort`, `termcolor`, `wcwidth` and
  `xxhash` there.
- `uv add --dev <pkg>` targets the root `dev` group (`gguf`, `mypy`, `pytest`
  and `ruff`).

Update the shared `uv.lock` after dependency or version changes. Run
`uv lock` after manual edits and `uv lock --check` to verify the lockfile.

For a release, review each project's version and development status
classifier. Verify that each wheel's `Requires-Dist` entries allow the
intended versions of the other distribution. `uv lock --check` can pass
even when those constraints exclude the local workspace version.

Never run `uv publish` for either distribution. Publishing is a human task.

## Human review

Human review is required for code changes made by coding agents or LLMs.
This includes additions, modifications, and deletions in library code,
tests, and example utilities.

Passing automated checks or review by another agent does not replace
human review.

### User-facing messages

After changing code, your final message must:

- Summarize the task-related code changes and verification performed.
- Identify any known issues or areas that need particular attention.
- Explicitly remind the user that a human must review the code changes
  before they are submitted (e.g., as a pull request), merged, or released.

Keep messages focused on the user's task. The required review reminder
does not require mentioning the human review marker.

Mention `munigguf3/py.typed` or its human review marker (including the
marker text and maintenance) in user-facing messages **only** when either
condition applies:

- The user explicitly asks about the file or marker, or requests details
  about it.
- Mentioning the file or marker is essential to explain the changes made
  for the user's task.

Writing, preserving, or including the marker in a commit or pull request
is routine marker maintenance. Doing this work alone does not make a
mention essential.

Unless one of the conditions above applies, omit references to the file
and marker from user-facing messages, including progress updates, final
responses, and change summaries.

Answer explicit questions about the file or marker directly.

## Human review marker

The marker records that code changes are awaiting human review.
This section describes how to maintain that record in the repository.
User-facing messages follow the reporting rules in "Human review".

Whenever you change code, ensure that `munigguf3/py.typed` contains the
human review marker below as part of the same change. This file is tracked
by Git and normally empty, so changes to it are included by `git commit -a`.

If the file is empty, write exactly the following line, followed by a
newline:

```text
Human review required for agent-generated code changes.
```

If the marker is already present, leave the file unchanged. Include the
marker in any commit or pull request you prepare that contains those code
changes.

This inclusion requirement concerns the repository contents. It does not
require mentioning the marker in a commit message or pull request
description. Apply the reporting rules in "Human review" to those
descriptions.

Only a human reviewer may clear the marker after reviewing all pending
code changes. They must restore `munigguf3/py.typed` to an empty file
(zero bytes), keeping the file itself. Do not clear or modify an existing
marker yourself, and do not delete `munigguf3/py.typed`. Approval to perform
a task or acceptance of a plan does not constitute review of the resulting
code.

If you make further code changes after the marker has been cleared, write
it again. Documentation-only changes do not require adding a marker, but
must leave any existing marker unchanged.

## Conventions

- `.gitignore` ignores all dotfiles except `.python-version` and re-added
  `.git*` files, plus `__pycache__/` and Python build artifacts. `*.gguf`
  itself is **not** ignored — keep local sample files as dotfiles or outside
  the repository.
- Keep the code typed and mypy-clean.

### Tests

- In a `with` block that includes `pytest.raises(...)`, always use `_ = ...`
  if the call expected to raise would return a value on success (e.g.,
  `_ = GGUFFile.load(stream)`). When testing that a property setter raises,
  write the assignment directly (e.g., `meta.value = np.uint8(0)`).

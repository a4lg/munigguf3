"""Write real GGUF files with gguf and verify their metadata with munigguf3."""

from collections.abc import Callable, Mapping
from contextlib import closing
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from gguf import GGUFWriter
from numpy.typing import NDArray

from munigguf3.munigguf3 import (
    Data,
    GGUFFile,
    GGUFMetadataValue,
    GGUFMetadataValueType,
    GGUFTensor,
)

type Expected = str | list[str] | np.generic | NDArray[np.generic]
type MetadataCase = tuple[Callable[[GGUFWriter, Any], None], Expected]


def write_gguf(writer: GGUFWriter) -> None:
    with closing(writer):
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()


def tensor_bytes(tensor: GGUFTensor) -> bytes:
    output = BytesIO()
    tensor.serialize_data(output)
    return output.getvalue()


def assert_metadata(
    metadata: Mapping[str, GGUFMetadataValue], expected: Mapping[str, Expected]
) -> None:
    assert metadata.keys() == expected.keys()
    for key, value in expected.items():
        field = metadata[key]
        length = len(value) if isinstance(value, (list, np.ndarray)) else None
        tag = (
            GGUFMetadataValueType.STRING
            if isinstance(value, (str, list))
            else Data.get_metadata_tag_from_numpy(value.dtype)
        )
        assert field.typetag == (length is not None, tag), key
        assert field.length == length, key
        if isinstance(value, (str, list)):
            assert field.value == value, key
        else:
            np.testing.assert_array_equal(field.value, value, strict=True, err_msg=key)


def check_written_metadata(
    writer: GGUFWriter, expected: Mapping[str, Expected]
) -> None:
    """Also check the architecture field added by GGUFWriter.__init__."""
    write_gguf(writer)
    assert writer.path is not None
    with GGUFFile.load(writer.path) as model:
        assert not model.tensors
        assert_metadata(
            model.metadata, {'general.architecture': writer.arch, **expected}
        )


def check_metadata(
    tmp_path: Path,
    prefix: str,
    cases: Mapping[str, MetadataCase],
    *,
    arch: str = 'llama',
) -> None:
    """Write one group of single-argument setters and check every prefixed key."""
    writer = GGUFWriter(tmp_path / 'metadata.gguf', arch=arch)
    expected = {}
    for key, (setter, value) in cases.items():
        # The writer expects ordinary Python scalars and sequences.
        setter(writer, value if isinstance(value, (str, list)) else value.tolist())
        expected[prefix + key] = value
    check_written_metadata(writer, expected)

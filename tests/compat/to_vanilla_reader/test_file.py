"""Inspect the file header and tensor layout through GGUFReader."""

import io
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pytest
from gguf import GGUF_DEFAULT_ALIGNMENT, GGUFEndian, GGUFReader, GGUFValueType

from munigguf3 import (
    BytesBackedGGUFTensor,
    CallbackBasedGGUFTensor,
    GGMLQuantizationType,
    GGUFFile,
    GGUFMetadataValue,
    GGUFTensorInfo,
    NumPyBackedGGUFTensor,
)


def test_empty_file(tmp_path: Path) -> None:
    path = tmp_path / 'empty.gguf'
    GGUFFile().save(path)

    reader = GGUFReader(path)
    assert reader.endianess == GGUFEndian.LITTLE
    assert reader.fields['GGUF.version'].contents() == 3
    assert reader.fields['GGUF.kv_count'].contents() == 0
    assert reader.fields['GGUF.tensor_count'].contents() == 0
    assert reader.tensors == []
    assert reader.alignment == GGUF_DEFAULT_ALIGNMENT
    assert reader.data_offset == path.stat().st_size


@pytest.mark.parametrize('output', ['path', 'file', 'buffer'])
@pytest.mark.parametrize(
    'alignment, offsets',
    [
        # The three tensor starts and the file end, relative to reader.data_offset.
        (None, [0, 64, 96, 128]),
        (8, [0, 40, 64, 80]),
        (128, [0, 128, 256, 384]),
    ],
)
def test_mixed_tensors(
    tmp_path: Path, output: str, alignment: int | None, offsets: list[int]
) -> None:
    model = GGUFFile()
    model.metadata['general.architecture'] = GGUFMetadataValue('llama')
    if alignment is not None:
        model.metadata['general.alignment'] = GGUFMetadataValue(np.uint32(alignment))

    # The payloads occupy 36, 18 and 12 bytes before padding.
    bias = np.arange(9, dtype='<f4')
    packed = bytes(range(18))
    indices = np.arange(-6, 6, dtype=np.int8).reshape(2, 2, 3)

    def write_indices(writer: BinaryIO) -> None:
        writer.write(indices.tobytes())

    model.tensors['output.bias'] = NumPyBackedGGUFTensor(
        GGUFTensorInfo(GGMLQuantizationType.F32, shape=[9]), bias
    )
    model.tensors['token_embd.weight'] = BytesBackedGGUFTensor(
        GGUFTensorInfo(GGMLQuantizationType.Q4_0, shape=[1, 32]), packed
    )
    model.tensors['indices'] = CallbackBasedGGUFTensor(
        write_indices, GGUFTensorInfo(GGMLQuantizationType.I8, shape=[2, 2, 3])
    )
    path = tmp_path / 'mixed.gguf'
    if output == 'path':
        model.save(path)
    elif output == 'file':
        with path.open('wb') as stream:
            model.save(stream)
    else:
        # GGUFReader needs a file to memory-map.
        buffer = io.BytesIO()
        model.save(buffer)
        path.write_bytes(buffer.getvalue())

    reader = GGUFReader(path)
    assert reader.fields['GGUF.tensor_count'].contents() == 3
    assert reader.fields['GGUF.kv_count'].contents() == (2 if alignment is None else 3)
    assert reader.fields['general.quantization_version'].contents() == 2
    assert reader.fields['general.architecture'].contents() == 'llama'
    if alignment is None:
        assert 'general.alignment' not in reader.fields
    else:
        assert reader.fields['general.alignment'].types == [GGUFValueType.UINT32]
    assert reader.alignment == (alignment or GGUF_DEFAULT_ALIGNMENT)
    assert reader.data_offset % reader.alignment == 0

    assert [tensor.name for tensor in reader.tensors] == list(model.tensors)
    boundaries = [tensor.data_offset for tensor in reader.tensors]
    boundaries.append(path.stat().st_size)
    assert [pos - reader.data_offset for pos in boundaries] == offsets
    np.testing.assert_array_equal(reader.tensors[0].data, bias, strict=True)
    assert reader.tensors[1].data.tobytes() == packed
    np.testing.assert_array_equal(reader.tensors[2].data, indices, strict=True)

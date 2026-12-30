"""Read GGUFWriter's tensor descriptors and payloads with munigguf3."""

from contextlib import closing
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from gguf import (
    GGML_QUANT_SIZES,
    GGML_QUANT_VERSION,
    GGUF_DEFAULT_ALIGNMENT,
    GGUFWriter,
)
from gguf import GGMLQuantizationType as OrigGGMLQuantizationType
from numpy.typing import NDArray

from munigguf3 import GGMLQuantizationType, GGUFFile, NumPyMemMappedGGUFFileLoader

from ..tensor_types import RAW_QUANT_TYPES
from .helpers import tensor_bytes, write_gguf


@pytest.mark.parametrize('use_temp_file', [False, True])
@pytest.mark.parametrize('alignment', [None, 128])
def test_add_tensor(tmp_path: Path, use_temp_file: bool, alignment: int | None) -> None:
    path = tmp_path / 'mixed.gguf'
    writer = GGUFWriter(path, 'llama', use_temp_file=use_temp_file)
    if alignment is not None:
        writer.add_custom_alignment(alignment)
    tensors: dict[GGMLQuantizationType, NDArray[np.generic]] = {
        GGMLQuantizationType.F16: np.array([-1.5, 0.25], dtype=np.float16),
        GGMLQuantizationType.F32: np.arange(24, dtype=np.float32).reshape(1, 2, 3, 4),
        GGMLQuantizationType.F64: np.array([1 / 3, -1e30], dtype=np.float64),
        GGMLQuantizationType.I8: np.arange(-6, 6, dtype=np.int8).reshape(2, 2, 3),
        GGMLQuantizationType.I16: np.array([-1234, 5678], dtype=np.int16),
        GGMLQuantizationType.I32: np.arange(6, dtype=np.int32).reshape(2, 3),
        GGMLQuantizationType.I64: np.array([-(2**45), 2**55 + 1], dtype=np.int64),
    }
    for kind, data in tensors.items():
        writer.add_tensor(kind.name, data)
    parameter_count, *_ = writer.get_total_parameter_count()
    write_gguf(writer)

    align = alignment or GGUF_DEFAULT_ALIGNMENT
    with GGUFFile.load(path) as gguf:
        assert list(gguf.tensors) == [kind.name for kind in tensors]
        assert sum(t.num_elements for t in gguf.tensors.values()) == parameter_count
        assert gguf.alignment == align
        assert gguf.orig_tensor_data_offset % align == 0
        assert not gguf.orig_file_has_unused_data
        offset = 0
        for kind, data in tensors.items():
            tensor = gguf.tensors[kind.name]
            assert tensor.tensor_type is kind
            assert tensor.shape == list(data.shape)
            assert tensor.size == data.nbytes
            assert tensor.offset == offset
            assert tensor.file_offset == gguf.orig_tensor_data_offset + offset
            expected = data.astype(data.dtype.newbyteorder('<')).tobytes()
            assert tensor_bytes(tensor) == expected
            offset += GGUFWriter.ggml_pad(data.nbytes, align)
        assert gguf.orig_tensor_data_offset + offset == path.stat().st_size


@pytest.mark.parametrize('raw_type', RAW_QUANT_TYPES, ids=lambda q: q.name)
def test_add_raw_tensor(tmp_path: Path, raw_type: OrigGGMLQuantizationType) -> None:
    path = tmp_path / 'raw.gguf'
    writer = GGUFWriter(path, 'llama')
    writer.add_quantization_version(GGML_QUANT_VERSION)
    # The writer accepts a byte shape. The GGUF descriptor counts elements.
    block_size, block_bytes = GGML_QUANT_SIZES[raw_type]
    data = np.arange(3 * 2 * block_bytes, dtype=np.uint8)
    writer.add_tensor(
        'weight', data, raw_shape=(3, 2 * block_bytes), raw_dtype=raw_type
    )
    write_gguf(writer)

    with GGUFFile.load(path, loader=NumPyMemMappedGGUFFileLoader) as gguf:
        tensor = gguf.tensors['weight']
        assert tensor.tensor_type is GGMLQuantizationType[raw_type.name]
        assert tensor.shape == [3, 2 * block_size]
        assert tensor.num_elements == 3 * 2 * block_size
        assert tensor.size == data.nbytes
        assert tensor_bytes(tensor) == data.tobytes()


def test_write_tensor_data(tmp_path: Path) -> None:
    path = tmp_path / 'incremental.gguf'
    weights = np.arange(15, dtype=np.float32).reshape(3, 5)
    bias = np.array([-1, 2, 3], dtype=np.int16)
    tensors: dict[str, NDArray[np.generic]] = {
        'weight': weights,
        'empty': np.empty((0, 5), dtype=np.float16),
        'bias': bias,
    }
    with closing(GGUFWriter(None, 'llama')) as writer:
        for name, data in tensors.items():
            writer.add_tensor_info(name, data.shape, data.dtype, data.nbytes)
        writer.write_header_to_file(path)
        writer.write_kv_data_to_file()
        writer.write_ti_data_to_file()  # ti_data: tensor info data
        for data in tensors.values():
            writer.write_tensor_data(data)

    with GGUFFile.load(path, actualize_tensors=False) as info:
        assert not info.tensor_actualized
        assert info.tensor_metadata['weight'].shape == [3, 5]
        # An empty tensor shares its offset with the following payload.
        assert info.tensor_metadata['empty'].shape == [0, 5]
        assert info.tensor_metadata['empty'].offset == 64
        assert info.tensor_metadata['bias'].offset == 64
        with pytest.raises(ValueError, match='tensor data not actualized'):
            _ = info.tensors

    with GGUFFile.load(BytesIO(path.read_bytes())) as gguf:
        # Access in reverse order to exercise lazy seeking on the stream.
        assert tensor_bytes(gguf.tensors['bias']) == bias.astype('<i2').tobytes()
        assert tensor_bytes(gguf.tensors['empty']) == b''
        assert tensor_bytes(gguf.tensors['weight']) == weights.astype('<f4').tobytes()


def test_rejected_tensor_additions(tmp_path: Path) -> None:
    path = tmp_path / 'rejected.gguf'
    writer = GGUFWriter(path, 'llama')
    writer.add_tensor('weight', np.array([1, 2], dtype=np.int8))
    with pytest.raises(ValueError, match='Duplicated tensor name'):
        writer.add_tensor('weight', np.array([3], dtype=np.int8))
    with pytest.raises(ValueError, match='supported'):
        writer.add_tensor('invalid', np.array([1j], dtype=np.complex64))
    write_gguf(writer)

    with GGUFFile.load(path) as gguf:
        assert list(gguf.tensors) == ['weight']
        assert tensor_bytes(gguf.tensors['weight']) == b'\x01\x02'


@pytest.mark.parametrize(
    'name, shape, raw_type, error',
    [
        ('x' * 65, (1,), None, 'string is too long'),
        ('weight', (1, 1, 1, 1, 1), None, 'too many dimensions'),
        ('weight', (31,), OrigGGMLQuantizationType.Q4_0, 'invalid for Q4_0'),
    ],
)
def test_invalid_tensor_info(
    tmp_path: Path,
    name: str,
    shape: tuple[int, ...],
    raw_type: OrigGGMLQuantizationType | None,
    error: str,
) -> None:
    path = tmp_path / 'invalid.gguf'
    writer = GGUFWriter(path, 'llama')
    writer.add_tensor(name, np.zeros(shape, dtype=np.int8), raw_dtype=raw_type)
    write_gguf(writer)
    with path.open('rb') as stream, pytest.raises(ValueError, match=error):
        _ = GGUFFile.load(stream)


@pytest.mark.parametrize('actualize', [True, False])
def test_truncated_tensor(tmp_path: Path, actualize: bool) -> None:
    path = tmp_path / 'truncated.gguf'
    writer = GGUFWriter(path, 'llama')
    # A full alignment unit ensures that the last byte belongs to the tensor.
    writer.add_tensor('weight', np.arange(GGUF_DEFAULT_ALIGNMENT, dtype=np.int8))
    write_gguf(writer)
    with (
        BytesIO(path.read_bytes()[:-1]) as stream,
        pytest.raises(ValueError, match='weight: end of tensor exceeds the file size'),
    ):
        _ = GGUFFile.load(stream, actualize_tensors=actualize)

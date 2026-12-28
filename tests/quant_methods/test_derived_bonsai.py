"""Test the Bonsai example and its vanilla property delegation."""

# Largely implemented by Codex (GPT-6.1 Sol).

import io
import pickle
from typing import assert_type

import pytest

from munigguf3 import (
    BytesBackedGGUFTensor,
    GGMLQuantizationType,
    GGUFFile,
    GGUFTensorInfo,
)
from munigguf3.forks.bonsai import PrismMLQuantizationType

from ..stream import PreservedStreamPosition


@pytest.mark.parametrize('quant', GGMLQuantizationType)
def test_vanilla_properties(quant: GGMLQuantizationType) -> None:
    bonsai = PrismMLQuantizationType[quant.name]
    assert type(bonsai) is PrismMLQuantizationType
    assert bonsai.is_vanilla
    assert bonsai.is_quantized == quant.is_quantized
    assert bonsai.block_size == quant.block_size
    assert bonsai.bytes_per_block == quant.bytes_per_block
    assert bonsai.additional_bytes_per_row == quant.additional_bytes_per_row
    assert bonsai.interleaved_rows == quant.interleaved_rows
    assert bonsai.additional_bytes_per_tensor == quant.additional_bytes_per_tensor
    assert bonsai.bits_per_weight == quant.bits_per_weight
    assert bonsai.bytes_per_block_matrix == quant.bytes_per_block_matrix
    shape = [quant.interleaved_rows, quant.block_size]
    assert bonsai.get_tensor_size(shape) == quant.get_tensor_size(shape)


@pytest.mark.parametrize(
    'quant, value',
    [
        # Note:
        # Here, we use PrismMLQuantizationType.NAME (not mypy-clean but
        # available as usual enums) instead of PrismMLQuantizationType['NAME'].
        # mypy does not check parameter types inside `pytest.mark.parametrize`.
        (PrismMLQuantizationType.PQ2_0, 142),
        (PrismMLQuantizationType.PQ1_0, 144),
        (PrismMLQuantizationType.PQ2_0M, 145),
    ],
)
def test_fork_properties(quant: PrismMLQuantizationType, value: int) -> None:
    assert quant.value == value
    assert not quant.is_vanilla
    assert quant.is_quantized
    assert quant.block_size == 64 if quant == PrismMLQuantizationType['PQ1_0'] else 128
    assert quant.additional_bytes_per_row == 0
    assert quant.interleaved_rows == 1
    assert quant.additional_bytes_per_tensor == 0


def test_bytes_per_block() -> None:
    assert PrismMLQuantizationType['PQ2_0'].bytes_per_block == 34


def test_members_and_serialization() -> None:
    assert list(PrismMLQuantizationType.__members__) == [
        'PQ2_0',
        'PQ1_0',
        'PQ2_0M',
        *GGMLQuantizationType.__members__,
    ]
    for quant in PrismMLQuantizationType:
        assert PrismMLQuantizationType(quant.value) is quant
        assert pickle.loads(pickle.dumps(quant)) is quant


def test_gguf_roundtrip_and_typing() -> None:
    gguf = GGUFFile[PrismMLQuantizationType]()
    quant = PrismMLQuantizationType['PQ2_0']
    assert_type(quant, PrismMLQuantizationType)
    assert_type(quant.is_vanilla, bool)
    gguf.tensors['test'] = BytesBackedGGUFTensor(
        GGUFTensorInfo(quant, shape=[128]), b'\0' * 34
    )
    with PreservedStreamPosition(stream := io.BytesIO()):
        gguf.save(stream)
    loaded = GGUFFile.load(stream, quant_method=PrismMLQuantizationType)
    assert_type(loaded, GGUFFile[PrismMLQuantizationType])
    assert loaded.tensors['test'].tensor_type is quant
    assert not loaded.tensors['test'].tensor_type.is_vanilla
    assert loaded.tensors['test'].size == 34
    assert loaded.tensors['test'].shape == [128]
    saved = io.BytesIO()
    loaded.save(saved)
    assert saved.getvalue() == stream.getvalue()

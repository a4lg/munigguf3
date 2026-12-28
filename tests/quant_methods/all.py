"""Represents all quantization types to be tested."""

from munigguf3 import GGMLQuantizationType, GGMLQuantizationTypeBase
from munigguf3.forks.bonsai import PrismMLQuantizationType
from munigguf3.forks.ik_llama import IkLlamaQuantizationType
from munigguf3.forks.rocmfpx import ROCmFPXQuantizationType

ALL_QUANT_TYPES: list[GGMLQuantizationTypeBase] = [
    *GGMLQuantizationType,
    *IkLlamaQuantizationType,
    *PrismMLQuantizationType,
    *ROCmFPXQuantizationType,
]

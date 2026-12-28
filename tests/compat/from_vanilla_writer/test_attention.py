"""Attention, per-layer settings and rotary position embeddings."""

from pathlib import Path

import numpy as np
from gguf import GGUFWriter as W
from gguf import RopeScalingType

from .helpers import check_metadata, check_written_metadata


def test_attention_dimensions(tmp_path: Path) -> None:
    check_metadata(
        tmp_path,
        'llama.attention.',
        {
            'head_count': (W.add_head_count, np.uint32(32)),
            'head_count_kv': (W.add_head_count_kv, np.uint32(8)),
            'key_length': (W.add_key_length, np.uint32(128)),
            'value_length': (W.add_value_length, np.uint32(64)),
            'key_length_mla': (W.add_key_length_mla, np.uint32(192)),
            'value_length_mla': (W.add_value_length_mla, np.uint32(96)),
            'key_length_swa': (W.add_key_length_swa, np.uint32(160)),
            'value_length_swa': (W.add_value_length_swa, np.uint32(80)),
            'indexer.head_count': (W.add_indexer_head_count, np.uint32(16)),
            'indexer.key_length': (W.add_indexer_key_length, np.uint32(256)),
            'indexer.top_k': (W.add_indexer_top_k, np.uint32(2048)),
            'shared_kv_layers': (W.add_shared_kv_layers, np.uint32(2)),
            'sliding_window': (W.add_sliding_window, np.uint32(4096)),
            'sliding_window_pattern': (W.add_sliding_window_pattern, np.uint32(4)),
            'relative_buckets_count': (
                W.add_relative_attn_buckets_count,
                np.uint32(48),
            ),
        },
    )


def test_per_layer_parameters(tmp_path: Path) -> None:
    # Integer arrays use INT32 even when the scalar form uses UINT32.
    check_metadata(
        tmp_path,
        'llama.',
        {
            'feed_forward_length': (
                W.add_feed_forward_length,
                np.array([2048, 4096, 3072], np.int32),
            ),
            'attention.head_count': (W.add_head_count, np.array([8, 16, 8], np.int32)),
            'attention.head_count_kv': (
                W.add_head_count_kv,
                np.array([4, 8, 2], np.int32),
            ),
            'attention.sliding_window_pattern': (
                W.add_sliding_window_pattern,
                np.array([True, False, True], np.bool_),
            ),
        },
    )


def test_attention_normalization_and_scaling(tmp_path: Path) -> None:
    check_metadata(
        tmp_path,
        'llama.attention.',
        {
            'causal': (W.add_causal_attention, np.bool_(False)),
            'max_alibi_bias': (W.add_max_alibi_bias, np.float32(8.0)),
            'clamp_kqv': (W.add_clamp_kqv, np.float32(3.5)),
            'layer_norm_epsilon': (W.add_layer_norm_eps, np.float32(1e-6)),
            'layer_norm_rms_epsilon': (W.add_layer_norm_rms_eps, np.float32(1e-5)),
            'group_norm_epsilon': (W.add_group_norm_eps, np.float32(1e-4)),
            'group_norm_groups': (W.add_group_norm_groups, np.uint32(16)),
            'scale': (W.add_attention_scale, np.float32(0.125)),
            'output_scale': (W.add_attn_output_scale, np.float32(0.75)),
            'temperature_length': (W.add_attn_temperature_length, np.uint32(8192)),
            'temperature_scale': (W.add_attn_temperature_scale, np.float32(1.25)),
        },
    )


def test_lora_ranks(tmp_path: Path) -> None:
    check_metadata(
        tmp_path,
        'llama.attention.',
        {
            'q_lora_rank': (W.add_q_lora_rank, np.uint32(1536)),
            'kv_lora_rank': (W.add_kv_lora_rank, np.uint32(512)),
            'decay_lora_rank': (W.add_decay_lora_rank, np.uint32(64)),
            'iclr_lora_rank': (W.add_iclr_lora_rank, np.uint32(32)),
            'value_residual_mix_lora_rank': (
                W.add_value_residual_mix_lora_rank,
                np.uint32(16),
            ),
            'gate_lora_rank': (W.add_gate_lora_rank, np.uint32(128)),
        },
    )


def test_rope(tmp_path: Path) -> None:
    check_metadata(
        tmp_path,
        'llama.rope.',
        {
            'dimension_count': (W.add_rope_dimension_count, np.uint32(128)),
            'dimension_count_swa': (W.add_rope_dimension_count_swa, np.uint32(64)),
            'dimension_sections': (
                W.add_rope_dimension_sections,
                np.array([16, 24, 24], np.int32),
            ),
            'freq_base': (W.add_rope_freq_base, np.float32(500000)),
            'freq_base_swa': (W.add_rope_freq_base_swa, np.float32(10000)),
            'scaling.factor': (W.add_rope_scaling_factor, np.float32(8)),
            'scaling.alpha': (W.add_rope_scaling_alpha, np.float32(1.5)),
            'scaling.attn_factor': (W.add_rope_scaling_attn_factors, np.float32(1.125)),
            'scaling.original_context_length': (
                W.add_rope_scaling_orig_ctx_len,
                np.uint32(8192),
            ),
            'scaling.finetuned': (W.add_rope_scaling_finetuned, np.bool_(True)),
            'scaling.yarn_log_multiplier': (
                W.add_rope_scaling_yarn_log_mul,
                np.float32(0.1),
            ),
            'scaling.yarn_ext_factor': (
                W.add_rope_scaling_yarn_ext_factor,
                np.float32(0.75),
            ),
            'scaling.yarn_attn_factor': (
                W.add_rope_scaling_yarn_attn_factor,
                np.float32(1.25),
            ),
            'scaling.yarn_beta_fast': (
                W.add_rope_scaling_yarn_beta_fast,
                np.float32(32),
            ),
            'scaling.yarn_beta_slow': (
                W.add_rope_scaling_yarn_beta_slow,
                np.float32(1),
            ),
        },
    )


def test_rope_scaling_type(tmp_path: Path) -> None:
    writer = W(tmp_path / 'rope.gguf', arch='llama')
    writer.add_rope_scaling_type(RopeScalingType.YARN)
    check_written_metadata(writer, {'llama.rope.scaling.type': 'yarn'})

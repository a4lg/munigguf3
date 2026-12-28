"""Model dimensions, experts, activations and architecture-specific metadata."""

from pathlib import Path

import numpy as np
from gguf import ExpertGatingFuncType, PoolingType
from gguf import GGUFWriter as W

from .helpers import check_metadata, check_written_metadata


def test_model_dimensions(tmp_path: Path) -> None:
    check_metadata(
        tmp_path,
        'llama.',
        {
            'tensor_data_layout': (W.add_tensor_data_layout, 'Meta AI original pth'),
            'vocab_size': (W.add_vocab_size, np.uint32(128256)),
            'context_length': (W.add_context_length, np.uint32(131072)),
            'embedding_length': (W.add_embedding_length, np.uint32(4096)),
            'embedding_length_out': (W.add_embedding_length_out, np.uint32(2048)),
            'features_length': (W.add_features_length, np.uint32(768)),
            'block_count': (W.add_block_count, np.uint32(32)),
            'leading_dense_block_count': (
                W.add_leading_dense_block_count,
                np.uint32(3),
            ),
            'full_attention_interval': (W.add_full_attention_interval, np.uint32(6)),
            'kda.head_dim': (W.add_kda_head_dim, np.uint32(512)),
            'shortconv.l_cache': (W.add_shortconv_l_cache, np.uint32(3)),
            'feed_forward_length': (W.add_feed_forward_length, np.uint32(11008)),
            'use_parallel_residual': (W.add_parallel_residual, np.bool_(True)),
            'decoder_start_token_id': (W.add_decoder_start_token_id, np.uint32(0)),
            'decoder_block_count': (W.add_decoder_block_count, np.uint32(12)),
            'embedding_length_per_layer_input': (
                W.add_embedding_length_per_layer_input,
                np.uint32(256),
            ),
            'altup.active_idx': (W.add_altup_active_idx, np.uint32(1)),
            'altup.num_inputs': (W.add_altup_num_inputs, np.uint32(4)),
            'nextn_predict_layers': (W.add_nextn_predict_layers, np.uint32(2)),
            'n_deepstack_layers': (W.add_num_deepstack_layers, np.uint32(5)),
        },
    )


def test_experts(tmp_path: Path) -> None:
    check_metadata(
        tmp_path,
        'llama.',
        {
            'expert_count': (W.add_expert_count, np.uint32(128)),
            'expert_used_count': (W.add_expert_used_count, np.uint32(6)),
            'expert_shared_count': (W.add_expert_shared_count, np.uint32(1)),
            'expert_group_count': (W.add_expert_group_count, np.uint32(8)),
            'expert_group_used_count': (W.add_expert_group_used_count, np.uint32(2)),
            'experts_per_group': (W.add_experts_per_group, np.uint32(16)),
            'expert_feed_forward_length': (
                W.add_expert_feed_forward_length,
                np.uint32(2048),
            ),
            'expert_shared_feed_forward_length': (
                W.add_expert_shared_feed_forward_length,
                np.uint32(4096),
            ),
            'expert_chunk_feed_forward_length': (
                W.add_expert_chunk_feed_forward_length,
                np.uint32(512),
            ),
            'expert_weights_scale': (W.add_expert_weights_scale, np.float32(2.5)),
            'expert_weights_norm': (W.add_expert_weights_norm, np.bool_(False)),
            'expert_group_scale': (W.add_expert_group_scale, np.float32(0.75)),
            'moe_every_n_layers': (W.add_moe_every_n_layers, np.uint32(3)),
            'moe_latent_size': (W.add_moe_latent_size, np.uint32(1024)),
            'interleave_moe_layer_step': (
                W.add_interleave_moe_layer_step,
                np.uint32(4),
            ),
        },
    )


def test_gating_pooling_and_dense_features(tmp_path: Path) -> None:
    writer = W(tmp_path / 'features.gguf', arch='llama')
    writer.add_expert_gating_func(ExpertGatingFuncType.SIGMOID)
    writer.add_pooling_type(PoolingType.LAST)
    writer.add_dense_features_dims('projection', 512, 64)
    check_written_metadata(
        writer,
        {
            'llama.expert_gating_func': np.uint32(2),
            'llama.pooling_type': np.uint32(3),
            'llama.projection_feat_in': np.uint32(512),
            'llama.projection_feat_out': np.uint32(64),
        },
    )


def test_scaling_and_activations(tmp_path: Path) -> None:
    check_metadata(
        tmp_path,
        '',
        {
            'llama.logit_scale': (W.add_logit_scale, np.float32(0.125)),
            'llama.attn_logit_softcapping': (
                W.add_attn_logit_softcapping,
                np.float32(50),
            ),
            'llama.router_logit_softcapping': (
                W.add_router_logit_softcapping,
                np.float32(25),
            ),
            'llama.final_logit_softcapping': (
                W.add_final_logit_softcapping,
                np.float32(30),
            ),
            'llama.swin_norm': (W.add_swin_norm, np.bool_(True)),
            'llama.residual_scale': (W.add_residual_scale, np.float32(0.5)),
            'llama.embedding_scale': (W.add_embedding_scale, np.float32(1.25)),
            'llama.activation_sparsity_scale': (
                W.add_activation_sparsity_scale,
                np.array([0.5, 0.1], np.float32),
            ),
            'llama.swiglu_clamp_exp': (
                W.add_swiglu_clamp_exp,
                np.array([4, 6], np.float32),
            ),
            'llama.swiglu_clamp_shexp': (
                W.add_swiglu_clamp_shexp,
                np.array([5, 7], np.float32),
            ),
            'xielu.alpha_p': (W.add_xielu_alpha_p, np.array([0.7, 0.8], np.float32)),
            'xielu.alpha_n': (W.add_xielu_alpha_n, np.array([0.6, 0.9], np.float32)),
            'xielu.beta': (W.add_xielu_beta, np.array([0.5, 0.25], np.float32)),
            'xielu.eps': (W.add_xielu_eps, np.array([-1e-6, -1e-5], np.float32)),
            'diffusion.shift_logits': (W.add_diffusion_shift_logits, np.bool_(False)),
        },
    )


def test_state_space_model(tmp_path: Path) -> None:
    check_metadata(
        tmp_path,
        'mamba.ssm.',
        {
            'conv_kernel': (W.add_ssm_conv_kernel, np.uint32(4)),
            'inner_size': (W.add_ssm_inner_size, np.uint32(4096)),
            'state_size': (W.add_ssm_state_size, np.uint32(128)),
            'time_step_rank': (W.add_ssm_time_step_rank, np.uint32(64)),
            'group_count': (W.add_ssm_group_count, np.uint32(8)),
            'dt_b_c_rms': (W.add_ssm_dt_b_c_rms, np.bool_(True)),
        },
        arch='mamba',
    )


def test_rwkv(tmp_path: Path) -> None:
    check_metadata(
        tmp_path,
        'rwkv6.',
        {
            'rescale_every_n_layers': (W.add_rescale_every_n_layers, np.uint32(6)),
            'time_mix_extra_dim': (W.add_time_mix_extra_dim, np.uint32(32)),
            'time_decay_extra_dim': (W.add_time_decay_extra_dim, np.uint32(64)),
            'wkv.head_size': (W.add_wkv_head_size, np.uint32(128)),
            'token_shift_count': (W.add_token_shift_count, np.uint32(2)),
        },
        arch='rwkv6',
    )

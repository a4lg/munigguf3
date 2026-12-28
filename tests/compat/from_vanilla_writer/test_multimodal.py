"""Vision and audio metadata written by GGUFWriter."""

from pathlib import Path

import numpy as np
from gguf import GGUFWriter as W

from .helpers import check_metadata


def test_vision_encoder(tmp_path: Path) -> None:
    check_metadata(
        tmp_path,
        'clip.',
        {
            'has_vision_encoder': (W.add_clip_has_vision_encoder, np.bool_(True)),
            'has_audio_encoder': (W.add_clip_has_audio_encoder, np.bool_(False)),
            'projector_type': (W.add_clip_projector_type, 'mlp'),
            'vision.projector_type': (
                W.add_clip_vision_projector_type,
                'qwen2vl_merger',
            ),
            'vision.projection_dim': (W.add_vision_projection_dim, np.uint32(4096)),
            'vision.patch_size': (W.add_vision_patch_size, np.uint32(14)),
            'vision.embedding_length': (W.add_vision_embedding_length, np.uint32(1024)),
            'vision.feed_forward_length': (
                W.add_vision_feed_forward_length,
                np.uint32(2816),
            ),
            'vision.block_count': (W.add_vision_block_count, np.uint32(24)),
            'vision.attention.head_count': (W.add_vision_head_count, np.uint32(16)),
            'vision.attention.layer_norm_epsilon': (
                W.add_vision_attention_layernorm_eps,
                np.float32(1e-6),
            ),
            'vision.spatial_merge_size': (
                W.add_vision_spatial_merge_size,
                np.uint32(2),
            ),
            'use_gelu': (W.add_vision_use_gelu, np.bool_(False)),
            'use_silu': (W.add_vision_use_silu, np.bool_(True)),
            'vision.projector.scale_factor': (
                W.add_vision_projector_scale_factor,
                np.uint32(4),
            ),
            'vision.sam.block_count': (W.add_vision_sam_layers_count, np.uint32(12)),
            'vision.sam.embedding_length': (
                W.add_vision_sam_embedding_length,
                np.uint32(768),
            ),
            'vision.sam.head_count': (W.add_vision_sam_head_count, np.uint32(8)),
        },
        arch='clip',
    )


def test_vision_preprocessing(tmp_path: Path) -> None:
    check_metadata(
        tmp_path,
        'clip.vision.',
        {
            'image_size': (W.add_vision_image_size, np.uint32(336)),
            'image_max_pixels': (W.add_vision_max_pixels, np.uint32(1048576)),
            'image_min_pixels': (W.add_vision_min_pixels, np.uint32(4096)),
            'preproc_max_tiles': (W.add_vision_preproc_max_tiles, np.uint32(12)),
            'preproc_min_tiles': (W.add_vision_preproc_min_tiles, np.uint32(1)),
            'preproc_image_size': (W.add_vision_preproc_image_size, np.uint32(448)),
            'image_mean': (
                W.add_vision_image_mean,
                np.array([0.485, 0.456, 0.406], np.float32),
            ),
            'image_std': (
                W.add_vision_image_std,
                np.array([0.229, 0.224, 0.225], np.float32),
            ),
        },
        arch='clip',
    )


def test_vision_attention(tmp_path: Path) -> None:
    check_metadata(
        tmp_path,
        'clip.vision.',
        {
            'window_size': (W.add_vision_window_size, np.uint32(112)),
            'n_wa_pattern': (W.add_vision_n_wa_pattern, np.uint32(4)),
            'wa_layer_indexes': (
                W.add_vision_wa_layer_indexes,
                np.array([2, 5, 9], np.int32),
            ),
            'is_deepstack_layers': (
                W.add_vision_is_deepstack_layers,
                np.array([False, True, False], np.bool_),
            ),
        },
        arch='clip',
    )


def test_audio_encoder(tmp_path: Path) -> None:
    check_metadata(
        tmp_path,
        'clip.audio.',
        {
            'projector_type': (W.add_clip_audio_projector_type, 'qwen2a'),
            'projection_dim': (W.add_audio_projection_dim, np.uint32(4096)),
            'embedding_length': (W.add_audio_embedding_length, np.uint32(1280)),
            'feed_forward_length': (W.add_audio_feed_forward_length, np.uint32(5120)),
            'block_count': (W.add_audio_block_count, np.uint32(32)),
            'attention.head_count': (W.add_audio_head_count, np.uint32(20)),
            'attention.layer_norm_epsilon': (
                W.add_audio_attention_layernorm_eps,
                np.float32(1e-5),
            ),
            'num_mel_bins': (W.add_audio_num_mel_bins, np.uint32(80)),
            'chunk_size': (W.add_audio_chunk_size, np.uint32(100)),
            'conv_kernel_size': (W.add_audio_conv_kernel_size, np.uint32(3)),
            'max_pos_emb': (W.add_audio_max_pos_emb, np.uint32(1500)),
            'projector.stack_factor': (W.add_audio_stack_factor, np.uint32(4)),
            'projector.window_size': (W.add_audio_projector_window_size, np.uint32(50)),
            'projector.downsample_rate': (
                W.add_audio_projector_downsample_rate,
                np.uint32(2),
            ),
            'projector.head_count': (W.add_audio_projector_head_count, np.uint32(8)),
        },
        arch='clip',
    )


def test_audio_decoder(tmp_path: Path) -> None:
    check_metadata(
        tmp_path,
        'wavtokenizer-dec.',
        {
            'posnet.embedding_length': (W.add_posnet_embedding_length, np.uint32(512)),
            'posnet.block_count': (W.add_posnet_block_count, np.uint32(6)),
            'convnext.embedding_length': (
                W.add_convnext_embedding_length,
                np.uint32(768),
            ),
            'convnext.block_count': (W.add_convnext_block_count, np.uint32(8)),
        },
        arch='wavtokenizer-dec',
    )

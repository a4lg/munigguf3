"""Tokenizer, special token, chat template and classifier metadata."""

from pathlib import Path

import numpy as np
from gguf import GGUFWriter as W
from gguf import TokenType

from .helpers import check_metadata, check_written_metadata


def test_vocabulary(tmp_path: Path) -> None:
    check_metadata(
        tmp_path,
        '',
        {
            'tokenizer.ggml.model': (W.add_tokenizer_model, 'gpt2'),
            'tokenizer.ggml.pre': (W.add_tokenizer_pre, 'llama-bpe'),
            'tokenizer.ggml.tokens': (W.add_token_list, ['<unk>', '', '▁雪', '🌏']),
            'tokenizer.ggml.merges': (W.add_token_merges, ['a b', '▁ 雪']),
            'tokenizer.ggml.token_type': (
                W.add_token_types,
                np.array([2, 3, 1, 1], np.int32),
            ),
            'tokenizer.ggml.token_type_count': (W.add_token_type_count, np.uint32(3)),
            'tokenizer.ggml.scores': (
                W.add_token_scores,
                np.array([0, 1, -2.5, -3.25], np.float32),
            ),
            'tokenizer.chat_template': (
                W.add_chat_template,
                '{{ messages[0].content }}',
            ),
            'llama.classifier.output_labels': (
                W.add_classifier_output_labels,
                ['負', '正'],
            ),
        },
    )


def test_binary_tokenizer_inputs(tmp_path: Path) -> None:
    writer = W(tmp_path / 'vocabulary.gguf', arch='llama')
    writer.add_token_list([b'<s>', '世界'.encode()])
    writer.add_token_merges([bytearray('世 界', 'utf-8')])
    writer.add_token_types([TokenType.CONTROL, TokenType.NORMAL])
    writer.add_precompiled_charsmap(b'\x00\x80\xff')
    check_written_metadata(
        writer,
        {
            'tokenizer.ggml.tokens': ['<s>', '世界'],
            'tokenizer.ggml.merges': ['世 界'],
            'tokenizer.ggml.token_type': np.array([3, 1], np.int32),
            'tokenizer.ggml.precompiled_charsmap': np.array([0, 128, 255], np.uint8),
        },
    )


def test_special_tokens(tmp_path: Path) -> None:
    check_metadata(
        tmp_path,
        'tokenizer.ggml.',
        {
            'unknown_token_id': (W.add_unk_token_id, np.uint32(0)),
            'bos_token_id': (W.add_bos_token_id, np.uint32(1)),
            'eos_token_id': (W.add_eos_token_id, np.uint32(2)),
            'padding_token_id': (W.add_pad_token_id, np.uint32(3)),
            # The spelling of this key is part of the upstream format.
            'seperator_token_id': (W.add_sep_token_id, np.uint32(4)),
            'mask_token_id': (W.add_mask_token_id, np.uint32(5)),
            'eot_token_id': (W.add_eot_token_id, np.uint32(6)),
            'eom_token_id': (W.add_eom_token_id, np.uint32(7)),
            'add_bos_token': (W.add_add_bos_token, np.bool_(True)),
            'add_eos_token': (W.add_add_eos_token, np.bool_(False)),
            'add_sep_token': (W.add_add_sep_token, np.bool_(True)),
            'add_space_prefix': (W.add_add_space_prefix, np.bool_(False)),
            'remove_extra_whitespaces': (
                W.add_remove_extra_whitespaces,
                np.bool_(True),
            ),
        },
    )


def test_named_chat_templates(tmp_path: Path) -> None:
    writer = W(tmp_path / 'chat.gguf', arch='llama')
    writer.add_chat_template(
        [
            {'name': 'default', 'template': '{{ messages }}'},
            {'name': 'tool-use', 'template': '{{ tools }}\n{{ messages }}'},
        ]
    )
    check_written_metadata(
        writer,
        {
            'tokenizer.chat_template': '{{ messages }}',
            'tokenizer.chat_templates': ['tool_use'],
            'tokenizer.chat_template.tool_use': '{{ tools }}\n{{ messages }}',
        },
    )

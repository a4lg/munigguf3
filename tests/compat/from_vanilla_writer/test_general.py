"""General, provenance and sampling metadata written by GGUFWriter."""

from pathlib import Path

import numpy as np
from gguf import GGUFWriter as W

from .helpers import Expected, check_metadata, check_written_metadata


def test_general(tmp_path: Path) -> None:
    check_metadata(
        tmp_path,
        'general.',
        {
            'type': (W.add_type, 'model'),
            'file_type': (W.add_file_type, np.uint32(15)),
            'quantization_version': (W.add_quantization_version, np.uint32(2)),
            'alignment': (W.add_custom_alignment, np.uint32(64)),
            'name': (W.add_name, '日本語モデル'),
            'author': (W.add_author, 'Example Author'),
            'version': (W.add_version, '1.2.3'),
            'organization': (W.add_organization, 'Example Lab'),
            'finetune': (W.add_finetune, 'Instruct'),
            'basename': (W.add_basename, 'Example'),
            'description': (W.add_description, '英語と日本語\nEnglish and Japanese'),
            'quantized_by': (W.add_quantized_by, 'Quantizer'),
            'size_label': (W.add_size_label, '8B'),
            'license': (W.add_license, 'mit'),
            'license.name': (W.add_license_name, 'MIT License'),
            'license.link': (W.add_license_link, 'https://example.org/license'),
            'tags': (W.add_tags, ['chat', '翻訳']),
            'languages': (W.add_languages, ['en', 'ja']),
        },
    )


def test_links(tmp_path: Path) -> None:
    check_metadata(
        tmp_path,
        'general.',
        {
            'url': (W.add_url, 'https://example.org/model'),
            'doi': (W.add_doi, '10.1234/model'),
            'uuid': (W.add_uuid, 'cd72d29c-078b-44cb-bd87-038c08ea652c'),
            'repo_url': (W.add_repo_url, 'https://example.org/model.git'),
            'source.url': (W.add_source_url, 'https://example.org/source'),
            'source.doi': (W.add_source_doi, '10.1234/source'),
            'source.uuid': (W.add_source_uuid, 'b5213cbd-97c7-46d9-9a3d-aabfbbd00e84'),
            'source.repo_url': (
                W.add_source_repo_url,
                'https://example.org/source.git',
            ),
        },
    )


def test_indexed_sources(tmp_path: Path) -> None:
    writer = W(tmp_path / 'sources.gguf', arch='llama')
    writer.add_base_model_count(2)
    writer.add_dataset_count(2)
    expected: dict[str, Expected] = {
        'general.base_model.count': np.uint32(2),
        'general.dataset.count': np.uint32(2),
    }
    fields = {
        'name': (writer.add_base_model_name, writer.add_dataset_name),
        'author': (writer.add_base_model_author, writer.add_dataset_author),
        'version': (writer.add_base_model_version, writer.add_dataset_version),
        'organization': (
            writer.add_base_model_organization,
            writer.add_dataset_organization,
        ),
        'description': (
            writer.add_base_model_description,
            writer.add_dataset_description,
        ),
        'url': (writer.add_base_model_url, writer.add_dataset_url),
        'doi': (writer.add_base_model_doi, writer.add_dataset_doi),
        'uuid': (writer.add_base_model_uuid, writer.add_dataset_uuid),
        'repo_url': (writer.add_base_model_repo_url, writer.add_dataset_repo_url),
    }
    for field, (add_model, add_dataset) in fields.items():
        for index in range(2):
            model_name = f'Model {index} {field}'
            dataset_name = f'Dataset {index} {field}'
            add_model(index, model_name)
            add_dataset(index, dataset_name)
            expected[f'general.base_model.{index}.{field}'] = model_name
            expected[f'general.dataset.{index}.{field}'] = dataset_name
    check_written_metadata(writer, expected)


def test_sampling(tmp_path: Path) -> None:
    check_metadata(
        tmp_path,
        'general.sampling.',
        {
            'sequence': (W.add_sampling_sequence, 'kfypmt'),
            'top_k': (W.add_sampling_top_k, np.int32(40)),
            'top_p': (W.add_sampling_top_p, np.float32(0.95)),
            'min_p': (W.add_sampling_min_p, np.float32(0.05)),
            'xtc_probability': (W.add_sampling_xtc_probability, np.float32(0.3)),
            'xtc_threshold': (W.add_sampling_xtc_threshold, np.float32(0.1)),
            'temp': (W.add_sampling_temp, np.float32(0.8)),
            'penalty_last_n': (W.add_sampling_penalty_last_n, np.int32(-1)),
            'penalty_repeat': (W.add_sampling_penalty_repeat, np.float32(1.1)),
            'mirostat': (W.add_sampling_mirostat, np.int32(2)),
            'mirostat_tau': (W.add_sampling_mirostat_tau, np.float32(5)),
            'mirostat_eta': (W.add_sampling_mirostat_eta, np.float32(0.125)),
        },
    )

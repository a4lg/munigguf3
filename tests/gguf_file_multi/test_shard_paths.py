"""
Test MultiGGUFFiles.get_subsequent_shards()
"""

import numpy as np

from munigguf3 import GGUFMetadataValue, MultiGGUFFiles


def test_shard_paths() -> None:
    NONSPLIT_METADATA: dict[str, GGUFMetadataValue] = {}
    # Note: test_metadata_parsing_kv_type.py checks that
    # "split.count" loaded from a GGUF file is always in UINT16.
    # Still, modifying the GGUFFile object can create an invalid metadata.
    INVALID_METADATA: dict[str, GGUFMetadataValue] = {
        'split.count': GGUFMetadataValue(np.float32(5.0)),
    }
    SPLIT_METADATA_0 = {
        'split.count': GGUFMetadataValue(np.uint16(0)),
    }
    SPLIT_METADATA_1 = {
        'split.count': GGUFMetadataValue(np.uint16(1)),
    }
    SPLIT_METADATA_5 = {
        'split.count': GGUFMetadataValue(np.uint16(5)),
    }
    METADATA_LIST: list[dict[str, GGUFMetadataValue]] = [
        NONSPLIT_METADATA,
        INVALID_METADATA,
        SPLIT_METADATA_0,
        SPLIT_METADATA_1,
        SPLIT_METADATA_5,
    ]

    # If the path does not match to the expected pattern, None is returned.
    for metadata in METADATA_LIST:
        assert MultiGGUFFiles.get_subsequent_shards(metadata, 'model.gguf') is None
        assert MultiGGUFFiles.get_subsequent_shards(metadata, 'path/model.gguf') is None

    # Invalid file name suffixes
    for suffix in [
        '00000-of-00000',  # split.count == 0 is invalid
        '00000-of-00001',  # shard number == 0 is invalid
        '00001-of-00000',  # split.count == 0 is invalid
        '00002-of-00005',  # non-first shard (get_subsequent_shards requires the first)
    ]:
        for metadata in METADATA_LIST:
            assert (
                MultiGGUFFiles.get_subsequent_shards(metadata, f'model-{suffix}.gguf')
                is None
            )
            assert (
                MultiGGUFFiles.get_subsequent_shards(
                    metadata, f'path/model-{suffix}.gguf'
                )
                is None
            )

    # 00001-of-00001 (filename only)
    # No remaining shards but not None
    FN = 'model-00001-of-00001.gguf'
    assert MultiGGUFFiles.get_subsequent_shards(SPLIT_METADATA_1, FN) == (1, [])
    for metadata in METADATA_LIST:
        if metadata != SPLIT_METADATA_1:
            assert MultiGGUFFiles.get_subsequent_shards(metadata, FN) is None

    # 00001-of-00001 (path)
    FN = 'path/model-00001-of-00001.gguf'
    assert MultiGGUFFiles.get_subsequent_shards(SPLIT_METADATA_1, FN) == (1, [])
    for metadata in METADATA_LIST:
        if metadata != SPLIT_METADATA_1:
            assert MultiGGUFFiles.get_subsequent_shards(metadata, FN) is None

    # 00001-of-00005 (filename only)
    # Returns remaining shards (2—5)
    FN = 'model-00001-of-00005.gguf'
    assert MultiGGUFFiles.get_subsequent_shards(SPLIT_METADATA_5, FN) == (
        5,
        [
            'model-00002-of-00005.gguf',
            'model-00003-of-00005.gguf',
            'model-00004-of-00005.gguf',
            'model-00005-of-00005.gguf',
        ],
    )
    for metadata in METADATA_LIST:
        if metadata != SPLIT_METADATA_5:
            assert MultiGGUFFiles.get_subsequent_shards(metadata, FN) is None

    # 00001-of-00005 (path)
    FN = 'path/model-00001-of-00005.gguf'
    assert MultiGGUFFiles.get_subsequent_shards(SPLIT_METADATA_5, FN) == (
        5,
        [
            'path/model-00002-of-00005.gguf',
            'path/model-00003-of-00005.gguf',
            'path/model-00004-of-00005.gguf',
            'path/model-00005-of-00005.gguf',
        ],
    )
    for metadata in METADATA_LIST:
        if metadata != SPLIT_METADATA_5:
            assert MultiGGUFFiles.get_subsequent_shards(metadata, FN) is None

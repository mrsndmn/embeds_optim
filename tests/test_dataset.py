"""
Tests for dataset loading (fineweb_edu_translated_ru).

These tests load the real dataset from HuggingFace. Run manually:

    PYTHONPATH=./src pytest tests/test_dataset.py -m manual -v
"""

import pytest

from my.data.dataset import build_my_dataset
from my.trainer.arguments import MyTrainingArguments


@pytest.mark.manual
def test_fineweb_edu_translated_ru_loads():
    """Load real fineweb_edu_translated_ru with 1 shard and small item limit."""
    args = MyTrainingArguments(
        output_dir="test_output",
        dataset="fineweb_edu_translated_ru",
        limit_dataset_shards=1,
        offset_dataset_shards=0,
        limit_dataset_items=10,
    )
    train_dataset = build_my_dataset(args)
    assert train_dataset is not None
    assert len(train_dataset) <= 10
    assert len(train_dataset) > 0
    # Check we get a row with expected structure (TransWebEdu typically has 'text' or similar)
    row = train_dataset[0]
    assert isinstance(row, dict)
    assert len(row) > 0

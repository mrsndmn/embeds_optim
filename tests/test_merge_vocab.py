"""
Tests for scripts/run_once/merge_vocab.py.

Covers:
  - Loading tokenizer from a merged checkpoint: padding works, eos/pad come from input model.
  - Merged checkpoint tokenizer has eos_token from input (e.g. <|end_of_text|>), not from ru_vocab.
  - _ensure_pad_token allows padding on tokenizers that have no pad token by default.
"""

from pathlib import Path

import pytest


# Checkpoint paths that should have a tokenizer with pad_token set (after merge_vocab fix)
MERGED_CHECKPOINT_PATHS = [
    "artifacts/experiments/original_models/Llama-3.2-ru-giga-1B/checkpoint-0",
    "artifacts/experiments/original_models/Llama-3.2-ru-tpro-1B/checkpoint-0",
]

# Llama EOS token; merge_vocab must preserve this from input model, not use ru_vocab's pad token
LLAMA_EOS_TOKEN = "<|end_of_text|>"


def _checkpoint_with_tokenizer_exists(path: str) -> bool:
    """Return True if path exists and contains tokenizer files."""
    p = Path(path)
    if not p.is_dir():
        return False
    return (p / "tokenizer.json").exists() or (p / "tokenizer_config.json").exists()


@pytest.mark.parametrize("checkpoint_path", MERGED_CHECKPOINT_PATHS)
def test_load_tokenizer_from_checkpoint_and_run_tokenization_with_padding(checkpoint_path: str):
    """Load tokenizer from a merged checkpoint and run tokenization with padding.

    Regression test: tokenizers saved by merge_vocab.py must have a pad token set
    so that callers can use padding=True without ValueError.
    """
    if not _checkpoint_with_tokenizer_exists(checkpoint_path):
        pytest.skip(f"Checkpoint not found or has no tokenizer: {checkpoint_path}")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(checkpoint_path, local_files_only=True)
    texts = ["Hello world", "Привет мир"]

    result = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=64,
        return_tensors="pt",
    )

    assert "input_ids" in result
    assert "attention_mask" in result
    assert result["input_ids"].shape[0] == 2
    assert result["attention_mask"].shape[0] == 2
    assert result["input_ids"].shape[1] == result["attention_mask"].shape[1]


@pytest.mark.parametrize("checkpoint_path", MERGED_CHECKPOINT_PATHS)
def test_merged_checkpoint_preserves_eos_token_from_input(checkpoint_path: str):
    """Merged tokenizer must keep eos_token from input model (e.g. <|end_of_text|>), not ru_vocab's pad."""
    if not _checkpoint_with_tokenizer_exists(checkpoint_path):
        pytest.skip(f"Checkpoint not found or has no tokenizer: {checkpoint_path}")

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(checkpoint_path, local_files_only=True)
    assert getattr(tokenizer, "eos_token", None) == LLAMA_EOS_TOKEN, (
        "merge_vocab must preserve eos_token from input model (Llama <|end_of_text|>), "
        "not from ru_vocab_model (e.g. <|finetune_right_pad_id|>)."
    )
    assert tokenizer.eos_token_id is not None


def test_ensure_pad_token_allows_padding():
    """_ensure_pad_token makes a tokenizer without pad_token support padding."""
    from transformers import AutoTokenizer

    from scripts.run_once.merge_vocab import _ensure_pad_token

    # Llama-style models typically have no pad_token by default
    tokenizer = AutoTokenizer.from_pretrained("unsloth/Llama-3.2-1B")
    if getattr(tokenizer, "pad_token", None) is not None:
        # If this model now has pad_token, clear it to simulate the broken case
        tokenizer.pad_token = None
        tokenizer.pad_token_id = None

    _ensure_pad_token(tokenizer)
    assert getattr(tokenizer, "pad_token", None) is not None

    result = tokenizer(
        ["short", "a longer sequence here"],
        padding=True,
        return_tensors="pt",
    )
    assert "input_ids" in result
    assert "attention_mask" in result
    assert result["input_ids"].shape[0] == 2

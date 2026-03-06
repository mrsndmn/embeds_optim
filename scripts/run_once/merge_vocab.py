"""
Merge Russian (Cyrillic) vocabulary into an existing LLM (default HF causal LMs only).

- Removes all tokens containing Cyrillic from the input model tokenizer.
- Inserts Cyrillic tokens from ru_vocab_model tokenizer (new IDs appended).
- Uses model.resize_token_embeddings(); new token rows are then re-initialized with --init_std.
- Saves merged_cyrillic_token_ids in model config.
"""

import argparse
import json
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerFast
from tokenizers import Tokenizer

# Cyrillic Unicode range (basic + extended)
CYRILLIC_PATTERN = re.compile(r"[\u0400-\u04FF]")

# Private Use Area: unique placeholder for removed token IDs so vocab has no holes
_PLACEHOLDER_PREFIX = "\uE000"
_PLACEHOLDER_SUFFIX = "\uE001"


def _placeholder_token_for_id(tid: int) -> str:
    """Unique token string for a removed ID so OrderedVocab has no holes."""
    return f"{_PLACEHOLDER_PREFIX}{tid}{_PLACEHOLDER_SUFFIX}"


def has_cyrillic(text: str) -> bool:
    """Return True if text contains any Cyrillic character."""
    return bool(CYRILLIC_PATTERN.search(text))


def get_input_cyrillic_ids(tokenizer) -> set[int]:
    """Token IDs in input tokenizer that decode to text containing Cyrillic.
    Uses decode() because vocab keys may be stored in a different encoding (e.g. Latin-1)."""
    vocab_size = len(tokenizer)
    return {tid for tid in range(vocab_size) if has_cyrillic(tokenizer.decode([tid]))}


def get_ru_cyrillic_tokens(tokenizer) -> list[tuple[str, int]]:
    """List of (decoded_token_str, original_id) for Cyrillic tokens in ru tokenizer, sorted by id.
    Uses decode() so token strings are proper Unicode for the merged vocab."""
    vocab_size = len(tokenizer)
    cyrillic = []
    for tid in range(vocab_size):
        decoded = tokenizer.decode([tid])
        if has_cyrillic(decoded):
            cyrillic.append((decoded, tid))
    return sorted(cyrillic, key=lambda x: x[1])


def init_new_token_embeddings(
    model, new_token_ids: list[int], init_std: float = 0.02
) -> None:
    """Re-initialize embedding rows for new token IDs with normal(0, init_std)."""
    if not new_token_ids:
        return
    ids_tensor = torch.tensor(new_token_ids, dtype=torch.long, device=model.device)
    with torch.no_grad():
        embed = model.get_input_embeddings()
        embed.weight[ids_tensor] = torch.randn(
            len(ids_tensor), embed.weight.shape[1],
            device=embed.weight.device, dtype=embed.weight.dtype
        ) * init_std
        lm_head = model.get_output_embeddings()
        if lm_head is not None:
            lm_head.weight[ids_tensor] = torch.randn(
                len(ids_tensor), lm_head.weight.shape[1],
                device=lm_head.weight.device, dtype=lm_head.weight.dtype
            ) * init_std


def build_merged_tokenizer_json(
    input_tokenizer,
    ru_tokenizer,
    new_id_start: int,
    ru_cyrillic: list[tuple[str, int]],
    input_cyrillic_ids: set[int],
):
    """
    Build tokenizer JSON: input with Cyrillic removed from vocab/merges, plus ru Cyrillic tokens/merges.
    Returns (json_dict, new_vocab_size, list of new Cyrillic token IDs).
    """
    backend = input_tokenizer.backend_tokenizer
    j = json.loads(backend.to_str())

    model = j.get("model", {})
    if "vocab" not in model:
        raise ValueError("Expected tokenizer model to have 'vocab'")
    vocab = model["vocab"]
    merges = model.get("merges", [])

    # Remove merges whose resulting token id is Cyrillic (result token = left + right in BPE)
    # Use unfiltered vocab to look up the merged token id
    def merge_produces_cyrillic(m):
        parts = m.strip().split() if isinstance(m, str) else list(m)
        merged_str = "".join(parts)
        tid = vocab.get(merged_str)
        return tid is not None and tid in input_cyrillic_ids

    merges = [m for m in merges if not merge_produces_cyrillic(m)]

    # Remove input token IDs that decode to Cyrillic (vocab keys may be mojibake)
    vocab = {t: i for t, i in vocab.items() if i not in input_cyrillic_ids}

    # Fill holes: add placeholder entries for removed IDs so OrderedVocab has no holes (avoids save warning)
    for tid in input_cyrillic_ids:
        vocab[_placeholder_token_for_id(tid)] = tid

    # Assign new IDs to ru Cyrillic tokens
    merged_cyrillic_ids = []
    for token_str, _ in ru_cyrillic:
        tid = new_id_start + len(merged_cyrillic_ids)
        vocab[token_str] = tid
        merged_cyrillic_ids.append(tid)

    # Add Cyrillic merges from ru tokenizer
    ru_backend = ru_tokenizer.backend_tokenizer
    ru_j = json.loads(ru_backend.to_str())
    ru_model = ru_j.get("model", {})
    ru_merges = ru_model.get("merges", [])
    for m in ru_merges:
        parts = m.strip().split() if isinstance(m, str) else list(m)
        if has_cyrillic("".join(parts)):
            merges.append(m)

    model["vocab"] = vocab
    model["merges"] = merges
    j["model"] = model

    new_vocab_size = new_id_start + len(merged_cyrillic_ids)
    return j, new_vocab_size, merged_cyrillic_ids


def main():
    parser = argparse.ArgumentParser(description="Merge Russian vocabulary into an LLM")
    parser.add_argument("--input_model", required=True, help="HuggingFace model path for the base model")
    parser.add_argument("--ru_vocab_model", required=True, help="HuggingFace model path for Russian vocabulary")
    parser.add_argument("--output_dir", required=True, help="Directory to save merged model and tokenizer")
    parser.add_argument(
        "--init_std",
        type=float,
        default=0.02,
        help="Std for normal init of new Cyrillic token embeddings (default: 0.02)",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading input model and tokenizer...")
    model = AutoModelForCausalLM.from_pretrained(
        args.input_model,
        torch_dtype=torch.bfloat16,
    )
    input_tokenizer = AutoTokenizer.from_pretrained(args.input_model)

    print("Loading ru_vocab tokenizer...")
    ru_tokenizer = AutoTokenizer.from_pretrained(args.ru_vocab_model, trust_remote_code=True)

    original_vocab_size = len(input_tokenizer)
    input_cyrillic_ids = get_input_cyrillic_ids(input_tokenizer)
    ru_cyrillic = get_ru_cyrillic_tokens(ru_tokenizer)

    # Only add ru Cyrillic tokens whose decoded string is not already in input (by decoded string)
    input_decoded = {input_tokenizer.decode([tid]) for tid in range(original_vocab_size)}
    ru_cyrillic = [(t, i) for t, i in ru_cyrillic if t not in input_decoded]

    new_id_start = original_vocab_size
    print(
        f"Original vocab size: {original_vocab_size}, removing {len(input_cyrillic_ids)} Cyrillic, adding {len(ru_cyrillic)} from ru_vocab"
    )

    j, new_vocab_size, merged_cyrillic_ids = build_merged_tokenizer_json(
        input_tokenizer, ru_tokenizer, new_id_start, ru_cyrillic, input_cyrillic_ids
    )

    # Reconstruct tokenizer from modified JSON
    tokenizer_json_str = json.dumps(j, ensure_ascii=False)
    new_backend = Tokenizer.from_str(tokenizer_json_str)
    merged_tokenizer = PreTrainedTokenizerFast(tokenizer_object=new_backend)
    merged_tokenizer.padding_side = input_tokenizer.padding_side
    if getattr(input_tokenizer, "pad_token", None) is not None:
        merged_tokenizer.pad_token = input_tokenizer.pad_token

    # Resize embeddings and lm_head via HF built-in, then explicitly init new token rows
    model.resize_token_embeddings(new_vocab_size, mean_resizing=False)
    init_new_token_embeddings(model, merged_cyrillic_ids, init_std=args.init_std)

    model.config.vocab_size = new_vocab_size
    model.config.merged_cyrillic_token_ids = merged_cyrillic_ids
    model.vocab_size = new_vocab_size

    print(f"Saving to {output_dir} (vocab_size={new_vocab_size}, {len(merged_cyrillic_ids)} new Cyrillic token IDs)")
    model.save_pretrained(output_dir)
    merged_tokenizer.save_pretrained(output_dir)


if __name__ == "__main__":
    main()

import argparse
import hashlib
import json
import os
import sys
from typing import List, Optional

from mls.manager.job.utils import get_in_progress_jobs, training_job_api_from_profile

from my.constants import BASELINE_MODELS


def random_reinit_embeddings_low_dim_ablation_128k_experiments() -> list[dict]:
    """Random reinit embeddings, low-dim ablation at ~128k token batch: Llama 1B, 8 GPU, 50k steps, seq_len=2048.

    Same setup as random_reinit_embeddings_low_dim_ablation_experiments() but with a ~128k token
    global batch size (64 sequences × 2048 tokens ≈ 131 072 tokens).

    With num_gpus=8, per_device_train_batch_size=4:
      gradient_accumulation_steps = 64 / (8 * 4) = 2 → total_batch_size = 4*8*2 = 64 sequences

    10 evenly-spaced checkpoints: save_steps = 50000 / 10 = 5000.

    Jobs:
      1–3, 5–6: embeddings_linear_projection_reinit, embedding_low_dim ∈ {128, 256, 512, 1024, 2048}, wd=0.1.
      4:        embeddings_reinit (no projection), wd=0.01 (default).

    Maps to Jobs 25-30 in experiment plan (Jobs 25-27: low_dim 128, 256, 512; Job 28: reinit-only; Jobs 29-30: low_dim 1024, 2048).
    """
    experiment_group = "random-reinit-embeddings-low-dim-ablation-128k"
    experiment_slug = "random_reinit_low_dim_ablation_128k"
    num_gpus = 8
    instance_type = "a100.8gpu"
    per_device_train_batch_size = 4   # recommended for 1B
    gradient_accumulation_steps = 2   # total_batch_size = 4*8*2 = 64 sequences × 2048 = ~131k tokens
    max_sequence_length = 2048
    max_steps = 50000
    warmup_steps = 1000
    save_steps = 5000                 # 10 checkpoints over 50k steps
    limit_dataset_items = 0           # no limit
    model_checkpoint = BASELINE_MODELS[0]  # Llama 1B
    model_slug = model_checkpoint.split("/")[-1]

    variants = [
        # (description_short, description, optimized_params, extra_args)
        (
            "ft_reinit_lp_emb_128",
            "random reinit embeds + low-dim projection (dim=128, 128k-tok-batch)",
            "embeddings_linear_projection_reinit",
            ["--embedding_low_dim 128", "--weight_decay 0.1"],
        ),
        (
            "ft_reinit_lp_emb_256",
            "random reinit embeds + low-dim projection (dim=256, 128k-tok-batch)",
            "embeddings_linear_projection_reinit",
            ["--embedding_low_dim 256", "--weight_decay 0.1"],
        ),
        (
            "ft_reinit_lp_emb_512",
            "random reinit embeds + low-dim projection (dim=512, 128k-tok-batch)",
            "embeddings_linear_projection_reinit",
            ["--embedding_low_dim 512", "--weight_decay 0.1"],
        ),
        (
            "ft_reinit_emb",
            "random reinit embeds only (no projection, 128k-tok-batch)",
            "embeddings_reinit",
            [],
        ),
        # DO NOT ADD 1024 AND 2048 ABLATIONS HERE!
    ]

    configs = []
    for description_short, description, optimized_params, extra_args in variants:
        args_parts = [
            f"--model_checkpoint {model_checkpoint}",
            f"--limit_dataset_items {limit_dataset_items}",
            f"--gradient_accumulation_steps {gradient_accumulation_steps}",
            f"--per_device_train_batch_size {per_device_train_batch_size}",
            f"--max_sequence_length {max_sequence_length}",
            f"--max_steps {max_steps}",
            f"--warmup_steps {warmup_steps}",
            f"--save_steps {save_steps}",
            f"--optimized_params {optimized_params}",
        ] + extra_args
        args_for_hash = " ".join(args_parts).strip()
        cmd_hash = hashlib.sha1(args_for_hash.encode("utf-8")).hexdigest()[:8]
        output_dir = os.path.join(
            f"artifacts/experiments_in_progress/{experiment_group}",
            f"{model_slug}_{description_short}_{cmd_hash}",
        )
        configs.append({
            "args": args_for_hash,
            "output_dir": output_dir,
            "description": f"{description} ({model_slug})",
            "cmd_hash": cmd_hash,
            "instance_type": instance_type,
            "experiment_slug": experiment_slug,
            "num_gpus": num_gpus,
        })
    return configs


def random_reinit_embeddings_low_dim_ablation_128k_experiments_4gpu() -> list[dict]:
    """Random reinit embeddings, low-dim ablation at ~128k token batch (4 GPU variant): Llama 1B, 4 GPU, 50k steps, seq_len=2048.

    Same setup as random_reinit_embeddings_low_dim_ablation_128k_experiments() but with 4 GPUs instead of 8,
    and ablating low dim projection sizes: 768, 1024, 1536, 2048, 3072, 4096.

    With num_gpus=4, per_device_train_batch_size=4:
      gradient_accumulation_steps = 64 / (4 * 4) = 4 → total_batch_size = 4*4*4 = 64 sequences

    10 evenly-spaced checkpoints: save_steps = 50000 / 10 = 5000.

    Jobs:
      1–6: embeddings_linear_projection_reinit, embedding_low_dim ∈ {768, 1024, 1536, 2048, 3072, 4096}, wd=0.1.
    """
    experiment_group = "random-reinit-embeddings-low-dim-ablation-128k"
    experiment_slug = "random_reinit_low_dim_ablation_128k_4gpu"
    num_gpus = 4
    instance_type = "a100.4gpu"
    per_device_train_batch_size = 4   # recommended for 1B
    gradient_accumulation_steps = 4   # total_batch_size = 4*4*4 = 64 sequences × 2048 = ~131k tokens
    max_sequence_length = 2048
    max_steps = 50000
    warmup_steps = 1000
    save_steps = 5000                 # 10 checkpoints over 50k steps
    limit_dataset_items = 0           # no limit
    model_checkpoint = BASELINE_MODELS[0]  # Llama 1B
    model_slug = model_checkpoint.split("/")[-1]

    variants = [
        (
            "ft_reinit_lp_emb_768",
            "random reinit embeds + low-dim projection (dim=768, 128k-tok-batch, 4gpu)",
            "embeddings_linear_projection_reinit",
            ["--embedding_low_dim 768", "--weight_decay 0.1"],
        ),
        (
            "ft_reinit_lp_emb_1024",
            "random reinit embeds + low-dim projection (dim=1024, 128k-tok-batch, 4gpu)",
            "embeddings_linear_projection_reinit",
            ["--embedding_low_dim 1024", "--weight_decay 0.1"],
        ),
        (
            "ft_reinit_lp_emb_1536",
            "random reinit embeds + low-dim projection (dim=1536, 128k-tok-batch, 4gpu)",
            "embeddings_linear_projection_reinit",
            ["--embedding_low_dim 1536", "--weight_decay 0.1"],
        ),
        (
            "ft_reinit_lp_emb_2048",
            "random reinit embeds + low-dim projection (dim=2048, 128k-tok-batch, 4gpu)",
            "embeddings_linear_projection_reinit",
            ["--embedding_low_dim 2048", "--weight_decay 0.1"],
        ),
        (
            "ft_reinit_lp_emb_3072",
            "random reinit embeds + low-dim projection (dim=3072, 128k-tok-batch, 4gpu)",
            "embeddings_linear_projection_reinit",
            ["--embedding_low_dim 3072", "--weight_decay 0.1"],
        ),
        (
            "ft_reinit_lp_emb_4096",
            "random reinit embeds + low-dim projection (dim=4096, 128k-tok-batch, 4gpu)",
            "embeddings_linear_projection_reinit",
            ["--embedding_low_dim 4096", "--weight_decay 0.1"],
        ),
    ]

    configs = []
    for description_short, description, optimized_params, extra_args in variants:
        args_parts = [
            f"--model_checkpoint {model_checkpoint}",
            f"--limit_dataset_items {limit_dataset_items}",
            f"--gradient_accumulation_steps {gradient_accumulation_steps}",
            f"--per_device_train_batch_size {per_device_train_batch_size}",
            f"--max_sequence_length {max_sequence_length}",
            f"--max_steps {max_steps}",
            f"--warmup_steps {warmup_steps}",
            f"--save_steps {save_steps}",
            f"--optimized_params {optimized_params}",
        ] + extra_args
        args_for_hash = " ".join(args_parts).strip()
        cmd_hash = hashlib.sha1(args_for_hash.encode("utf-8")).hexdigest()[:8]
        output_dir = os.path.join(
            f"artifacts/experiments_in_progress/{experiment_group}",
            f"{model_slug}_{description_short}_{cmd_hash}",
        )
        configs.append({
            "args": args_for_hash,
            "output_dir": output_dir,
            "description": f"{description} ({model_slug})",
            "cmd_hash": cmd_hash,
            "instance_type": instance_type,
            "experiment_slug": experiment_slug,
            "num_gpus": num_gpus,
        })
    return configs


def pretrained_init_embeddings_low_dim_projection_experiments() -> list[dict]:
    """Pretrained-init + low-dim projection ablation (near-zero linear init): Llama 1B, 4 GPU, 50k steps, seq_len=2048.

    Test whether the linear projection architecture provides benefits beyond random-reinit recovery
    when starting from pretrained embeddings. Use near-zero linear projection initialization to avoid
    catastrophic interference with pretrained embeddings, and lower learning rate for stability.

    With num_gpus=4, per_device_train_batch_size=4:
      gradient_accumulation_steps = 64 / (4 * 4) = 4 → total_batch_size = 4*4*4 = 64 sequences

    10 evenly-spaced checkpoints: save_steps = 50000 / 10 = 5000.

    Jobs:
      1–3: embeddings_linear_projection_pretrained, embedding_low_dim ∈ {1024, 2048, 3072}, LR=5e-6, wd=0.1.

    Maps to Jobs 39-41 in experiment plan.
    """
    experiment_group = "pretrained-init-embeddings-low-dim-projection"
    experiment_slug = "pretrained_init_low_dim_projection"
    num_gpus = 4
    instance_type = "a100.4gpu"
    per_device_train_batch_size = 4   # recommended for 1B
    gradient_accumulation_steps = 4   # total_batch_size = 4*4*4 = 64 sequences × 2048 = ~131k tokens
    max_sequence_length = 2048
    max_steps = 50000
    warmup_steps = 1000
    save_steps = 5000                 # 10 checkpoints over 50k steps
    limit_dataset_items = 0           # no limit
    learning_rate = 5e-6              # 10× lower than standard 5e-5
    model_checkpoint = BASELINE_MODELS[0]  # Llama 1B
    model_slug = model_checkpoint.split("/")[-1]

    variants = [
        (
            "ft_pretrained_lp_emb_1024",
            "pretrained + low-dim projection (dim=1024, near-zero init, 128k-tok, 4gpu)",
            "embeddings_linear_projection_pretrained",
            ["--embedding_low_dim 1024", "--weight_decay 0.1", f"--learning_rate {learning_rate}"],
        ),
        (
            "ft_pretrained_lp_emb_2048",
            "pretrained + low-dim projection (dim=2048, near-zero init, 128k-tok, 4gpu)",
            "embeddings_linear_projection_pretrained",
            ["--embedding_low_dim 2048", "--weight_decay 0.1", f"--learning_rate {learning_rate}"],
        ),
        (
            "ft_pretrained_lp_emb_3072",
            "pretrained + low-dim projection (dim=3072, near-zero init, 128k-tok, 4gpu)",
            "embeddings_linear_projection_pretrained",
            ["--embedding_low_dim 3072", "--weight_decay 0.1", f"--learning_rate {learning_rate}"],
        ),
    ]

    configs = []
    for description_short, description, optimized_params, extra_args in variants:
        args_parts = [
            f"--model_checkpoint {model_checkpoint}",
            f"--limit_dataset_items {limit_dataset_items}",
            f"--gradient_accumulation_steps {gradient_accumulation_steps}",
            f"--per_device_train_batch_size {per_device_train_batch_size}",
            f"--max_sequence_length {max_sequence_length}",
            f"--max_steps {max_steps}",
            f"--warmup_steps {warmup_steps}",
            f"--save_steps {save_steps}",
            f"--optimized_params {optimized_params}",
        ] + extra_args
        args_for_hash = " ".join(args_parts).strip()
        cmd_hash = hashlib.sha1(args_for_hash.encode("utf-8")).hexdigest()[:8]
        output_dir = os.path.join(
            f"artifacts/experiments_in_progress/{experiment_group}",
            f"{model_slug}_{description_short}_{cmd_hash}",
        )
        configs.append({
            "args": args_for_hash,
            "output_dir": output_dir,
            "description": f"{description} ({model_slug})",
            "cmd_hash": cmd_hash,
            "instance_type": instance_type,
            "experiment_slug": experiment_slug,
            "num_gpus": num_gpus,
        })
    return configs


def random_reinit_embeddings_low_dim_ablation_128k_experiments_4gpu_muon() -> list[dict]:
    """Random reinit embeddings, low-dim ablation with Muon optimizer (4 GPU variant): Llama 1B, 4 GPU, 50k steps, seq_len=2048.

    Test whether the Muon optimizer (torch.optim.Muon) applied to the linear projection layer provides
    better optimization dynamics for random embedding reinitalization recovery compared to AdamW.

    With num_gpus=4, per_device_train_batch_size=4:
      gradient_accumulation_steps = 64 / (4 * 4) = 4 → total_batch_size = 4*4*4 = 64 sequences

    10 evenly-spaced checkpoints: save_steps = 50000 / 10 = 5000.

    Jobs:
      1–3: embeddings_linear_projection_reinit_muon, embedding_low_dim ∈ {1024, 2048, 3072}, wd=0.1.

    Maps to Jobs 42-44 in experiment plan.
    """
    experiment_group = "random-reinit-embeddings-low-dim-ablation-128k"
    experiment_slug = "random_reinit_low_dim_ablation_128k_4gpu_muon"
    num_gpus = 4
    instance_type = "a100.4gpu"
    per_device_train_batch_size = 4   # recommended for 1B
    gradient_accumulation_steps = 4   # total_batch_size = 4*4*4 = 64 sequences × 2048 = ~131k tokens
    max_sequence_length = 2048
    max_steps = 50000
    warmup_steps = 1000
    save_steps = 5000                 # 10 checkpoints over 50k steps
    limit_dataset_items = 0           # no limit
    model_checkpoint = BASELINE_MODELS[0]  # Llama 1B
    model_slug = model_checkpoint.split("/")[-1]

    variants = [
        (
            "ft_reinit_lp_emb_muon_1024",
            "random reinit embeds + low-dim projection, Muon optimizer (dim=1024, 128k-tok, 4gpu)",
            "embeddings_linear_projection_reinit_muon",
            ["--embedding_low_dim 1024", "--weight_decay 0.1"],
        ),
        (
            "ft_reinit_lp_emb_muon_2048",
            "random reinit embeds + low-dim projection, Muon optimizer (dim=2048, 128k-tok, 4gpu)",
            "embeddings_linear_projection_reinit_muon",
            ["--embedding_low_dim 2048", "--weight_decay 0.1"],
        ),
        (
            "ft_reinit_lp_emb_muon_3072",
            "random reinit embeds + low-dim projection, Muon optimizer (dim=3072, 128k-tok, 4gpu)",
            "embeddings_linear_projection_reinit_muon",
            ["--embedding_low_dim 3072", "--weight_decay 0.1"],
        ),
    ]

    configs = []
    for description_short, description, optimized_params, extra_args in variants:
        args_parts = [
            f"--model_checkpoint {model_checkpoint}",
            f"--limit_dataset_items {limit_dataset_items}",
            f"--gradient_accumulation_steps {gradient_accumulation_steps}",
            f"--per_device_train_batch_size {per_device_train_batch_size}",
            f"--max_sequence_length {max_sequence_length}",
            f"--max_steps {max_steps}",
            f"--warmup_steps {warmup_steps}",
            f"--save_steps {save_steps}",
            f"--optimized_params {optimized_params}",
        ] + extra_args
        args_for_hash = " ".join(args_parts).strip()
        cmd_hash = hashlib.sha1(args_for_hash.encode("utf-8")).hexdigest()[:8]
        output_dir = os.path.join(
            f"artifacts/experiments_in_progress/{experiment_group}",
            f"{model_slug}_{description_short}_{cmd_hash}",
        )
        configs.append({
            "args": args_for_hash,
            "output_dir": output_dir,
            "description": f"{description} ({model_slug})",
            "cmd_hash": cmd_hash,
            "instance_type": instance_type,
            "experiment_slug": experiment_slug,
            "num_gpus": num_gpus,
        })
    return configs


def selective_embeddings_weight_decay_experiments() -> list[dict]:
    """Selective embeddings weight decay: Llama 1B, random reinit, 4 GPU, 50k steps, seq_len=2048.

    Test whether selective weight decay applied only to embeddings of tokens that appear in the
    current training batch enables better recovery from random embedding reinitialization.

    With num_gpus=4, per_device_train_batch_size=4:
      gradient_accumulation_steps = 64 / (4 * 4) = 4 → total_batch_size = 4*4*4 = 64 sequences

    10 evenly-spaced checkpoints: save_steps = 50000 / 10 = 5000.

    Jobs:
      1: selective_weight_decay = 0.01
      2: selective_weight_decay = 0.1

    Maps to Jobs 37-38 in experiment plan.
    """
    experiment_group = "selective-embeddings-weight-decay"
    experiment_slug = "selective_embeddings_weight_decay"
    num_gpus = 4
    instance_type = "a100.4gpu"
    per_device_train_batch_size = 4   # recommended for 1B
    gradient_accumulation_steps = 4   # total_batch_size = 4*4*4 = 64 sequences × 2048 = ~131k tokens
    max_sequence_length = 2048
    max_steps = 50000
    warmup_steps = 1000
    save_steps = 5000                 # 10 checkpoints over 50k steps
    limit_dataset_items = 0           # no limit
    model_checkpoint = BASELINE_MODELS[0]  # Llama 1B
    model_slug = model_checkpoint.split("/")[-1]

    variants = [
        (
            "ft_reinit_emb_selective_wd_0.01",
            "random reinit embeds, selective WD=0.01, 128k-tok",
            "embeddings_reinit_selective_wd",
            ["--selective_weight_decay 0.01"],
        ),
        (
            "ft_reinit_emb_selective_wd_0.1",
            "random reinit embeds, selective WD=0.1, 128k-tok",
            "embeddings_reinit_selective_wd",
            ["--selective_weight_decay 0.1"],
        ),
    ]

    configs = []
    for description_short, description, optimized_params, extra_args in variants:
        args_parts = [
            f"--model_checkpoint {model_checkpoint}",
            f"--limit_dataset_items {limit_dataset_items}",
            f"--gradient_accumulation_steps {gradient_accumulation_steps}",
            f"--per_device_train_batch_size {per_device_train_batch_size}",
            f"--max_sequence_length {max_sequence_length}",
            f"--max_steps {max_steps}",
            f"--warmup_steps {warmup_steps}",
            f"--save_steps {save_steps}",
            f"--optimized_params {optimized_params}",
            f"--weight_decay 0.0",  # Disable optimizer weight decay; selective WD applied manually
        ] + extra_args
        args_for_hash = " ".join(args_parts).strip()
        cmd_hash = hashlib.sha1(args_for_hash.encode("utf-8")).hexdigest()[:8]
        output_dir = os.path.join(
            f"artifacts/experiments_in_progress/{experiment_group}",
            f"{model_slug}_{description_short}_{cmd_hash}",
        )
        configs.append({
            "args": args_for_hash,
            "output_dir": output_dir,
            "description": f"{description} ({model_slug})",
            "cmd_hash": cmd_hash,
            "instance_type": instance_type,
            "experiment_slug": experiment_slug,
            "num_gpus": num_gpus,
        })
    return configs


def ru_vocab_experiments() -> list[dict]:
    """Russian vocabulary adaptation: Llama 1B with extended Russian vocab, 4 GPU, 50k steps, seq_len=2048.

    Adapt pretrained English LLMs (Llama 3.2 1B) to Russian language by extending the tokenizer vocabulary
    with Russian tokens and finetuning both the embedding layer (embed_tokens) and output projection (lm_head)
    while keeping the backbone frozen. This is necessary because both layers have new rows for the extended vocab.

    Test two Russian tokenizer variants (ru-giga and ru-tpro) extended with Russian vocabulary.

    With num_gpus=4, per_device_train_batch_size=4:
      gradient_accumulation_steps = 128 / (4 * 4) = 8 → total_batch_size = 4*4*8 = 128 sequences ≈ 262k tokens

    10 evenly-spaced checkpoints: save_steps = 50000 / 10 = 5000.

    Jobs:
      45-46: Direct training of embeddings + lm_head (baseline approach)
      47-48: Low-dim projection architecture (low_dim=2048) to test whether projection reduces catastrophic forgetting

    Maps to Jobs 45-48 in experiment plan.
    """
    experiment_group = "ru-vocab"
    experiment_slug = "ru_vocab"
    num_gpus = 4
    instance_type = "a100.4gpu"
    per_device_train_batch_size = 4   # recommended for 1B
    gradient_accumulation_steps = 8   # total_batch_size = 4*4*8 = 128 sequences × 2048 = ~262k tokens
    max_sequence_length = 2048
    max_steps = 50000
    warmup_steps = 1000
    save_steps = 5000                 # 10 checkpoints over 50k steps
    limit_dataset_items = 0           # no limit
    dataset = "fineweb_edu_translated_ru"
    optimized_params = "embeddings_lm_head"  # Train both embed_tokens and lm_head for extended vocab
    learning_rate = 5e-5
    weight_decay = 0.01

    # Use the extended-vocab checkpoints in original_models
    # Jobs 45-46: Direct training (embeddings + lm_head)
    # Jobs 47-48: Low-dim projection (embeddings_linear_projection_pretrained, low_dim=2048)
    variants = [
        # Jobs 45-46: Direct training of embeddings + lm_head
        (
            "artifacts/experiments/original_models/Llama-3.2-ru-giga-1B/checkpoint-0",
            "Llama-3.2-ru-giga-1B",
            "ft_ru_giga_emb_lmhead",
            "Llama 1B ru-giga, embeddings + lm_head, 262k-tok",
            "embeddings_lm_head",
            [],
        ),
        (
            "artifacts/experiments/original_models/Llama-3.2-ru-tpro-1B/checkpoint-0",
            "Llama-3.2-ru-tpro-1B",
            "ft_ru_tpro_emb_lmhead",
            "Llama 1B ru-tpro, embeddings + lm_head, 262k-tok",
            "embeddings_lm_head",
            [],
        ),
        # Jobs 47-48: Low-dim projection architecture (low_dim=2048) with lm_head unfrozen
        # Use embeddings_linear_projection_pretrained_lm_head to train both projection path and output layer
        # IMPORTANT: Use default LR (5e-5) for Russian vocab adaptation, not the lower LR (5e-6) from pretrained-init experiments
        (
            "artifacts/experiments/original_models/Llama-3.2-ru-giga-1B/checkpoint-0",
            "Llama-3.2-ru-giga-1B",
            "ft_ru_giga_lp_2048",
            "Llama 1B ru-giga, low-dim projection (2048) + lm_head, 262k-tok",
            "embeddings_linear_projection_pretrained_lm_head",
            ["--embedding_low_dim 2048", "--weight_decay 0.1", "--learning_rate 5e-5"],
        ),
        (
            "artifacts/experiments/original_models/Llama-3.2-ru-tpro-1B/checkpoint-0",
            "Llama-3.2-ru-tpro-1B",
            "ft_ru_tpro_lp_2048",
            "Llama 1B ru-tpro, low-dim projection (2048) + lm_head, 262k-tok",
            "embeddings_linear_projection_pretrained_lm_head",
            ["--embedding_low_dim 2048", "--weight_decay 0.1", "--learning_rate 5e-5"],
        ),
    ]

    configs = []
    for model_checkpoint, model_slug, description_short, description, opt_params, extra_args in variants:
        args_parts = [
            f"--model_checkpoint {model_checkpoint}",
            f"--dataset {dataset}",
            f"--limit_dataset_items {limit_dataset_items}",
            f"--gradient_accumulation_steps {gradient_accumulation_steps}",
            f"--per_device_train_batch_size {per_device_train_batch_size}",
            f"--max_sequence_length {max_sequence_length}",
            f"--max_steps {max_steps}",
            f"--warmup_steps {warmup_steps}",
            f"--save_steps {save_steps}",
            f"--optimized_params {opt_params}",
        ]
        # Add extra args for projection jobs, or use defaults for direct training
        if extra_args:
            args_parts.extend(extra_args)
        else:
            args_parts.extend([
                f"--learning_rate {learning_rate}",
                f"--weight_decay {weight_decay}",
            ])
        args_for_hash = " ".join(args_parts).strip()
        cmd_hash = hashlib.sha1(args_for_hash.encode("utf-8")).hexdigest()[:8]
        output_dir = os.path.join(
            f"artifacts/experiments_in_progress/{experiment_group}",
            f"{model_slug}_{description_short}_{cmd_hash}",
        )
        configs.append({
            "args": args_for_hash,
            "output_dir": output_dir,
            "description": f"{description} ({model_slug})",
            "cmd_hash": cmd_hash,
            "instance_type": instance_type,
            "experiment_slug": experiment_slug,
            "num_gpus": num_gpus,
        })
    return configs


def build_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch training jobs over a configurable grid.")


    # General execution/runtime configuration
    parser.add_argument(
        "--profile",
        default="default",
        help="Profile name for training_job_api_from_profile.",
    )
    parser.add_argument(
        "--base_image",
        default="cr.ai.cloud.ru/aicloud-base-images/py3.12-torch2.7.0:0.0.41",
    )

    # Job description
    parser.add_argument(
        "--author_name",
        default="ARKHIP (d.tarasov)",
        help="Author name tag for job description.",
    )
    parser.add_argument(
        "--telegram_nick",
        default="mrsndmn",
        help="Author name tag for job description.",
    )

    # Behavior
    parser.add_argument(
        "--dry",
        action="store_true",
        help="Only print generated scripts, do not launch jobs.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Run jobs even if a matching experiment output directory already exists.",
    )

    return parser.parse_args()

# # Example experiment group with simple finetuning
# def finetune_experiments():
#     experiment_configs = []
#     experiment_slug = "MyLLM"
#     experiment_group = "fineweb_finetune"
#     model_checkpoints = BASELINE_MODELS
#     num_gpus = 2
#     total_batch_size = 4
#     per_device_train_batch_size = 1
#     gradient_accumulation_steps = total_batch_size // (per_device_train_batch_size * num_gpus)
#     for model_checkpoint in model_checkpoints:
#         # Build arguments-only string (exactly what the script receives) for hashing
#         model_checkpoint_for_output_dir = model_checkpoint.split("/")[-1]
#         args_parts = [
#                 f"--model_checkpoint {model_checkpoint} --limit_dataset_items 16 --gradient_accumulation_steps {gradient_accumulation_steps}",
#         ]
#         args_for_hash = " ".join(args_parts).strip()
#         cmd_hash = hashlib.sha1(args_for_hash.encode("utf-8")).hexdigest()[:8]
#         output_dir = os.path.join(f"artifacts/experiments_in_progress/{experiment_group}", f"{model_checkpoint_for_output_dir}_{cmd_hash}")
#         experiment_configs.append({
#             "args": args_for_hash,
#             "output_dir": output_dir,
#             "description": f"{model_checkpoint}",
#             "cmd_hash": cmd_hash,
#             "instance_type": f"a100.{num_gpus}gpu",
#             "experiment_slug": experiment_slug,
#         })
#     return experiment_configs


if __name__ == "__main__":
    args = build_args()

    workdir = os.getcwd()
    workdir = workdir.replace('/mnt/virtual_ai0001053-00054_SR004-nfs2/', '/workspace-SR004.nfs2/')

    python_path = sys.executable
    env_prefix = python_path.removesuffix("/python").replace('/home/jovyan/.mlspace/envs/', '/workspace-SR004.nfs2/d.tarasov/envs/')
    print(f"env_prefix={env_prefix}")
    print(f"workdir={workdir}")


    client, extra_options = training_job_api_from_profile(args.profile)

    author_name = args.author_name
    telegram_nick = args.telegram_nick

    # Get in-progress jobs once at the start
    region = extra_options["region"]
    in_progress_jobs = get_in_progress_jobs()
    in_progress_job_descs = {job.get("job_desc", "") for job in in_progress_jobs}

    jobs_planned = 0
    jobs_launched = 0
    jobs_dry = 0
    launched_jobs: List[dict] = []

    experiment_configs = [
        *random_reinit_embeddings_low_dim_ablation_128k_experiments(),
        *random_reinit_embeddings_low_dim_ablation_128k_experiments_4gpu(),
        *random_reinit_embeddings_low_dim_ablation_128k_experiments_4gpu_muon(),
        *selective_embeddings_weight_decay_experiments(),
        *pretrained_init_embeddings_low_dim_projection_experiments(),
        *ru_vocab_experiments(),
    ]


    for experiment_config in experiment_configs:
        jobs_planned += 1

        training_args = experiment_config["args"]
        output_dir = experiment_config["output_dir"]
        description = experiment_config["description"]
        instance_type = experiment_config["instance_type"]
        cmd_hash = experiment_config["cmd_hash"]
        experiment_slug = experiment_config["experiment_slug"]

        # If the directory already exists, treat as duplicate and skip
        # artifacts/experiments_in_progress/linear-projection-embeddings-poc/Llama-3.2-1B_806c0ae6
        finished_output_dir = output_dir.replace("/experiments_in_progress/", "/experiments/")
        if os.path.isdir(finished_output_dir) and not args.force:
            print(f"\033[33mSkipping: matching experiment already exists at:\033[0m {finished_output_dir}")
            continue
        elif os.path.isdir(output_dir) and args.force:
            print(f"\033[35mForce enabled: re-running even though directory exists:\033[0m {output_dir}")

        # Compose full command with explicit output_dir
        base_cmd = (
            f"cd {workdir} && ./scripts/jobs/prepare_multinode_accelerate.sh scripts/train.py {training_args} --output_dir {output_dir} --logging_dir {output_dir}/logs "
        )

        job_desc = (
            f"[embeds_optim/{experiment_slug}]: {description} {cmd_hash} "
            f"#{author_name} #rnd #multimodal #notify_completed @{telegram_nick}"
        )

        # Check if job with same description already exists in queue
        if job_desc in in_progress_job_descs:
            print(f"\033[33mSkipping: job already in queue with description:\033[0m {job_desc}")
            continue

        payload = {
            "script": base_cmd,
            "job_desc": job_desc,
            "env_variables": {
                "PYTHONPATH": "./src",
                "HF_HOME": "/workspace-SR004.nfs2/.cache/huggingface",
                "ENV_PREFIX": env_prefix,
                "WORKDIR": workdir,
                "NLTK_DATA": "/workspace-SR004.nfs2/nltk_data",
            },
            "instance_type": instance_type,
            "region": extra_options["region"],
            "type": "binary_exp",
            "shm_size_class": "medium",
            "base_image": args.base_image,
            "n_workers": 1,
            "processes_per_worker": 1,
        }

        print(f"\033[32m Would launch with description:\033[0m {job_desc}")
        print(f"\033[90m     Command: {base_cmd}\033[0m")
        jobs_dry += 1
        if args.dry:
            continue

        result = client.run_job(payload=payload)
        jobs_launched += 1
        job_name = result.get("job_name") if isinstance(result, dict) else None
        if job_name:
            launched_jobs.append({
                "job_name": job_name,
                "job_desc": job_desc,
                "output_dir": output_dir,
            })
        print("result", result)

    if args.dry:
        print(f"[DRY] Total jobs planned: {jobs_planned}")
        print(f"[DRY] Jobs printed (dry): {jobs_dry}")
    else:
        print(f"Total jobs planned: {jobs_planned}")
        print(f"Jobs launched: {jobs_launched}")

    # Machine-readable JSON for callers that need to poll these jobs
    out = {"jobs": launched_jobs, "launched": len(launched_jobs)}
    print("__TRAINING_JOBS_JSON__")
    print(json.dumps(out))

import argparse
import hashlib
import json
import os
import sys
from typing import List, Optional

from mls.manager.job.utils import get_in_progress_jobs, training_job_api_from_profile

from my.constants import BASELINE_MODELS


def linear_projection_embeddings_poc_experiments() -> list[dict]:
    """POC: linear-projection embeddings vs baseline (embeddings + LM head)."""
    experiment_group = "linear-projection-embeddings-poc"
    experiment_slug = "linear_projection_poc"
    num_gpus = 1
    per_device_train_batch_size = 2
    gradient_accumulation_steps = 8  # total_batch_size=16 = per_device(2) * num_gpus(1) * grad_accum(8)
    limit_dataset_items = 2048
    max_sequence_length = 512
    max_steps = 500
    instance_type = "a100.1gpu"
    # Llama 1B from baselines
    model_checkpoint = BASELINE_MODELS[0]
    model_slug = model_checkpoint.split("/")[-1]

    configs = []
    for optimized_params, description_short, description in [
        ("embeddings_linear_projection", "ft_linear_projection_emb", "linear-projection embeddings"),
        ("embeddings", "ft_emb", "baseline embeddings (no projection)"),
    ]:
        args_parts = [
            f"--model_checkpoint {model_checkpoint}",
            f"--limit_dataset_items {limit_dataset_items}",
            f"--gradient_accumulation_steps {gradient_accumulation_steps}",
            f"--per_device_train_batch_size {per_device_train_batch_size}",
            f"--max_sequence_length {max_sequence_length}",
            f"--max_steps {max_steps}",
            f"--optimized_params {optimized_params}",
        ]
        if optimized_params == "embeddings_linear_projection":
            args_parts.append("--embedding_low_dim 128")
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


def linear_projection_embeddings_scaled_experiments() -> list[dict]:
    """Scaled: linear-projection embeddings vs baseline, 4 GPU, ~100k token batch, 10k steps, no dataset limit."""
    experiment_group = "linear-projection-embeddings-scaled"
    num_gpus = 4
    instance_type = "a100.4gpu"
    per_device_train_batch_size = 4
    gradient_accumulation_steps = 3  # total_batch_size=48 = per_device(4) * num_gpus(4) * grad_accum(3)
    max_sequence_length = 2048
    max_steps = 10000
    limit_dataset_items = 0  # no limit
    # Llama 1B from baselines
    model_checkpoint = BASELINE_MODELS[0]
    model_slug = model_checkpoint.split("/")[-1]

    configs = []
    for optimized_params, description_short, description in [
        ("embeddings_linear_projection", "ft_linear_projection_emb", "linear-projection embeddings scaled"),
        ("embeddings", "ft_emb", "baseline embeddings scaled (no projection)"),
    ]:
        args_parts = [
            f"--model_checkpoint {model_checkpoint}",
            f"--limit_dataset_items {limit_dataset_items}",
            f"--gradient_accumulation_steps {gradient_accumulation_steps}",
            f"--per_device_train_batch_size {per_device_train_batch_size}",
            f"--max_sequence_length {max_sequence_length}",
            f"--max_steps {max_steps}",
            f"--optimized_params {optimized_params}",
        ]
        if optimized_params == "embeddings_linear_projection":
            args_parts.append("--embedding_low_dim 128")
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
            "experiment_slug": "linear_projection_scaled",
            "num_gpus": num_gpus,
        })
    return configs


def linear_projection_embeddings_scaled_3b_experiments() -> list[dict]:
    """Scaled: linear-projection embeddings vs baseline for Llama 3B, 4 GPU, ~100k token batch, 10k steps, no dataset limit."""
    experiment_group = "linear-projection-embeddings-scaled-3b"
    num_gpus = 4
    instance_type = "a100.4gpu"
    per_device_train_batch_size = 2  # recommended for 3B
    gradient_accumulation_steps = 6  # total_batch_size=48 = per_device(2) * num_gpus(4) * grad_accum(6)
    max_sequence_length = 2048
    max_steps = 10000
    limit_dataset_items = 0  # no limit
    # Llama 3B from baselines
    model_checkpoint = BASELINE_MODELS[1]
    model_slug = model_checkpoint.split("/")[-1]

    configs = []
    for optimized_params, description_short, description in [
        ("embeddings_linear_projection", "ft_linear_projection_emb", "linear-projection embeddings 3b scaled"),
        ("embeddings", "ft_emb", "baseline embeddings 3b scaled (no projection)"),
    ]:
        args_parts = [
            f"--model_checkpoint {model_checkpoint}",
            f"--limit_dataset_items {limit_dataset_items}",
            f"--gradient_accumulation_steps {gradient_accumulation_steps}",
            f"--per_device_train_batch_size {per_device_train_batch_size}",
            f"--max_sequence_length {max_sequence_length}",
            f"--max_steps {max_steps}",
            f"--optimized_params {optimized_params}",
        ]
        if optimized_params == "embeddings_linear_projection":
            args_parts.append("--embedding_low_dim 128")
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
            "experiment_slug": "linear_projection_scaled_3b",
            "num_gpus": num_gpus,
        })
    return configs


def linear_projection_embeddings_init_ablation_experiments() -> list[dict]:
    """Weight init ablation for linear projection: 4 variants × Llama 1B, 1k steps, 100 warmup steps.

    Variants:
      1) normal_1e-5           — normal init, mean=0, std=1e-5
      2) zeros                 — zero-initialised linear layer
      3) normal_1e-5 + wd=0.1 — (1) with weight_decay=0.1
      4) zeros + wd=0.1       — (2) with weight_decay=0.1
    """
    experiment_group = "linear-projection-embeddings-init-ablation"
    experiment_slug = "linear_projection_init_ablation"
    num_gpus = 1
    instance_type = "a100.1gpu"
    per_device_train_batch_size = 4   # recommended for 1B
    gradient_accumulation_steps = 32  # total_batch_size = 4*1*32 = 128
    max_sequence_length = 512
    max_steps = 1000
    warmup_steps = 100
    limit_dataset_items = 0           # no limit (consistent with scaled experiments)
    embedding_low_dim = 128
    model_checkpoint = BASELINE_MODELS[0]  # Llama 1B
    model_slug = model_checkpoint.split("/")[-1]

    variants = [
        # (description_short, description, proj_init, weight_decay)
        ("ft_lp_normal1e5",       "linear-proj init=normal_1e-5",           "normal_1e-5", 0.01),
        ("ft_lp_zeros",           "linear-proj init=zeros",                  "zeros",       0.01),
        ("ft_lp_normal1e5_wd01",  "linear-proj init=normal_1e-5 wd=0.1",    "normal_1e-5", 0.1),
        ("ft_lp_zeros_wd01",      "linear-proj init=zeros wd=0.1",           "zeros",       0.1),
    ]

    configs = []
    for description_short, description, proj_init, weight_decay in variants:
        args_parts = [
            f"--model_checkpoint {model_checkpoint}",
            f"--limit_dataset_items {limit_dataset_items}",
            f"--gradient_accumulation_steps {gradient_accumulation_steps}",
            f"--per_device_train_batch_size {per_device_train_batch_size}",
            f"--max_sequence_length {max_sequence_length}",
            f"--max_steps {max_steps}",
            f"--warmup_steps {warmup_steps}",
            f"--optimized_params embeddings_linear_projection",
            f"--embedding_low_dim {embedding_low_dim}",
            f"--embedding_linear_proj_init {proj_init}",
            f"--weight_decay {weight_decay}",
        ]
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


def linear_projection_embeddings_init_ablation_scaled_experiments() -> list[dict]:
    """Weight init ablation for linear projection, scaled: 4 variants × {Llama 1B, Llama 3B}.

    Matches the POC init-ablation variants but uses 4 GPUs, 10k steps, 1000 warmup steps,
    and total_batch_size=128 sequences (maintained via adjusted grad_accum per model size).

    1B: per_device=4, grad_accum=8  → total_batch_size = 4*4*8 = 128
    3B: per_device=2, grad_accum=16 → total_batch_size = 2*4*16 = 128

    Variants:
      1) normal_1e-5           — normal init, mean=0, std=1e-5
      2) zeros                 — zero-initialised linear layer
      3) normal_1e-5 + wd=0.1 — (1) with weight_decay=0.1
      4) zeros + wd=0.1       — (2) with weight_decay=0.1
    """
    experiment_group = "linear-projection-embeddings-init-ablation-scaled"
    experiment_slug = "linear_projection_init_ablation_scaled"
    num_gpus = 4
    instance_type = "a100.4gpu"
    max_sequence_length = 512
    max_steps = 10000
    warmup_steps = 1000
    limit_dataset_items = 0
    embedding_low_dim = 128

    # (model_checkpoint, per_device_bs, grad_accum)
    model_configs = [
        (BASELINE_MODELS[0], 4, 8),   # Llama 1B: 4*4*8=128
        (BASELINE_MODELS[1], 2, 16),  # Llama 3B: 2*4*16=128
    ]

    variants = [
        # (description_short, description, proj_init, weight_decay)
        ("ft_lp_normal1e5",       "linear-proj init=normal_1e-5",        "normal_1e-5", 0.01),
        ("ft_lp_zeros",           "linear-proj init=zeros",               "zeros",       0.01),
        ("ft_lp_normal1e5_wd01",  "linear-proj init=normal_1e-5 wd=0.1", "normal_1e-5", 0.1),
        ("ft_lp_zeros_wd01",      "linear-proj init=zeros wd=0.1",        "zeros",       0.1),
    ]

    configs = []
    for model_checkpoint, per_device_train_batch_size, gradient_accumulation_steps in model_configs:
        model_slug = model_checkpoint.split("/")[-1]
        for description_short, description, proj_init, weight_decay in variants:
            args_parts = [
                f"--model_checkpoint {model_checkpoint}",
                f"--limit_dataset_items {limit_dataset_items}",
                f"--gradient_accumulation_steps {gradient_accumulation_steps}",
                f"--per_device_train_batch_size {per_device_train_batch_size}",
                f"--max_sequence_length {max_sequence_length}",
                f"--max_steps {max_steps}",
                f"--warmup_steps {warmup_steps}",
                f"--optimized_params embeddings_linear_projection",
                f"--embedding_low_dim {embedding_low_dim}",
                f"--embedding_linear_proj_init {proj_init}",
                f"--weight_decay {weight_decay}",
            ]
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


def random_reinit_embeddings_experiments() -> list[dict]:
    """Random reinit embeddings: two variants on Llama 1B, 8 GPU, 10k steps, 1000 warmup steps.

    Both jobs reinitialise embedding weights with normal(mean=0, std=1/sqrt(hidden_size)).

    Variants:
      1) embeddings_linear_projection_reinit — reinit both low_dim_embed and high_dim_embed
         (normal std=1/sqrt(d_model)), kaiming-uniform init on linear, weight_decay=0.1.
      2) embeddings_reinit — reinit embed_tokens (normal std=1/sqrt(d_model)),
         plain embedding-only fine-tuning, no projection, weight_decay=0.01.
    """
    experiment_group = "random-reinit-embeddings"
    experiment_slug = "random_reinit_embeddings"
    num_gpus = 8
    instance_type = "a100.8gpu"
    per_device_train_batch_size = 4   # recommended for 1B
    gradient_accumulation_steps = 4   # total_batch_size = 4*8*4 = 128
    max_sequence_length = 512
    max_steps = 10000
    warmup_steps = 1000
    limit_dataset_items = 0           # no limit
    model_checkpoint = BASELINE_MODELS[0]  # Llama 1B
    model_slug = model_checkpoint.split("/")[-1]

    variants = [
        # (description_short, description, optimized_params, extra_args)
        (
            "ft_reinit_lp_emb",
            "random reinit embeds + low-dim projection",
            "embeddings_linear_projection_reinit",
            ["--embedding_low_dim 128", "--weight_decay 0.1"],
        ),
        (
            "ft_reinit_emb",
            "random reinit embeds only (no projection)",
            "embeddings_reinit",
            [],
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


def random_reinit_embeddings_low_dim_ablation_experiments() -> list[dict]:
    """Random reinit embeddings, low-dim ablation: Llama 1B, 8 GPU, 50k steps, seq_len=2048.

    Both nn.Embedding tables (low_dim_embed + high_dim_embed for Jobs 21–23, embed_tokens for Job 24)
    are reinitialised with normal(mean=0, std=1/sqrt(hidden_size)).

    Jobs 21–23: embeddings_linear_projection_reinit, embedding_low_dim ∈ {128, 256, 512}, wd=0.1.
    Job 24:     embeddings_reinit (no projection), wd=0.01 (default).
    """
    experiment_group = "random-reinit-embeddings-low-dim-ablation"
    experiment_slug = "random_reinit_low_dim_ablation"
    num_gpus = 8
    instance_type = "a100.8gpu"
    per_device_train_batch_size = 4   # recommended for 1B
    gradient_accumulation_steps = 4   # total_batch_size = 4*8*4 = 128
    max_sequence_length = 2048
    max_steps = 50000
    warmup_steps = 1000
    limit_dataset_items = 0           # no limit
    model_checkpoint = BASELINE_MODELS[0]  # Llama 1B
    model_slug = model_checkpoint.split("/")[-1]

    variants = [
        # (description_short, description, optimized_params, extra_args)
        (
            "ft_reinit_lp_emb_128",
            "random reinit embeds + low-dim projection (dim=128)",
            "embeddings_linear_projection_reinit",
            ["--embedding_low_dim 128", "--weight_decay 0.1"],
        ),
        (
            "ft_reinit_lp_emb_256",
            "random reinit embeds + low-dim projection (dim=256)",
            "embeddings_linear_projection_reinit",
            ["--embedding_low_dim 256", "--weight_decay 0.1"],
        ),
        (
            "ft_reinit_lp_emb_512",
            "random reinit embeds + low-dim projection (dim=512)",
            "embeddings_linear_projection_reinit",
            ["--embedding_low_dim 512", "--weight_decay 0.1"],
        ),
        (
            "ft_reinit_emb",
            "random reinit embeds only (no projection)",
            "embeddings_reinit",
            [],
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


def random_reinit_embeddings_low_dim_ablation_128k_experiments() -> list[dict]:
    """Random reinit embeddings, low-dim ablation at ~128k token batch: Llama 1B, 8 GPU, 50k steps, seq_len=2048.

    Same setup as random_reinit_embeddings_low_dim_ablation_experiments() but with a ~128k token
    global batch size (64 sequences × 2048 tokens ≈ 131 072 tokens).

    With num_gpus=8, per_device_train_batch_size=4:
      gradient_accumulation_steps = 64 / (8 * 4) = 2 → total_batch_size = 4*8*2 = 64 sequences

    10 evenly-spaced checkpoints: save_steps = 50000 / 10 = 5000.

    Jobs:
      1–3: embeddings_linear_projection_reinit, embedding_low_dim ∈ {128, 256, 512}, wd=0.1.
      4:   embeddings_reinit (no projection), wd=0.01 (default).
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
        *linear_projection_embeddings_poc_experiments(),
        *linear_projection_embeddings_scaled_experiments(),
        *linear_projection_embeddings_scaled_3b_experiments(),
        *linear_projection_embeddings_init_ablation_experiments(),
        *linear_projection_embeddings_init_ablation_scaled_experiments(),
        *random_reinit_embeddings_experiments(),
        # *random_reinit_embeddings_low_dim_ablation_experiments(),
        *random_reinit_embeddings_low_dim_ablation_128k_experiments(),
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

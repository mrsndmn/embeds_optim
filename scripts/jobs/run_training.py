import argparse
import hashlib
import json
import os
import sys
from typing import List, Optional

from mls.manager.job.utils import get_in_progress_jobs, training_job_api_from_profile

from my.constants import BASELINE_MODELS


def random_reinit_embeddings_low_dim_ablation_128k_experiments() -> list[dict]:
    """Random-reinit low-dim ablations for Llama 1B (8 GPU)."""
    experiment_group = "random-reinit-embeddings-low-dim-ablation-128k"
    experiment_slug = "random_reinit_low_dim_ablation_128k"
    num_gpus = 8
    instance_type = "a100.8gpu"
    per_device_train_batch_size = 4
    gradient_accumulation_steps = 2
    max_sequence_length = 2048
    max_steps = 50000
    warmup_steps = 1000
    save_steps = 5000
    limit_dataset_items = 0
    model_checkpoint = BASELINE_MODELS[0]
    model_slug = model_checkpoint.split("/")[-1]

    variants = [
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


def random_reinit_embeddings_low_dim_ablation_128k_experiments_4gpu() -> list[dict]:
    """Random-reinit low-dim ablations for Llama 1B (4 GPU)."""
    experiment_group = "random-reinit-embeddings-low-dim-ablation-128k"
    experiment_slug = "random_reinit_low_dim_ablation_128k_4gpu"
    num_gpus = 4
    instance_type = "a100.4gpu"
    per_device_train_batch_size = 4
    gradient_accumulation_steps = 4
    max_sequence_length = 2048
    max_steps = 50000
    warmup_steps = 1000
    save_steps = 5000
    limit_dataset_items = 0
    model_checkpoint = BASELINE_MODELS[0]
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
    """Pretrained-init low-dim projection ablations for Llama 1B."""
    experiment_group = "pretrained-init-embeddings-low-dim-projection"
    experiment_slug = "pretrained_init_low_dim_projection"
    num_gpus = 4
    instance_type = "a100.4gpu"
    per_device_train_batch_size = 4
    gradient_accumulation_steps = 4
    max_sequence_length = 2048
    max_steps = 50000
    warmup_steps = 1000
    save_steps = 5000
    limit_dataset_items = 0
    learning_rate = 5e-6
    model_checkpoint = BASELINE_MODELS[0]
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
    """Random-reinit low-dim ablations with Muon for Llama 1B."""
    experiment_group = "random-reinit-embeddings-low-dim-ablation-128k"
    experiment_slug = "random_reinit_low_dim_ablation_128k_4gpu_muon"
    num_gpus = 4
    instance_type = "a100.4gpu"
    per_device_train_batch_size = 4
    gradient_accumulation_steps = 4
    max_sequence_length = 2048
    max_steps = 50000
    warmup_steps = 1000
    save_steps = 5000
    limit_dataset_items = 0
    model_checkpoint = BASELINE_MODELS[0]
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
    """Selective embedding weight-decay ablations for Llama 1B."""
    experiment_group = "selective-embeddings-weight-decay"
    experiment_slug = "selective_embeddings_weight_decay"
    num_gpus = 4
    instance_type = "a100.4gpu"
    per_device_train_batch_size = 4
    gradient_accumulation_steps = 4
    max_sequence_length = 2048
    max_steps = 50000
    warmup_steps = 1000
    save_steps = 5000
    limit_dataset_items = 0
    model_checkpoint = BASELINE_MODELS[0]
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
            f"--weight_decay 0.0",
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
    """Russian vocabulary adaptation jobs for extended-vocab Llama 1B checkpoints.

    New experiments with lower learning rate (1e-4) and no bias in linear projection:
    - ru-giga and ru-tpro tokenizers
    - Embeddings-only training (with and without linear projection low_dim=2048)
    - Full model unfreeze (with and without linear projection low_dim=2048)
    - LoRA (r=256, rsLoRA) with linear projection (low_dim=2048)
    - All variants with projection disable bias in embeddings linear projection
    - Learning rate: 1e-4
    """
    experiment_group = "ru-vocab"
    experiment_slug = "ru_vocab_lr1e4_nobias"
    num_gpus = 4
    instance_type = "a100.4gpu"
    per_device_train_batch_size = 8  # For embeddings-only
    gradient_accumulation_steps = 4  # total_batch_size = 8*4*4 = 128
    max_sequence_length = 2048
    max_steps = 5000
    warmup_steps = 500
    save_steps = 2000
    limit_dataset_items = 0
    dataset = "fineweb_edu_translated_ru"
    learning_rate = 1e-4
    weight_decay = 0.01

    # Define base checkpoints for both tokenizers
    checkpoints = [
        ("artifacts/experiments/original_models/Llama-3.2-ru-giga-1B/checkpoint-0", "Llama-3.2-ru-giga-1B"),
        ("artifacts/experiments/original_models/Llama-3.2-ru-tpro-1B/checkpoint-0", "Llama-3.2-ru-tpro-1B"),
    ]

    variants = []

    for model_checkpoint, model_slug in checkpoints:
        tokenizer_name = "ru-giga" if "ru-giga" in model_slug else "ru-tpro"

        # Embeddings-only training WITHOUT linear projection
        variants.append((
            f"ft_{tokenizer_name}_emb_lmhead_lr1e4",
            f"Llama 1B {tokenizer_name}, embeddings+lm_head, lr=1e-4, 128k-tok",
            "embeddings_lm_head",
            model_checkpoint,
            model_slug,
            per_device_train_batch_size,
            gradient_accumulation_steps,
            [],
        ))

        # Embeddings-only training WITH linear projection (low_dim=2048, no bias)
        variants.append((
            f"ft_{tokenizer_name}_emb_lp2048_nobias_lr1e4",
            f"Llama 1B {tokenizer_name}, embeddings+lm_head + LP(2048, no bias), lr=1e-4, 128k-tok",
            "embeddings_linear_projection_pretrained_lm_head",
            model_checkpoint,
            model_slug,
            per_device_train_batch_size,
            gradient_accumulation_steps,
            ["--embedding_low_dim 2048", "--embedding_linear_projection_bias false"],
        ))

        # Full model unfreeze WITHOUT linear projection
        # Use smaller batch size for full unfreeze
        variants.append((
            f"ft_{tokenizer_name}_full_lr1e4",
            f"Llama 1B {tokenizer_name}, full unfreeze, lr=1e-4, 128k-tok",
            "full",
            model_checkpoint,
            model_slug,
            2,  # smaller batch size for full unfreeze
            16,  # gradient_accumulation_steps = 16 to maintain total_batch_size=128
            [],
        ))

        # Full model unfreeze WITH linear projection (low_dim=2048, no bias)
        variants.append((
            f"ft_{tokenizer_name}_full_lp2048_nobias_lr1e4",
            f"Llama 1B {tokenizer_name}, full unfreeze + LP(2048, no bias), lr=1e-4, 128k-tok",
            "full_unfreeze_with_linear_projection",
            model_checkpoint,
            model_slug,
            2,  # smaller batch size for full unfreeze
            16,  # gradient_accumulation_steps = 16 to maintain total_batch_size=128
            ["--embedding_low_dim 2048", "--embedding_linear_projection_bias false"],
        ))

        # LoRA (r=256, rsLoRA) WITH linear projection (low_dim=2048, no bias)
        variants.append((
            f"ft_{tokenizer_name}_lora_lp2048_nobias_lr1e4",
            f"Llama 1B {tokenizer_name}, LoRA (r=256, rsLoRA) + LP(2048, no bias), lr=1e-4, 128k-tok",
            "lora_with_linear_projection",
            model_checkpoint,
            model_slug,
            4,  # LoRA allows larger batch size than full unfreeze
            8,  # gradient_accumulation_steps = 8 to maintain total_batch_size=128
            ["--embedding_low_dim 2048", "--embedding_linear_projection_bias false"],
        ))

    configs = []
    for description_short, description, opt_params, model_checkpoint, model_slug, batch_size, grad_accum, extra_args in variants:
        args_parts = [
            f"--model_checkpoint {model_checkpoint}",
            f"--dataset {dataset}",
            f"--limit_dataset_items {limit_dataset_items}",
            f"--gradient_accumulation_steps {grad_accum}",
            f"--per_device_train_batch_size {batch_size}",
            f"--max_sequence_length {max_sequence_length}",
            f"--max_steps {max_steps}",
            f"--warmup_steps {warmup_steps}",
            f"--save_steps {save_steps}",
            f"--optimized_params {opt_params}",
            f"--learning_rate {learning_rate}",
            f"--weight_decay {weight_decay}",
        ]
        args_parts.extend(extra_args)
        args_for_hash = " ".join(args_parts).strip()
        cmd_hash = hashlib.sha1(args_for_hash.encode("utf-8")).hexdigest()[:8]
        output_dir = os.path.join(
            f"artifacts/experiments_in_progress/{experiment_group}",
            f"{model_slug}_{description_short}_{cmd_hash}",
        )
        configs.append({
            "args": args_for_hash,
            "output_dir": output_dir,
            "description": f"{description}",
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

        finished_output_dir = output_dir.replace("/experiments_in_progress/", "/experiments/")
        if os.path.isdir(finished_output_dir) and not args.force:
            print(f"\033[33mSkipping: matching experiment already exists at:\033[0m {finished_output_dir}")
            continue
        elif os.path.isdir(output_dir) and args.force:
            print(f"\033[35mForce enabled: re-running even though directory exists:\033[0m {output_dir}")

        base_cmd = (
            f"cd {workdir} && ./scripts/jobs/prepare_multinode_accelerate.sh scripts/train.py {training_args} --disable_tqdm 1 --output_dir {output_dir} --logging_dir {output_dir}/logs "
        )

        job_desc = (
            f"[embeds_optim/{experiment_slug}]: {description} {cmd_hash} "
            f"#{author_name} #rnd #multimodal #notify_completed @{telegram_nick}"
        )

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

    out = {"jobs": launched_jobs, "launched": len(launched_jobs)}
    print("__TRAINING_JOBS_JSON__")
    print(json.dumps(out))

import argparse
import hashlib
import os
from itertools import product
from typing import List, Optional

from mls.manager.job.utils import get_in_progress_jobs, training_job_api_from_profile


def build_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch training jobs over a configurable grid.")


    # General execution/runtime configuration
    parser.add_argument(
        "--python_path",
        # default="/workspace-SR004.nfs2/d.tarasov/envs/compression_horizon/bin/python",
        required=True,
        help="Absolute path to the Python interpreter inside the target environment.",
    )
    parser.add_argument(
        "--profile",
        default="default",
        help="Profile name for training_job_api_from_profile.",
    )

    # Job description
    parser.add_argument(
        "--experiment_slug",
        required=True,
        help="Project slug: jobs description will start with this slug. Must be short not more 4 symbols.",
    )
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
    python_path = args.python_path

    client, extra_options = training_job_api_from_profile(args.profile)

    author_name = args.author_name
    telegram_nick = args.telegram_nick

    # Get in-progress jobs once at the start
    region = extra_options["region"]
    in_progress_jobs = get_in_progress_jobs()
    in_progress_job_descs = {job.get("job_desc", "") for job in in_progress_jobs}

    hybrid_alpha_values = parse_hybrid_alpha_list(args.hybrid_alphas)

    jobs_planned = 0
    jobs_launched = 0
    jobs_dry = 0

    for (
        model_checkpoint,
    ) in product(
        model_checkpoints,
    ):
        jobs_planned += 1
        # Build arguments-only string (exactly what the script receives) for hashing
        args_parts = [
            f"--dtype {args.dtype}",
            f"--random_seed {random_seed}",
        ]

        args_for_hash = " ".join(args_parts).strip()
        cmd_hash8 = hashlib.sha1(args_for_hash.encode("utf-8")).hexdigest()[:8]
        output_dir = os.path.join("artifacts/experiments", f"{prefix}_{cmd_hash8}")

        # If the directory already exists, treat as duplicate and skip
        if os.path.isdir(output_dir) and not args.force:
            print(f"\033[33mSkipping: matching experiment already exists at:\033[0m {output_dir}")
            continue
        elif os.path.isdir(output_dir) and args.force:
            print(f"\033[35mForce enabled: re-running even though directory exists:\033[0m {output_dir}")

        # Compose full command with explicit output_dir
        base_cmd = (
            f"cd {workdir} && {python_path} scripts/activation_distillation.py {args_for_hash} --output_dir {output_dir} "
        )

        job_desc = (
            f"CH: {cmd_hash8} init={embedding_init_method} "
            f"#{author_name} #rnd #multimodal #notify_completed {telegram_nick}"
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
            },
            "instance_type": args.instance_type,
            "region": extra_options["region"],
            "type": "binary_exp",
            "shm_size_class": "medium",
            "base_image": args.base_image,
            "n_workers": args.n_workers,
            "processes_per_worker": args.processes_per_worker,
        }

        print(f"\033[32m Would launch with description:\033[0m {job_desc}")
        print(f"\033[90m     Command: {base_cmd}\033[0m")
        jobs_dry += 1
        if args.dry:
            continue

        result = client.run_job(payload=payload)
        jobs_launched += 1
        print(embedding_init_method, random_seed, max_sequence_length, result)

    if args.dry:
        print(f"[DRY] Total jobs planned: {jobs_planned}")
        print(f"[DRY] Jobs printed (dry): {jobs_dry}")
    else:
        print(f"Total jobs planned: {jobs_planned}")
        print(f"Jobs launched: {jobs_launched}")

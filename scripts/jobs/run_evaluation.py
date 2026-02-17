import argparse
import hashlib
import json
import os
import sys
from itertools import product
from typing import List, Optional

from mls.manager.job.utils import get_in_progress_jobs, training_job_api_from_profile

from my.constants import BENCHMARK_GROUPS


def build_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch training jobs over a configurable grid.")

    # Output format for automation (e.g. bot parsing)
    parser.add_argument(
        "--output",
        choices=("text", "json"),
        default="text",
        help="Output format: text (default) or json. When json, prints only launched_jobs JSON to stdout.",
    )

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

    # Eval script args
    parser.add_argument(
        "--benchmark_group",
        default="all",
        choices=BENCHMARK_GROUPS.keys(),
        help="Benchmark group:" + ", ".join(BENCHMARK_GROUPS.keys()),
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


def _log(msg: str, output_json: bool) -> None:
    """Print to stdout (text mode) or stderr (json mode) so JSON is the only stdout in json mode."""
    if output_json:
        print(msg, file=sys.stderr)
    else:
        print(msg)


if __name__ == "__main__":
    args = build_args()
    output_json = args.output == "json"

    workdir = os.getcwd()
    workdir = workdir.replace('/mnt/virtual_ai0001053-00054_SR004-nfs2/', '/workspace-SR004.nfs2/')

    python_path = sys.executable
    env_prefix = python_path.removesuffix("/python").replace('/home/jovyan/.mlspace/envs/', '/workspace-SR004.nfs2/d.tarasov/envs/')
    _log(f"env_prefix={env_prefix}", output_json)
    _log(f"workdir={workdir}", output_json)

    client, extra_options = training_job_api_from_profile(args.profile)

    author_name = args.author_name
    telegram_nick = args.telegram_nick
    experiment_slug = "MyLLM"
    num_gpus = 1
    instance_type = f"a100.{num_gpus}gpu"

    # Get in-progress jobs once at the start
    region = extra_options["region"]
    in_progress_jobs = get_in_progress_jobs()
    in_progress_job_descs = {job.get("job_desc", "") for job in in_progress_jobs}

    # Compose full command with explicit output_dir

    if args.force:
        force = " --force "
    else:
        force = " "

    base_cmd = (
        f"cd {workdir} && ./scripts/jobs/prepare_multinode_accelerate.sh scripts/eval.py --benchmark_group {args.benchmark_group} {force} "
    )

    job_desc = (
        f"[embeds_optim/{experiment_slug}]: Eval benchmark_group={args.benchmark_group} force={args.force} "
        f"#{author_name} #rnd #multimodal #notify_completed @{telegram_nick}"
    )

    launched_jobs: List[dict] = []

    # Check if job with same description already exists in queue
    if job_desc in in_progress_job_descs and not args.force:
        _log(f"\033[33mSkipping: job already in queue with description:\033[0m {job_desc}", output_json)
    else:
        payload = {
            "script": base_cmd,
            "job_desc": job_desc,
            "env_variables": {
                "PYTHONPATH": "./src",
                "HF_HOME": "/workspace-SR004.nfs2/.cache/huggingface",
                "ENV_PREFIX": env_prefix,
                "WORKDIR": workdir,
                "NLTK_DATA": "/workspace-SR004.nfs2/nltk_data",
                "CUDA_LAUNCH_BLOCKING": "1",
            },
            "instance_type": instance_type,
            "region": extra_options["region"],
            "type": "binary_exp",
            "shm_size_class": "medium",
            "base_image": args.base_image,
            "n_workers": 1,
            "processes_per_worker": 1,
        }

        _log(f"\033[32m Would launch with description:\033[0m {job_desc}", output_json)
        _log(f"\033[90m     Command: {base_cmd}\033[0m", output_json)

        if args.dry:
            _log(f"[DRY] Jobs printed (dry).", output_json)
        else:
            result = client.run_job(payload=payload)
            job_name = result.get("job_name") if isinstance(result, dict) else None
            launched_jobs.append({
                "job_name": job_name,
                "job_desc": job_desc,
                "result": result,
            })
            _log(f"Job launched. {result}", output_json)

    if output_json:
        jobs = [{"job_name": e.get("job_name"), "job_desc": e.get("job_desc")} for e in launched_jobs]
        print(json.dumps({"jobs": jobs, "launched": len(launched_jobs)}, ensure_ascii=False, default=str))

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List

from mls.manager.job.utils import get_in_progress_jobs, training_job_api_from_profile

from my.constants import BENCHMARK_GROUPS, benchmarks_for_checkpoint


def _checkpoint_has_all_benchmark_results(checkpoint: Path, benchmarks: tuple) -> bool:
    """Return True if checkpoint has evaluation/<benchmark>.json for every benchmark."""
    eval_dir = checkpoint / "evaluation"
    if not eval_dir.is_dir():
        return False
    return all((eval_dir / f"{b}.json").exists() for b in benchmarks)


def _checkpoint_step(path: Path) -> int:
    """Extract step number from checkpoint dir name (e.g. checkpoint-1000 -> 1000)."""
    name = path.name
    if name.startswith("checkpoint-"):
        try:
            return int(name.split("-", 1)[1])
        except ValueError:
            pass
    return -1


def _filter_to_last_checkpoints(checkpoints: List[Path]) -> List[Path]:
    """Keep only the checkpoint with the highest step per model directory (same parent)."""
    if not checkpoints:
        return checkpoints
    by_parent: dict[Path, Path] = {}
    for p in checkpoints:
        parent = p.parent
        step = _checkpoint_step(p)
        if parent not in by_parent or step > _checkpoint_step(by_parent[parent]):
            by_parent[parent] = p
    return sorted(by_parent.values())


def _is_checkpoint_dir(path: Path) -> bool:
    """Return True if path is a model checkpoint dir (has config.json or adapter_config.json for LoRA)."""
    return path.is_dir() and ((path / "config.json").exists() or (path / "adapter_config.json").exists())


def _discover_checkpoints(root: Path, model_filter=None) -> List[Path]:
    """Traverse directory tree under root and collect all checkpoint dirs (checkpoint-* with config.json or adapter_config.json)."""
    checkpoints = []
    if not root.is_dir():
        return checkpoints
    for path in root.rglob("checkpoint-*"):
        if _is_checkpoint_dir(path):
            path_resolved = path.resolve()
            if model_filter is not None and model_filter not in str(path_resolved):
                continue
            checkpoints.append(path_resolved)
    return sorted(checkpoints)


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
    parser.add_argument(
        "--model_filter",
        default=None,
        help="Only launch jobs for checkpoints whose path contains this substring.",
    )
    parser.add_argument(
        "--in_progress",
        action="store_true",
        help="Discover checkpoints under artifacts/experiments_in_progress/ instead of artifacts/experiments/.",
    )
    parser.add_argument(
        "--all_checkpoints",
        action="store_true",
        help="Launch jobs for all discovered checkpoints. Default: only the latest checkpoint per model (highest step).",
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
    in_progress_jobs = get_in_progress_jobs()
    in_progress_job_descs = {job.get("job_desc", "") for job in in_progress_jobs}

    if args.force:
        force = " --force "
    else:
        force = " "

    project_root = Path(os.getcwd())
    if args.in_progress:
        artifacts_root = (project_root / "artifacts" / "experiments_in_progress").resolve()
    else:
        artifacts_root = (project_root / "artifacts" / "experiments").resolve()

    checkpoints = _discover_checkpoints(artifacts_root, model_filter=args.model_filter)
    if not args.all_checkpoints:
        checkpoints = _filter_to_last_checkpoints(checkpoints)
    if not checkpoints:
        _log(f"No checkpoints found under {artifacts_root} — nothing to launch.", output_json)
        if output_json:
            print(json.dumps({"jobs": [], "launched": 0}, ensure_ascii=False, default=str))
        sys.exit(0)

    benchmarks_for_group = BENCHMARK_GROUPS[args.benchmark_group]
    checkpoints_to_evaluate = []
    for checkpoint in checkpoints:
        try:
            rel_checkpoint = checkpoint.relative_to(project_root)
        except ValueError:
            rel_checkpoint = checkpoint

        effective_benchmarks = benchmarks_for_checkpoint(checkpoint, benchmarks_for_group)
        if _checkpoint_has_all_benchmark_results(checkpoint, effective_benchmarks) and not args.force:
            _log(f"\033[33mSkipping: all benchmark results exist:\033[0m {rel_checkpoint}", output_json)
            continue
        checkpoints_to_evaluate.append(checkpoint)

    checkpoints = checkpoints_to_evaluate

    _log(f"Found {len(checkpoints)} checkpoint(s) to evaluate.", output_json)
    launched_jobs: List[dict] = []

    for checkpoint in checkpoints:
        try:
            rel_checkpoint = checkpoint.relative_to(project_root)
        except ValueError:
            rel_checkpoint = checkpoint
        base_cmd = (
            f"cd {workdir} && ./scripts/jobs/prepare_multinode_accelerate.sh scripts/eval.py "
            f"--benchmark_group {args.benchmark_group} --checkpoint {rel_checkpoint} {force}"
        )
        job_desc = (
            f"[embeds_optim/{experiment_slug}]: Eval benchmark_group={args.benchmark_group} "
            f"checkpoint={rel_checkpoint} force={args.force} "
            f"#{author_name} #rnd #multimodal #notify_completed @{telegram_nick}"
        )

        if job_desc in in_progress_job_descs and not args.force:
            _log(f"\033[33mSkipping: job already in queue:\033[0m {job_desc}", output_json)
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

        _log(f"\033[32mWould launch:\033[0m {job_desc}", output_json)
        _log(f"\033[90m    Command: {base_cmd}\033[0m", output_json)

        if args.dry:
            continue
        result = client.run_job(payload=payload)
        job_name = result.get("job_name") if isinstance(result, dict) else None
        launched_jobs.append({
            "job_name": job_name,
            "job_desc": job_desc,
            "result": result,
        })
        in_progress_job_descs.add(job_desc)
        _log(f"Job launched. {result}", output_json)

    if args.dry:
        _log(f"[DRY] {len(checkpoints)} job(s) would be launched.", output_json)

    if output_json:
        jobs = [{"job_name": e.get("job_name"), "job_desc": e.get("job_desc")} for e in launched_jobs]
        print(json.dumps({"jobs": jobs, "launched": len(launched_jobs)}, ensure_ascii=False, default=str))

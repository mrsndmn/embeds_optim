#!/usr/bin/env python3
"""Run LightEval benchmarks for one or more model checkpoints and save results per benchmark."""

import argparse
import fcntl
import json
import numbers
import os
import sys
import tempfile
from pathlib import Path
import torch

from transformers import AutoModelForCausalLM

from my.models.llama.modeling_llama import MyLlamaForCausalLM  # noqa: F401 - register with AutoModelForCausalLM

from lighteval.logging.evaluation_tracker import EvaluationTracker
from lighteval.models.transformers.transformers_model import TransformersModel, TransformersModelConfig
from lighteval.pipeline import ParallelismManager, Pipeline, PipelineParameters

from my.constants import BENCHMARK_GROUPS, BENCHMARK_TO_EVAL_BATCH_SIZE, BENCHMARK_TO_MAX_NEW_TOKENS, is_generative_bench

class NoopEvaluationTracker(EvaluationTracker):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("output_dir", tempfile.mkdtemp())
        super().__init__(*args, **kwargs)

    def save(self):
        pass


def _to_json_serializable(obj):
    """Recursively convert object to JSON-serializable form (handles lighteval result objects)."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, numbers.Number):
        return float(obj)
    if isinstance(obj, dict):
        return {k: _to_json_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_serializable(x) for x in obj]
    if hasattr(obj, "__dict__"):
        return _to_json_serializable(vars(obj))
    return str(obj)


def _benchmark_to_filename(benchmark: str) -> str:
    """Convert benchmark name to a safe filename (e.g. arc:easy -> arc_easy)."""
    return benchmark.replace(":", "_").replace("|", "_")


def _check_checkpoint(path: Path) -> Path:
    """Resolve to absolute path and ensure it exists. Exits on failure."""
    resolved = path.resolve()
    if not resolved.is_dir():
        print(f"Error: model checkpoint path does not exist or is not a directory: {resolved}", file=sys.stderr)
        sys.exit(1)
    return resolved


def _checkpoint_step(path: Path) -> int:
    """Extract step number from checkpoint dir name (e.g. checkpoint-1000 -> 1000)."""
    name = path.name
    if name.startswith("checkpoint-"):
        try:
            return int(name.split("-", 1)[1])
        except ValueError:
            pass
    return -1


def _filter_to_last_checkpoints(checkpoints: list[Path]) -> list[Path]:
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


def _discover_checkpoints(root: Path, model_filter=None) -> list[Path]:
    """Traverse directory tree under root and collect all checkpoint dirs (checkpoint-* with config.json)."""
    checkpoints = []
    if not root.is_dir():
        return checkpoints
    for path in root.rglob("checkpoint-*"):
        if path.is_dir() and (path / "config.json").exists():
            path_resolved = path.resolve()
            if model_filter is not None and model_filter not in str(path_resolved):
                continue
            checkpoints.append(path_resolved)
    return sorted(checkpoints)


def main() -> None:

    import ssl
    ssl._create_default_https_context = ssl._create_unverified_context

    # LightEval task modules (e.g. ifeval, ifbench) require NLTK punkt. With multi-node/multi-process
    # runs, all processes would download concurrently and race on the same NLTK_DATA dir → FileExistsError.
    # Use a file lock so only one process downloads; others wait and then see the data.
    import nltk
    nltk_data_dir = os.environ.get("NLTK_DATA", os.path.expanduser("~/nltk_data"))
    os.makedirs(nltk_data_dir, exist_ok=True)
    lock_path = os.path.join(nltk_data_dir, ".nltk_download.lock")
    with open(lock_path, "a") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            nltk.download("punkt", quiet=True, download_dir=nltk_data_dir)
            nltk.download("punkt_tab", quiet=True, download_dir=nltk_data_dir)
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    parser = argparse.ArgumentParser(
        description="Evaluate one or more model checkpoints on one or more LightEval benchmarks.",
    )

    parser.add_argument(
        "--benchmark_group",
        default="all",
        choices=BENCHMARK_GROUPS.keys(),
        help="Benchmark group:" + ", ".join(BENCHMARK_GROUPS.keys()),
    )
    parser.add_argument(
        "--model_filter", "--model-filter",
        default=None,
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        metavar="PATH",
        help="Evaluate only this checkpoint directory. If not set, discover checkpoints under artifacts.",
    )
    parser.add_argument(
        "--all_checkpoints",
        action="store_true",
        help="Evaluate all discovered checkpoints. Default: only the latest checkpoint per model (highest step).",
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run evaluation even if result file already exists.",
    )
    parser.add_argument(
        "--in-progress",
        action="store_true",
        help="Evaluate in-progress job checkpoints (artifacts/experiments_in_progress/).",
    )
    parser.add_argument(
        "--dry",
        action="store_true",
        help="Print checkpoints and benchmarks to be evaluated and counts only; do not run evaluation.",
    )
    parser.add_argument(
        "--output",
        choices=("text", "json"),
        default="text",
        help="In --dry mode only: output format. json prints only expected_evaluations count to stdout.",
    )
    args = parser.parse_args()
    benchmark_group = BENCHMARK_GROUPS[args.benchmark_group]
    force = args.force

    if args.checkpoint is not None:
        model_paths = [_check_checkpoint(Path(args.checkpoint))]
    else:
        if args.in_progress:
            artifacts_root = Path("artifacts/experiments_in_progress").resolve()
        else:
            artifacts_root = Path("artifacts/experiments").resolve()
        model_paths = _discover_checkpoints(artifacts_root, model_filter=args.model_filter)
        if not args.all_checkpoints:
            model_paths = _filter_to_last_checkpoints(model_paths)

    if not model_paths:
        print(f"No checkpoints found under {artifacts_root} — nothing to evaluate.", file=sys.stderr)
        sys.exit(0)

    if args.dry:
        to_run = 0
        to_skip = 0
        for model_checkpoint in model_paths:
            evaluation_dir = model_checkpoint / "evaluation"
            for benchmark in benchmark_group:
                out_name = _benchmark_to_filename(benchmark)
                out_path = evaluation_dir / f"{out_name}.json"
                if out_path.exists() and not force:
                    to_skip += 1
                else:
                    to_run += 1
        if args.output == "json":
            print(json.dumps({"expected_evaluations": to_run}))
            return
        print("Checkpoints:")
        for p in model_paths:
            print(f"  {p}")
        print("\nBenchmarks:")
        for b in benchmark_group:
            print(f"  {b}")
        total = len(model_paths) * len(benchmark_group)
        print(f"\nStatistics:")
        print(f"  checkpoints: {len(model_paths)}")
        print(f"  benchmarks: {len(benchmark_group)}")
        print(f"  total (checkpoint, benchmark) pairs: {total}")
        print(f"  would run: {to_run}")
        print(f"  would skip (exists, use --force to re-run): {to_skip}")
        return

    print(f"Found {len(model_paths)} checkpoint(s)")

    for model_checkpoint in model_paths:
        evaluation_dir = model_checkpoint / "evaluation"
        evaluation_dir.mkdir(parents=True, exist_ok=True)

        hf_model = None  # loaded lazily on first benchmark that needs to run

        for benchmark in benchmark_group:
            out_name = _benchmark_to_filename(benchmark)
            out_path = evaluation_dir / f"{out_name}.json"
            if out_path.exists() and not force:
                print(f"Skipped (exists): {out_path}")
                continue

            if hf_model is None:
                hf_model = AutoModelForCausalLM.from_pretrained(
                    str(model_checkpoint), device_map="auto", torch_dtype=torch.bfloat16,
                    attn_implementation="flash_attention_2",
                )
                print("hf_model", type(hf_model), "benchmark_group", benchmark_group)

            evaluation_tracker = NoopEvaluationTracker()
            pipeline_params = PipelineParameters(
                launcher_type=ParallelismManager.ACCELERATE,
            )
            batch_size = BENCHMARK_TO_EVAL_BATCH_SIZE.get(benchmark, None)
            max_new_tokens = BENCHMARK_TO_MAX_NEW_TOKENS.get(benchmark, None)
            if is_generative_bench(benchmark):
                assert max_new_tokens is not None, "Max new tokens is required for generative benchmarks!"

            print(benchmark, "batch_size", batch_size, "max_new_tokens", max_new_tokens)
            config = TransformersModelConfig(
                model_name=str(model_checkpoint),
                batch_size=batch_size,
                generation_parameters={
                    'max_new_tokens': max_new_tokens,
                }
            )
            model = TransformersModel.from_model(hf_model, config)

            pipeline = Pipeline(
                model=model,
                pipeline_parameters=pipeline_params,
                evaluation_tracker=evaluation_tracker,
                tasks=benchmark,
                # max_samples=1,
            )
            results = pipeline.evaluate()
            pipeline.show_results()
            full_results = pipeline.get_results()

            with open(out_path, "w") as f:
                json.dump(_to_json_serializable(full_results), f, indent=2)

            print(f"Saved: {out_path}")

        if len(benchmark_group) > 1 and 'full_results' in locals():
            del full_results, results, pipeline, model

        if hf_model is not None:
            del hf_model
            torch.cuda.empty_cache()

if __name__ == "__main__":
    main()

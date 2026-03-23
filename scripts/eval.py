#!/usr/bin/env python3
"""Run LightEval benchmarks for one or more model checkpoints and save results per benchmark."""

import argparse
import dataclasses
import fcntl
import json
import numbers
import os
import sys
import tempfile
import time
from pathlib import Path
import torch

from transformers import AutoModelForCausalLM

from my.models.llama.modeling_llama import MyLlamaForCausalLM  # noqa: F401 - register with AutoModelForCausalLM

from lighteval.logging.evaluation_tracker import EvaluationTracker
from lighteval.models.model_output import ModelResponse
from lighteval.models.transformers.transformers_model import TransformersModel, TransformersModelConfig
from lighteval.pipeline import ParallelismManager, Pipeline, PipelineParameters
from lighteval.tasks.lighteval_task import LightevalTask
from lighteval.utils import cache_management as lighteval_cache_management

from my.constants import (
    BENCHMARK_GROUPS,
    BENCHMARK_TO_EVAL_BATCH_SIZE,
    BENCHMARK_TO_MAX_NEW_TOKENS,
    benchmarks_for_checkpoint,
    is_generative_bench,
)

# Valid ModelResponse field names; parquet/pandas can produce dicts with int keys (e.g. 1517) that must be dropped
_MODEL_RESPONSE_FIELDS = {f.name for f in dataclasses.fields(ModelResponse)}

# ---------------------------------------------------------------------------
# Root cause of duplicate sample_id in lighteval cache (PIQA and any multi-split task)
# ---------------------------------------------------------------------------
# Why doc.id is duplicated (lighteval bug):
#   In lighteval/tasks/lighteval_task.py, _get_docs_from_split() does:
#     for split in splits:  # e.g. ["validation", "test"] for PIQA
#       for ix, item in enumerate(self.dataset[split]):
#         doc.id = str(ix)   # <-- ix is index WITHIN split, not global
#   So validation row 1517 and test row 1517 both get doc.id = "1517". With
#   evaluation_splits=["validation", "test"] (see piqa.py), we get two different
#   docs (different content) with the same id.
#
# Downstream:
# 1) cache_samples() does all_samples = existing_data + new_data and never
#    deduplicates; (sample_id, sampling_method) filter uses a set so both 1517
#    rows pass as "new" and both get written.
# 2) get_samples_from_cache() uses .set_index("sample_id") and .loc[doc.id];
#    with duplicate index, .loc returns a DataFrame and _load_sample breaks.
#
# We patch _load_sample (read path) and cache_samples (write path) to tolerate
# and prevent duplicates.


def _patched_load_sample(self, sample):
    """Load a sample from cache: handle duplicate sample_id (take one row), filter to valid fields, convert arrays to lists."""
    import pandas as pd
    # Duplicate sample_id in cache -> .loc[doc.id] returns a DataFrame; take a single row (last = most recent)
    if isinstance(sample, pd.DataFrame):
        sample = sample.iloc[-1]
    if isinstance(sample, pd.core.series.Series):
        sample = json.loads(sample.to_json())
    raw = sample["sample"]
    if isinstance(raw, dict):
        raw = {k: v for k, v in raw.items() if str(k) in _MODEL_RESPONSE_FIELDS}
        # ModelResponse expects lists; parquet/pandas often give numpy arrays
        raw = _dict_arrays_to_lists(raw)
    return ModelResponse(**raw)


def _dict_arrays_to_lists(obj):
    """Recursively convert numpy arrays in a dict to lists (for ModelResponse from cache)."""
    import numpy as np
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _dict_arrays_to_lists(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_dict_arrays_to_lists(x) for x in obj]
    return obj


def _patched_cache_samples(self, docs, results, task_ids, sampling_method):
    """Wrap lighteval cache_samples then deduplicate parquet by sample_id (last wins)."""
    from datasets import Dataset, load_dataset

    lighteval_cache_management.SampleCache._original_cache_samples(
        self, docs, results, task_ids, sampling_method
    )
    for task_id in task_ids:
        if task_id.sampling_method != sampling_method:
            continue
        cache_file = self.get_cache_path(task_id)
        if not cache_file.exists():
            continue
        try:
            dataset = load_dataset("parquet", data_files=str(cache_file), split="train")
            data = dataset.to_list()
            by_id = {row["sample_id"]: row for row in data}
            if len(by_id) < len(data):
                Dataset.from_list(list(by_id.values())).to_parquet(str(cache_file))
                self.existing_indices[task_id] = list(by_id.keys())
        except Exception:
            pass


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


def _is_checkpoint_dir(path: Path) -> bool:
    """Return True if path is a model checkpoint dir (has config.json or adapter_config.json for LoRA)."""
    return path.is_dir() and ((path / "config.json").exists() or (path / "adapter_config.json").exists())


def _is_lora_checkpoint(path: Path) -> bool:
    """Return True if the checkpoint directory contains a PEFT/LoRA adapter (adapter_config.json)."""
    return (path / "adapter_config.json").exists()


def _discover_checkpoints(root: Path, model_filter=None) -> list[Path]:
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


def _load_lora_model(checkpoint_path: Path):
    """Load a LoRA checkpoint: load the base model, then apply the PEFT adapter and merge weights.

    LoRA checkpoints contain adapter_config.json (with base_model_name_or_path) and
    adapter_model.safetensors, but no config.json or full model weights. We:
    1. Read adapter_config.json to find the base model path.
    2. Load the base model via AutoModelForCausalLM (which picks up MyLlamaForCausalLM).
    3. Load the LoRA adapter on top via PeftModel.from_pretrained.
    4. Merge LoRA weights into the base model for efficient inference.
    """
    from peft import PeftModel

    adapter_config_path = checkpoint_path / "adapter_config.json"
    with open(adapter_config_path) as f:
        adapter_cfg = json.load(f)

    base_model_path = adapter_cfg.get("base_model_name_or_path")
    if base_model_path is None:
        raise ValueError(
            f"adapter_config.json at {checkpoint_path} does not contain 'base_model_name_or_path'"
        )

    # Resolve relative paths (e.g. "artifacts/experiments/original_models/...") against project root
    base_model_path = Path(base_model_path)
    if not base_model_path.is_absolute():
        # Try relative to the project root (cwd)
        candidate = Path.cwd() / base_model_path
        if candidate.exists():
            base_model_path = candidate
        else:
            raise FileNotFoundError(
                f"Base model path from adapter_config.json not found: {base_model_path} "
                f"(also tried {candidate})"
            )

    print(f"[LoRA] Loading base model from: {base_model_path}")
    base_model = AutoModelForCausalLM.from_pretrained(
        str(base_model_path),
        device_map="auto",
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    )

    print(f"[LoRA] Applying adapter from: {checkpoint_path}")
    lora_model = PeftModel.from_pretrained(
        base_model,
        str(checkpoint_path),
        torch_dtype=torch.bfloat16,
    )

    print("[LoRA] Merging adapter weights into base model")
    merged_model = lora_model.merge_and_unload()

    return merged_model


def _apply_test_split_only():
    """Force all LightevalTask instances to use only the 'test' split (avoids validation + duplicate doc.id)."""
    _orig_init = LightevalTask.__init__

    def _init_with_test_split_only(self, config):
        _orig_init(self, config)
        if "test" in self.evaluation_split:
            self.evaluation_split = ["test"]

    LightevalTask.__init__ = _init_with_test_split_only


def main() -> None:
    # Patch lighteval cache: load (handle duplicates + invalid keys), write (dedupe by sample_id)
    lighteval_cache_management.SampleCache._load_sample = _patched_load_sample
    lighteval_cache_management.SampleCache._original_cache_samples = (
        lighteval_cache_management.SampleCache.cache_samples
    )
    lighteval_cache_management.SampleCache.cache_samples = _patched_cache_samples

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
    parser.add_argument(
        "--test-split-only",
        default=True,
        help="Use only the 'test' dataset split for all benchmarks (overrides task defaults like validation+test).",
    )
    args = parser.parse_args()
    if args.test_split_only:
        _apply_test_split_only()
        print("Using test split only for all benchmarks.")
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
            effective = benchmarks_for_checkpoint(model_checkpoint, benchmark_group)
            evaluation_dir = model_checkpoint / "evaluation"
            for benchmark in effective:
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
        all_effective = set()
        for p in model_paths:
            all_effective.update(benchmarks_for_checkpoint(p, benchmark_group))
        print("\nBenchmarks (effective per checkpoint, _ru excluded for non-original/non-ru-vocab):")
        for b in sorted(all_effective):
            print(f"  {b}")
        total = sum(len(benchmarks_for_checkpoint(p, benchmark_group)) for p in model_paths)
        print(f"\nStatistics:")
        print(f"  checkpoints: {len(model_paths)}")
        print(f"  benchmarks (base group): {len(benchmark_group)}")
        print(f"  total (checkpoint, benchmark) pairs: {total}")
        print(f"  would run: {to_run}")
        print(f"  would skip (exists, use --force to re-run): {to_skip}")
        return

    print(f"Found {len(model_paths)} checkpoint(s)")

    for model_checkpoint in model_paths:
        evaluation_dir = model_checkpoint / "evaluation"
        evaluation_dir.mkdir(parents=True, exist_ok=True)

        effective_benchmarks = benchmarks_for_checkpoint(model_checkpoint, benchmark_group)
        hf_model = None  # loaded lazily on first benchmark that needs to run

        for benchmark in effective_benchmarks:
            out_name = _benchmark_to_filename(benchmark)
            out_path = evaluation_dir / f"{out_name}.json"
            if out_path.exists() and not force:
                print(f"Skipped (exists): {out_path}")
                continue

            if hf_model is None:
                if _is_lora_checkpoint(model_checkpoint):
                    hf_model = _load_lora_model(model_checkpoint)
                else:
                    hf_model = AutoModelForCausalLM.from_pretrained(
                        str(model_checkpoint), device_map="auto", torch_dtype=torch.bfloat16,
                        attn_implementation="flash_attention_2",
                    )
                print("hf_model", type(hf_model), "effective_benchmarks", effective_benchmarks)

            evaluation_tracker = NoopEvaluationTracker()
            pipeline_params = PipelineParameters(
                launcher_type=ParallelismManager.ACCELERATE,
            )
            batch_size = BENCHMARK_TO_EVAL_BATCH_SIZE.get(benchmark, None)
            max_new_tokens = BENCHMARK_TO_MAX_NEW_TOKENS.get(benchmark, None)
            if is_generative_bench(benchmark):
                assert max_new_tokens is not None, "Max new tokens is required for generative benchmarks!"

            print(benchmark, "batch_size", batch_size, "max_new_tokens", max_new_tokens)
            # Use a cache dir per checkpoint to avoid corrupted/incompatible global lighteval cache
            # (e.g. TypeError: ModelResponse() got multiple values for keyword argument '1517')
            cache_dir = str(model_checkpoint / ".lighteval_cache")
            config = TransformersModelConfig(
                model_name=str(model_checkpoint),
                batch_size=batch_size,
                cache_dir=cache_dir,
                generation_parameters={
                    'max_new_tokens': max_new_tokens,
                }
            )
            model = TransformersModel.from_model(hf_model, config)

            # Retry loop for transient network errors (e.g. httpx.ReadTimeout during dataset download)
            max_retries = 3
            for attempt in range(1, max_retries + 1):
                try:
                    pipeline = Pipeline(
                        model=model,
                        pipeline_parameters=pipeline_params,
                        evaluation_tracker=evaluation_tracker,
                        tasks=benchmark,
                        # max_samples=1,
                    )
                    results = pipeline.evaluate()
                    break
                except (ConnectionError, TimeoutError, OSError) as exc:
                    if attempt < max_retries:
                        wait = 30 * attempt
                        print(f"[RETRY] Attempt {attempt}/{max_retries} failed for {benchmark}: {exc}. Retrying in {wait}s...")
                        time.sleep(wait)
                    else:
                        raise
                except Exception as exc:
                    # Catch httpx/httpcore timeout errors that don't inherit from stdlib
                    exc_name = type(exc).__name__
                    if "Timeout" in exc_name or "ReadTimeout" in exc_name or "ConnectError" in exc_name:
                        if attempt < max_retries:
                            wait = 30 * attempt
                            print(f"[RETRY] Attempt {attempt}/{max_retries} failed for {benchmark}: {exc}. Retrying in {wait}s...")
                            time.sleep(wait)
                        else:
                            raise
                    else:
                        raise

            pipeline.show_results()
            full_results = pipeline.get_results()

            with open(out_path, "w") as f:
                json.dump(_to_json_serializable(full_results), f, indent=2)

            print(f"Saved: {out_path}")

        if len(effective_benchmarks) > 1 and 'full_results' in locals():
            del full_results, results, pipeline, model

        if hf_model is not None:
            del hf_model
            torch.cuda.empty_cache()

if __name__ == "__main__":
    main()

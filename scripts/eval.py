#!/usr/bin/env python3
"""Run LightEval benchmarks for one or more model checkpoints and save results per benchmark."""

import argparse
import json
import numbers
import sys
import tempfile
from pathlib import Path
import torch

from transformers import AutoModelForCausalLM

from lighteval.logging.evaluation_tracker import EvaluationTracker
from lighteval.models.transformers.transformers_model import TransformersModel, TransformersModelConfig
from lighteval.pipeline import ParallelismManager, Pipeline, PipelineParameters

from my.constants import BENCHMARK_GROUPS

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



def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate one or more model checkpoints on one or more LightEval benchmarks.",
    )
    parser.add_argument(
        "--model",
        nargs="+",
        required=True,
        type=Path,
        help="Local path(s) to model checkpoint directory (must exist).",
    )
    parser.add_argument(
        "--benchmark_group",
        required=True,
        choices=BENCHMARK_GROUPS.keys(),
        help="Benchmark group:" + ", ".join(BENCHMARK_GROUPS.keys()),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run evaluation even if result file already exists.",
    )
    args = parser.parse_args()
    model_paths = [_check_checkpoint(p) for p in args.model]
    benchmark_group = BENCHMARK_GROUPS[args.benchmark_group]
    force = args.force


    for model_checkpoint in model_paths:
        evaluation_dir = model_checkpoint / "evaluation"
        evaluation_dir.mkdir(parents=True, exist_ok=True)

        hf_model = AutoModelForCausalLM.from_pretrained(str(model_checkpoint), device_map="auto", torch_dtype=torch.bfloat16)

        for benchmark in benchmark_group:
            out_name = _benchmark_to_filename(benchmark)
            out_path = evaluation_dir / f"{out_name}.json"
            if out_path.exists() and not force:
                print(f"Skipped (exists): {out_path}")
                continue

            evaluation_tracker = NoopEvaluationTracker()
            pipeline_params = PipelineParameters(launcher_type=ParallelismManager.NONE)
            config = TransformersModelConfig(model_name=str(model_checkpoint))
            model = TransformersModel.from_model(hf_model, config)

            pipeline = Pipeline(
                model=model,
                pipeline_parameters=pipeline_params,
                evaluation_tracker=evaluation_tracker,
                tasks=benchmark,
            )
            results = pipeline.evaluate()
            pipeline.show_results()
            full_results = pipeline.get_results()

            with open(out_path, "w") as f:
                json.dump(_to_json_serializable(full_results), f, indent=2)

            print(f"Saved: {out_path}")

        del hf_model

if __name__ == "__main__":
    main()

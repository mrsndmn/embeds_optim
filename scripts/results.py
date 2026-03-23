"""Dump evaluation results from artifacts: aggregate last checkpoints per experiment and print a table."""

import argparse
import json
from pathlib import Path

from tabulate import tabulate

# Preferred metric keys for display (first present wins)
PREFERRED_METRIC_KEYS = ("acc_norm", "acc", "ppl", "overall_ppl", "qem")


def extract_checkpoint_step(checkpoint_dir_name: str) -> int:
    """Parse step from directory name: checkpoint-12345 -> 12345."""
    try:
        return int(checkpoint_dir_name.split("-")[-1])
    except (ValueError, IndexError):
        return -1


def get_last_checkpoints_per_experiment(
    artifacts_root: Path,
    experiment_groups: list[str] | None,
    model_filter: str | None,
) -> list[tuple[str, str, Path]]:
    """
    Scan artifacts/experiments and return (experiment_name, model_slug, checkpoint_path)
    for the last checkpoint only in each experiment/model.
    """
    experiments_dir = artifacts_root / "experiments"
    if not experiments_dir.is_dir():
        return []

    rows: list[tuple[str, str, Path]] = []

    for exp_path in sorted(experiments_dir.iterdir()):
        if not exp_path.is_dir():
            continue
        experiment_name = exp_path.name
        if experiment_groups is not None and experiment_name not in experiment_groups:
            continue

        for model_path in sorted(exp_path.iterdir()):
            if not model_path.is_dir():
                continue
            model_slug = model_path.name
            if model_filter is not None and model_filter.lower() not in model_slug.lower():
                continue

            checkpoints: list[tuple[int, Path]] = []
            for cp_path in model_path.iterdir():
                if not cp_path.is_dir() or not cp_path.name.startswith("checkpoint-"):
                    continue
                if (cp_path / "config.json").exists() or (cp_path / "adapter_config.json").exists():
                    step = extract_checkpoint_step(cp_path.name)
                    checkpoints.append((step, cp_path))

            if not checkpoints:
                continue
            last_step = max(s for s, _ in checkpoints)
            last_cp = next(p for s, p in checkpoints if s == last_step)
            rows.append((experiment_name, model_slug, last_cp))

    return rows


def read_benchmark_metric(checkpoint_path: Path, benchmark_filename_stem: str) -> str:
    """Read one benchmark JSON and return a short metric string for the table."""
    eval_file = checkpoint_path / "evaluation" / f"{benchmark_filename_stem}.json"
    if not eval_file.exists():
        return ""

    try:
        with open(eval_file) as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return ""

    results_all = data.get("results", {}).get("all")
    if results_all is None:
        results_all = data.get("results", data)

    value = None
    for key in PREFERRED_METRIC_KEYS:
        if key in results_all:
            value = results_all[key]
            break
    if value is None and isinstance(results_all, dict):
        # Fallback: first numeric value
        for v in results_all.values():
            if isinstance(v, (int, float)):
                value = v
                break
    if value is None:
        return ""

    if isinstance(value, (int, float)):
        if benchmark_filename_stem.replace("_", ":").startswith(("arc", "hellaswag", "mmlu")):
            value = value * 100
        return f"{value:.2f}"
    return str(value)


def collect_benchmark_stems(rows: list[tuple[str, str, Path]]) -> list[str]:
    """Collect all benchmark filename stems (without .json) from evaluation dirs."""
    stems: set[str] = set()
    for _, _, cp_path in rows:
        eval_dir = cp_path / "evaluation"
        if eval_dir.is_dir():
            for f in eval_dir.glob("*.json"):
                stems.add(f.stem)
    return sorted(stems)


def build_table(
    rows: list[tuple[str, str, Path]],
    benchmarks: list[str],
) -> list[list[str]]:
    """Build table rows: [experiment, model, bench1, bench2, ...]."""
    table_rows: list[list[str]] = []
    for experiment_name, model_slug, cp_path in rows:
        base = [experiment_name, model_slug]
        for bench in benchmarks:
            base.append(read_benchmark_metric(cp_path, bench))
        table_rows.append(base)
    return sorted(table_rows, key=lambda r: (r[0], r[1]))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Dump evaluation results for last checkpoints per experiment from artifacts.",
    )
    parser.add_argument(
        "--tablefmt",
        choices=("simple", "latex", "github"),
        default="github",
        help="Output table format.",
    )
    parser.add_argument(
        "--experiment_group",
        nargs="+",
        default=None,
        metavar="EXP",
        help="Only include these experiment names (paths under artifacts/experiments/).",
    )
    parser.add_argument(
        "--model",
        default=None,
        metavar="SUBSTR",
        help="Filter checkpoints by model: only include paths containing this substring.",
    )
    parser.add_argument(
        "--artifacts",
        type=Path,
        default=Path("artifacts"),
        help="Path to artifacts root (default: artifacts).",
    )
    args = parser.parse_args()

    artifacts_root = args.artifacts.resolve()
    rows = get_last_checkpoints_per_experiment(
        artifacts_root,
        experiment_groups=args.experiment_group,
        model_filter=args.model,
    )

    if not rows:
        print("No last checkpoints found.", flush=True)
        return

    benchmarks = collect_benchmark_stems(rows)
    headers = ["experiment", "model"] + benchmarks
    table_rows = build_table(rows, benchmarks)

    print(
        tabulate(
            table_rows,
            headers=headers,
            tablefmt=args.tablefmt,
            disable_numparse=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

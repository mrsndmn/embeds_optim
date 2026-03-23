#!/usr/bin/env python3
"""Visualize benchmark metrics across checkpoints for experiment/model series."""

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

PREFERRED_METRIC_KEYS = ("acc_norm", "acc", "ppl", "overall_ppl", "qem")

# Plot style (paper-like: pca_vs_sequence_length.py)
FONT_SIZE_TITLE = 16
FONT_SIZE_LABEL = 14
FONT_SIZE_LEGEND = 11
FONT_SIZE_TICK = 12
PLOT_LINEWIDTH = 2.5
PLOT_MARKERSIZE = 6
PLOT_DPI = 150
PLOT_GRID_ALPHA = 0.3


@dataclass(frozen=True)
class Series:
    experiment: str
    model: str
    checkpoints: list[tuple[int, Path]]

    @property
    def label(self) -> str:
        return f"{self.experiment}/{self.model}"


def parse_label_map(label_map_str: str | None) -> dict[str, str] | None:
    """Parse 'original:custom,original2:custom2' into mapping dict."""
    if label_map_str is None:
        return None

    label_map: dict[str, str] = {}
    for mapping in label_map_str.split(","):
        mapping = mapping.strip()
        if not mapping:
            continue
        if ":" not in mapping:
            raise ValueError(f"Invalid label mapping format: '{mapping}'. Expected 'original:custom'")
        original, custom = mapping.split(":", 1)
        label_map[original.strip()] = custom.strip()

    return label_map if label_map else None


def get_series_label(series: Series, label_map: dict[str, str] | None) -> str:
    """Get display label for a series with optional remapping."""
    if label_map is None:
        print("series.label", series.label, len(series.label))
        if len(series.label) > 30:
            return series.label[:10] + "..." + series.label[-10:]
        return series.label

    full = series.label
    experiment = series.experiment
    model = series.model
    exp_tail = experiment.split("_")[-1]

    for key in (full, experiment, exp_tail, model):
        if key in label_map:
            return label_map[key]
    return full


def extract_checkpoint_step(checkpoint_dir_name: str) -> int:
    """Parse step from directory name: checkpoint-12345 -> 12345."""
    try:
        return int(checkpoint_dir_name.split("-")[-1])
    except (ValueError, IndexError):
        return -1


def discover_series(
    artifacts_root: Path,
    experiment_groups: list[str] | None,
    model_filter: str | None,
) -> list[Series]:
    experiments_dir = artifacts_root / "experiments"
    if not experiments_dir.is_dir():
        return []

    model_filter_lc = model_filter.lower() if model_filter is not None else None
    result: list[Series] = []

    for exp_path in sorted(experiments_dir.iterdir()):
        if not exp_path.is_dir():
            continue
        experiment_name = exp_path.name
        if experiment_groups is not None and experiment_name not in experiment_groups:
            continue

        for model_path in sorted(exp_path.iterdir()):
            if not model_path.is_dir():
                continue
            model_name = model_path.name
            if model_filter_lc is not None and model_filter_lc not in model_name.lower():
                continue

            checkpoints: list[tuple[int, Path]] = []
            for cp_path in model_path.iterdir():
                if not cp_path.is_dir() or not cp_path.name.startswith("checkpoint-"):
                    continue
                step = extract_checkpoint_step(cp_path.name)
                if step < 0:
                    continue
                checkpoints.append((step, cp_path))

            if checkpoints:
                checkpoints.sort(key=lambda x: x[0])
                result.append(Series(experiment=experiment_name, model=model_name, checkpoints=checkpoints))

    return result


def discover_benchmarks(series_list: Iterable[Series]) -> list[str]:
    benchmarks: set[str] = set()
    for series in series_list:
        for _, cp_path in series.checkpoints:
            eval_dir = cp_path / "evaluation"
            if not eval_dir.is_dir():
                continue
            for result_file in eval_dir.glob("*.json"):
                benchmarks.add(result_file.stem)
    return sorted(benchmarks)


def _first_numeric_value(container: object) -> float | None:
    if isinstance(container, (int, float)):
        return float(container)
    if isinstance(container, dict):
        for value in container.values():
            numeric = _first_numeric_value(value)
            if numeric is not None:
                return numeric
    if isinstance(container, list):
        for value in container:
            numeric = _first_numeric_value(value)
            if numeric is not None:
                return numeric
    return None


def read_benchmark_metric(checkpoint_path: Path, benchmark: str, preferred_keys: tuple[str, ...]) -> float | None:
    eval_file = checkpoint_path / "evaluation" / f"{benchmark}.json"
    if not eval_file.exists():
        return None

    try:
        with open(eval_file) as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return None

    results_all = data.get("results", {}).get("all")
    if results_all is None:
        results_all = data.get("results", data)

    if isinstance(results_all, dict):
        for key in preferred_keys:
            value = results_all.get(key)
            if isinstance(value, (int, float)):
                return float(value)
            if isinstance(value, dict):
                for nested_key in ("value", "mean", "score"):
                    nested = value.get(nested_key)
                    if isinstance(nested, (int, float)):
                        return float(nested)

    return _first_numeric_value(results_all)


def _require_matplotlib():
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "matplotlib is required for plotting. Install it with:\n"
            "/home/jovyan/.mlspace/envs/embeds_optim/bin/python -m pip install matplotlib"
        ) from exc
    return plt


def plot_benchmark(
    benchmark: str,
    series_list: list[Series],
    preferred_keys: tuple[str, ...],
    out_file: Path,
    label_map: dict[str, str] | None,
) -> bool:
    plt = _require_matplotlib()
    color_cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", ["#1f77b4"])
    plt.figure(figsize=(10, 6))
    has_data = False

    for idx, series in enumerate(series_list):
        steps: list[int] = []
        values: list[float] = []
        for step, cp_path in series.checkpoints:
            metric = read_benchmark_metric(cp_path, benchmark, preferred_keys)
            if metric is None:
                continue
            steps.append(step)
            values.append(metric)

        if not steps:
            continue

        has_data = True
        color = color_cycle[idx % len(color_cycle)]
        plt.plot(
            steps,
            values,
            marker="o",
            linewidth=PLOT_LINEWIDTH,
            markersize=PLOT_MARKERSIZE,
            color=color,
            label=get_series_label(series, label_map),
        )

    if not has_data:
        plt.close()
        return False

    plt.title(benchmark, fontsize=FONT_SIZE_TITLE)
    plt.xlabel("Checkpoint step", fontsize=FONT_SIZE_LABEL)
    plt.ylabel("Metric value", fontsize=FONT_SIZE_LABEL)
    plt.legend(loc="best", fontsize=FONT_SIZE_LEGEND)
    plt.tick_params(axis="both", labelsize=FONT_SIZE_TICK)
    plt.grid(True, alpha=PLOT_GRID_ALPHA)
    plt.xlim(left=0)
    plt.ylim(bottom=0)
    plt.tight_layout()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_file, dpi=PLOT_DPI)
    plt.close()
    return True


def plot_benchmarks_single_figure(
    benchmarks: list[str],
    series_list: list[Series],
    preferred_keys: tuple[str, ...],
    out_file: Path,
    label_map: dict[str, str] | None,
) -> list[str]:
    plt = _require_matplotlib()
    color_cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", ["#1f77b4"])
    n = len(benchmarks)
    ncols = min(3, max(1, n))
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(5.0 * ncols, 3.6 * nrows), squeeze=False)
    axes_flat = list(axes.flatten())

    plotted: list[str] = []
    for idx, benchmark in enumerate(benchmarks):
        ax = axes_flat[idx]
        has_data = False
        for s_idx, series in enumerate(series_list):
            steps: list[int] = []
            values: list[float] = []
            for step, cp_path in series.checkpoints:
                metric = read_benchmark_metric(cp_path, benchmark, preferred_keys)
                if metric is None:
                    continue
                steps.append(step)
                values.append(metric)

            if not steps:
                continue

            has_data = True
            color = color_cycle[s_idx % len(color_cycle)]
            ax.plot(
                steps,
                values,
                marker="o",
                linewidth=PLOT_LINEWIDTH,
                markersize=PLOT_MARKERSIZE,
                color=color,
                label=get_series_label(series, label_map),
            )

        if has_data:
            plotted.append(benchmark)
            ax.set_title(benchmark, fontsize=FONT_SIZE_TITLE)
            ax.set_xlabel("Checkpoint step", fontsize=FONT_SIZE_LABEL)
            ax.set_ylabel("Metric value", fontsize=FONT_SIZE_LABEL)
            ax.legend(loc="best", fontsize=FONT_SIZE_LEGEND)
            ax.tick_params(axis="both", labelsize=FONT_SIZE_TICK)
            ax.grid(True, alpha=PLOT_GRID_ALPHA)
            ax.set_xlim(left=0)
            ax.set_ylim(bottom=0)
        else:
            ax.set_title(f"{benchmark} (no data)", fontsize=FONT_SIZE_TITLE)
            ax.axis("off")

    for idx in range(n, len(axes_flat)):
        axes_flat[idx].axis("off")

    fig.tight_layout()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file, dpi=PLOT_DPI)
    plt.close(fig)
    return plotted


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot benchmark metrics over checkpoints for experiment/model series under artifacts/experiments."
        )
    )
    parser.add_argument(
        "--artifacts",
        type=Path,
        default=Path("artifacts"),
        help="Path to artifacts root (default: artifacts).",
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
        help="Only include model directories containing this substring (case-insensitive).",
    )
    parser.add_argument(
        "--benchmarks",
        type=str,
        default="all",
        help="Which benchmarks to plot: 'all' or comma-separated list, e.g. 'arc,hellaswag,mmlu'.",
    )
    parser.add_argument(
        "--metric-keys",
        type=str,
        default=",".join(PREFERRED_METRIC_KEYS),
        help="Comma-separated preference order of metric keys from results['all'].",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for plots. Default: artifacts/plots/benchmarks_progress",
    )
    parser.add_argument(
        "--separate-figures",
        action="store_true",
        help="Save each benchmark in its own figure file (default: one figure with subplots).",
    )
    parser.add_argument(
        "--label-map",
        type=str,
        default=None,
        help=(
            "Comma-separated mappings for legend labels. "
            "Format: 'original1:custom1,original2:custom2'. "
            "Keys can match 'experiment/model', experiment name, experiment tail after last '_', or model name."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifacts_root = args.artifacts.resolve()
    output_dir = args.output_dir
    if output_dir is None:
        output_dir = artifacts_root / "plots" / "benchmarks_progress"
    output_dir = output_dir.resolve()

    preferred_keys = tuple(k.strip() for k in args.metric_keys.split(",") if k.strip())
    if not preferred_keys:
        preferred_keys = PREFERRED_METRIC_KEYS
    label_map = parse_label_map(args.label_map)

    series_list = discover_series(
        artifacts_root=artifacts_root,
        experiment_groups=args.experiment_group,
        model_filter=args.model,
    )
    if not series_list:
        print("No experiment/model series found.")
        return

    if args.benchmarks == "all":
        benchmarks = discover_benchmarks(series_list)
    else:
        benchmarks = [b.strip() for b in args.benchmarks.split(",") if b.strip()]

    if not benchmarks:
        print("No benchmarks found.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    if not args.separate_figures:
        out_file = output_dir / "all_benchmarks_over_checkpoints.png"
        plotted = plot_benchmarks_single_figure(
            benchmarks=benchmarks,
            series_list=series_list,
            preferred_keys=preferred_keys,
            out_file=out_file,
            label_map=label_map,
        )
        if plotted:
            print(f"Saved combined plot: {out_file}")
            print(f"Benchmarks with data: {', '.join(plotted)}")
        else:
            print("No numeric benchmark data found to plot.")
        return

    plotted_count = 0
    for benchmark in benchmarks:
        out_file = output_dir / f"{benchmark}_over_checkpoints.png"
        if plot_benchmark(benchmark, series_list, preferred_keys, out_file, label_map):
            print(f"Saved plot: {out_file}")
            plotted_count += 1
        else:
            print(f"Skipped '{benchmark}': no numeric data across selected checkpoints.")

    print(f"Done. Plotted {plotted_count}/{len(benchmarks)} benchmarks into {output_dir}")


if __name__ == "__main__":
    main()

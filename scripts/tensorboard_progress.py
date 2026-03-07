#!/usr/bin/env python3
"""Visualize training metrics from TensorBoard logs across experiment/model series."""

import argparse
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Series:
    experiment: str
    model: str
    run_dir: Path
    event_file: Path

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
        return series.label

    full = series.label
    experiment = series.experiment
    model = series.model
    exp_tail = experiment.split("_")[-1]

    for key in (full, experiment, exp_tail, model):
        if key in label_map:
            return label_map[key]
    return full


@dataclass(frozen=True)
class ScalarPoint:
    step: int
    value: float


def _require_matplotlib():
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "matplotlib is required for plotting. Install it with:\n"
            "/home/jovyan/.mlspace/envs/embeds_optim/bin/python -m pip install matplotlib"
        ) from exc
    return plt


def _require_event_accumulator():
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "tensorboard is required for reading event logs. Install it with:\n"
            "/home/jovyan/.mlspace/envs/embeds_optim/bin/python -m pip install tensorboard"
        ) from exc
    return EventAccumulator


def _latest_event_file_for_model(model_dir: Path) -> tuple[Path, Path] | None:
    runs_dir = model_dir / "runs"
    if not runs_dir.is_dir():
        return None

    event_files = sorted(runs_dir.rglob("events.out.tfevents.*"))
    if not event_files:
        return None

    # "Latest run" means run dir with the newest event file.
    latest_event = max(event_files, key=lambda path: path.stat().st_mtime)
    latest_run_dir = latest_event.parent

    run_event_files = sorted(latest_run_dir.glob("events.out.tfevents.*"))
    if not run_event_files:
        return None

    latest_run_event = max(run_event_files, key=lambda path: path.stat().st_mtime)
    return latest_run_dir, latest_run_event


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

            latest = _latest_event_file_for_model(model_path)
            if latest is None:
                continue
            run_dir, event_file = latest
            result.append(
                Series(
                    experiment=experiment_name,
                    model=model_name,
                    run_dir=run_dir,
                    event_file=event_file,
                )
            )

    return result


def _read_scalars(event_file: Path, tag: str) -> list[ScalarPoint]:
    EventAccumulator = _require_event_accumulator()
    accumulator = EventAccumulator(str(event_file), size_guidance={"scalars": 0})
    accumulator.Reload()
    tags = set(accumulator.Tags().get("scalars", []))
    if tag not in tags:
        return []

    points = []
    for scalar in accumulator.Scalars(tag):
        step = int(scalar.step)
        value = float(scalar.value)
        if math.isfinite(value):
            points.append(ScalarPoint(step=step, value=value))
    return points


def discover_metrics(series_list: list[Series]) -> list[str]:
    EventAccumulator = _require_event_accumulator()
    all_metrics: set[str] = set()

    for series in series_list:
        accumulator = EventAccumulator(str(series.event_file), size_guidance={"scalars": 0})
        accumulator.Reload()
        all_metrics.update(accumulator.Tags().get("scalars", []))

    return sorted(all_metrics)


def _downsample(points: list[ScalarPoint], max_points: int) -> list[ScalarPoint]:
    if max_points <= 0 or len(points) <= max_points:
        return points
    stride = math.ceil(len(points) / max_points)
    sampled = points[::stride]
    if sampled[-1].step != points[-1].step:
        sampled.append(points[-1])
    return sampled


def plot_metric(
    metric: str,
    series_list: list[Series],
    out_file: Path,
    max_points: int,
    label_map: dict[str, str] | None,
) -> bool:
    plt = _require_matplotlib()
    plt.figure(figsize=(10, 5))
    has_data = False

    for series in series_list:
        points = _read_scalars(series.event_file, metric)
        if not points:
            continue
        has_data = True
        points = _downsample(points, max_points=max_points)
        steps = [p.step for p in points]
        values = [p.value for p in points]
        plt.plot(steps, values, linewidth=1.4, label=get_series_label(series, label_map))

    if not has_data:
        plt.close()
        return False

    plt.title(metric)
    plt.xlabel("Training step")
    plt.ylabel("Metric value")
    plt.legend(loc="best")
    plt.tight_layout()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_file)
    plt.close()
    return True


def plot_metrics_single_figure(
    metrics: list[str],
    series_list: list[Series],
    out_file: Path,
    max_points: int,
    label_map: dict[str, str] | None,
) -> list[str]:
    plt = _require_matplotlib()
    n = len(metrics)
    ncols = min(3, max(1, n))
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(5.0 * ncols, 3.6 * nrows), squeeze=False)
    axes_flat = list(axes.flatten())

    plotted: list[str] = []
    for idx, metric in enumerate(metrics):
        ax = axes_flat[idx]
        has_data = False
        for series in series_list:
            points = _read_scalars(series.event_file, metric)
            if not points:
                continue
            has_data = True
            points = _downsample(points, max_points=max_points)
            ax.plot(
                [p.step for p in points],
                [p.value for p in points],
                linewidth=1.4,
                label=get_series_label(series, label_map),
            )

        if has_data:
            plotted.append(metric)
            ax.set_title(metric)
            ax.set_xlabel("Training step")
            ax.set_ylabel("Metric value")
            ax.legend(loc="best", fontsize=8)
        else:
            ax.set_title(f"{metric} (no data)")
            ax.axis("off")

    for idx in range(n, len(axes_flat)):
        axes_flat[idx].axis("off")

    fig.tight_layout()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_file)
    plt.close(fig)
    return plotted


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot TensorBoard scalar metrics over training steps from latest run per experiment/model."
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
        "--metrics",
        type=str,
        default="all",
        help="Which metrics to plot: 'all' or comma-separated list, e.g. 'train/loss,eval/loss,grad_norm'.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for plots. Default: artifacts/plots/tensorboard_progress",
    )
    parser.add_argument(
        "--single-figure",
        action="store_true",
        help="Save all selected metrics in one figure with subplots.",
    )
    parser.add_argument(
        "--max-points",
        type=int,
        default=2000,
        help="Maximum points per curve to draw (uniform downsampling, default: 2000).",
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
        output_dir = artifacts_root / "plots" / "tensorboard_progress"
    output_dir = output_dir.resolve()
    label_map = parse_label_map(args.label_map)

    series_list = discover_series(
        artifacts_root=artifacts_root,
        experiment_groups=args.experiment_group,
        model_filter=args.model,
    )
    if not series_list:
        print("No experiment/model series with TensorBoard logs found.")
        return

    if args.metrics == "all":
        metrics = discover_metrics(series_list)
    else:
        metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]

    if not metrics:
        print("No TensorBoard scalar metrics found.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Found {len(series_list)} series (latest run per model):")
    for series in series_list:
        print(f"  {get_series_label(series, label_map)} -> {series.run_dir}")

    if args.single_figure:
        out_file = output_dir / "all_tensorboard_metrics_over_steps.png"
        plotted = plot_metrics_single_figure(
            metrics=metrics,
            series_list=series_list,
            out_file=out_file,
            max_points=args.max_points,
            label_map=label_map,
        )
        if plotted:
            print(f"Saved combined plot: {out_file}")
            print(f"Metrics with data: {', '.join(plotted)}")
        else:
            print("No numeric TensorBoard scalar data found to plot.")
        return

    plotted_count = 0
    for metric in metrics:
        safe_name = metric.replace("/", "__").replace(":", "_").replace("|", "_")
        out_file = output_dir / f"{safe_name}_over_steps.png"
        if plot_metric(metric, series_list, out_file=out_file, max_points=args.max_points, label_map=label_map):
            print(f"Saved plot: {out_file}")
            plotted_count += 1
        else:
            print(f"Skipped '{metric}': no scalar data in selected latest runs.")

    print(f"Done. Plotted {plotted_count}/{len(metrics)} metrics into {output_dir}")


if __name__ == "__main__":
    main()

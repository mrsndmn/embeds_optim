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
        if len(series.label) > 50:
            return series.label[:20] + "..." + series.label[-20:]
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


# Plot style (paper-like: pca_vs_sequence_length.py)
FONT_SIZE_TITLE = 16
FONT_SIZE_LABEL = 14
FONT_SIZE_LEGEND = 11
FONT_SIZE_TICK = 12
PLOT_LINEWIDTH = 2.5
PLOT_DPI = 150
PLOT_GRID_ALPHA = 0.3
ORIGINAL_ALPHA_WHEN_SMOOTHED = 0.5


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


def _load_scalars_for_tags(event_file: Path, tags: set[str] | None) -> dict[str, list[ScalarPoint]]:
    """Load one event file once and return scalar data for requested tags. If tags is None, load all. Speeds up multi-metric plotting."""
    EventAccumulator = _require_event_accumulator()
    accumulator = EventAccumulator(str(event_file), size_guidance={"scalars": 0})
    accumulator.Reload()
    available = set(accumulator.Tags().get("scalars", []))
    to_load = tags if tags is not None else available
    to_load = to_load & available
    result: dict[str, list[ScalarPoint]] = {}
    for tag in to_load:
        points = []
        for scalar in accumulator.Scalars(tag):
            step = int(scalar.step)
            value = float(scalar.value)
            if math.isfinite(value):
                points.append(ScalarPoint(step=step, value=value))
        result[tag] = points
    return result


def discover_metrics(series_list: list[Series]) -> list[str]:
    EventAccumulator = _require_event_accumulator()
    all_metrics: set[str] = set()

    for series in series_list:
        accumulator = EventAccumulator(str(series.event_file), size_guidance={"scalars": 0})
        accumulator.Reload()
        all_metrics.update(accumulator.Tags().get("scalars", []))

    return sorted(all_metrics)


def _load_series_data(
    series_list: list[Series],
    metrics: list[str],
) -> list[tuple[Series, dict[str, list[ScalarPoint]]]]:
    """Load each event file once and return (series, tag -> points) for all requested metrics. Use for fast plotting."""
    tags = set(metrics)
    result: list[tuple[Series, dict[str, list[ScalarPoint]]]] = []
    for series in series_list:
        data = _load_scalars_for_tags(series.event_file, tags)
        result.append((series, data))
    return result


def discover_metrics_and_load_all(
    series_list: list[Series],
) -> tuple[list[str], list[tuple[Series, dict[str, list[ScalarPoint]]]]]:
    """Load each event file once; return (sorted metric names, series_data). Use when metrics='all' for one-pass load."""
    all_metrics: set[str] = set()
    series_data: list[tuple[Series, dict[str, list[ScalarPoint]]]] = []
    for series in series_list:
        data = _load_scalars_for_tags(series.event_file, None)
        all_metrics.update(data.keys())
        series_data.append((series, data))
    return sorted(all_metrics), series_data


def _downsample(points: list[ScalarPoint], max_points: int) -> list[ScalarPoint]:
    if max_points <= 0 or len(points) <= max_points:
        return points
    stride = math.ceil(len(points) / max_points)
    sampled = points[::stride]
    if sampled[-1].step != points[-1].step:
        sampled.append(points[-1])
    return sampled


def _smooth(points: list[ScalarPoint], window: int) -> list[ScalarPoint]:
    """Apply rolling mean over values; window is number of points. If window <= 1, return points unchanged."""
    if window <= 1 or len(points) < 2:
        return points
    half = window // 2
    result: list[ScalarPoint] = []
    values = [p.value for p in points]
    for i in range(len(points)):
        lo = max(0, i - half)
        hi = min(len(points), i + half + 1)
        mean_val = sum(values[lo:hi]) / (hi - lo)
        result.append(ScalarPoint(step=points[i].step, value=mean_val))
    return result


def plot_metric(
    metric: str,
    series_data: list[tuple[Series, dict[str, list[ScalarPoint]]]],
    out_file: Path,
    max_points: int,
    smooth_window: int,
    log_y: bool,
    label_map: dict[str, str] | None,
) -> bool:
    plt = _require_matplotlib()
    color_cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", ["#1f77b4"])
    plt.figure(figsize=(10, 6))
    has_data = False

    for idx, (series, data) in enumerate(series_data):
        points = data.get(metric, [])
        if not points:
            continue
        has_data = True
        points = _downsample(points, max_points=max_points)
        steps = [p.step for p in points]
        values = [p.value for p in points]
        color = color_cycle[idx % len(color_cycle)]
        if smooth_window > 0:
            plt.plot(
                steps,
                values,
                linewidth=PLOT_LINEWIDTH,
                color=color,
                alpha=ORIGINAL_ALPHA_WHEN_SMOOTHED,
                zorder=0,
            )
            points = _smooth(points, smooth_window)
            steps = [p.step for p in points]
            values = [p.value for p in points]
        plt.plot(steps, values, linewidth=PLOT_LINEWIDTH, color=color, label=get_series_label(series, label_map))

    if not has_data:
        plt.close()
        return False

    plt.title(metric, fontsize=FONT_SIZE_TITLE)
    plt.xlabel("Training step", fontsize=FONT_SIZE_LABEL)
    plt.ylabel("Metric value", fontsize=FONT_SIZE_LABEL)
    plt.legend(loc="best", fontsize=FONT_SIZE_LEGEND)
    plt.tick_params(axis="both", labelsize=FONT_SIZE_TICK)
    plt.grid(True, alpha=PLOT_GRID_ALPHA)
    plt.xlim(left=0)
    if log_y:
        plt.yscale("log")
    else:
        plt.ylim(bottom=0)
    plt.tight_layout()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_file, dpi=PLOT_DPI)
    plt.close()
    return True


def plot_metrics_single_figure(
    metrics: list[str],
    series_data: list[tuple[Series, dict[str, list[ScalarPoint]]]],
    out_file: Path,
    max_points: int,
    smooth_window: int,
    log_y: bool,
    label_map: dict[str, str] | None,
) -> list[str]:
    plt = _require_matplotlib()
    color_cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", ["#1f77b4"])
    n = len(metrics)
    ncols = min(3, max(1, n))
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(5.0 * ncols, 3.6 * nrows), squeeze=False)
    axes_flat = list(axes.flatten())

    plotted: list[str] = []
    for idx, metric in enumerate(metrics):
        ax = axes_flat[idx]
        has_data = False
        for s_idx, (series, data) in enumerate(series_data):
            points = data.get(metric, [])
            if not points:
                continue
            has_data = True
            points = _downsample(points, max_points=max_points)
            steps = [p.step for p in points]
            values = [p.value for p in points]
            color = color_cycle[s_idx % len(color_cycle)]
            if smooth_window > 0:
                ax.plot(
                    steps,
                    values,
                    linewidth=PLOT_LINEWIDTH,
                    color=color,
                    alpha=ORIGINAL_ALPHA_WHEN_SMOOTHED,
                    zorder=0,
                )
                points = _smooth(points, smooth_window)
                steps = [p.step for p in points]
                values = [p.value for p in points]
            ax.plot(
                [p.step for p in points],
                [p.value for p in points],
                linewidth=PLOT_LINEWIDTH,
                color=color,
                label=get_series_label(series, label_map),
            )

        if has_data:
            plotted.append(metric)
            ax.set_title(metric, fontsize=FONT_SIZE_TITLE)
            ax.set_xlabel("Training step", fontsize=FONT_SIZE_LABEL)
            ax.set_ylabel("Metric value", fontsize=FONT_SIZE_LABEL)
            ax.legend(loc="best", fontsize=FONT_SIZE_LEGEND)
            ax.tick_params(axis="both", labelsize=FONT_SIZE_TICK)
            ax.grid(True, alpha=PLOT_GRID_ALPHA)
            ax.set_xlim(left=0)
            if log_y:
                ax.set_yscale("log")
            else:
                ax.set_ylim(bottom=0)
        else:
            ax.set_title(f"{metric} (no data)", fontsize=FONT_SIZE_TITLE)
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
        "--smooth",
        type=int,
        default=10,
        metavar="N",
        help="Rolling window size for smoothing values (0 = no smoothing, default: 0).",
    )
    parser.add_argument(
        "--log-y",
        action="store_true",
        help="Use log scale for y-axis.",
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
        metrics, series_data = discover_metrics_and_load_all(series_list)
    else:
        metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
        series_data = _load_series_data(series_list, metrics)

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
            series_data=series_data,
            out_file=out_file,
            max_points=args.max_points,
            smooth_window=args.smooth,
            log_y=args.log_y,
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
        if plot_metric(
            metric,
            series_data=series_data,
            out_file=out_file,
            max_points=args.max_points,
            smooth_window=args.smooth,
            log_y=args.log_y,
            label_map=label_map,
        ):
            print(f"Saved plot: {out_file}")
            plotted_count += 1
        else:
            print(f"Skipped '{metric}': no scalar data in selected latest runs.")

    print(f"Done. Plotted {plotted_count}/{len(metrics)} metrics into {output_dir}")


if __name__ == "__main__":
    main()

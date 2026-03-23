import argparse
from pathlib import Path

TARGET_FILES = {"optimizer.pt", "model.safetensors"}


def parse_step(checkpoint_dir: Path) -> int:
    name = checkpoint_dir.name
    if not name.startswith("checkpoint-"):
        return -1
    try:
        return int(name.split("-", 1)[1])
    except ValueError:
        return -1


def dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file() or path.is_symlink():
        return path.stat().st_size

    total = 0
    for p in path.rglob("*"):
        if p.is_file() and not p.is_symlink():
            total += p.stat().st_size
    return total


def human_size(size_bytes: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB", "PB"]
    value = float(size_bytes)
    for unit in units:
        if value < 1024.0 or unit == units[-1]:
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{size_bytes} B"


def list_model_dirs(experiments_root: Path) -> list[Path]:
    model_dirs: list[Path] = []
    if not experiments_root.is_dir():
        return model_dirs

    for experiment_dir in sorted(experiments_root.iterdir()):
        if not experiment_dir.is_dir():
            continue
        for model_dir in sorted(experiment_dir.iterdir()):
            if model_dir.is_dir():
                model_dirs.append(model_dir)
    return model_dirs


def plan_deletions(model_dir: Path) -> tuple[list[Path], Path | None]:
    checkpoints = [
        p for p in model_dir.iterdir()
        if p.is_dir() and p.name.startswith("checkpoint-")
    ]
    if len(checkpoints) <= 1:
        return [], checkpoints[0] if checkpoints else None

    checkpoints_sorted = sorted(checkpoints, key=lambda p: (parse_step(p), p.name))
    checkpoint_to_keep = checkpoints_sorted[-1]
    checkpoints_to_clean = checkpoints_sorted[:-1]

    delete_targets: list[Path] = []
    for checkpoint_dir in checkpoints_to_clean:
        for target_name in TARGET_FILES:
            target_path = checkpoint_dir / target_name
            if target_path.exists() and target_path.is_file():
                delete_targets.append(target_path)
    return delete_targets, checkpoint_to_keep


def run_cleanup(experiments_root: Path, dry_run: bool) -> None:
    model_dirs = list_model_dirs(experiments_root)

    total_models = len(model_dirs)
    touched_models = 0
    total_targets = 0
    total_bytes = 0

    print(f"Experiments root: {experiments_root}")
    print(f"Discovered model directories: {total_models}")
    print(f"Mode: {'DRY RUN' if dry_run else 'APPLY'}")
    print()

    for model_dir in model_dirs:
        delete_targets, checkpoint_to_keep = plan_deletions(model_dir)
        if not delete_targets:
            continue

        touched_models += 1
        model_bytes = sum(dir_size_bytes(path) for path in delete_targets)
        total_targets += len(delete_targets)
        total_bytes += model_bytes

        print(f"[MODEL] {model_dir}")
        if checkpoint_to_keep is not None:
            print(f"  Keep last checkpoint: {checkpoint_to_keep.name}")
        print(f"  Delete targets: {len(delete_targets)}")
        print(f"  Reclaimable: {human_size(model_bytes)}")

        if not dry_run:
            for target in delete_targets:
                if target.exists():
                    target.unlink()
        print()

    print("=== Summary ===")
    print(f"Models scanned: {total_models}")
    print(f"Models with cleaned checkpoints: {touched_models}")
    print(f"Deletion targets: {total_targets}")
    print(f"Estimated free space: {human_size(total_bytes)} ({total_bytes} bytes)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Remove only model.safetensors and optimizer.pt from all but the latest checkpoint "
            "in each model directory."
        ),
    )
    parser.add_argument(
        "--experiments-root",
        type=Path,
        default=Path("artifacts/experiments"),
        help="Path to artifacts/experiments root.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Apply deletion. By default runs in dry mode.",
    )
    args = parser.parse_args()

    run_cleanup(experiments_root=args.experiments_root.resolve(), dry_run=not args.apply)


if __name__ == "__main__":
    main()

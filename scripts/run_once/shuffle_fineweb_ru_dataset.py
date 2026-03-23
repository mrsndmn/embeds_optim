"""
Shuffle the Russian translated FineWeb dataset (HF dataset on disk).

Loads the dataset from the path used by fineweb_edu_translated_ru (same as
translated_ru_dataset_path in MyTrainingArguments), shuffles it with a fixed
seed, splits into shards, saves each shard in parallel to a temp directory,
then merges into the final output directory.

Performance: Use --num-shards to parallelize the save step (default 8). Shards
are written to <output-dir>.shards/ in parallel, then concatenated and saved
to <output-dir>. Use --max-shard-size to tune the final merge write.

Usage:

  PYTHONPATH=./src python scripts/run_once/shuffle_fineweb_ru_dataset.py \\
    --input-dir artifacts/datasets/fineweb_edu_translated_ru/dataset \\
    --output-dir artifacts/datasets/fineweb_edu_translated_ru_shuffled

  # Faster: more shards and larger final shard size (more RAM)
  PYTHONPATH=./src python scripts/run_once/shuffle_fineweb_ru_dataset.py \\
    --input-dir artifacts/datasets/fineweb_edu_translated_ru/dataset \\
    --output-dir artifacts/datasets/fineweb_edu_translated_ru_shuffled \\
    --num-shards 16 --max-shard-size 1GB
"""

from __future__ import annotations

import argparse
import os
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed

import datasets


def _save_shard(shard: datasets.Dataset, path: str) -> None:
    os.makedirs(path, exist_ok=True)
    shard.save_to_disk(path, max_shard_size="500MB")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Shuffle the Russian translated FineWeb dataset (HF format on disk)."
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default="./artifacts/datasets/fineweb_edu_translated_ru",
        help="Path to the dataset directory (load_from_disk format).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./artifacts/datasets/fineweb_edu_translated_ru_shuffled",
        help="Directory to write the shuffled dataset.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for shuffling (default: 42).",
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=32,
        help="Number of shards to write in parallel (default: 8).",
    )
    parser.add_argument(
        "--max-shard-size",
        type=str,
        default="1GB",
        help="Max shard size for final merged save (default: 1GB).",
    )
    args = parser.parse_args()

    if not os.path.isdir(args.input_dir):
        raise SystemExit(f"Input directory does not exist: {args.input_dir}")

    print(f"Loading dataset from {args.input_dir}...")
    ds = datasets.load_from_disk(args.input_dir)
    n = len(ds)
    print(f"Loaded {n} rows.")

    print(f"Shuffling with seed={args.seed}...")
    ds = ds.shuffle(seed=args.seed)

    shards_dir = args.output_dir.rstrip("/") + ".shards"
    os.makedirs(shards_dir, exist_ok=True)
    try:
        print(f"Saving {args.num_shards} shards in parallel to {shards_dir}...")
        with ThreadPoolExecutor(max_workers=args.num_shards) as executor:
            futures = {}
            for i in range(args.num_shards):
                shard = ds.shard(num_shards=args.num_shards, index=i)
                if len(shard) == 0:
                    continue
                path = os.path.join(shards_dir, f"shard_{i:04d}")
                futures[executor.submit(_save_shard, shard, path)] = i
            for fut in as_completed(futures):
                fut.result()
                print(f"  Shard {futures[fut]} done.")

        print(f"Merging shards into {args.output_dir}...")
        os.makedirs(args.output_dir, exist_ok=True)
        shard_dirs = sorted(
            os.path.join(shards_dir, d)
            for d in os.listdir(shards_dir)
            if os.path.isdir(os.path.join(shards_dir, d)) and d.startswith("shard_")
        )
        merged = datasets.concatenate_datasets(
            [datasets.load_from_disk(p) for p in shard_dirs]
        )
        merged.save_to_disk(
            args.output_dir,
            max_shard_size=args.max_shard_size,
        )
        print(f"Saved shuffled dataset to {args.output_dir}")
    finally:
        if os.path.isdir(shards_dir):
            print(f"Removing temporary shards dir {shards_dir}...")
            shutil.rmtree(shards_dir)

    # Sanity check
    reloaded = datasets.load_from_disk(args.output_dir)
    assert len(reloaded) == n, "Row count mismatch after save"
    print(f"Verified: {len(reloaded)} rows.")


if __name__ == "__main__":
    main()

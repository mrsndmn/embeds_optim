"""
Convert TransWebEdu (britllm/TransWebEdu) JSONL.GZ data to FineWeb-Edu–style parquet.

TransWebEdu is multi-way parallel to FineWeb-Edu; each line is JSON with a text field
and optional meta_data (id, dump, url, etc.). This script produces parquet with the
same schema as HuggingFaceFW/fineweb-edu so existing dataloaders work unchanged.

Processing is streamed and parallelized: each input file is converted to a temporary
HF dataset (parquet), then all temp files are merged into final shards. Use --n-workers
to process multiple files in parallel and avoid loading everything into memory.

Usage:

  # From Hugging Face Hub (downloads then converts)
  PYTHONPATH=./src python scripts/run_once/convert_transweb_edu_to_fineweb_format.py \\
    --repo britllm/TransWebEdu \\
    --language rus_Cyrl \\
    --output-dir artifacts/datasets/fineweb_edu_translated_ru \\
    [--part 4] [--max-chunks 19] [--max-shards 4] [--n-workers 4]

  # From local directory of .jsonl.gz files
  PYTHONPATH=./src python scripts/run_once/convert_transweb_edu_to_fineweb_format.py \\
    --input-dir /path/to/rus_Cyrl \\
    --output-dir artifacts/datasets/fineweb_edu_translated_ru \\
    [--max-shards 4] [--n-workers 4]

Output: parquet files under output_dir (e.g. train-00000-of-00004.parquet) with
columns: text, id, dump, url, date, file_path, language, language_score, token_count,
score, int_score.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from datasets import Dataset, Features, Value, load_dataset
from huggingface_hub import hf_hub_download, list_repo_files


# FineWeb-Edu schema (matches HuggingFaceFW/fineweb-edu)
FINEWEB_COLUMNS = [
    "text",
    "id",
    "dump",
    "url",
    "date",
    "file_path",
    "language",
    "language_score",
    "token_count",
    "score",
    "int_score",
]

FINEWEB_FEATURES = Features({
    "text": Value("string"),
    "id": Value("string"),
    "dump": Value("string"),
    "url": Value("string"),
    "date": Value("string"),
    "file_path": Value("string"),
    "language": Value("string"),
    "language_score": Value("float32"),
    "token_count": Value("int64"),
    "score": Value("float32"),
    "int_score": Value("int64"),
})


def _text_from_row(row: dict, text_key: str) -> str:
    """Extract text from a TransWebEdu row (supports text, text_ru, text_en, or meta_data)."""
    if text_key and text_key in row:
        val = row[text_key]
        return val if isinstance(val, str) else ""
    for key in ("text", "text_ru", "text_en", "content"):
        if key in row and row[key]:
            return row[key] if isinstance(row[key], str) else ""
    meta = row.get("meta_data")
    if isinstance(meta, dict):
        return (meta.get("content") or meta.get("text") or "") or ""
    if isinstance(meta, str):
        try:
            m = json.loads(meta)
            return (m.get("content") or m.get("text") or "") if isinstance(m, dict) else ""
        except Exception:
            pass
    return ""


def _meta_from_row(row: dict) -> dict:
    """Extract meta_data as dict from a TransWebEdu row."""
    meta = row.get("meta_data")
    if meta is None:
        return {}
    if isinstance(meta, dict):
        return meta
    if isinstance(meta, str):
        try:
            out = json.loads(meta)
            return out if isinstance(out, dict) else {}
        except Exception:
            pass
    return {}


def _to_fineweb_row(
    row: dict,
    row_id: int,
    part: int,
    chunk: int,
    text_key: str,
) -> dict:
    """Map one TransWebEdu JSON object to FineWeb-Edu schema."""
    text = _text_from_row(row, text_key)
    meta = _meta_from_row(row)
    uid_prefix = row.get("uid_prefix", "")

    return {
        "text": text,
        "id": meta.get("id") or meta.get("uid") or f"transweb_{part}_{chunk}_{row_id}",
        "dump": meta.get("dump", ""),
        "url": meta.get("url", ""),
        "date": meta.get("date", ""),
        "file_path": meta.get("file_path", ""),
        "language": meta.get("language", "ru"),
        "language_score": float(meta.get("language_score", 0.0)),
        "token_count": int(meta.get("token_count", 0)),
        "score": float(meta.get("score", 0.0)),
        "int_score": int(meta.get("int_score", 0)),
    }


def _stream_jsonl_gz(path: str):
    """Yield JSON objects from a .jsonl.gz file."""
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def _infer_text_key_from_sample(rows_sample: list[dict]) -> str:
    """Infer which key holds the main text (text, text_ru, content, etc.)."""
    if not rows_sample:
        return "text"
    first = rows_sample[0]
    for key in ("text", "text_ru", "text_en", "content"):
        if key in first and first[key]:
            return key
    if "meta_data" in first:
        return ""
    return "text"


def _peek_text_key(input_path: str, max_lines: int = 5) -> str:
    """Peek first few lines of a .jsonl.gz file to infer text key (no full load)."""
    sample = []
    for i, obj in enumerate(_stream_jsonl_gz(input_path)):
        if i >= max_lines:
            break
        sample.append(obj)
    return _infer_text_key_from_sample(sample)


def _schema_string_to_large_string(schema: pa.Schema) -> pa.Schema:
    """Return a schema with string columns cast to large_string (avoids offset overflow)."""
    fields = []
    for i in range(len(schema)):
        f = schema.field(i)
        if pa.types.is_string(f.type) and not pa.types.is_large_string(f.type):
            fields.append(pa.field(f.name, pa.large_string()))
        else:
            fields.append(f)
    return pa.schema(fields)


def _table_string_to_large_string(table: pa.Table) -> pa.Table:
    """Cast string columns to large_string to avoid offset overflow on take/concat."""
    arrays = []
    for i in range(table.num_columns):
        col = table.column(i)
        if pa.types.is_string(col.type) and not pa.types.is_large_string(col.type):
            arrays.append(pc.cast(col, pa.large_string()))
        else:
            arrays.append(col)
    return pa.table(arrays, names=table.column_names)


def _merge_temp_parquets_to_shards(
    temp_parquet_paths: list[str],
    output_dir: str,
    max_shards: int,
) -> int:
    """
    Merge temp parquet files into final sharded parquets (one temp file at a time).
    Uses round-robin assignment to shards. Returns total row count.
    """
    os.makedirs(output_dir, exist_ok=True)
    writers: list[pq.ParquetWriter | None] = [None] * max_shards
    schema: pa.Schema | None = None
    total_rows = 0
    try:
        for path in sorted(temp_parquet_paths):
            table = pq.read_table(path)
            table = _table_string_to_large_string(table)
            if schema is None:
                schema = _schema_string_to_large_string(table.schema)
                for k in range(max_shards):
                    out_path = os.path.join(
                        output_dir,
                        f"train-{k:05d}-of-{max_shards:05d}.parquet",
                    )
                    writers[k] = pq.ParquetWriter(out_path, schema)

            n = table.num_rows
            # Assign each row to a shard (round-robin), then write by shard in batch
            indices_by_shard: list[list[int]] = [[] for _ in range(max_shards)]
            for i in range(n):
                shard_id = (total_rows + i) % max_shards
                indices_by_shard[shard_id].append(i)
            for shard_id, indices in enumerate(indices_by_shard):
                if indices:
                    writers[shard_id].write_table(table.take(indices))
            total_rows += n
        return total_rows
    finally:
        for w in writers:
            if w is not None:
                w.close()


def _fineweb_row_generator(
    input_path: str,
    part: int,
    chunk: int,
    text_key: str,
    max_rows: int | None = None,
):
    """Yield FineWeb-style rows from a .jsonl.gz file (streaming)."""
    for row_id, obj in enumerate(_stream_jsonl_gz(input_path)):
        if max_rows is not None and row_id >= max_rows:
            break
        yield _to_fineweb_row(obj, row_id, part, chunk, text_key)


def _process_one_file(
    input_path: str,
    part: int,
    chunk: int,
    text_key: str,
    temp_dir: str,
    max_rows_per_file: int | None = None,
) -> str:
    """
    Convert one .jsonl.gz file to a temporary parquet (streaming).
    Returns path to the written parquet. Used as worker entry point.
    """
    def gen():
        return _fineweb_row_generator(
            input_path, part, chunk, text_key, max_rows=max_rows_per_file
        )

    ds = Dataset.from_generator(gen, features=FINEWEB_FEATURES)
    out_path = os.path.join(temp_dir, f"chunk_{chunk:05d}.parquet")
    ds.to_parquet(out_path)
    return out_path


def download_transweb_files(
    repo_id: str,
    language: str,
    part: int,
    max_chunks: int,
    cache_dir: str | None,
) -> list[str]:
    """Download TransWebEdu .jsonl.gz files from HF and return local paths."""
    files = list_repo_files(repo_id, repo_type="dataset")
    prefix = f"{language}.jsonl_part{part:02d}_chunk_"
    pattern = re.compile(re.escape(prefix) + r"(\d+)\.gz")
    matching = [f for f in files if pattern.match(f)]
    matching.sort(key=lambda f: int(pattern.match(f).group(1)))
    to_download = matching[:max_chunks]
    paths = []
    for f in to_download:
        path = hf_hub_download(
            repo_id=repo_id,
            filename=f,
            repo_type="dataset",
            cache_dir=cache_dir,
            local_dir=None,
        )
        paths.append(path)
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert TransWebEdu JSONL.GZ to FineWeb-Edu format parquet."
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--repo",
        type=str,
        default="britllm/TransWebEdu",
        help="HuggingFace repo (e.g. britllm/TransWebEdu). Use with --language.",
    )
    group.add_argument(
        "--input-dir",
        type=str,
        help="Local directory containing .jsonl.gz files (if set, --repo is ignored).",
    )
    parser.add_argument(
        "--language",
        type=str,
        default="rus_Cyrl",
        help="Language file prefix (e.g. rus_Cyrl, arb_Arab). Used only with --repo.",
    )
    parser.add_argument(
        "--part",
        type=int,
        default=4,
        help="Part index for repo files (e.g. part04 -> 4). Used only with --repo.",
    )
    parser.add_argument(
        "--max-chunks",
        type=int,
        default=19,
        help="Max number of chunk files to download per part (only with --repo).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="artifacts/datasets/fineweb_edu_translated_ru",
        help="Directory to write parquet shards.",
    )
    parser.add_argument(
        "--max-shards",
        type=int,
        default=20,
        help="Number of parquet shards to write (splits rows across shards).",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="HF cache dir for downloads (default: HF_HOME or ~/.cache/huggingface).",
    )
    parser.add_argument(
        "--text-key",
        type=str,
        default="",
        help="JSON key for text (default: auto-detect: text, text_ru, text_en, content).",
    )
    parser.add_argument(
        "--n-workers",
        type=int,
        default=1,
        help="Number of parallel workers to process input files (default: 1).",
    )
    parser.add_argument(
        "--max-rows-per-file",
        type=int,
        default=None,
        metavar="N",
        help="Limit rows processed per original file (for testing). Default: no limit.",
    )
    args = parser.parse_args()

    if args.input_dir:
        input_paths = sorted(Path(args.input_dir).glob("*.jsonl*.gz"))
        input_paths = [str(p) for p in input_paths]
        if not input_paths:
            raise SystemExit(f"No .jsonl.gz files in {args.input_dir}")
        part, chunk_base = 0, 0
    else:
        input_paths = download_transweb_files(
            args.repo,
            args.language,
            args.part,
            args.max_chunks,
            args.cache_dir,
        )
        if not input_paths:
            raise SystemExit(
                f"No files found for repo={args.repo} language={args.language} part={args.part}"
            )
        part, chunk_base = args.part, 0

    text_key = args.text_key
    if not text_key:
        print("Inferring text key from first file...")
        text_key = _peek_text_key(input_paths[0])
        print(f"Using text key: {text_key or '(from meta_data)'}")

    def job_args():
        for idx, path in enumerate(input_paths):
            yield (path, part, chunk_base + idx)

    temp_parquet_paths: list[str] = []
    job_list = list(job_args())

    with tempfile.TemporaryDirectory(prefix="transweb_convert_") as temp_dir:
        if args.n_workers <= 1:
            for path, p, ch in job_list:
                out_path = _process_one_file(
                    path, p, ch, text_key, temp_dir, args.max_rows_per_file
                )
                temp_parquet_paths.append(out_path)
                print(f"Converted {os.path.basename(path)} -> {os.path.basename(out_path)}")
        else:
            with ProcessPoolExecutor(max_workers=args.n_workers) as executor:
                futures = {
                    executor.submit(
                        _process_one_file,
                        path,
                        p,
                        ch,
                        text_key,
                        temp_dir,
                        args.max_rows_per_file,
                    ): path
                    for path, p, ch in job_list
                }
                for future in as_completed(futures):
                    path = futures[future]
                    out_path = future.result()
                    temp_parquet_paths.append(out_path)
                    print(f"Converted {os.path.basename(path)} -> {os.path.basename(out_path)}")

        if not temp_parquet_paths:
            raise SystemExit("No files were converted.")

        print("Merging temp parquets into final shards...")
        total_rows = _merge_temp_parquets_to_shards(
            temp_parquet_paths,
            args.output_dir,
            args.max_shards,
        )

    for i in range(args.max_shards):
        out_path = os.path.join(
            args.output_dir,
            f"train-{i:05d}-of-{args.max_shards:05d}.parquet",
        )
        if os.path.isfile(out_path):
            print(f"Wrote {out_path}")

    # Save as HF dataset (loadable with Dataset.load_from_disk)
    dataset_dir = os.path.join(args.output_dir, "dataset")
    data_files = [
        os.path.join(
            args.output_dir,
            f"train-{i:05d}-of-{args.max_shards:05d}.parquet",
        )
        for i in range(args.max_shards)
    ]
    ds_for_disk = load_dataset("parquet", data_files=data_files, split="train")
    ds_for_disk.save_to_disk(dataset_dir)
    print(f"Saved dataset to {dataset_dir} (load with Dataset.load_from_disk)")

    print(f"Done. Total rows: {total_rows}. Output: {args.output_dir}")

    # Sanity check: load result dataset and show head
    result_ds = Dataset.load_from_disk(dataset_dir)
    print(f"Result dataset: {len(result_ds)} rows, columns: {result_ds.column_names}")
    print("Head (first 3 rows):")
    print(result_ds[:3])


if __name__ == "__main__":
    main()

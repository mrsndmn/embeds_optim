import glob
import os
import datasets
from datasets import load_dataset
from my.trainer.arguments import MyTrainingArguments

def build_my_dataset(training_args: MyTrainingArguments):

    base_output_dir = os.path.basename(training_args.output_dir)

    dataset_shards_limit = training_args.limit_dataset_shards

    if training_args.dataset == "fineweb_edu":
        fineweb_dataset = load_dataset(
            "HuggingFaceFW/fineweb-edu",
            "sample-10BT",
            num_proc=16,
            split="train",
            cache_dir="/workspace-SR004.nfs2/d.tarasov/HF_CACHE",
        )
    elif training_args.dataset == "fineweb_edu_translated_ru":
        fineweb_dataset = datasets.load_from_disk(training_args.translated_ru_dataset_path)
    else:
        raise ValueError(f"invalid dataset name: {training_args.dataset}")

    TOTAL_SHARDS = 100  # CONSTANT
    dataset_shards = []

    for i in range(TOTAL_SHARDS):
        if i < training_args.offset_dataset_shards or i >= training_args.offset_dataset_shards + dataset_shards_limit:
            continue
        dataset_shards.append(fineweb_dataset.shard(index=i, num_shards=TOTAL_SHARDS))

    print(f"loaded {len(dataset_shards)} shards")
    fineweb_dataset = datasets.concatenate_datasets(dataset_shards)

    train_dataset = fineweb_dataset
    print("dataset len", len(train_dataset))

    if training_args.limit_dataset_items > 0:
        train_dataset = train_dataset.select(range(training_args.limit_dataset_items))

    return train_dataset


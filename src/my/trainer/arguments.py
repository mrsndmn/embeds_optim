from dataclasses import dataclass, field
from typing import Optional
from transformers import TrainingArguments


AVAILABLE_OPTIMIZED_PARAMS = [
    "full",
    "lora",
    "embeddings",
    "embeddings_reinit",
    "embeddings_reinit_selective_wd",
    "lm_head",
    "embeddings_lm_head",
    "embeddings_linear_projection",
    "embeddings_linear_projection_reinit",
    "embeddings_linear_projection_reinit_muon",
    "embeddings_linear_projection_pretrained",
    "embeddings_linear_projection_pretrained_lm_head",
    "full_unfreeze_with_linear_projection",
    "lora_with_linear_projection",
]

@dataclass
class MyTrainingArguments(TrainingArguments):

    output_dir: str = field(default="")

    # Override default values from TrainingArguments
    ddp_find_unused_parameters: bool = field(default=False)
    load_best_model_at_end: bool = field(default=False)
    remove_unused_columns: bool = field(default=False)

    per_device_train_batch_size: int = field(default=1)
    gradient_accumulation_steps: int = field(default=32)
    per_device_eval_batch_size: int = field(default=1)
    num_train_epochs: int = field(default=1)

    learning_rate: float = field(default=3e-4)
    max_grad_norm: float = field(default=1.0)
    warmup_steps: int = field(default=1000)
    lr_scheduler_type: str = field(default="cosine_with_min_lr")
    lr_scheduler_kwargs: str = field(
        default_factory=lambda: {"min_lr": 5e-5},
        metadata={
            "help": (
                "Additional keyword arguments to pass to the learning rate scheduler. "
                "Pass as JSON (recommended), e.g. --lr_scheduler_kwargs '{\"min_lr\": 0.0001}', "
                "or as key=value pairs, e.g. --lr_scheduler_kwargs 'min_lr=0.0001'."
            )
        },
    )

    optim: str = field(default="adamw_torch_fused")
    weight_decay: float = field(default=0.01)

    average_tokens_across_devices: bool = field(default=True)
    eval_strategy: str = field(default="no")

    save_strategy: str = field(default="steps")
    save_steps: int = field(default=1000)
    save_total_limit: int | None = field(default=10)
    save_only_model: bool = field(default=False)
    push_to_hub: bool = field(default=False)

    bf16: bool = field(default=False) # we dont need mixed precision due to all training is usually in bf16
    torch_compile: bool = field(default=True)

    report_to: str = field(default="tensorboard")  # clearml | wandb | none | tensorboard
    logging_steps: int = field(default=1)
    dataloader_drop_last: bool = field(default=True)
    dataloader_num_workers: int = field(default=16)
    # dataloader_prefetch_factor: Optional[int] = field(default=8)

    # Project-specific arguments

    # DataLoading
    dataset: str = field(default="fineweb_edu")  # fineweb_edu | fineweb_edu_translated_ru
    translated_ru_dataset_path: str = field(
        default="./artifacts/datasets/fineweb_edu_translated_ru_shuffled",
        metadata={"help": "Path to converted TransWebEdu parquet dir (fineweb-edu format). Used when dataset=fineweb_edu_translated_ru."},
    )
    limit_dataset_items: int = field(default=0)
    limit_dataset_shards: int = field(default=100)
    offset_dataset_shards: int = field(default=0)
    max_sequence_length: int = field(default=4096)

    # Model
    model_checkpoint: str = field(default="")
    optimized_params: str = field(default="full")  # see AVAILABLE_OPTIMIZED_PARAMS
    embedding_low_dim: int = field(default=128)
    use_embedding_linear_projection: bool = field(
        default=False,
        metadata={
            "help": (
                "If True, use composite embeddings: linear(low_dim_embed(ids)) + high_dim_embed(ids) "
                "with high_dim frozen. Requires embedding_low_dim to be set."
            )
        },
    )
    embedding_linear_proj_init: str = field(
        default="default",
        metadata={
            "help": (
                "Weight initialisation strategy for the low-dim linear projection. "
                "Options: 'default' (PyTorch default kaiming-uniform), "
                "'normal_1e-5' (normal, mean=0, std=1e-5), "
                "'zeros' (zero-initialised weights and bias). "
                "Only used when optimized_params=='embeddings_linear_projection'."
            )
        },
    )
    selective_weight_decay: float = field(
        default=0.0,
        metadata={
            "help": (
                "Selective weight decay strength for embeddings. "
                "Applied only to embeddings of tokens that appear in the current batch. "
                "Only used when optimized_params=='embeddings_reinit_selective_wd'. "
                "Typical values: 0.01, 0.1."
            )
        },
    )
    embedding_linear_projection_bias: bool = field(
        default=True,
        metadata={
            "help": (
                "Whether to use bias in the linear projection layer. "
                "Only applies when using linear projection embeddings. "
                "Set to False to disable bias."
            )
        },
    )
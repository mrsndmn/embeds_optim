import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import GenerationConfig, Trainer
from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
from transformers.trainer import EvalLoopContainer, IterableDatasetShard, _is_peft_model, find_batch_size, logger, nested_detach
from transformers.trainer_pt_utils import distributed_concat
from transformers.trainer_utils import EvalLoopOutput, denumpify_detensorize, has_length


class MyTrainer(Trainer):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Initialize tracking for selective weight decay
        self.tokens_seen_in_batch = None
        self.use_selective_weight_decay = (
            hasattr(self.args, "optimized_params")
            and self.args.optimized_params == "embeddings_reinit_selective_wd"
            and hasattr(self.args, "selective_weight_decay")
            and self.args.selective_weight_decay > 0
        )
        if self.use_selective_weight_decay:
            print(f"[MyTrainer] Selective weight decay enabled (strength={self.args.selective_weight_decay})")

    def prepare_model_before_training(model, tokenizer):
        return

    def create_optimizer(self):
        """
        Setup the optimizer with support for split optimizer (Muon for linear, AdamW for embeddings).
        """
        # Check if model requires split optimizer
        if hasattr(self.model, '_use_split_optimizer') and self.model._use_split_optimizer:
            from my.trainer.muon import Muon, SplitOptimizer

            split_config = self.model._split_optimizer_config
            linear_params = split_config['linear_params']
            embedding_params = split_config['embedding_params']

            print(f"[MyTrainer] Creating split optimizer:")
            print(f"  - Muon for {len(linear_params)} linear layer parameters")
            print(f"  - AdamW for {len(embedding_params)} embedding parameters")

            # Create Muon optimizer for linear layer
            muon_optimizer = Muon(
                linear_params,
                lr=self.args.learning_rate,
                betas=(0.9, 0.999),
                eps=1e-8,
                weight_decay=self.args.weight_decay,
            )

            # Create AdamW optimizer for embeddings
            adamw_optimizer = torch.optim.AdamW(
                embedding_params,
                lr=self.args.learning_rate,
                betas=(0.9, 0.999),
                eps=1e-8,
                weight_decay=self.args.weight_decay,
            )

            # Wrap in SplitOptimizer
            self.optimizer = SplitOptimizer([muon_optimizer, adamw_optimizer])
            print(f"[MyTrainer] Split optimizer created successfully")
            return self.optimizer
        else:
            # Default optimizer creation
            return super().create_optimizer()

    # def compute_loss(
    #     self,
    #     model,
    #     inputs,
    #     return_outputs=False,
    #     num_items_in_batch=None,
    #     num_start_gist_tokens_items_in_batch=None,
    #     log_metrics=True,
    #     log_prefix="debug",
    #     force_log=False,
    # ):
    #     """
    #     How the loss is computed by Trainer. By default, all models return the loss in the first element.

    #     Subclass and override for custom behavior.
    #     """

    #     # if (self.label_smoother is not None or self.compute_loss_func is not None) and "labels" in inputs:

    #     labels = inputs.pop("labels")

    #     unwrapped_model = self.accelerator.unwrap_model(model)

    #     attention_mask = inputs["attention_mask"]
    #     model_kwargs = {
    #         "input_ids": inputs["input_ids"],
    #         "attention_mask": attention_mask,
    #         "use_cache": False,
    #         "output_attentions": False,
    #     }

    #     if self.model_accepts_loss_kwargs:
    #         loss_kwargs = {}
    #         if num_items_in_batch is not None:
    #             loss_kwargs["num_items_in_batch"] = num_items_in_batch
    #         model_kwargs = {**model_kwargs, **loss_kwargs}


    #     fused_linear_cross_entropy = True

    #     torch.compiler.cudagraph_mark_step_begin()
    #     outputs = model(
    #         fused_linear_cross_entropy=fused_linear_cross_entropy,
    #         labels=labels,
    #         **model_kwargs,
    #     )
    #     # [ bs, seq_len, 2 ]

    #     if self.args.past_index >= 0:
    #         self._past = outputs[self.args.past_index]

    #     if fused_linear_cross_entropy:
    #         loss = outputs.loss
    #     elif labels is not None and self.label_smoother is not None or self.compute_loss_func is not None:
    #         if _is_peft_model(unwrapped_model):
    #             model_name = unwrapped_model.base_model.model._get_name()
    #         else:
    #             model_name = unwrapped_model._get_name()

    #         # User-defined compute_loss function
    #         if self.compute_loss_func is not None:
    #             loss = self.compute_loss_func(
    #                 outputs.logits,
    #                 labels,
    #                 vocab_size=unwrapped_model.config.vocab_size,
    #                 num_items_in_batch=num_items_in_batch,
    #             )
    #         elif model_name in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.values():
    #             loss = self.label_smoother(outputs, labels, shift_labels=True)
    #         else:
    #             loss = self.label_smoother(outputs, labels)
    #     else:
    #         if isinstance(outputs, dict) and "loss" not in outputs:
    #             raise ValueError(
    #                 "The model did not return a loss from the inputs, only the following keys: "
    #                 f"{','.join(outputs.keys())}. For reference, the inputs it received are {','.join(inputs.keys())}."
    #             )
    #         # We don't use .loss here since the model may return tuples instead of ModelOutput.
    #         loss = outputs["loss"] if isinstance(outputs, dict) else outputs[0]

    #     moe_loss = torch.tensor(0.0, device=loss.device, dtype=loss.dtype)
    #     lm_loss = loss.detach()
    #     if self.args.average_tokens_across_devices and (self.model_accepts_loss_kwargs or self.compute_loss_func):
    #         loss *= self.accelerator.num_processes

    #     outputs.loss = loss

    #     # Convert to scalars to avoid device issues during distributed gathering
    #     # The transformers library will handle scalar metrics properly
    #     lm_loss_value = lm_loss.detach()
    #     moe_loss_value = moe_loss.detach()

    #     total_tokens = attention_mask.sum().clamp(min=1)
    #     gist_tokens = (special_embeddings_mask.bool() & attention_mask.bool()).sum()
    #     gist_tokens_percent = (gist_tokens.float() / total_tokens.float()) * 100 / self.args.gradient_accumulation_steps

    #     metrics = {
    #         "lm_loss": lm_loss_value / self.accelerator.num_processes,
    #         "moe_loss": moe_loss_value / self.accelerator.num_processes,
    #         "gist_tokens_percent": gist_tokens_percent.detach() / self.accelerator.num_processes,
    #     }

    #     return (loss, outputs) if return_outputs else (loss, metrics)

    def compute_loss(
        self,
        model: nn.Module,
        inputs: dict[str, torch.Tensor | Any],
        return_outputs: bool = False,
        num_items_in_batch: torch.Tensor | None = None,
    ):
        """
        How the loss is computed by Trainer. By default, all models return the loss in the first element.

        Args:
            model (`nn.Module`):
                The model to compute the loss for.
            inputs (`dict[str, Union[torch.Tensor, Any]]`):
                The input data for the model.
            return_outputs (`bool`, *optional*, defaults to `False`):
                Whether to return the model outputs along with the loss.
            num_items_in_batch (Optional[torch.Tensor], *optional*):
                The number of items in the batch. If num_items_in_batch is not passed,

        Returns:
            The loss of the model along with its output if return_outputs was set to True

        Subclass and override for custom behavior. If you are not using `num_items_in_batch` when computing your loss,
        make sure to overwrite `self.model_accepts_loss_kwargs` to `False`. Otherwise, the loss calculating might be slightly inaccurate when performing gradient accumulation.
        """

        assert "labels" in inputs, 'labels are requred!'

        inputs["num_items_in_batch"] = num_items_in_batch
        inputs['fused_linear_cross_entropy'] = True
        outputs = model(**inputs)

        loss = outputs.loss


        if (
            self.args.average_tokens_across_devices
            and (self.model_accepts_loss_kwargs or self.compute_loss_func)
            and num_items_in_batch is not None
        ):
            loss *= self.accelerator.num_processes if self.args.n_gpu <= 1 else self.args.n_gpu

        return (loss, outputs) if return_outputs else loss

    def training_step(self, model: nn.Module, inputs: dict[str, torch.Tensor | Any], num_items_in_batch: torch.Tensor | None = None) -> torch.Tensor:
        """
        Override training_step to track tokens seen in the batch for selective weight decay.

        Args:
            model: The model to train
            inputs: The input batch
            num_items_in_batch: Number of items in the batch (for gradient accumulation)
        """
        # Track tokens if selective weight decay is enabled
        if self.use_selective_weight_decay and "input_ids" in inputs:
            input_ids = inputs["input_ids"]
            # Get unique token IDs from the current micro-batch
            # We'll accumulate across gradient accumulation steps
            unique_tokens = torch.unique(input_ids).cpu()

            if self.tokens_seen_in_batch is None:
                # First micro-batch in gradient accumulation window
                self.tokens_seen_in_batch = set(unique_tokens.tolist())
            else:
                # Accumulate tokens across micro-batches
                self.tokens_seen_in_batch.update(unique_tokens.tolist())

        # Call parent's training_step
        return super().training_step(model, inputs, num_items_in_batch)

    def _apply_selective_weight_decay(self):
        """
        Apply decoupled weight decay (AdamW-style) to embeddings of tokens that appeared in the batch.
        Called after optimizer.step() but before optimizer.zero_grad().
        """
        if not self.use_selective_weight_decay or self.tokens_seen_in_batch is None:
            return

        # Get the current learning rate (after warmup/decay schedule)
        lr = self.optimizer.param_groups[0]["lr"]
        wd = self.args.selective_weight_decay

        # Apply weight decay: weight *= (1 - lr * wd)
        decay_factor = 1.0 - lr * wd

        # Access embedding layer
        model = self.accelerator.unwrap_model(self.model)
        embed_weight = model.model.embed_tokens.weight

        # Apply decay only to tokens that appeared in the batch (vectorized)
        with torch.no_grad():
            indices = torch.tensor(
                list(self.tokens_seen_in_batch),
                device=embed_weight.device,
                dtype=torch.long,
            )
            mask = indices < embed_weight.size(0)
            if mask.any():
                embed_weight[indices[mask]] *= decay_factor

        # Reset token tracking for next gradient accumulation window
        self.tokens_seen_in_batch = None

    def optimizer_step(self, *args, **kwargs):
        """
        Override optimizer_step to apply selective weight decay after the optimizer step.
        """
        # Call parent's optimizer_step (which calls optimizer.step())
        result = super().optimizer_step(*args, **kwargs)

        # Apply selective weight decay after optimizer.step() but before zero_grad()
        if self.use_selective_weight_decay:
            self._apply_selective_weight_decay()

        return result

    def _remove_optimizer_states_from_previous_checkpoints(self, current_checkpoint_dir: Path) -> None:
        """Remove optimizer.pt and scheduler.pt from all checkpoint dirs except the current one."""
        if not current_checkpoint_dir.is_dir():
            return
        parent = current_checkpoint_dir.parent
        for path in parent.iterdir():
            if not path.is_dir() or not path.name.startswith("checkpoint-"):
                continue
            if path == current_checkpoint_dir:
                continue
            for name in ("optimizer.pt", "scheduler.pt"):
                f = path / name
                if f.is_file():
                    try:
                        f.unlink()
                        logger.info("Removed optimizer state %s from previous checkpoint %s", name, path)
                    except OSError as e:
                        logger.warning("Failed to remove %s from %s: %s", f, path, e)

    def save_model(self, output_dir: str | None = None, _internal_call: bool = False):

        while True:
            try:
                super().save_model(output_dir, _internal_call)
                break
            except Exception as e:
                if "No space left on device" in str(e):
                    print("Error in saving model", e)
                    time.sleep(300)
                else:
                    raise e
        if self.is_world_process_zero():
            saved_dir = Path(output_dir or self.args.output_dir)
            if saved_dir.name.startswith("checkpoint-"):
                self._remove_optimizer_states_from_previous_checkpoints(saved_dir)
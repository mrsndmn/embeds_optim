from typing import Optional
import torch
import torch.nn as nn
from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss


def ForCausalLMLossFusedLinearCE(
    lm_head_weight,
    last_hidden_state,
    labels,
    vocab_size: int,
    num_items_in_batch: Optional[int] = None,
    ignore_index: int = -100,
    shift_labels: Optional[torch.Tensor] = None,
    **kwargs,
) -> torch.Tensor:
    # Upcast to float if we need to compute the loss to avoid potential precision issues

    if shift_labels is None:
        # Shift so that tokens < n predict n
        labels = nn.functional.pad(labels, (0, 1), value=ignore_index)
        shift_labels = labels[..., 1:].contiguous()

    # Flatten the tokens
    shift_labels = shift_labels.view(-1)
    # Enable model parallelism
    shift_labels = shift_labels.to(last_hidden_state.device)
    # loss = fixed_cross_entropy(logits, shift_labels, num_items_in_batch, ignore_index, **kwargs)
    
    assert num_items_in_batch is not None
    
    liger_lce = LigerFusedLinearCrossEntropyLoss(reduction='sum')

    # Ensure 2D shape (B*T, H) even if the input accidentally becomes 2D or non-contiguous
    hidden_2d = last_hidden_state.reshape(-1, last_hidden_state.shape[-1])
    # print('lm_head_weight', lm_head_weight.shape, 'hidden_2d', hidden_2d.shape, 'shift_labels', shift_labels.shape)
    loss = liger_lce(lm_head_weight, hidden_2d, shift_labels)

    loss = loss / num_items_in_batch

    return loss




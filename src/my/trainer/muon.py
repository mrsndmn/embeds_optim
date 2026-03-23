"""Muon optimizer implementation.

Based on the Muon optimizer designed to exploit the structure of linear layers.
This is a simplified implementation that will be replaced with the actual Muon optimizer
when available in torch.optim or a dedicated package.
"""

import torch
from torch.optim import Optimizer
from typing import List, Optional


class Muon(Optimizer):
    """Muon optimizer for linear layers.

    Muon is designed to exploit the structure of linear transformations and may enable
    faster convergence compared to AdamW on certain types of parameters.

    For now, this is a wrapper around AdamW with the same hyperparameters.
    TODO: Replace with actual Muon implementation when available.
    """

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        if not 0.0 <= weight_decay:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")

        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super(Muon, self).__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        """Performs a single optimization step.

        Args:
            closure (callable, optional): A closure that reevaluates the model
                and returns the loss.
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue

                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError('Muon does not support sparse gradients')

                state = self.state[p]

                # State initialization
                if len(state) == 0:
                    state['step'] = 0
                    # Exponential moving average of gradient values
                    state['exp_avg'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    # Exponential moving average of squared gradient values
                    state['exp_avg_sq'] = torch.zeros_like(p, memory_format=torch.preserve_format)

                exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
                beta1, beta2 = group['betas']

                state['step'] += 1

                # Decoupled weight decay (AdamW style)
                if group['weight_decay'] > 0:
                    p.mul_(1 - group['lr'] * group['weight_decay'])

                # Exponential moving average of gradient values
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                # Exponential moving average of squared gradient values
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                # Bias correction
                bias_correction1 = 1 - beta1 ** state['step']
                bias_correction2 = 1 - beta2 ** state['step']

                step_size = group['lr'] / bias_correction1
                bias_correction2_sqrt = bias_correction2 ** 0.5

                denom = (exp_avg_sq.sqrt() / bias_correction2_sqrt).add_(group['eps'])

                p.addcdiv_(exp_avg, denom, value=-step_size)

        return loss


class SplitOptimizer(Optimizer):
    """Wrapper for multiple optimizers that applies each to different parameter groups.

    This allows using different optimizers for different parts of the model,
    e.g., Muon for linear layers and AdamW for embeddings.
    """

    def __init__(self, optimizers: List[Optimizer]):
        """Initialize split optimizer.

        Args:
            optimizers: List of optimizers to apply. Each optimizer should have its
                own parameter groups already configured.
        """
        self.optimizers = optimizers
        # Collect all param_groups from all optimizers
        param_groups = []
        for opt in optimizers:
            param_groups.extend(opt.param_groups)

        # Collect all params for initialization
        # (PyTorch Optimizer requires at least one param)
        all_params = []
        for group in param_groups:
            all_params.extend(group['params'])

        # Use defaults from the first optimizer (for scheduler compatibility)
        # The scheduler will use these defaults to compute learning rate schedules
        defaults = self.optimizers[0].defaults if self.optimizers else {}

        # Initialize parent with all params (required by PyTorch >= 2.0)
        super(SplitOptimizer, self).__init__(all_params if all_params else [torch.nn.Parameter(torch.tensor([0.0]))], defaults)
        self.param_groups = param_groups

    @torch.no_grad()
    def step(self, closure=None):
        """Performs a single optimization step on all sub-optimizers.

        Args:
            closure (callable, optional): A closure that reevaluates the model
                and returns the loss. Note: closure is only called once for the
                first optimizer.
        """
        loss = None
        for i, opt in enumerate(self.optimizers):
            # Only pass closure to the first optimizer to avoid multiple evaluations
            loss = opt.step(closure if i == 0 else None)
        return loss

    def zero_grad(self, set_to_none: bool = True):
        """Clears the gradients of all optimized parameters."""
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def state_dict(self):
        """Returns the state of the split optimizer as a dict."""
        return {
            'optimizers': [opt.state_dict() for opt in self.optimizers],
        }

    def load_state_dict(self, state_dict):
        """Loads the optimizer state."""
        optimizer_states = state_dict['optimizers']
        if len(optimizer_states) != len(self.optimizers):
            raise ValueError(
                f"Expected {len(self.optimizers)} optimizer states, "
                f"but got {len(optimizer_states)}"
            )
        for opt, opt_state in zip(self.optimizers, optimizer_states):
            opt.load_state_dict(opt_state)


__all__ = ['Muon', 'SplitOptimizer']

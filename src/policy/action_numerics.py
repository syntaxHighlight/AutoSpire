"""Stable hard-label action probabilities; never used for attention or distillation.

Barron et al., A Fix for Softmax and Cross-Entropy, §2, equations (5–6):
https://jonbarron.info/softmaxfix/ . Excluding one argmax makes all remaining
exponentials <= 1, so log1p(sum(exp(others))) evaluates the same normalizer
without losing the small loss or the maximum logit's gradient.
"""

import torch
from torch import Tensor


def _log1p(value: Tensor) -> Tensor:
    if torch.compiler.is_compiling() and value.device.type == 'mps':
        # Inductor's current MPS lowering expands log1p(x) to log(1 + x).
        # This exact identity retains small x. Bound its argument away from 1
        # before atanh so the inactive branch cannot poison backward at large x.
        small = value <= 1
        bounded = torch.where(small, value, 0.)
        stable = 2 * torch.atanh(bounded / (2 + bounded))
        return torch.where(small, stable, torch.log1p(value))
    return torch.log1p(value)


def action_log_softmax(logits: Tensor, legal: Tensor | None = None) -> Tensor:
    """Normalize the last axis, with at least one legal finite candidate per row.

    Illegal slots are ignored even if their logits are nonfinite. A singleton
    has exactly zero log-probability and gradient. Nonfinite legal inputs remain
    visible as NaNs rather than being mistaken for padding or a forced choice.
    Half and BF16 logits accumulate in FP32; FP64 inputs retain their precision.
    """
    values = logits.float() if logits.dtype in (torch.float16, torch.bfloat16) else logits
    if legal is None:
        legal = torch.ones_like(values, dtype=torch.bool)
    values = values.masked_fill(~legal, -float('inf'))
    maximum_index = values.argmax(-1, keepdim=True)
    maximum = values.gather(-1, maximum_index)
    is_maximum = torch.zeros_like(legal).scatter(-1, maximum_index, True)
    # Constant zero at the maximum is essential: z_max - z_max cancels the
    # small target gradient when the shifted maximum participates in backward.
    shifted = torch.where(is_maximum, 0., values - maximum)
    others = shifted.masked_fill(is_maximum, -float('inf'))
    normalizer = _log1p(others.exp().sum(-1, keepdim=True))
    probabilities = shifted - normalizer
    # A nonfinite maximum also exposes empty legal rows. Combine before the
    # reduction: MPS Inductor cannot combine two dynamic singleton bool reductions.
    finite = ((torch.isfinite(values) | ~legal) & torch.isfinite(maximum)).all(-1, keepdim=True)
    return torch.where(finite, probabilities, float('nan'))


def action_cross_entropy(logits: Tensor, targets: Tensor,
                         legal: Tensor | None = None) -> Tensor:
    """Unreduced hard-label negative log-probabilities, with labels on the last axis."""
    return -action_log_softmax(logits, legal).gather(-1, targets.unsqueeze(-1)).squeeze(-1)

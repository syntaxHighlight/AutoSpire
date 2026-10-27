"""Shared Scene/Trace RMS normalization and mixed-precision rounding."""

import torch
from torch import Tensor
from transformers.models.llama.modeling_llama import LlamaRMSNorm


class RMSNorm(LlamaRMSNorm):
    """Keep HF's FP32 statistics without widening the BF16 residual stream.

    HF rounds normalized values before multiplying the master scale. Preserve
    that boundary, then restore BF16 after scaling. A fixed unit scale uses
    the same computation for the Scene input bypass without learned weights.
    """

    def __init__(self, hidden_size: int, eps: float = 1e-6, *,
                 elementwise_affine: bool = True) -> None:
        super().__init__(hidden_size, eps=eps)
        if not elementwise_affine:
            del self.weight
            self.register_buffer('weight', torch.ones(hidden_size), persistent=False)

    def forward(self, hidden_states: Tensor) -> Tensor:
        normalized: Tensor = super().forward(hidden_states)
        if hidden_states.dtype == torch.bfloat16:
            return normalized.to(hidden_states.dtype)
        return normalized

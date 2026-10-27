"""Capacity-shaped scalar return supervision and detached action weights."""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from policy.packed_trace import capacity_bucket
from policy.value import ValueHead


@dataclass(frozen=True)
class ValueBucket:
    """Keep trainable value operations on fixed trajectory/time capacities."""

    predictions: Tensor
    targets: Tensor
    valid: Tensor
    batches: tuple[int, ...]
    lengths: tuple[int, ...]

    @classmethod
    def evaluate(cls, head: ValueHead, hidden: Tensor, batches: Sequence[int],
                 returns: Sequence[Sequence[float]]) -> 'ValueBucket':
        if hidden.ndim != 3:
            raise ValueError('value supervision requires hidden [batch,time,dimension]')
        if not batches or len(batches) != len(returns) or any(not row for row in returns):
            raise ValueError('value supervision requires one nonempty return row per batch')
        lengths = tuple(2 * len(row) for row in returns)
        if any(not 0 <= batch < hidden.shape[0] or length > hidden.shape[1]
               for batch, length in zip(batches, lengths, strict=True)):
            raise ValueError('value supervision positions must fit hidden trajectories')
        batch_capacity = capacity_bucket(len(batches))
        time_capacity = capacity_bucket(max(lengths))
        # The original axes are only a source map. Gathering directly into the
        # final B/T bucket avoids a concatenation with sum(real lengths) rows.
        source_batches = []
        source_positions = []
        target_rows = []
        valid_rows = []
        for index in range(batch_capacity):
            length = lengths[index] if index < len(lengths) else 0
            source_batches.append([batches[index] if length else 0] * time_capacity)
            source_positions.append([position if position < length else 0
                                     for position in range(time_capacity)])
            target_rows.append([returns[index][position // 2] if position < length else 0.0
                                for position in range(time_capacity)])
            valid_rows.append([position < length for position in range(time_capacity)])
        source = torch.tensor([source_batches, source_positions], dtype=torch.long,
                              device='cpu').to(device=hidden.device)
        targets = torch.tensor(target_rows, dtype=torch.float32, device='cpu').to(hidden.device)
        valid = torch.tensor(valid_rows, dtype=torch.bool, device='cpu').to(hidden.device)
        inputs = hidden[source[0], source[1]].masked_fill(~valid[..., None], 0)
        predictions = head(inputs).float()
        return cls(predictions, targets, valid, tuple(batches), lengths)

    def loss_sum(self, *, kind: str = 'huber') -> Tensor:
        """Sum equally weighted trajectory means, ignoring every capacity slot."""
        if kind == 'huber':
            losses = F.huber_loss(self.predictions, self.targets, reduction='none')
        elif kind == 'mse':
            # Match Huber's quadratic-region scale while retaining tail gradients.
            losses = 0.5 * F.mse_loss(self.predictions, self.targets, reduction='none')
        else:
            raise ValueError('value loss kind must be huber or mse')
        losses = losses.masked_fill(~self.valid, 0)
        counts = self.valid.sum(dim=1).clamp_min(1)
        return (losses.sum(dim=1) / counts).sum()

    def action_weights(self, *, strength: float, temperature: float,
                       minimum: float, maximum: float) -> Tensor:
        """Compute AWR weights at Scene positions on the same physical bucket."""
        advantage = (self.targets[:, ::2] - self.predictions[:, ::2].detach()) / temperature
        clipped = advantage.clamp(math.log(minimum), math.log(maximum)).exp()
        return (1 + strength * (clipped - 1)).detach()

    def public_rows(self) -> tuple[tuple[Tensor, ...], tuple[Tensor, ...]]:
        """Expose real-length views only at the public reporting boundary."""
        return (tuple(self.predictions[index, :length]
                      for index, length in enumerate(self.lengths)),
                tuple(self.targets[index, :length] for index, length in enumerate(self.lengths)))

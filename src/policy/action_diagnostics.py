"""Detached, bounded reductions of existing teacher-forced action-head logits."""

from collections.abc import Callable, Sequence

import torch
from torch import Tensor
from torch.nn import functional as F

from policy.complete_action import ActionRole
from policy.query_buckets import QueryBucket, QueryScores
from policy.tensor_batching import _pad_rows

# Absolute logit range, after conversion to FP32; independent of candidate count.
NEAR_FLAT_LOGIT_TOLERANCE = 1e-5
COLLAPSE_ROLES = ('source', 'target')
COLLAPSE_STATISTICS = ('count', 'nonfinite_count', 'near_flat_fraction',
                       'first_argmax_fraction', 'accuracy_above_chance', 'normalized_entropy')


@torch.no_grad()
def action_head_collapse_counts(
    rows: Sequence[Tensor | Callable[[], Tensor]], roles: Sequence[ActionRole],
    targets: Tensor, *, correctness: Tensor | None = None,
) -> Tensor:
    """Return source/target sums without materializing lazy Crystal-head rows.

    Columns hold eligible count, nonfinite count, near-flat count, first-argmax
    count, sum(correct - 1/N), and sum(H/log(N)). Only finite rows contribute to
    the last four columns. Padding and forced choices never contribute. Supplied
    correctness uses the policy's greedy tie rule for accuracy; raw first-argmax
    counts continue to describe the score table itself.
    """
    totals = torch.zeros((2, 6), dtype=torch.float32, device=targets.device)
    if isinstance(rows, QueryScores):
        for bucket in rows.buckets:
            totals.add_(_bucket_collapse_counts(bucket, roles, targets, correctness))
        # Generic deep-prefix scorers retain standalone rows. Ordinary logits
        # never pass through this compatibility materialization path.
        override_indices = tuple(rows.overrides)
        if override_indices:
            override_rows = torch.tensor(override_indices, device=targets.device)
            totals.add_(action_head_collapse_counts(
                tuple(rows.overrides[index] for index in override_indices),
                tuple(roles[index] for index in override_indices),
                targets.index_select(0, override_rows), correctness=None if correctness is None else
                correctness.index_select(0, override_rows)))
        return totals
    for role_index, role in enumerate(COLLAPSE_ROLES):
        buckets: dict[int, list[int]] = {}
        for index, (row, row_role) in enumerate(zip(rows, roles, strict=True)):
            if row_role == role and isinstance(row, Tensor) and row.numel() >= 2:
                capacity = 1 << (row.numel() - 1).bit_length()
                buckets.setdefault(capacity, []).append(index)
        for capacity, indices in buckets.items():
            # Bound padding even for heterogeneous, unusually wide candidate sets.
            batch_size = max(1, min(128, 8192 // capacity))
            for start in range(0, len(indices), batch_size):
                selected = indices[start:start + batch_size]
                values = [rows[index] for index in selected]
                tensors = [row.detach().float() for row in values if isinstance(row, Tensor)]
                logits = _pad_rows(tensors, length=capacity, padding_value=-float('inf'))
                sizes = targets.new_tensor([row.numel() for row in tensors])
                legal = torch.arange(capacity, device=targets.device)[None, :] < sizes[:, None]
                finite = (torch.isfinite(logits) | ~legal).all(-1)
                # Invalid rows remain visible in the count, but cannot poison sums.
                safe = torch.where(finite[:, None], logits, 0).masked_fill(~legal, -float('inf'))
                maximum, prediction = safe.max(-1)
                minimum = safe.masked_fill(~legal, float('inf')).min(-1).values
                near_flat = maximum - minimum <= NEAR_FLAT_LOGIT_TOLERANCE
                selected_rows = targets.new_tensor(selected)
                labels = targets.index_select(0, selected_rows)
                correct = (prediction.eq(labels) if correctness is None else
                           correctness.index_select(0, selected_rows))
                above_chance = correct.float() - sizes.float().reciprocal()
                log_probs = F.log_softmax(safe, dim=-1)
                # Padded and underflowed probabilities contribute 0 log 0 = 0.
                entropy = -(log_probs.exp() * log_probs.masked_fill(
                    ~torch.isfinite(log_probs), 0)).sum(-1) / sizes.float().log()
                totals[role_index].add_(torch.stack((
                    sizes.new_full((), len(selected)).float(), (~finite).sum().float(),
                    (near_flat & finite).sum().float(), ((prediction == 0) & finite).sum().float(),
                    above_chance.masked_fill(~finite, 0).sum(),
                    entropy.clamp(0, 1).masked_fill(~finite, 0).sum(),
                )))
    return totals


def _bucket_collapse_counts(bucket: QueryBucket, roles: Sequence[ActionRole],
                            targets: Tensor, correctness: Tensor | None) -> Tensor:
    logits = bucket.masked_logits().detach()
    sizes = torch.tensor(bucket.lengths, dtype=torch.float32,
                         device='cpu').to(logits.device)
    finite = (torch.isfinite(logits) | ~bucket.legal).all(-1)
    safe = torch.where(finite[:, None], logits, 0).masked_fill(
        ~bucket.legal & bucket.active[:, None], -float('inf'))
    maximum, prediction = safe.max(-1)
    minimum = safe.masked_fill(~bucket.legal, float('inf')).min(-1).values
    near_flat = maximum - minimum <= NEAR_FLAT_LOGIT_TOLERANCE
    indices = torch.tensor([max(0, index) for index in bucket.indices], dtype=torch.long,
                           device='cpu').to(logits.device)
    labels = targets.index_select(0, indices)
    correct = (prediction.eq(labels) if correctness is None else
               correctness.index_select(0, indices))
    above_chance = correct.float() - sizes.clamp_min(1).reciprocal()
    log_probs = F.log_softmax(safe, dim=-1)
    entropy = -(log_probs.exp() * log_probs.masked_fill(
        ~torch.isfinite(log_probs), 0)).sum(-1) / sizes.clamp_min(2).log()
    totals = []
    for role in COLLAPSE_ROLES:
        eligible = torch.tensor([
            index >= 0 and roles[index] == role and length >= 2
            for index, length in zip(bucket.indices, bucket.lengths, strict=True)
        ], dtype=torch.bool, device='cpu').to(logits.device)
        valid = eligible & finite
        totals.append(torch.stack((
            eligible.sum().float(), (eligible & ~finite).sum().float(),
            (near_flat & valid).sum().float(), ((prediction == 0) & valid).sum().float(),
            above_chance.masked_fill(~valid, 0).sum(),
            entropy.clamp(0, 1).masked_fill(~valid, 0).sum(),
        )))
    return torch.stack(totals)


def action_head_collapse_metrics(totals: Tensor) -> dict[str, float]:
    """Transfer the small update aggregate once, then normalize by finite rows."""
    metrics: dict[str, float] = {}
    for role, values in zip(COLLAPSE_ROLES, totals.detach().cpu().tolist(), strict=True):
        count, nonfinite = values[:2]
        prefix = f'collapse/{role}/'
        metrics[prefix + 'count'] = count
        if count:
            metrics[prefix + 'nonfinite_count'] = nonfinite
        if count > nonfinite:
            for name, value in zip(COLLAPSE_STATISTICS[2:], values[2:], strict=True):
                metrics[prefix + name] = value / (count - nonfinite)
    return metrics

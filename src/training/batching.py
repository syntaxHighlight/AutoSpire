"""Deterministic epoch plans over precomputed, unpadded Trace lengths."""

import random
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from policy.trace_input import PolicyStep

TRACE_LAYOUT = 'interleaved-training-v1'


def training_positions(decisions: int) -> int:
    """Scene/action events when the final action has no subsequent readout."""
    if type(decisions) is not int or decisions < 0:
        raise ValueError('decision count must be a nonnegative integer')
    return max(0, 2 * decisions - 1)


def trajectory_length(steps: Sequence['PolicyStep']) -> int:
    """Count interleaved training inputs, omitting the final Action event.

    Real terminal evidence only supplies a label and consumes no model positions.
    """
    length = 0
    for step in steps:
        if step.space.terminal:
            if step.action not in (None, ()):
                raise ValueError('terminal state has no action')
        elif step.action is None:
            raise ValueError('supervision requires an action')
        else:
            length += 1
    return training_positions(length)


def plan_epoch(indices: Sequence[int], lengths: Mapping[int, int], *, seed: int,
               batch_size: int, bucket_size: int, batch_tokens: int,
               accumulation_steps: int, accumulation_tokens: int,
               ) -> tuple[tuple[tuple[int, ...], ...], ...]:
    """Return optimizer updates containing microbatches of trajectory indices.

    Shuffle indices, optionally sort local windows by length, then greedily pack
    up to batch_size trajectories and batch_tokens padded positions. Zero disables
    bucketing or the token budget; oversized trajectories remain whole singletons.
    Bucketing also shuffles completed microbatches to avoid a length curriculum.

    With accumulation_tokens > 0, close an update at the first microbatch boundary
    reaching that many actual, unpadded tokens, ignoring accumulation_steps.
    Otherwise group accumulation_steps microbatches. Flush any final partial
    update. Input indices must be unique and their supplied lengths positive.
    No trajectories are read here; callers can compute lengths in one stream pass.
    """
    if type(seed) is not int:
        raise ValueError('seed must be an integer')
    for name, value in (('batch_size', batch_size), ('accumulation_steps', accumulation_steps)):
        if type(value) is not int or value < 1:
            raise ValueError(f'{name} must be a positive integer')
    for name, value in (('bucket_size', bucket_size), ('batch_tokens', batch_tokens),
                        ('accumulation_tokens', accumulation_tokens)):
        if type(value) is not int or value < 0:
            raise ValueError(f'{name} must be a nonnegative integer')
    order = list(indices)
    if len(set(order)) != len(order):
        raise ValueError('duplicate trajectory indices')
    for index in order:
        if index not in lengths:
            raise ValueError(f'missing Trace length for trajectory {index}')
        if type(lengths[index]) is not int or lengths[index] < 1:
            raise ValueError(f'Trace length for trajectory {index} must be a positive integer')

    rng = random.Random(seed)
    rng.shuffle(order)
    if bucket_size:
        for start in range(0, len(order), bucket_size):
            order[start:start + bucket_size] = sorted(
                order[start:start + bucket_size], key=lengths.__getitem__)

    microbatches: list[tuple[int, ...]] = []
    batch: list[int] = []
    maximum = 0
    for index in order:
        next_maximum = max(maximum, lengths[index])
        if batch and (len(batch) == batch_size or (
            batch_tokens > 0 and (len(batch) + 1) * next_maximum > batch_tokens
        )):
            microbatches.append(tuple(batch))
            batch = []
            maximum = 0
        batch.append(index)
        maximum = max(maximum, lengths[index])
    if batch:
        microbatches.append(tuple(batch))
    if bucket_size:
        rng.shuffle(microbatches)

    updates: list[tuple[tuple[int, ...], ...]] = []
    update: list[tuple[int, ...]] = []
    tokens = 0
    for microbatch in microbatches:
        update.append(microbatch)
        tokens += sum(lengths[index] for index in microbatch)
        if (tokens >= accumulation_tokens if accumulation_tokens else
                len(update) == accumulation_steps):
            updates.append(tuple(update))
            update = []
            tokens = 0
    if update:
        updates.append(tuple(update))
    return tuple(updates)

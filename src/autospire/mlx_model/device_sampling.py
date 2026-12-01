"""Keep categorical draws and legal card-prefix state on the inference device."""

from collections.abc import Callable
from functools import cache
from typing import Protocol, cast

import mlx.core as mx
from mlx import nn

from autospire.actions import CardSelection

# Match the order in CardSelection.inspect before the original candidate order.
CANCEL = 0
SUBMIT = 1
FIRST_CARD = 2


class _Kernel(Protocol):
    def __call__(self, *, inputs: list[mx.array], template: list[tuple[str, int]],
                 grid: tuple[int, int, int], threadgroup: tuple[int, int, int],
                 output_shapes: list[tuple[int, ...]], output_dtypes: list[mx.Dtype],
                 stream: mx.Stream) -> list[mx.array]: ...


_CATEGORICAL_SOURCE = r'''
    uint row = thread_position_in_grid.x;
    if (row >= uint(seeds_shape[0])) return;
    int begin = offsets[row], end = offsets[row + 1];
    int count = 0, last = begin;
    bool finite = true;
    for (int i = begin; i < end; ++i) {
        if (allowed[i]) {
            ++count;
            last = i;
            finite = finite && metal::isfinite(logp[i]);
        }
    }

    ulong state = seeds[row];
    int chosen = last;
    if (count > 1 && finite) {
        state += 0x9E3779B97F4A7C15ul;
        ulong value = state;
        value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9ul;
        value = (value ^ (value >> 27)) * 0x94D049BB133111EBul;
        ulong point = (value ^ (value >> 31)) >> 11;

        float total = 0.0f;
        for (int i = begin; i < end; ++i) {
            if (allowed[i]) {
                total += metal::exp(logp[i]);
                // Compare in the 53-bit random domain without rounding the draw.
                if (point < ulong(metal::ceil(total * 0x1p53f))) {
                    chosen = i;
                    break;
                }
            }
        }
    }
    choices[row] = chosen - begin;
    probabilities[row] = FORCED_SUFFIX && count == 1 ? 0.0f
        : count != 0 && finite ? logp[chosen] : NAN;
    next_seeds[row] = state;
'''


@cache
def _categorical() -> _Kernel:
    return cast(_Kernel, mx.fast.metal_kernel(
        name="policy_categorical", input_names=["logp", "allowed", "offsets", "seeds"],
        output_names=["choices", "probabilities", "next_seeds"], source=_CATEGORICAL_SOURCE,
    ))


def categorical(
    logp: mx.array, allowed: mx.array, offsets: mx.array, seeds: mx.array, *, forced_suffix: bool = False,
) -> tuple[mx.array, mx.array, mx.array]:
    rows = seeds.size
    choices, probabilities, next_seeds = _categorical()(
        inputs=[logp, allowed, offsets, seeds], template=[("FORCED_SUFFIX", int(forced_suffix))],
        grid=(rows, 1, 1), threadgroup=(min(rows, 32), 1, 1), output_shapes=[(rows,)] * 3,
        output_dtypes=[mx.int32, mx.float32, mx.uint64], stream=mx.default_stream(mx.gpu),
    )
    return choices, probabilities, next_seeds


def sample_cards(
    selection: CardSelection, prefix: mx.array, options: mx.array, state: mx.array, probability: mx.array,
    live: mx.array, score: Callable[[mx.array], mx.array],
) -> tuple[mx.array, mx.array]:
    """Return a device record of card/terminal codes and its FP32 logP."""
    candidates = mx.arange(FIRST_CARD, options.shape[0], dtype=mx.int32)
    offsets = mx.array((0, options.shape[0]), dtype=mx.int32)
    used = mx.zeros(candidates.shape, dtype=mx.bool_)
    last = mx.array(-1, dtype=mx.int32)
    at_last_rank = mx.array(0, dtype=mx.int32)
    order = selection.definition_order
    if order is not None:
        ranks, eligible_counts = order
        rank_table = mx.array((-1, -1, *ranks), dtype=mx.int32)
        candidate_ranks = rank_table[FIRST_CARD:]
        remaining = mx.array(tuple(eligible_counts[rank] for rank in ranks), dtype=mx.int32)

    result: list[mx.array] = []
    for count in range(selection.maximum):
        if not selection.ordered:
            cards = (candidates > last) & (count + options.shape[0] - candidates >= selection.minimum)
        elif order is None:
            cards = ~used
        else:
            used_at_rank = mx.where(candidate_ranks == last, at_last_rank, 0)
            cards = ~used & (candidate_ranks >= last) & (count + remaining - used_at_rank >= selection.minimum)
        controls = mx.stack([live & (count == 0 and selection.cancelable),
                             ~live | (count >= selection.minimum)])
        # Unselected or completed routes have one no-op successor; it uses no RNG or logP.
        allowed = mx.concatenate([controls, live & cards])
        logp = nn.log_softmax(mx.where(allowed, score(prefix), -float("inf")))
        chosen, delta, state = categorical(logp, allowed, offsets, state, forced_suffix=True)
        option = chosen[0]
        probability = probability + delta[0]
        result.append(option)
        if count + 1 < selection.maximum:
            prefix = mx.concatenate([prefix, options[chosen]])
            live = live & (option >= FIRST_CARD)
            if order is None:
                last = option
            else:
                rank = rank_table[option]
                at_last_rank = mx.where(rank == last, at_last_rank + 1, 1)
                last = rank
            if selection.ordered:
                used = used | (candidates == option)
    # At maximum cardinality the only successor is submit with zero logP.
    return mx.stack(result), probability

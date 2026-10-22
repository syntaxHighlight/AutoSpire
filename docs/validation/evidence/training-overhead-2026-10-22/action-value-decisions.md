# Action and value decisions

2026-10-22. These are local implementation decisions; full-update acceptance is
reported separately by the integrating agent.

## Adopted

- Action encoding and conditional object reads now pass the final bucket width
  into the existing differentiable row assembler. Its explicit-width forward
  allocates the final output once. Its backward still unbinds and crops gradients,
  without retaining the inputs. The object-free read remains width zero.
- Complete-action object references are collected as integer indices, then
  gathered per Scene with `index_select`, within the existing row budget. The
  gather groups retain output-slot bindings, including repeated source/target
  references. Public supervision is compared with a separate scalar reference
  for scores, losses and all parameter gradients.
- Labelled value inputs are concatenated for one shared value-head call, then
  split back into trajectory rows. Each row retains its existing BCE mean before
  the trajectory means are summed. Unlabelled trajectories are excluded; one
  labelled trajectory uses its view directly without a concatenation.

The isolated value-head experiment is reproducible with:

```sh
UV_CACHE_DIR=/tmp/autospire-uv-cache uv run --project . --no-sync python docs/validation/evidence/training-overhead-2026-10-22/action-value-cpu.py
```

The saved `action-value-cpu.json` uses CPU FP32, dimension 256, two threads,
eight different trajectory lengths, four warmups and 20 measurements per path,
with alternating path order. Median forward plus backward time was 7.758 ms
for separate heads and 5.548 ms for the batched head, including the input copy.
Loss absolute error was zero and maximum parameter/input gradient absolute
error was 1.49e-8. This is not a full-update speedup or a GPU result.

## Candidate CE bucketing: not adopted

The current public `ActionScores` contract exposes a dense logits Tensor.
`supervise` returns those scores, and evaluation consumes that Tensor both for
grouped cross entropy and for argmax correctness. The concrete consumers are
the `ActionScores` declaration in policy contracts and `evaluate` in the trainer
(the score-matrix allocation and subsequent `index_select` before CE/argmax).

Changing only the training CE calculation to per-bucket calls would retain the
mandatory global padded score allocation and add row grouping/padding. It would
therefore fail this candidate's stated allocation objective. This slice does
not introduce a lazy/ragged public score representation or a separate training
supervision contract. No CE speedup or allocation reduction is claimed.

## Verification

- Row assembly tests cover explicit bucket sizes, empty rows, all-empty row groups,
  trailing shapes, negative-infinity padding, mixed FP32/BF16 inputs, numerical
  first/second derivatives, and rejection of truncating widths.
- Public policy tests cover forced choices, ordered selection, repeated object
  roles, scalar-reference scores and all parameter gradients, FP32/BF16, and
  checkpointing. Value tests compare joint supervision with independent public
  value predictions for unequal labelled lengths plus an unlabelled trajectory.
- The five targeted policy files passed 91 tests, with eight MPS cases deselected
  for the coordinating agent's serialized GPU validation. The four new value
  comparisons were also rerun in training mode and passed.
- Strict mypy passed for all three modified production modules. Ruff and
  `git diff --check` passed for this slice. Existing legacy test-helper modules
  have pre-existing strict-mypy errors; their global cleanup is outside this slice.

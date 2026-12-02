import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from struct import pack, unpack
from time import perf_counter

import mlx.core as mx
import pytest

from autospire.actions import (
    CANCEL_ACTION,
    PENDING_CARDS,
    ActionRoot,
    ActionSpace,
    CardSelection,
    CompleteAction,
    Composition,
)
from autospire.config import ModelConfig, Precision
from autospire.history import SampledAction
from autospire.mlx_model.inputs import EntityVocabulary, SceneRecords
from autospire.mlx_model.policy import Decision, ScenePolicy, model_roots


def _host_reference(model: ScenePolicy, decision: Decision, seed: int) -> SampledAction:
    """Evaluate the published prefix contract with the prior host sampler."""
    state = seed
    mask = (1 << 64) - 1

    def choose(row: Sequence[float]) -> int:
        nonlocal state
        if len(row) == 1:
            return 0
        state = (state + 0x9E3779B97F4A7C15) & mask
        value = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & mask
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
        point = ((value ^ (value >> 31)) >> 11) / (1 << 53)
        total = 0.0
        for index, score in enumerate(row):
            total += math.exp(score)
            if point < total:
                return index
        return len(row) - 1

    probabilities = decision.root_logp.tolist()
    index = choose(probabilities)
    root = decision.roots[index]
    logp = probabilities[index]
    if root.action is not None:
        return SampledAction(root.action, logp)
    prefix = list(root.prefix)
    while True:
        result = decision.space.inspect(prefix, root.source)
        if result.action is not None:
            return SampledAction(result.action, logp)
        if len(result.tokens) == 1:
            prefix.append(result.tokens[0])
        else:
            scores = model._suffix(decision, prefix, result.tokens).tolist()
            selected = choose(scores)
            prefix.append(result.tokens[selected])
            logp = unpack("f", pack("f", logp + scores[selected]))[0]


@pytest.mark.metal
@pytest.mark.parametrize("precision", ("float32", "bfloat16"))
def test_policy_reads_back_only_complete_actions_and_fp32_logp(
    precision: Precision, monkeypatch: pytest.MonkeyPatch,
) -> None:
    mx.random.seed(654)
    vocabulary = EntityVocabulary.from_catalog({"definitions": [], "accepted_tag_vocabulary": []}, "b" * 64)
    model = ScenePolicy(vocabulary, ModelConfig(16, 2, 2, 1, "A | A", precision=precision))
    keys = ("d", "a", "b", "c")
    scene = SceneRecords.from_observation({
        "player": {}, "scene": {"type": "card_select", "options": [{"key": "small"}, {"key": "large"}],
                                "selection": {"candidates": [
            {"kind": "inline", "card": {"key": key}} for key in keys
        ]}},
    })
    finite = ActionRoot(action=CompleteAction("end_turn"))
    another = ActionRoot(action=CompleteAction("leave", scope="room"))
    selection = ActionRoot(composition=PENDING_CARDS)
    small, large = Composition("option_cards", "small"), Composition("option_cards", "large")
    spaces = [ActionSpace((finite, another)), *(
        ActionSpace(roots, {PENDING_CARDS: rule}) for roots, rule in (
            ((finite, selection), CardSelection(keys, 0, 1, False)),
            ((selection,), CardSelection(keys, 0, 3, False)),
            ((selection,), CardSelection(keys, 3, 3, False)),
            ((selection,), CardSelection(keys, 2, 3, True, cancelable=True)),
            ((selection,), CardSelection(keys, 3, 3, True, definitions={
                "a": "CARD.A", "b": "CARD.B", "c": "CARD.B", "d": "CARD.C",
            })),
        )
    ), ActionSpace((ActionRoot(composition=small), ActionRoot(composition=large)), {
        small: CardSelection(keys, 2, 2, True), large: CardSelection(keys, 2, 3, False),
    })]
    preparations = [model.host.action(scene, space) for space in spaces]
    history = model.history.empty_history(model.compute_dtype)
    decisions = model.decisions(preparations, [history] * len(spaces))
    slot_seeds = (0, 1, 2, 3, 4, 5, 6, 7, 2**63, 2**64 - 1)
    rows = [decision for decision in decisions for _ in slot_seeds]
    seeds = slot_seeds * len(decisions)
    expected = [_host_reference(model, row, seed) for row, seed in zip(rows, seeds, strict=True)]
    delivered: list[tuple[int, SampledAction]] = []
    reads: list[tuple[int, ...]] = []
    timings: Counter[str] = Counter()
    tolist = mx.array.tolist

    def capture(array: mx.array) -> object:
        assert not delivered
        reads.append(tuple(array.shape))
        return tolist(array)

    def forbid(_: mx.array) -> object:
        pytest.fail("Policy made additional scalar or array reads during sampling")

    with monkeypatch.context() as patch:
        patch.setattr(mx.array, "tolist", capture)
        patch.setattr(mx.array, "item", forbid)
        patch.setattr(mx.array, "__array__", forbid, raising=False)
        actual = model.sample_batch(
            rows, seeds, on_sample=lambda i, action: delivered.append((i, action)),
            timings=timings, started=perf_counter(),
        )

    # Root and packed FP32 logP for all rows, three card/terminal slots for each composed decision.
    assert reads == [(2 * len(rows) + 3 * 5 * len(slot_seeds),)]
    assert timings["sampling_readback_batches"] == 1
    assert timings["sampling_readback_rows"] == len(rows)
    assert timings["sampling_readback_bytes"] == reads[0][0] * mx.int32.size
    assert sorted(delivered) == list(enumerate(actual))
    assert [sample.action for sample in actual] == [sample.action for sample in expected]
    assert any(sample.action == CANCEL_ACTION for sample in actual)
    assert any(sample.action.selected == () for sample in actual)
    assert {sample.action.selected for sample in actual[-len(slot_seeds):]} == {("small",), ("large",)}
    for row, sample, reference in zip(rows, actual, expected, strict=True):
        assert sample.log_probability == pytest.approx(reference.log_probability, abs=2e-6)
        score = model.log_probability(sample.action, row)
        assert score.dtype == mx.float32
        assert sample.log_probability == pytest.approx(score.item(), abs=2e-6)

    invalid = replace(decisions[0], root_logp=mx.array((0.0, float("nan"))))
    with pytest.raises(ValueError, match="Legal action probabilities must be finite"):
        model.sample_batch([invalid], [0])


@pytest.mark.metal
def test_policy_cost_accounts_for_every_scored_composition() -> None:
    vocabulary = EntityVocabulary.from_catalog({"definitions": [], "accepted_tag_vocabulary": []}, "b" * 64)
    model = ScenePolicy(vocabulary, ModelConfig(16, 2, 2, 1, "A | A"))
    keys = ("a", "b", "c", "d")
    scene = SceneRecords.from_observation({"player": {}, "scene": {
        "type": "rest", "options": [{"key": "small"}, {"key": "large"}, {"key": "all"}],
    }})
    small, large, all_cards = (Composition("option_cards", key) for key in ("small", "large", "all"))
    root = ActionRoot(composition=all_cards)
    space = ActionSpace((root, ActionRoot(composition=small), ActionRoot(composition=large)), {
        all_cards: CardSelection(keys, 4, 4, False),
        small: CardSelection(keys, 2, 2, True),
        large: CardSelection(keys, 2, 3, False),
    })
    roots = model_roots(space)
    assert roots[0].prefix == root.prefix
    assert roots[0].action == all_cards.complete(keys)
    prepared = model.host.action(scene, space)
    memory = len(scene.entities)
    # The single decoder layer executes fixed prefixes (2, 3) and (2, 3, 4) for the two compositions.
    small_work = 2 + 3 * 6 + 5 + 2 * memory + (13 + 5 * memory + 31) // 32
    large_work = 2 + 4 * 6 + 9 + 3 * memory + (29 + 9 * memory + 31) // 32
    assert model.online_suffix_work(prepared) == small_work + large_work

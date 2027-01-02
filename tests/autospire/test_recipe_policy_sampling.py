"""Unit tests for ActionHead scoring, CDF root sampling, SamplingPolicy, and inference isolation."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from dataclasses import replace as _dataclass_replace

import numpy as np
import pytest
import torch
from torch import nn

from autospire.config import CharacterExpertsConfig, CriticConfig, ModelConfig
from autospire.recipes import (
    DecisionRecipes,
    RecipeAction,
    RecipeError,
    RecipeOperand,
    RecipeRelation,
    RecipeRoutes,
    RecipeRowGroup,
    RecipeRows,
)
from autospire.representation.recipe_steps import PreparedRecipeDecision
from autospire.representation.scene_schema import OPERATIONS, ROLES
from autospire.torch_model.action_head import DenseActionAttention, uniform_from_key
from autospire.torch_model.actor_graph import install_actor_weights
from autospire.torch_model.recipe_policy import (
    RecipePolicy as _RealRecipePolicy,
)
from autospire.torch_model.recipe_policy import (
    RecipePolicyDecision,
)
from autospire.torch_model.recipe_policy import (
    RecipeStep as _RealRecipeStep,
)
from autospire.torch_model.recipe_runtime import RecipeActor
from autospire.torch_model.sampling_policy import PolicyArchitectureSpec, SamplingPolicy, draw_key


def RecipePolicy(  # noqa: N802
    *args,
    operations: Sequence[str] = OPERATIONS,
    roles: Sequence[str] = ROLES,
    **kwargs,
) -> _RealRecipePolicy:
    unknown_ops = set(operations) - set(OPERATIONS)
    if unknown_ops:
        raise ValueError(f"Unknown recipe operations: {sorted(unknown_ops)}")
    unknown_roles = set(roles) - set(ROLES)
    if unknown_roles:
        raise ValueError(f"Unknown recipe roles: {sorted(unknown_roles)}")
    return _RealRecipePolicy(*args, operations=operations, roles=roles, **kwargs)


def RecipeStep(  # noqa: N802
    decision: DecisionRecipes,
    command_ordinal: int,
    prepared: PreparedRecipeDecision | None = None,
    *,
    after: DecisionRecipes,
    character: str | None = None,
) -> _RealRecipeStep:
    from tests.autospire._native_support import native_decision, native_step

    linked = native_decision(
        after.revision,
        after.entities,
        sections=after.sections,
        relations=tuple(after.relations),
        actions=after.routes.actions if after.routes is not None else (),
    )
    return native_step(decision, linked, command_ordinal, prepared=prepared, character=character)


def _np(tensor: torch.Tensor) -> np.ndarray:
    cpu = tensor.detach().cpu()
    return (cpu.float() if cpu.dtype == torch.bfloat16 else cpu).numpy().copy()


def _value_and_grads(
    model: nn.Module, loss_fn: Callable[[], torch.Tensor],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    model.zero_grad(set_to_none=True)
    value = loss_fn()
    value.backward()
    grads = {
        name: (torch.zeros_like(param) if param.grad is None else param.grad.detach().clone())
        for name, param in model.named_parameters() if param.requires_grad
    }
    model.zero_grad(set_to_none=True)
    return value.detach(), grads


def _rows(*ids: int) -> RecipeRows:
    return RecipeRows(
        len(ids),
        np.arange(len(ids) + 1, dtype=np.uint32),
        np.array(ids, dtype=np.uint32),
        None,
    )


def _decode(
    entities: RecipeRowGroup, routes: RecipeRoutes, *relations: RecipeRelation,
    sections: Sequence[tuple[str, int]] = (),
) -> DecisionRecipes:
    from tests.autospire._native_support import native_decision

    return native_decision(
        "decision",
        entities,
        sections=sections or (("hand", entities.row_count),),
        relations=relations,
        actions=routes.actions,
    )


@dataclass(frozen=True, slots=True)
class _Sample:
    command_ordinal: int
    logp: torch.Tensor


def _decide(
    model: _RealRecipePolicy, decision: DecisionRecipes | PreparedRecipeDecision,
) -> RecipePolicyDecision:
    item = decision if isinstance(decision, PreparedRecipeDecision) else model.prepare_decision(decision)
    return model.decisions((item,))[0]


def _action_logp(model: _RealRecipePolicy, state: RecipePolicyDecision, command_ordinal: int) -> torch.Tensor:
    del model
    return state.root_log_probs[command_ordinal]


def _sample_roots(
    model: _RealRecipePolicy, states: Sequence[RecipePolicyDecision], keys: Sequence[int],
) -> tuple[_Sample, ...]:
    indices, logps = model.sample_roots_arrays(states, keys)
    return tuple(_Sample(int(indices[i].item()), logps[i]) for i in range(len(states)))


def test_policy_factory_and_decode_reject_unknown_schema_symbols() -> None:
    with pytest.raises(ValueError, match="Unknown recipe operations"):
        RecipePolicy(8, 8, operations=("use",))
    with pytest.raises(ValueError, match="Unknown recipe roles"):
        RecipePolicy(8, 8, roles=("amount",))
    with pytest.raises(KeyError):
        _decode(_rows(1), RecipeRoutes((RecipeAction("move", 0, ()),)))
    with pytest.raises(KeyError):
        _decode(_rows(1), RecipeRoutes(()), sections=(("draw", 1),))


def test_recipe_policy_scores_legal_routes_over_all_operand_kinds() -> None:
    torch.manual_seed(12)
    model = RecipePolicy(8, 8)

    def build(amount: int, target: int) -> DecisionRecipes:
        return _decode(_rows(1, 3, 5), RecipeRoutes((
            RecipeAction("end_turn", 0, ()),
            RecipeAction("play_card", 1, (
                RecipeOperand("source", "row", 0),
                RecipeOperand("target", "row", target),
                RecipeOperand("col", "scalar", amount),
            )),
        )))

    base = _decide(model, build(-2, 1))
    diff_scalar = _decide(model, build(3, 1))
    diff_target = _decide(model, build(-2, 2))
    assert torch.logsumexp(base.root_log_probs, dim=0).item() == pytest.approx(0.0, abs=1e-6)
    assert not torch.allclose(base.root_log_probs, diff_scalar.root_log_probs, atol=1e-5)
    assert not torch.allclose(base.root_log_probs, diff_target.root_log_probs, atol=1e-5)


def test_action_head_depends_on_post_backbone_context_and_non_operands() -> None:
    torch.manual_seed(40)
    model = RecipePolicy(8, 8)
    # Row 0 is a non-operand context/player row; rows 1, 2 are operands.
    routes = RecipeRoutes((
        RecipeAction("end_turn", 0, ()),
        RecipeAction("play_card", 1, (
            RecipeOperand("source", "row", 1),
            RecipeOperand("target", "row", 2),
        )),
    ))
    frame_a = _decode(_rows(0, 1, 2), routes)
    frame_b = _decode(_rows(5, 1, 2), routes)
    state_a, state_b = _decide(model, frame_a), _decide(model, frame_b)
    # Changing non-operand row 0 must change the action distribution through backbone attention.
    assert not torch.allclose(state_a.root_log_probs, state_b.root_log_probs, atol=1e-5)

    # The 2-layer SwiGLU action head expresses non-additive (source, target) interaction:
    # changing target shifts the relative preference between two distinct sources in the same frame.
    interaction_routes = RecipeRoutes(tuple(
        RecipeAction("play_card", ordinal, (
            RecipeOperand("source", "row", src),
            RecipeOperand("target", "row", tgt),
        )) for ordinal, (src, tgt) in enumerate(((0, 2), (1, 2), (0, 3), (1, 3)))
    ))
    lp = _decide(model, _decode(_rows(0, 1, 2, 3), interaction_routes)).root_log_probs
    diff_t1 = (lp[0] - lp[1]).item()
    diff_t2 = (lp[2] - lp[3]).item()
    assert abs(diff_t1 - diff_t2) > 1e-4


def test_native_consequence_scalars_distinguish_otherwise_identical_targets() -> None:
    torch.manual_seed(734)
    model = RecipePolicy(8, 8)

    def route(ordinal: int, target: int, dmg: int) -> RecipeAction:
        return RecipeAction("play_card", ordinal, (
            RecipeOperand("source", "row", 0),
            RecipeOperand("target", "row", target),
            RecipeOperand("actual_damage_to_target", "scalar", dmg),
        ))

    # Both enemies have the same public content. Only the per-action PlayCardConsequence scalars differ.
    def decision(reverse: bool) -> DecisionRecipes:
        return _decode(_rows(0, 1, 1), RecipeRoutes((
            route(0, 1, 18 if reverse else 6), route(1, 2, 6 if reverse else 18),
        )))

    first, second = decision(False), decision(True)
    left, right = _decide(model, first), _decide(model, second)
    assert abs(left.root_log_probs[0].item() - left.root_log_probs[1].item()) > 1e-6
    np.testing.assert_allclose(left.root_log_probs.tolist(), list(reversed(right.root_log_probs.tolist())), atol=1e-6)


def test_single_step_selections_use_the_action_head_and_history() -> None:
    torch.manual_seed(123)
    model = RecipePolicy(8, 16, schedule="AB")
    routes = RecipeRoutes((
        *(RecipeAction("select_one", ordinal, (RecipeOperand("target", "row", ordinal),)) for ordinal in (0, 1)),
        RecipeAction("finish_selection", 2, ()),
        RecipeAction("cancel", 3, ()),
    ))
    frame = _decode(_rows(1, 2, 3), routes)
    after_frame = _decode(_rows(4, 5, 6), routes)
    prepared = model.prepare_decision(frame)
    state = _decide(model, prepared)
    steps = [RecipeStep(frame, ordinal, prepared, after=after_frame) for ordinal in state.command_ordinals]
    assert len(steps) == 4
    requests = [((step,), (0,), (True,)) for step in steps]
    losses = model.training_batch_losses(requests)
    torch.testing.assert_close(losses.log_probs, state.root_log_probs)
    entropy = -torch.sum(state.root_log_probs.exp() * state.root_log_probs)
    torch.testing.assert_close(losses.entropies, entropy.expand(4))
    with pytest.raises(RecipeError):
        model.training_batch_losses((((RecipeStep(frame, 4, prepared, after=after_frame),), (0,), (True,)),))


def test_bf16_frozen_batches_match_single_scores_across_reordered_boundaries() -> None:
    torch.manual_seed(43)
    model = RecipePolicy(8, 352, compute_dtype="bfloat16", heads=11, schedule="ABCD")
    frames = []
    routes = RecipeRoutes(tuple(
        RecipeAction("play_card", i, (
            RecipeOperand("source", "row", i),
            RecipeOperand("target", "row", i + 1),
        )) for i in range(6)
    ))
    for length in (73, 112):
        frame = _decode(_rows(*(i % 8 for i in range(length))), routes, *(
            RecipeRelation(i % 8, i, "preview_target", i % 5) for i in range(length)
        ))
        frames.append(model.prepare_decision(frame))
    prepared = [frames[i % 2] for i in range(32)]
    states = model.decisions(prepared)
    actor = _sample_roots(model, states, list(range(32)))
    reversed_states = model.decisions(prepared[::-1])[::-1]
    single = [_decide(model, frame) for frame in frames]
    for i, sample in enumerate(actor):
        reference = _action_logp(model, single[i % 2], sample.command_ordinal)
        reordered = _action_logp(model, reversed_states[i], sample.command_ordinal)
        assert sample.logp.item() == pytest.approx(reference.item(), abs=0.005)
        assert reordered.item() == pytest.approx(reference.item(), abs=0.005)
    metrics = model.scene_compile_metrics()
    assert metrics["online_input_buckets"] == {
        "rows=2992,segments=32": 2, "rows=74,segments=1": 1, "rows=113,segments=1": 1,
    }


def test_frozen_cache_matches_uncached_decisions_and_refreshes_on_load_weights() -> None:
    torch.manual_seed(123)
    model = RecipePolicy(16, 16, compute_dtype=torch.bfloat16, heads=2, schedule="AB")
    frame = _decode(_rows(1, 2, 3, 4), RecipeRoutes((
        RecipeAction("end_turn", 0, ()),
        RecipeAction("play_card", 1, (
            RecipeOperand("source", "row", 0),
            RecipeOperand("target", "row", 2),
        )),
    )), RecipeRelation(0, 1, "parameter", None))
    prepared = model.prepare_decision(frame)
    uncached = model.decisions((prepared, prepared))
    model.enable_frozen_cache()
    cached = model.decisions((prepared, prepared))
    for left, right in zip(uncached, cached, strict=True):
        np.testing.assert_allclose(_np(left.root_log_probs), _np(right.root_log_probs), atol=1e-6)

    # Updating weights via load_weights must automatically refresh the frozen cache.
    updated = [(name, value.detach().clone() * 0.5) for name, value in model.state_dict().items()]
    model.load_weights(updated, strict=True)
    after_cached = model.decisions((prepared,))[0].root_log_probs
    model.disable_frozen_cache()
    after_uncached = model.decisions((prepared,))[0].root_log_probs
    np.testing.assert_allclose(_np(after_cached), _np(after_uncached), atol=1e-6)
    assert not np.allclose(_np(cached[0].root_log_probs), _np(after_cached))

    # Disabling frozen caches restores autograd flow through both attention and operation embeddings.
    model.enable_frozen_cache()
    model.disable_frozen_cache()
    _, grads = _value_and_grads(model, lambda: torch.sum(model.decisions((prepared,))[0].root_log_probs))
    assert bool(torch.any(grads["scene.blocks.0.self_attention.qkv_proj.weight"].chunk(3)[0] != 0).item())
    assert bool(torch.any(grads["action_head.operation_embeddings.weight"] != 0).item())
    assert bool(grads["entities.entity_ffn_out.weight"].any())


def test_sample_roots_arrays_is_batch_width_invariant(monkeypatch: pytest.MonkeyPatch) -> None:
    import autospire.torch_model.sampling_policy as sp

    torch.manual_seed(909)
    model = RecipePolicy(8, 16, heads=2, schedule="A")
    frames = [
        _decode(_rows(0, 1), RecipeRoutes((
            RecipeAction("end_turn", 0, ()),
            RecipeAction("use_potion", 1, ()),
        ))),
        _decode(_rows(0, 1, 2), RecipeRoutes((
            RecipeAction("end_turn", 0, ()),
            RecipeAction("use_potion", 1, ()),
            RecipeAction("play_card", 2, ()),
        ))),
        _decode(_rows(0), RecipeRoutes((
            RecipeAction("end_turn", 0, ()),
        ))),
    ]
    prepared = [model.prepare_decision(frame) for frame in frames]
    keys = [100 + i for i in range(len(prepared))]
    batched_states = model.decisions(prepared)
    batched_idx, batched_lp = model.sample_roots_arrays(batched_states, keys)
    singles: list[RecipePolicyDecision] = []
    for i, (item, key) in enumerate(zip(prepared, keys, strict=True)):
        single_state = model.decisions((item,))
        singles.append(single_state[0])
        single_idx, single_lp = model.sample_roots_arrays(single_state, (key,))
        assert int(batched_idx[i].item()) == int(single_idx[0].item())
        assert float(batched_lp[i].item()) == pytest.approx(float(single_lp[0].item()), abs=1e-5)

    # Non-shared `_packed_log_probs` path across separately produced decisions must agree too.
    mixed_idx, mixed_lp = model.sample_roots_arrays(singles, keys)
    assert mixed_idx.tolist() == batched_idx.tolist()
    np.testing.assert_allclose(mixed_lp.tolist(), batched_lp.tolist(), atol=1e-5)

    # Dense sampling must respect nonzero starts and repeated segments.
    for i in (0, 1, 2):
        repeated = [batched_states[i]] * 2
        idx, lp = model.sample_roots_arrays(repeated, [keys[i]] * 2)
        assert idx.tolist() == [batched_idx[i].item()] * 2
        assert lp.tolist() == [batched_lp[i].item()] * 2

    # Mismatched key counts must fail fast (including empty, single-action, and broadcast shapes).
    with pytest.raises(ValueError, match="RNG key"):
        model.sample_roots_arrays((), (keys[0],))
    with pytest.raises(ValueError, match="RNG key"):
        model.sample_roots_arrays((singles[2],), ())
    with pytest.raises(ValueError, match="RNG key"):
        model.sample_roots_arrays(batched_states, (keys[0],))

    # Strict `cdf > u` must never pick a zero-probability / -inf leading action when u == 0.0.
    zero_lead = _dataclass_replace(
        batched_states[0],
        _log_probs=torch.tensor([-float("inf"), 0.0], dtype=torch.float32, device=model.device),
        _action_count=2,
    )
    monkeypatch.setattr(sp, "uniform_from_key", lambda _k: 0.0)
    idx_zero, lp_zero = model.sample_roots_arrays((zero_lead,), (keys[0],))
    assert int(idx_zero[0].item()) == 1
    assert float(lp_zero[0].item()) == pytest.approx(0.0)
    monkeypatch.setattr(sp, "uniform_from_key", lambda _k: 1.0)
    for batch in (batched_states, [batched_states[1]]):
        fallback, _ = model.sample_roots_arrays(batch, keys[:len(batch)])
        assert fallback.tolist() == [len(state.command_ordinals) - 1 for state in batch]


@pytest.mark.parametrize(("score", "key"), [(8.35, 91199), (8.35, 1110686), (9.0, 1009366)])
def test_root_sampling_can_reach_small_tail_actions(score: float, key: int) -> None:
    scores = torch.tensor([score] + [-score] * 63)
    expected = scores.double().log_softmax(0)
    log_probs = expected.float()
    model = RecipePolicy(8, 16, heads=2)
    routes = RecipeRoutes(tuple(RecipeAction("play_card", i, ()) for i in range(64)))
    state = _dataclass_replace(_decide(model, _decode(_rows(0), routes)), _log_probs=log_probs, _action_count=64)
    index, logp = model.sample_roots_arrays([state], [key])
    reference = (expected.exp().cumsum(0) <= uniform_from_key(key)).sum()
    assert index.item() == reference.item() > 0
    torch.testing.assert_close(logp, expected[reference].float().reshape(1))


def test_logit_softcap_and_exact_policy_entropy_match_across_sampling_and_training() -> None:
    torch.manual_seed(2026)
    uncapped = RecipePolicy(8, 8)
    torch.manual_seed(2026)
    capped = RecipePolicy(8, 8, logit_softcap=1.5)
    # Inflate action scorer output weights to produce large raw logits that test softcap saturation.
    with torch.no_grad():
        for model in (uncapped, capped):
            model.action_head.scorer_out_w.mul_(40.0)

    frame = _decode(
        _rows(0, 1, 2),
        RecipeRoutes((
            RecipeAction("end_turn", 0, ()),
            RecipeAction("use_potion", 1, ()),
        )),
    )
    uncapped_state = _decide(uncapped, frame)
    capped_state = _decide(capped, frame)
    # Softcap limits maximum logit spread to 2 * cap = 3.0, so min log-prob >= -3.0 - log(3) > -4.2.
    assert float(torch.min(capped_state.root_log_probs).item()) > -4.2
    assert float(torch.min(capped_state.root_log_probs).item()) > float(torch.min(uncapped_state.root_log_probs).item()) - 1e-6

    # Sampling and training must agree identically under logit_softcap, and entropy matches -sum(p * log p).
    key = 7
    ordinal_arr, sampled_lp = capped.sample_roots_arrays((capped_state,), (key,))
    ordinal = int(ordinal_arr[0].item())
    expected_lp = sampled_lp[0].item()
    step = RecipeStep(frame, ordinal, after=frame)
    losses = capped.training_batch_losses([((step,), (0,), (True,))])
    train_lp, train_ent = losses.log_probs[0], losses.entropies[0]
    assert float(train_lp.item()) == pytest.approx(expected_lp, abs=1e-5)
    root_lp = capped_state.root_log_probs
    expected_ent = float(-torch.sum(torch.exp(root_lp) * root_lp).item())
    assert float(train_ent.item()) == pytest.approx(expected_ent, abs=1e-5)


def test_dense_action_attention_compares_candidates_and_masks_padding() -> None:
    torch.manual_seed(1006)
    attn = DenseActionAttention(width=16, heads=4)
    with torch.no_grad():
        attn.out_proj.weight.normal_(0.0, 0.25)

    # Decision 0: 3 valid actions + 1 pad; Decision 1: 2 valid actions + 2 pad.
    hidden = torch.randn((2, 4, 16), requires_grad=True)
    valid = torch.tensor([[True, True, True, False], [True, True, False, False]])
    out = attn(hidden, valid, compute_dtype=torch.float32)
    assert torch.isfinite(out).all()
    assert torch.count_nonzero(out[~valid]) == 0

    # Perturbing action 1 in decision 0 affects action 0 in decision 0, but NOT decision 1.
    perturbed = hidden.detach().clone()
    perturbed[0, 1] += 2.0
    out_pert = attn(perturbed, valid, compute_dtype=torch.float32)
    assert not torch.allclose(out[0, 0], out_pert[0, 0], atol=1e-4)
    torch.testing.assert_close(out[1], out_pert[1], atol=1e-6, rtol=1e-6)

    # Perturbing padded slots produces zero change and zero gradient.
    pad_pert = hidden.detach().clone()
    pad_pert[~valid] = 999.0
    out_pad = attn(pad_pert, valid, compute_dtype=torch.float32)
    torch.testing.assert_close(out_pad[valid], out[valid], atol=1e-6, rtol=1e-6)
    out.sum().backward()
    assert hidden.grad is not None and torch.isfinite(hidden.grad).all()
    assert torch.count_nonzero(hidden.grad[~valid]) == 0


def test_recipe_actor_online_sampling_matches_recipe_policy_offline_logp() -> None:
    def make_learner() -> _RealRecipePolicy:
        torch.manual_seed(314)
        return _RealRecipePolicy(
            8, 16, operations=OPERATIONS, roles=ROLES, heads=2, critic=CriticConfig(layers=1),
        )

    def make_actor() -> SamplingPolicy:
        return SamplingPolicy(8, 16, operations=OPERATIONS, roles=ROLES, heads=2)

    learner = make_learner()
    frame = _decode(_rows(1, 2), RecipeRoutes((
        RecipeAction("end_turn", 0, ()), RecipeAction("leave_room", 1, ()),
    )))

    async def run() -> tuple[int, float]:
        async with RecipeActor(make_actor, width=1, concurrency=1, wait_seconds=0.0, work_limit=1) as actor:
            assert type(actor.model) is SamplingPolicy
            await actor.run(lambda: install_actor_weights(actor.model, learner))

            def sample() -> tuple[int, float]:
                prepared = actor.model.prepare_decision(frame)
                with torch.inference_mode():
                    decisions = actor.model.decisions((prepared,))
                    ordinals, logps = actor.model.sample_roots_arrays(decisions, [draw_key(7)])
                return int(ordinals[0].item()), float(logps[0].item())

            return await actor.run(sample)

    action_index, online_logp = asyncio.run(run())
    step = RecipeStep(frame, action_index, prepared=learner.prepare_decision(frame), after=frame)
    with torch.no_grad():
        offline_logp = float(learner.training_batch_losses(
            (((step,), (0,), (True,)),),
        ).log_probs[0].item())
    assert online_logp == pytest.approx(offline_logp, abs=1e-6)


def test_sampling_policy_excludes_training_modules_and_strictly_loads_checkpoint_weights() -> None:
    torch.manual_seed(202612)
    experts = CharacterExpertsConfig(layers="B", shared_width=8, expert_width=8, characters=("Ironclad", "Silent"))
    full = RecipePolicy(
        16, 16, operations=OPERATIONS, roles=ROLES, heads=2, schedule="AB",
        critic=CriticConfig(layers=2), critic_move_count=5, character_experts=experts,
    )
    actor = SamplingPolicy(
        16, 16, operations=OPERATIONS, roles=ROLES, heads=2, schedule="AB",
        character_experts=experts,
    )

    actor_keys = set(actor.state_dict())
    assert actor_keys
    assert not any(k.startswith("critic.") for k in actor_keys)
    assert not hasattr(actor, "critic")
    assert actor.active_parameter_count() < full.active_parameter_count()

    # Load full training checkpoint state_dict into SamplingPolicy.
    checkpoint_weights = dict(full.state_dict())
    actor.load_weights(checkpoint_weights)
    assert set(actor.state_dict()) == actor_keys

    frame = _decode(_rows(1, 2, 3), RecipeRoutes((
        RecipeAction("end_turn", 0, ()),
        RecipeAction("play_card", 1, (RecipeOperand("source", "row", 0), RecipeOperand("target", "row", 2))),
    )))
    full_out, = full.decisions((full.prepare_decision(frame, character="Ironclad"),))
    actor_out, = actor.decisions((actor.prepare_decision(frame, character="Ironclad"),))
    torch.testing.assert_close(actor_out.root_log_probs, full_out.root_log_probs, rtol=0, atol=0)
    torch.testing.assert_close(actor_out.context_tokens, full_out.context_tokens, rtol=0, atol=0)

    # Unknown or typo keys must be strictly rejected.
    with pytest.raises(RuntimeError, match="Unexpected key"):
        actor.load_weights({**checkpoint_weights, "unknown_typo.weight": torch.zeros(1)})

    # Missing inference keys must be strictly rejected.
    missing = {k: v for k, v in checkpoint_weights.items() if k != "entities.scene_summary_embed.weight"}
    with pytest.raises(RuntimeError, match="Missing key"):
        actor.load_weights(missing)


def test_policy_architecture_spec_from_config_snapshot_and_shared_scoring() -> None:
    torch.manual_seed(202613)
    cfg = ModelConfig(
        width=16,
        heads=2,
        scene_schedule="AB",
        precision="float32",
        critic=CriticConfig(layers=1),
        character_experts=CharacterExpertsConfig(
            layers="B", shared_width=8, expert_width=8, characters=("Ironclad", "Silent"),
        ),
        logit_softcap=2.0,
        group_logit_softcap=1.5,
    )
    learner = _RealRecipePolicy.from_config(16, cfg, critic_move_count=4, numeric_symbol_ids=(2, 3))
    actor = SamplingPolicy.from_config(16, cfg, numeric_symbol_ids=(2, 3))
    snapshot = learner.make_public_snapshot()

    assert isinstance(learner._spec, PolicyArchitectureSpec)
    assert learner._spec == actor._spec == snapshot._spec
    assert learner.configuration is cfg and actor.configuration is cfg and snapshot.configuration is cfg
    assert not hasattr(snapshot, "critic")

    frame_a = _decode(_rows(1, 2), RecipeRoutes((
        RecipeAction("play_card", 0, (RecipeOperand("source", "row", 0),)),
        RecipeAction("end_turn", 1, ()),
    )))
    frame_b = _decode(_rows(2, 3, 4), RecipeRoutes((
        RecipeAction("play_card", 0, (RecipeOperand("source", "row", 1),)),
        RecipeAction("play_card", 1, (RecipeOperand("source", "row", 2),)),
        RecipeAction("end_turn", 2, ()),
    )))
    steps = (
        RecipeStep(frame_a, 1, after=frame_a, character="Silent"),
        RecipeStep(frame_b, 0, after=frame_b, character="Ironclad"),
    )
    requests = ((steps, (0, 1), (True, True)),)
    prepared = learner.prepare_training_batch(requests)
    assert prepared.packed is not None
    losses = learner.training_batch_losses(requests, prepared=prepared)
    prox_sel, prox_all = snapshot.proximal_batch_log_probs(
        prepared.packed,
        attention=prepared.attention,
        policy_inv_order=prepared.policy_inv_order,
    )
    assert prox_all is not None and losses.all_log_probs is not None
    assert prox_all.dtype == torch.float32
    assert losses.all_log_probs.dtype == torch.float32
    torch.testing.assert_close(prox_sel, losses.log_probs.detach(), rtol=0, atol=1e-6)
    torch.testing.assert_close(prox_all, losses.all_log_probs, rtol=0, atol=1e-6)

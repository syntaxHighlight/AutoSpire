"""Training and legal decoding on shared Scene/Trace features for discrete Flow."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import Tensor
from torch.nn import functional as F

from game.observation import ProtocolError
from policy.complete_action import ROLES
from policy.discrete_flow import FlowLayout, bounded_transition
from policy.tensor_batching import _pad_rows

if TYPE_CHECKING:
    from policy.scene_trace import SceneTracePolicy, TraceMemory


@dataclass(frozen=True)
class DecisionFeatures:
    """One online backbone pass, reusable for actor, current-action Q and pre-action V.

    Locations include every nonterminal decision, including forced commands and
    the final action. No current label is fused into its own state. Tensors retain
    gradients and must never be cached across parameter updates.
    """

    memory: 'TraceMemory'
    hidden: Tensor
    locations: tuple[tuple[int, int], ...]
    scenes: tuple[int, ...]
    states: Tensor


@dataclass(frozen=True)
class FlowSupervision:
    per_action_loss: Tensor
    loss_sum: Tensor
    unweighted_loss_sum: Tensor
    action_count: int
    slot_count: int
    locations: tuple[tuple[int, int], ...]

    @property
    def loss(self) -> Tensor:
        # Weights change each action's contribution, never the sample denominator.
        return self.loss_sum / max(1, self.action_count)


@dataclass(frozen=True)
class FlowDecoding:
    actions: list[tuple[str, ...]]
    endpoint_scores: Tensor
    fallbacks: tuple[bool, ...]


def flow_layouts(memory: 'TraceMemory', scenes: Sequence[int]) -> list[FlowLayout]:
    steps = {scene: step for row, indices in zip(memory.trajectories, memory.scene_indices, strict=True)
             for step, scene in zip(row, indices, strict=True) if not step.space.terminal}
    return [FlowLayout.from_scene(steps[scene].structure or steps[scene].space.structure,
                                 memory.crystals[scene] if memory.crystals else None)
            for scene in scenes]


def _endpoint_batch(model: 'SceneTracePolicy', memory: 'TraceMemory', scenes: Sequence[int],
                    contexts: Tensor, layouts: Sequence[FlowLayout],
                    noisy: Sequence[tuple[int, ...]], times: Tensor) -> tuple[Tensor, ...]:
    head = model.flow_head
    if head is None:
        raise ProtocolError('Flow endpoint scoring requires a Flow model')
    results: list[Tensor] = []
    # Bound Scene reads and slot/category tables, preserving oversized singletons.
    start = 0
    while start < len(layouts):
        end = start
        largest_objects = largest_slots = largest_categories = 0
        while end < len(layouts):
            layout = layouts[end]
            objects = max(largest_objects, len(memory.objects[scenes[end]]))
            slots = max(largest_slots, len(layout.domains))
            categories = max(largest_categories, len({token for domain in layout.domains for token in domain}))
            count = end - start + 1
            if end > start and (count > 32 or count * objects > 8192
                                or count * slots * categories > 32768):
                break
            largest_objects, largest_slots, largest_categories = objects, slots, categories
            end += 1
        chosen = layouts[start:end]
        banks = [memory.objects[scene] for scene in scenes[start:end]]
        raw = _pad_rows(banks, length=largest_objects)
        object_valid = (torch.arange(largest_objects, device=contexts.device)[None] <
                        torch.tensor([len(bank) for bank in banks], device=contexts.device)[:, None])
        candidates = []
        category_valid = []
        roles = []
        noise_rows = []
        slot_valid = []
        local_indices = []
        local_valid = []
        for index, layout in enumerate(chosen, start):
            table, domains = head.candidate_embeddings(layout, memory.objects[scenes[index]],
                                                        memory.references[scenes[index]])
            candidates.append(F.pad(table, (0, 0, 0, largest_categories - len(table))))
            valid = torch.zeros((largest_slots, largest_categories), dtype=torch.bool)
            for slot, domain in enumerate(domains):
                valid[slot, list(domain)] = True
            valid[len(domains):, 0] = True
            category_valid.append(valid)
            roles.append([ROLES.index(role) for role in layout.roles] + [0] * (largest_slots - len(domains)))
            noise_rows.append([*(domain[category] for domain, category in zip(domains, noisy[index], strict=True)),
                               *([0] * (largest_slots - len(domains)))])
            slot_valid.append([True] * len(domains) + [False] * (largest_slots - len(domains)))
            width = max(map(len, domains))
            local_indices.append(torch.tensor([(*domain, *([0] * (width - len(domain)))) for domain in domains],
                                               device=contexts.device))
            local_valid.append((torch.arange(width)[None] < torch.tensor([len(domain) for domain in domains])[:, None]
                                ).to(contexts.device))
        logits = head(
            contexts[start:end], torch.stack(candidates), torch.stack(category_valid).to(contexts.device),
            torch.tensor(roles, device=contexts.device), torch.tensor(slot_valid, device=contexts.device),
            torch.tensor(noise_rows, device=contexts.device), times[start:end], raw, object_valid)
        results.extend(row[:len(layout.domains)].gather(1, indices).masked_fill(~valid, -float('inf'))
                       for row, layout, indices, valid in zip(logits.unbind(0), chosen, local_indices, local_valid, strict=True))
        start = end
    return tuple(results)


def flow_endpoint_logits(model: 'SceneTracePolicy', features: DecisionFeatures,
                         noisy_actions: Sequence[tuple[str, ...]], times: Tensor) -> tuple[Tensor, ...]:
    """Public mathematical seam: full noisy configurations -> endpoint slot logits.

    Noisy configurations may violate cross-slot grammar. Only their per-slot
    categories must belong to the scene-determined domains. No label is read.
    """
    layouts = flow_layouts(features.memory, features.scenes)
    if len(noisy_actions) != len(layouts) or times.shape != (len(layouts),):
        raise ProtocolError('Flow endpoint batch size mismatch')
    if not bool(torch.isfinite(times).all()) or bool(((times < 0) | (times > 1)).any()):
        raise ProtocolError('Flow time must lie in [0,1]')
    noisy = []
    for layout, tokens in zip(layouts, noisy_actions, strict=True):
        if len(tokens) != len(layout.domains):
            raise ProtocolError('Flow noisy slot capacity mismatch')
        try:
            noisy.append(tuple(domain.index(token) for domain, token in zip(layout.domains, tokens, strict=True)))
        except ValueError as error:
            raise ProtocolError('Flow noisy category is outside the scene domain') from error
    return _endpoint_batch(model, features.memory, features.scenes, features.states, layouts,
                           noisy, times.to(device=features.states.device))


def flow_supervision(model: 'SceneTracePolicy', features: DecisionFeatures, *,
                      action_weights: Tensor | None = None,
                      generator: torch.Generator | None = None) -> FlowSupervision:
    layouts = flow_layouts(features.memory, features.scenes)
    count = len(layouts)
    if action_weights is not None and (action_weights.shape != (count,) or
            not bool(torch.isfinite(action_weights).all()) or bool((action_weights < 0).any())):
        raise ProtocolError('Flow action weights must be finite nonnegative per-decision values')
    times = torch.rand(count, generator=generator)
    noisy = []
    targets = []
    for index, (layout, (batch, timestep)) in enumerate(zip(layouts, features.locations, strict=True)):
        action = features.memory.trajectories[batch][timestep].action
        if action is None:
            raise ProtocolError('Flow supervision requires every complete action label')
        target = layout.target(action)
        targets.append(target)
        # Both source support and path dimensionality depend only on the scene.
        noise = tuple(int(torch.randint(len(domain), (), generator=generator)) for domain in layout.domains)
        use_endpoint = torch.rand(len(target), generator=generator) < times[index]
        noisy.append(tuple(label if bool(use) else source for label, source, use in zip(
            target, noise, use_endpoint, strict=True)))
    scores = _endpoint_batch(model, features.memory, features.scenes, features.states, layouts,
                             noisy, times.to(features.states.device))
    losses = [F.cross_entropy(row, torch.tensor(target, device=row.device), reduction='mean')
              for row, target in zip(scores, targets, strict=True)]
    per_action = torch.stack(losses) if losses else features.states.sum().reshape(1)[:0]
    weights = (torch.ones_like(per_action) if action_weights is None else
               action_weights.detach().to(device=per_action.device, dtype=per_action.dtype))
    return FlowSupervision(per_action, (per_action * weights).sum(), per_action.sum(), count,
                           sum(len(layout.domains) for layout in layouts), features.locations)


def decode_flow_actions(model: 'SceneTracePolicy', memory: 'TraceMemory', scenes: Sequence[int],
                        contexts: Tensor, *, sample: bool,
                        generators: Sequence[torch.Generator | None]) -> FlowDecoding:
    """Finite-step CTMC approximation then legal endpoint beam projection.

    Scores are sums of endpoint slot log posteriors, not complete-action marginal
    log probabilities. Sampling adds independent slot Gumbels before constrained
    search; it is an approximate endpoint projection, not exact joint sampling.
    Both modes sample the initial noise and intermediate CTMC. Greedy refers to
    the final constrained endpoint projection; the complete generation remains
    stochastic and reproducible under the session's owned random stream.
    """
    layouts = flow_layouts(memory, scenes)
    if len(generators) != len(layouts) or len(contexts) != len(layouts):
        raise ProtocolError('Flow inference batch size mismatch')
    noisy = [tuple(int(torch.randint(len(domain), (), generator=generator))
                   for domain in layout.domains)
             for layout, generator in zip(layouts, generators, strict=True)]
    steps = model.policy_config.flow_steps
    scores: tuple[Tensor, ...] = ()
    for step in range(steps):
        time = step / steps
        scores = _endpoint_batch(model, memory, scenes, contexts, layouts, noisy,
                                 contexts.new_full((len(layouts),), time, dtype=torch.float32))
        if step == steps - 1:
            break  # Final posterior, rather than evaluating the singular rate at t=1.
        updated = []
        for layout, row, current, generator in zip(layouts, scores, noisy, generators, strict=True):
            probabilities = row.softmax(-1).cpu()
            if not bool(torch.isfinite(probabilities).all()):
                raise ProtocolError('Flow endpoint posterior is nonfinite')
            categories = []
            for slot, domain in enumerate(layout.domains):
                transition = bounded_transition(probabilities[slot, :len(domain)], current[slot], time, 1 / steps)
                categories.append(int(torch.multinomial(transition, 1, generator=generator)))
            updated.append(tuple(categories))
        noisy = updated
    actions = []
    endpoint_scores = []
    fallbacks = []
    for layout, row, generator in zip(layouts, scores, generators, strict=True):
        probabilities = row.log_softmax(-1)
        if not bool(torch.isfinite(probabilities.exp()).all()):
            raise ProtocolError('Flow endpoint posterior is nonfinite')
        decode_scores = probabilities
        if sample:
            uniform = torch.rand(row.shape, generator=generator).clamp_(1e-7, 1 - 1e-7)
            decode_scores = probabilities - (-uniform.log()).log().to(probabilities.device)
        action, fallback = layout.decode(decode_scores, beam_width=model.policy_config.flow_beam_width)
        actions.append(action)
        fallbacks.append(fallback)
        endpoint_scores.append(probabilities[torch.arange(len(layout.domains), device=row.device),
                                               torch.tensor(layout.target(action), device=row.device)].sum())
    return FlowDecoding(actions, torch.stack(endpoint_scores) if endpoint_scores else
                         contexts.new_empty((0,), dtype=torch.float32), tuple(fallbacks))

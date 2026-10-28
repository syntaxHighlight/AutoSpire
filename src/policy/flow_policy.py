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
    endpoint_correct_slots: Tensor
    endpoint_slot_count: int
    endpoint_correct_actions: Tensor
    endpoint_action_count: int

    @property
    def loss(self) -> Tensor:
        # Weights change each action's contribution, never the sample denominator.
        return self.loss_sum / max(1, self.action_count)


@dataclass(frozen=True)
class FlowDecoding:
    actions: list[tuple[str, ...]]
    endpoint_scores: Tensor
    fallbacks: tuple[bool, ...]


@dataclass(frozen=True)
class _EndpointBlock:
    logits: Tensor
    shapes: tuple[tuple[int, int], ...]

    def rows(self, values: Tensor) -> tuple[Tensor, ...]:
        return tuple(row[:slots, :categories] for row, (slots, categories)
                     in zip(values.unbind(0), self.shapes, strict=True))


def flow_layouts(memory: 'TraceMemory', scenes: Sequence[int]) -> list[FlowLayout]:
    steps = {scene: step for row, indices in zip(memory.trajectories, memory.scene_indices, strict=True)
             for step, scene in zip(row, indices, strict=True) if not step.space.terminal}
    return [FlowLayout.from_scene(steps[scene].structure or steps[scene].space.structure,
                                 memory.crystals[scene] if memory.crystals else None)
            for scene in scenes]


def _endpoint_blocks(model: 'SceneTracePolicy', memory: 'TraceMemory', scenes: Sequence[int],
                     contexts: Tensor, layouts: Sequence[FlowLayout],
                     noisy: Sequence[tuple[int, ...]], times: Tensor) -> tuple[_EndpointBlock, ...]:
    head = model.flow_head
    if head is None:
        raise ProtocolError('Flow endpoint scoring requires a Flow model')
    results: list[_EndpointBlock] = []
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
        projected = head.objects(raw)
        object_valid = (torch.arange(largest_objects, device=contexts.device)[None] <
                        torch.tensor([len(bank) for bank in banks], device=contexts.device)[:, None])
        candidates = []
        category_valid = []
        roles = []
        noise_rows = []
        slot_valid = []
        local_indices = []
        local_valid = []
        local_width = max(len(domain) for layout in chosen for domain in layout.domains)
        shapes = []
        for index, layout in enumerate(chosen, start):
            table, domains = head.candidate_embeddings(layout, projected[index - start],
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
            shapes.append((len(domains), width))
            local_indices.append([
                *[(*domain, *([0] * (local_width - len(domain)))) for domain in domains],
                *[(0,) * local_width for _ in range(largest_slots - len(domains))]])
            # A scene-external slot gets one finite dummy category. Ignored CE
            # targets and trimmed decoding exclude it, without all-inf softmax.
            local_valid.append([
                *[[True] * len(domain) + [False] * (local_width - len(domain)) for domain in domains],
                *[[True] + [False] * (local_width - 1) for _ in range(largest_slots - len(domains))]])
        slot_mask = torch.tensor(slot_valid, device=contexts.device)
        logits = head(
            contexts[start:end], torch.stack(candidates), torch.stack(category_valid).to(contexts.device),
            torch.tensor(roles, device=contexts.device), slot_mask,
            torch.tensor(noise_rows, device=contexts.device), times[start:end], projected, object_valid)
        local = logits.gather(2, torch.tensor(local_indices, device=contexts.device))
        local = local.masked_fill(~slot_mask[..., None], 0)
        local = local.masked_fill(~torch.tensor(local_valid, device=contexts.device), -float('inf'))
        results.append(_EndpointBlock(local, tuple(shapes)))
        start = end
    return tuple(results)


def _endpoint_batch(model: 'SceneTracePolicy', memory: 'TraceMemory', scenes: Sequence[int],
                    contexts: Tensor, layouts: Sequence[FlowLayout],
                    noisy: Sequence[tuple[int, ...]], times: Tensor) -> tuple[Tensor, ...]:
    return tuple(row for block in _endpoint_blocks(model, memory, scenes, contexts, layouts, noisy, times)
                 for row in block.rows(block.logits))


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
    blocks = _endpoint_blocks(model, features.memory, features.scenes, features.states, layouts,
                              noisy, times.to(features.states.device))
    losses = []
    correct_slots = features.states.new_zeros((), dtype=torch.long)
    correct_actions = features.states.new_zeros((), dtype=torch.long)
    eligible_slots = eligible_actions = 0
    start = 0
    for block in blocks:
        end = start + len(block.shapes)
        capacity = block.logits.shape[1]
        labels = torch.tensor([(*target, *([-100] * (capacity - len(target))))
                               for target in targets[start:end]], device=block.logits.device)
        slot_losses = F.cross_entropy(block.logits.transpose(1, 2), labels,
                                      ignore_index=-100, reduction='none')
        losses.append(slot_losses.sum(-1) / block.logits.new_tensor(
            [slots for slots, _ in block.shapes]))
        # Observe the same sampled denoising forward without retaining its graph.
        # Constant domains and scene-external padding are not prediction choices.
        eligible = [[len(domain) > 1 for domain in layout.domains]
                    for layout in layouts[start:end]]
        eligible_slots += sum(sum(row) for row in eligible)
        eligible_actions += sum(any(row) for row in eligible)
        mask = torch.tensor([row + [False] * (capacity - len(row)) for row in eligible],
                            device=block.logits.device)
        correct = block.logits.detach().argmax(-1) == labels
        correct_slots = correct_slots + (correct & mask).sum()
        correct_actions = correct_actions + ((correct | ~mask).all(-1) & mask.any(-1)).sum()
        start = end
    per_action = torch.cat(losses) if losses else features.states.sum().reshape(1)[:0]
    weights = (torch.ones_like(per_action) if action_weights is None else
               action_weights.detach().to(device=per_action.device, dtype=per_action.dtype))
    return FlowSupervision(per_action, (per_action * weights).sum(), per_action.sum(), count,
                           sum(len(layout.domains) for layout in layouts), features.locations,
                           correct_slots, eligible_slots, correct_actions, eligible_actions)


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
    blocks: tuple[_EndpointBlock, ...] = ()
    for step in range(steps):
        time = step / steps
        blocks = _endpoint_blocks(model, memory, scenes, contexts, layouts, noisy,
                                  contexts.new_full((len(layouts),), time, dtype=torch.float32))
        if step == steps - 1:
            break  # Final posterior, rather than evaluating the singular rate at t=1.
        rows: list[Tensor] = []
        for block in blocks:
            probabilities = block.logits.softmax(-1).cpu()
            if not bool(torch.isfinite(probabilities).all()):
                raise ProtocolError('Flow endpoint posterior is nonfinite')
            rows.extend(block.rows(probabilities))
        updated = []
        for layout, probabilities, current, generator in zip(layouts, rows, noisy, generators, strict=True):
            categories = []
            for slot, domain in enumerate(layout.domains):
                transition = bounded_transition(probabilities[slot, :len(domain)], current[slot], time, 1 / steps)
                categories.append(int(torch.multinomial(transition, 1, generator=generator)))
            updated.append(tuple(categories))
        noisy = updated
    actions = []
    fallbacks = []
    posteriors = []
    rows = []
    for block in blocks:
        posterior = block.logits.log_softmax(-1)
        cpu = posterior.cpu()
        if not bool(torch.isfinite(cpu.exp()).all()):
            raise ProtocolError('Flow endpoint posterior is nonfinite')
        posteriors.append(posterior)
        rows.extend(block.rows(cpu))
    targets = []
    for layout, probabilities, generator in zip(layouts, rows, generators, strict=True):
        decode_scores = probabilities
        if sample:
            uniform = torch.rand(probabilities.shape, generator=generator).clamp_(1e-7, 1 - 1e-7)
            decode_scores = probabilities - (-uniform.log()).log()
        action, fallback = layout.decode(decode_scores, beam_width=model.policy_config.flow_beam_width)
        actions.append(action)
        fallbacks.append(fallback)
        targets.append(layout.target(action))
    endpoint_scores = []
    start = 0
    for block, posterior in zip(blocks, posteriors, strict=True):
        end = start + len(block.shapes)
        capacity = posterior.shape[1]
        indices = torch.tensor([(*target, *([0] * (capacity - len(target))))
                                for target in targets[start:end]], device=posterior.device)
        valid = (torch.arange(capacity, device=posterior.device)[None] <
                 torch.tensor([slots for slots, _ in block.shapes], device=posterior.device)[:, None])
        endpoint_scores.append(posterior.gather(2, indices[..., None]).squeeze(-1)
                               .masked_fill(~valid, 0).sum(-1))
        start = end
    return FlowDecoding(actions, torch.cat(endpoint_scores) if endpoint_scores else
                         contexts.new_empty((0,), dtype=torch.float32), tuple(fallbacks))

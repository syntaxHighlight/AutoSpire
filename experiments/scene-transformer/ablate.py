"""Bounded, interleaved ablations on already loaded native observations.

This is measurement-only research, with no training admission or checkpoint.
Run from the repository root with PYTHONPATH=src and the project uv environment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, ExitStack
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch
from baseline_candidate_scoring import IndexedCandidates, candidate_scores
from torch import Tensor, nn
from torch.nn import functional as F

from encoding.scene_encoder import SceneVectors
from encoding.scene_input import SceneInput, SceneInputAdapter
from encoding.tensors import EntityBatch, Vocabulary, collate
from policy.scene_trace import SceneTraceConfig, SceneTracePolicy, TraceStep, _scene_batches
from replay.playback.projection import boundary_projection
from training.data.dataset import _validated_steps

Scores = Callable[[Tensor, Sequence[IndexedCandidates], Sequence[Tensor], nn.Linear, nn.Linear], Tensor]


def anchor(hidden: Tensor, keys: Sequence[Tensor], pointer: nn.Linear, symbol: nn.Linear) -> Tensor:
    # Match production's zero-valued head connection; do not add one kernel per
    # unrelated scene table to every single-query decode call.
    value = pointer.weight[:0].sum() + symbol.weight[:0].sum()
    if symbol.bias is not None:
        value = value + symbol.bias[:0].sum()
    return value


def ragged(hidden: Tensor, requests: Sequence[IndexedCandidates], keys: Sequence[Tensor],
           pointer: nn.Linear, symbol: nn.Linear) -> Tensor:
    return candidate_scores(hidden, requests, keys, pointer, symbol,
                            gradient_anchor=anchor(hidden, keys, pointer, symbol))


def per_query(hidden: Tensor, requests: Sequence[IndexedCandidates], keys: Sequence[Tensor],
              pointer: nn.Linear, symbol: nn.Linear, *, dense: bool) -> Tensor:
    rows = []
    for request in requests:
        if len(request.indices) == 1:
            rows.append(hidden.new_zeros(1))
            continue
        query = hidden[request.batch, request.position]
        indices = torch.tensor(request.indices, device=hidden.device)
        if dense:
            # Historical dense reference: only ONE query by its own scene at a time.
            # Bounded source selection ensures the object table has at most 512 rows.
            scores = torch.cat((symbol(query), keys[request.scene] @ pointer(query)
                                / math.sqrt(query.shape[-1])))
            rows.append(scores.index_select(0, indices))
        else:
            # Single-query specialization: no batch-index tensors, grouping or
            # concatenation of per-scene key tables. Score only legal candidates.
            symbol_slots = [j for j,index in enumerate(request.indices) if index < symbol.out_features]
            pointer_slots = [j for j,index in enumerate(request.indices) if index >= symbol.out_features]
            if not pointer_slots:
                values = symbol.weight.index_select(0,indices) @ query
                if symbol.bias is not None:
                    values = values+symbol.bias.index_select(0,indices)
                rows.append(values)
                continue
            if not symbol_slots:
                rows.append(keys[request.scene].index_select(0,indices-symbol.out_features)
                            @ pointer(query) / math.sqrt(query.shape[-1]))
                continue
            symbol_ids = torch.tensor([request.indices[j] for j in symbol_slots],
                                      dtype=torch.long, device=hidden.device)
            pointer_ids = torch.tensor([request.indices[j]-symbol.out_features for j in pointer_slots],
                                       dtype=torch.long, device=hidden.device)
            symbol_values = (symbol.weight.index_select(0, symbol_ids) * query).sum(-1)
            if symbol.bias is not None:
                symbol_values = symbol_values + symbol.bias.index_select(0, symbol_ids)
            pointer_values = keys[request.scene].index_select(0, pointer_ids) @ pointer(query)
            pointer_values = pointer_values / math.sqrt(query.shape[-1])
            values = hidden.new_zeros(len(request.indices))
            # Candidate order need not partition symbols before pointers.
            values = values.index_copy(0, torch.tensor(symbol_slots,dtype=torch.long,device=hidden.device),
                                       symbol_values)
            values = values.index_copy(0, torch.tensor(pointer_slots,dtype=torch.long,device=hidden.device),
                                       pointer_values)
            rows.append(values)
    rows[0] = rows[0] + anchor(hidden, keys, pointer, symbol)
    return nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=-math.inf)


def dense_reference(hidden: Tensor, requests: Sequence[IndexedCandidates], keys: Sequence[Tensor],
                    pointer: nn.Linear, symbol: nn.Linear) -> Tensor:
    return per_query(hidden, requests, keys, pointer, symbol, dense=True)


def single_fast(hidden: Tensor, requests: Sequence[IndexedCandidates], keys: Sequence[Tensor],
                pointer: nn.Linear, symbol: nn.Linear) -> Tensor:
    return per_query(hidden, requests, keys, pointer, symbol, dense=False)


def symbol_dense(hidden: Tensor, requests: Sequence[IndexedCandidates], keys: Sequence[Tensor],
                 pointer: nn.Linear, symbol: nn.Linear) -> Tensor:
    """Dense fixed 19 symbols; only legal pointers, in bounded 128-query groups."""
    rows: list[Tensor] = []
    for start in range(0, len(requests), 128):
        group = requests[start:start + 128]
        queries = hidden[torch.tensor([r.batch for r in group], device=hidden.device),
                         torch.tensor([r.position for r in group], device=hidden.device)]
        symbols = symbol(queries)
        projected = pointer(queries)
        slots: list[int] = []
        query_ids: list[int] = []
        values_by_scene: dict[int, list[int]] = {}
        entries_by_scene: dict[int, list[tuple[int, int]]] = {}
        offset = 0
        sizes = []
        for i, request in enumerate(group):
            sizes.append(len(request.indices))
            for j, index in enumerate(request.indices):
                if len(request.indices) > 1 and index >= symbol.out_features:
                    values_by_scene.setdefault(request.scene, []).append(index-symbol.out_features)
                    entries_by_scene.setdefault(request.scene, []).append((offset+j, i))
            offset += len(request.indices)
        if offset > 8192:
            raise ValueError('experiment legal-candidate chunk exceeded 8192 slots')
        selected_keys = []
        for scene, ids in values_by_scene.items():
            selected_keys.append(keys[scene].index_select(
                0, torch.tensor(ids, device=hidden.device)))
            slots.extend(slot for slot, _ in entries_by_scene[scene])
            query_ids.extend(query for _, query in entries_by_scene[scene])
        flat = hidden.new_zeros(offset)
        if slots:
            pointer_values = (torch.cat(selected_keys) * projected.index_select(
                0, torch.tensor(query_ids, device=hidden.device))).sum(-1)
            flat = flat.index_copy(0, torch.tensor(slots, device=hidden.device),
                                   pointer_values / math.sqrt(hidden.shape[-1]))
        symbol_slots, symbol_rows, symbol_ids = [], [], []
        offset = 0
        for i, request in enumerate(group):
            for j, index in enumerate(request.indices):
                if len(request.indices) > 1 and index < symbol.out_features:
                    symbol_slots.append(offset+j)
                    symbol_rows.append(i)
                    symbol_ids.append(index)
            offset += len(request.indices)
        if symbol_slots:
            flat = flat.index_copy(0, torch.tensor(symbol_slots, device=hidden.device), symbols[
                torch.tensor(symbol_rows, device=hidden.device),
                torch.tensor(symbol_ids, device=hidden.device)])
        offset = 0
        for size in sizes:
            rows.append(flat[offset:offset+size])
            offset += size
    rows[0] = rows[0] + anchor(hidden, keys, pointer, symbol)
    return nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=-math.inf)


def source(path: Path, ascension: int, limit: int) -> tuple[list[TraceStep], dict[str, Any]]:
    raw = path.read_bytes()
    records = json.loads(raw)
    row = {'run_hash': path.stem, 'ascension': ascension}
    steps, _ = _validated_steps(row, records, lambda value, a: boundary_projection(value, ascension=a))
    # Keep each scene type's smallest and largest actual scene, then size quantiles.
    inputs = [SceneInputAdapter().encode(s.observation) for s in steps]
    sizes = [len(scene.all_entities) for scene in inputs]
    eligible = [i for i, size in enumerate(sizes) if size <= 512 and not steps[i].space.terminal]
    by_type: dict[str, list[int]] = {}
    for i in eligible:
        by_type.setdefault(inputs[i].scene_type, []).append(i)
    chosen: list[int] = []
    for indices in by_type.values():
        chosen.extend((min(indices, key=sizes.__getitem__), max(indices, key=sizes.__getitem__)))
    unique = list(dict.fromkeys(chosen))
    # Spread types before adding extra extremes if the limit is small.
    unique = unique[::2] + unique[1::2]
    unique = list(dict.fromkeys(unique))[:limit]
    if len(unique) < limit:
        ordered = sorted(eligible, key=sizes.__getitem__)
        unique.extend(i for i in ordered[::max(1, len(ordered)//limit)] if i not in unique)
        unique = unique[:limit]
    return [steps[i] for i in unique], dict(
        path=str(path), sha256=hashlib.sha256(raw).hexdigest(), ascension=ascension,
        native_records=len(records), decision_steps=len(steps),
        abandoned=sum(bool(r.get('abandoned')) for r in records),
        validation='full _validated_steps order/executed/abandoned/boundary continuity validation',
        measurement_only=True, selected_step_indices=unique,
        selected_types=[inputs[i].scene_type for i in unique],
        selected_entities=[sizes[i] for i in unique],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--records', type=Path, required=True)
    parser.add_argument('--ascension', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='mps')
    parser.add_argument('--dimension', type=int, default=16)
    parser.add_argument('--layers', type=int, default=2)
    parser.add_argument('--scenes', type=int, default=12)
    parser.add_argument('--rounds', type=int, default=5)
    parser.add_argument('--inner', type=int, default=3)
    args = parser.parse_args()
    if min(args.rounds, args.inner, args.scenes) < 1:
        parser.error('positive rounds, inner and scenes required')
    torch.set_num_threads(2)
    torch.manual_seed(7)
    if args.device == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable; run outside the filesystem sandbox with approval')

    def sync() -> None:
        if args.device == 'mps':
            torch.mps.synchronize()

    def timed(function: Callable[[], object]) -> float:
        sync()
        begin = time.perf_counter()
        function()
        sync()
        return time.perf_counter()-begin

    steps, metadata = source(args.records, args.ascension, args.scenes)
    vocabulary = Vocabulary.from_observations(step.observation for step in steps)
    model = SceneTracePolicy(SceneTraceConfig(vocabulary, dimension=args.dimension, heads=2,
                            scene_layers=args.layers, trace_layers=1, summary_tokens=1)).to(args.device)
    # Independent one-step trajectories avoid asserting continuity of the sampled scenes.
    model.eval()
    with torch.no_grad():
        memory = model.encode([[step] for step in steps])
        original_hidden, queries = model._sequence(memory, None)
    requests = [IndexedCandidates(q.batch, q.position, q.scene,
                tuple(memory.token_indices[q.scene][option] for option in q.options)) for q in queries]
    labels = []
    for q in queries:
        b, t, j = q.choice
        action = memory.trajectories[b][t].action
        assert action is not None
        labels.append(q.options.index(action[j]))
    targets = torch.tensor(labels, device=args.device)
    hidden = original_hidden.detach().requires_grad_()
    keys = [value.detach().requires_grad_() for value in memory.keys]
    pointer, symbol = model.pointer_query, model.symbol_head
    parameters = [hidden, *keys, pointer.weight, symbol.weight]
    if symbol.bias is not None:
        parameters.append(symbol.bias)
    variants: dict[str, Scores] = dict(ragged=ragged, dense_reference=dense_reference,
                                      single_fast=single_fast, symbol_dense=symbol_dense)
    report: dict[str, Any] = dict(
        source=metadata, torch=torch.__version__, device=args.device, threads=2, seed=7,
        dimension=args.dimension, heads=2, scene_layers=args.layers, trace_layers=1,
        summary_tokens=1, scene_loops=1, trace_loops=1, rounds=args.rounds, inner=args.inner,
        warmup=1, loading='read+parse+continuity+selection+vocabulary excluded from every timed region',
        timing='interleaved rotated variant order; MPS sync only at throughput region boundaries',
        action_queries=len(requests), action_branching_queries=sum(len(r.indices)>1 for r in requests),
        legal_candidates=sum(len(r.indices) for r in requests),
        max_scene_objects=max(len(key) for key in keys),
    )
    branching = torch.tensor([i for i,r in enumerate(requests) if len(r.indices)>1], device=args.device)

    def loss(logits: Tensor) -> Tensor:
        return F.cross_entropy(logits.index_select(0, branching), targets.index_select(0, branching))

    reference = ragged(hidden, requests, keys, pointer, symbol)
    reference_loss = loss(reference)
    def leaf_gradients(value: Tensor) -> tuple[Tensor, ...]:
        values = torch.autograd.grad(value,parameters,allow_unused=True)
        return tuple(torch.zeros_like(parameter) if gradient is None else gradient
                     for parameter,gradient in zip(parameters,values,strict=True))

    gradients = leaf_gradients(reference_loss)
    finite = torch.isfinite(reference)
    validation: dict[str, object] = {}
    tolerance = 2e-4 if args.device == 'mps' else 2e-5
    absolute_tolerance = 2e-5
    for name, implementation in variants.items():
        output = implementation(hidden, requests, keys, pointer, symbol)
        value = loss(output)
        actual_grads = leaf_gradients(value)
        torch.testing.assert_close(output, reference, rtol=tolerance, atol=absolute_tolerance)
        torch.testing.assert_close(value, reference_loss, rtol=tolerance, atol=absolute_tolerance)
        for actual, expected in zip(actual_grads, gradients, strict=True):
            torch.testing.assert_close(actual, expected, rtol=tolerance, atol=absolute_tolerance)
        validation[name] = dict(max_logit_error=(output[finite]-reference[finite]).abs().max().item(),
            loss=value.item(), max_gradient_error=max(
                (actual-expected).abs().max().item() if actual.numel() else 0
                for actual,expected in zip(actual_grads, gradients, strict=True)))
    report['action_equivalence'] = validation

    def measure_interleaved(functions: dict[str, Callable[[], object]]) -> dict[str, object]:
        result: dict[str, list[float]] = {name: [] for name in functions}
        for function in functions.values():
            function()
        names = list(functions)
        for round_index in range(args.rounds):
            for name in names[round_index % len(names):]+names[:round_index % len(names)]:
                def repeated() -> None:
                    for _ in range(args.inner):
                        functions[name]()
                result[name].append(timed(repeated)/args.inner)
        return {name: dict(seconds=values, median_seconds=statistics.median(values))
                for name, values in result.items()}

    def train_head(implementation: Scores) -> None:
        # No optimizer: fixed weights and input leaves; loss.backward includes leaf accumulation.
        for parameter in parameters:
            parameter.grad = None
        torch.autograd.backward(loss(implementation(hidden, requests, keys, pointer, symbol)))

    def bind_head(implementation: Scores, *, training: bool) -> Callable[[], None]:
        def run() -> None:
            if training:
                train_head(implementation)
            else:
                decode_head(implementation)
        return run

    report['action_training_forward_backward'] = measure_interleaved({
        name: bind_head(implementation,training=True)
        for name,implementation in variants.items()})
    decode_requests = [r for r in requests if len(r.indices)>1][:32]

    @torch.no_grad()
    def decode_head(implementation: Scores) -> None:
        for request in decode_requests:
            implementation(hidden, [request], keys, pointer, symbol)

    report['action_decode_single_query'] = measure_interleaved({
        name: bind_head(implementation,training=False)
        for name,implementation in variants.items()})
    report['decode_queries_per_iteration'] = len(decode_requests)
    print(json.dumps(dict(stage='action_complete', queries=len(requests))), flush=True)

    scenes = [SceneInputAdapter().encode(step.observation) for step in steps]
    batch_indices = _scene_batches(scenes,summary_tokens=1,heads=2)
    batches = [[scenes[i] for i in indices] for indices in batch_indices]
    report['scene_batch_indices'] = [list(indices) for indices in batch_indices]
    report['scene_batching'] = 'production _scene_batches(summary_tokens=1,heads=2)'
    scene = model.scene

    def canonical(values: Sequence[SceneInput]) -> SceneVectors:
        # Keep the former roundtrip baseline explicit as production evolves.
        observations = [value.to_observation() for value in values]
        for value, observation in zip(values, observations, strict=True):
            if SceneInputAdapter().encode(observation) != value:
                raise ValueError('scene does not match canonical input grouping')
        batch = collate(observations, vocabulary,
                        max_entities=scene.max_entities)
        return scene._encode(values, batch)

    def no_repeat_adapter(values: Sequence[SceneInput]) -> SceneVectors:
        return scene.forward(values)

    for values in batches:
        with torch.no_grad():
            expected_scene, actual_scene = canonical(values), no_repeat_adapter(values)
            for name in ('summaries','records','maps','attachments','block_headers'):
                torch.testing.assert_close(getattr(expected_scene,name), getattr(actual_scene,name), rtol=0,atol=0)
    report['scene_equivalence'] = 'bitwise equal summaries/records/maps/attachments/headers'

    def scene_validation_objective(encoded: SceneVectors) -> Tensor:
        # Nonuniform coefficients avoid LayerNorm's constant squared norm masking differences.
        coefficients = torch.linspace(.1,1,args.dimension,device=args.device)
        return (encoded.summaries*coefficients).sum()+(encoded.records*coefficients).sum()

    scene_parameters = list(scene.parameters())
    expected_grads = torch.autograd.grad(scene_validation_objective(canonical(batches[0])),
                                        scene_parameters,allow_unused=True)
    actual_grads = torch.autograd.grad(scene_validation_objective(no_repeat_adapter(batches[0])),
                                      scene_parameters,allow_unused=True)
    scene_gradient_errors = []
    for expected_grad,actual_grad in zip(expected_grads,actual_grads,strict=True):
        if expected_grad is None:
            assert actual_grad is None
        else:
            assert actual_grad is not None
            torch.testing.assert_close(actual_grad,expected_grad,rtol=tolerance,atol=absolute_tolerance)
            scene_gradient_errors.append((actual_grad-expected_grad).abs().max().item())
    report['scene_gradient_equivalence'] = dict(max_error=max(scene_gradient_errors),
                                               rtol=tolerance,atol=absolute_tolerance)

    def scene_run(implementation: Callable[[Sequence[SceneInput]], SceneVectors], backward: bool) -> None:
        scene.zero_grad(set_to_none=True)
        model.pointer_key.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(backward):
            for values in batches:
                encoded = implementation(values)
                objective = encoded.summaries.square().mean()+encoded.records.square().mean()
                # Include existing per-scene pointer projection, with all selected addressable rows.
                for i in range(len(values)):
                    objects = torch.cat((encoded.records[i,:len(encoded.references[i])],
                        encoded.maps[i,:len(encoded.map_references[i])],
                        encoded.attachments[i,:len(encoded.attachment_references[i])]))
                    objective = objective+model.pointer_key(objects).square().mean()
                if backward:
                    torch.autograd.backward(objective)

    def bind_scene(implementation: Callable[[Sequence[SceneInput]], SceneVectors],
                   backward: bool) -> Callable[[], None]:
        def run() -> None:
            scene_run(implementation,backward)
        return run

    for backward, label in ((False,'scene_forward'), (True,'scene_forward_backward')):
        report[label] = measure_interleaved({
            name: bind_scene(implementation,backward)
            for name,implementation in dict(canonical=canonical,
                                           no_repeat_adapter=no_repeat_adapter).items()})
    print(json.dumps(dict(stage='scene_complete', batches=len(batches))), flush=True)

    # Separate intrusive diagnostic. Timings are nested; residual = full - children.
    stages: dict[str, float] = {}
    def instrument(owner: object, name: str, label: str) -> AbstractContextManager[object]:
        original = getattr(owner,name)
        def measured(*values: object, **keywords: object) -> object:
            sync()
            begin = time.perf_counter()
            result = original(*values,**keywords)
            sync()
            stages[label] = stages.get(label,0)+time.perf_counter()-begin
            return result
        return patch.object(owner,name,measured)

    with ExitStack() as stack:
        for owner,name,label in ((scene.fields,'forward','fields'),
                (scene.interaction,'forward','transformer'),
                (scene,'_attention_bias','relation_bias_and_attention_mask'),
                (model.pointer_key,'forward','pointer_projection'),
                (EntityBatch,'to','field_transfer'),
                (sys.modules[__name__],'collate','collation_cpu'),
                (SceneInput,'to_observation','observation_reconstruction'),
                (SceneInputAdapter,'encode','repeat_adapter_and_equality_lower_bound')):
            stack.enter_context(instrument(owner,name,label))
        stages['full_forward'] = timed(lambda: scene_run(canonical,False))
    report['scene_diagnostic_synchronized_seconds'] = stages
    report['scene_cpu_prepare_seconds'] = dict(
        observations_and_validation=timed(lambda: [
            SceneInputAdapter().encode(s.to_observation()) == s for s in scenes]),
        observations_and_collation=timed(lambda: [collate([s.to_observation() for s in values],
            vocabulary,max_entities=scene.max_entities) for values in batches]))
    report['limitations'] = [
        'Bounded sample of one measurement-only native path; no generalization or gameplay-quality claim',
        'Head input keys and Trace hidden states detached from the SAME unified-Scene model',
        'Single-query throughput sums serial score calls, excluding autoregressive Trace execution',
        'Dense reference is one query by its own at-most-512-object scene, never Q x all scene objects',
        'Scene objective exercises summaries, records and pointer keys; not end-to-end policy training loss',
        'Synchronized nested diagnostic timings must not be added or equated with throughput',
    ]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(stage='done',output=str(args.output))),flush=True)


if __name__ == '__main__':
    main()

"""Fixed-layout visualization of the real learned Scene/Trace computation.

This is an inspection artifact, not a general observation/action inference API.
Python scene grouping, action grammar and history layout are specialized to the
example; learned field values remain tensor inputs to the exported program.
Examples containing crystal-sphere scenes are rejected: their specialized Scene
and coordinate-action paths are not represented by this ordinary-scene wrapper.
"""

import copy
import json
import re
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.export.graph_signature import TensorArgument

from encoding.arrays import batch_arrays
from encoding.map_input import scene_map_input
from encoding.owner_layout import prepare_owner_layout
from encoding.tensors import LAYOUTS, EntityGroup
from game.actions import ActionSpace
from game.numbers import DecimalFeatures, NumberFeatures
from game.observation import Entity, Observation, ProtocolError, integer
from policy.complete_action import CompleteAction, action_role
from policy.contracts import SYMBOLS
from policy.crystal import prepare_crystal
from policy.scene_trace import SceneTracePolicy, TraceStep, array_trace_step


def _example(model: SceneTracePolicy) -> tuple[TraceStep, ...]:
    """Use existing vocabulary IDs only; never extend a training vocabulary."""
    vocabulary = model.vocabulary

    def entity(kind: str, ref: str, overrides: dict[str, str]) -> Entity:
        categories = {}
        for field in LAYOUTS[kind].categories:
            key = f'{kind}:{field}'
            values = vocabulary.categories.get(key, ())
            value = overrides.get(field, values[0] if values else '')
            if value not in values:
                raise ProtocolError(
                    f'model graph example requires vocabulary category {key}; '
                    'pass example= with vocabulary-compatible TraceStep objects')
            categories[field] = value
        numbers = {field: integer(0) for field in LAYOUTS[kind].numbers}
        if kind == 'player':
            numbers.update(hp=integer(60), max_hp=integer(80), max_energy=integer(3))
        return Entity(ref, kind, categories, numbers)

    entities = [entity('context', 'context', {'phase': 'map_select'}),
                entity('player', 'player', {}), entity('map_node', 'map:0', {})]
    action = ('select_map_node', 'map:0')
    command = {'cmd': 'action', 'action': 'select_map_node', 'args': {'row': 0, 'col': 0}}
    observation = Observation(vocabulary.game_build, vocabulary.protocol, tuple(entities), ())
    # ActionSpace validates its own grammar when encode aligns this action.
    space = ActionSpace('model-graph-example', {action: command})
    step = TraceStep(observation, space, action)
    return (step, step)


class _ModelGraph(nn.Module):
    """Tensor boundary around existing encoders, sequence assembly and heads."""

    def __init__(self, model: SceneTracePolicy, example: Sequence[TraceStep]) -> None:
        super().__init__()
        self.policy = model
        self.steps = tuple(example)
        arrays = []
        version = None
        self.actions = []
        for step in example:
            bound = array_trace_step(step, model.vocabulary)
            scene, version = scene_map_input(bound.array_scene, model.vocabulary, version,
                                             required_refs=bound.structure.references)
            if prepare_crystal(scene, model.vocabulary, step.space) is not None:
                raise ProtocolError(
                    'model graph export does not support crystal-sphere scenes in history or '
                    'the current decision; pass an ordinary-scene example')
            arrays.append(scene)
            if step.action is None:
                raise ProtocolError('model graph example requires demonstrated complete actions')
            self.actions.append(CompleteAction.from_tokens(step.action, bound.structure))
        self.arrays = tuple(arrays)
        self.layouts = tuple(prepare_owner_layout(item, model.vocabulary,
                             referenced_refs=step.space.structure.references,
                             owner_slots=model.policy_config.owner_slots)
                             for item, step in zip(arrays, example, strict=True))
        self.width = max(layout.interaction_count for layout in self.layouts)
        self.batch = batch_arrays(arrays, model.vocabulary,
                                  max_entities=model.policy_config.max_entities)
        self.record_refs = tuple(layout.record_references for layout in self.layouts)
        self.map_refs = tuple(layout.map_references for layout in self.layouts)
        self.attachment_refs = tuple(layout.attachment_references for layout in self.layouts)
        self.references = tuple(a + b + c for a, b, c in zip(
            self.record_refs, self.map_refs, self.attachment_refs, strict=True))
        self.inputs: dict[str, Tensor] = {}
        for kind, group in self.batch.groups.items():
            self.inputs[f'{kind}__categories'] = group.categories
            for field, number in group.numbers.items():
                for component in ('status', 'quantity'):
                    self.inputs[f'{kind}__{field}__{component}'] = getattr(number, component)
                if isinstance(number, NumberFeatures):
                    self.inputs[f'{kind}__{field}__values'] = number.values

    def forward(self, fields: dict[str, Tensor]) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        groups = {}
        for kind, group in self.batch.groups.items():
            numbers: dict[str, NumberFeatures | DecimalFeatures] = {}
            for field, number in group.numbers.items():
                key = f'{kind}__{field}'
                if isinstance(number, NumberFeatures):
                    numbers[field] = replace(number, status=fields[f'{key}__status'],
                                             quantity=fields[f'{key}__quantity'],
                                             values=fields[f'{key}__values'])
                else:
                    numbers[field] = replace(number, status=fields[f'{key}__status'],
                                             quantity=fields[f'{key}__quantity'])
            groups[kind] = EntityGroup(group.locations, fields[f'{kind}__categories'], numbers)
        batch = replace(self.batch, groups=groups)
        vectors = self.policy.scene._encode_layout(
            batch, layouts=self.layouts, width=self.width, state_ids=torch.stack([item.block_states for item in self.arrays]),
            block_ids=nn.utils.rnn.pad_sequence(
                [item.block_ids for item in self.layouts], batch_first=True),
            record_indices=[item.record_indices for item in self.layouts],
            map_indices=[item.map_indices for item in self.layouts],
            attachment_indices=[item.attachment_indices for item in self.layouts],
            references=self.record_refs, map_references=self.map_refs,
            attachment_references=self.attachment_refs)
        objects = tuple(torch.cat((records[:len(refs)], maps[:len(map_refs)],
                                   attachments[:len(attached_refs)]))
                        for records, maps, attachments, refs, map_refs, attached_refs in zip(
                            vectors.records.unbind(), vectors.maps.unbind(),
                            vectors.attachments.unbind(), vectors.references,
                            vectors.map_references, vectors.attachment_references, strict=True))
        projected = tuple(self.policy.action_head.objects(row) for row in objects)
        pieces = []
        for index, action in enumerate(self.actions):
            pieces.append(vectors.summaries[index].reshape(1, -1))
            if index == len(self.actions) - 1:
                continue
            operation = self.policy.action_head.operations.weight[SYMBOLS.index(action.operation)]
            values = torch.stack((operation, *(projected[index][self.references[index].index(
                item.reference)] for item in action.references)))
            roles = ('operation', *(item.role for item in action.references))
            pieces.append(self.policy.action_encoder([values], [roles]))
        inputs = torch.cat(pieces)[None]
        hidden = self.policy.trace(inputs, torch.zeros(inputs.shape[:2], dtype=torch.bool))
        # Operation and parameter queries follow the same shared read/update path
        # as ordinary decoding. The demonstrated prefix specializes routing only.
        current = len(self.steps) - 1
        head = self.policy.action_head
        query = head.read_query(hidden[0, -1], projected[current], 'operation')
        operation_scores = head.scores(query, head.operations.weight)[None]
        action = self.actions[current]
        query = head.advance(query, head.operations.weight[SYMBOLS.index(action.operation)])
        prefix: tuple[str, ...] = (action.operation,)
        rows = []
        for item in action.references or (None,):
            read = head.read_query(query, projected[current], action_role(prefix))
            rows.append(head.scores(read, projected[current]))
            if item is not None and action.operation != 'select_cards':
                selected = projected[current][self.references[current].index(item.reference)]
                query = head.advance(read, selected)
                prefix = (*prefix, item.reference)
            if action.operation == 'select_cards':
                break
        value_logits = self.policy.value_head(hidden[0])
        probabilities = value_logits.float().sigmoid()
        return (operation_scores, torch.stack(rows), value_logits,
                probabilities.mean(dim=-1), probabilities.var(dim=-1, correction=0))


def _name_nodes(program: torch.export.ExportedProgram) -> None:
    """Make Netron search useful without changing operators or provenance."""
    output = next(node for node in program.graph.nodes if node.op == 'output')
    values = output.args[0]
    if not isinstance(values, tuple) or len(values) != 5:
        raise TypeError('model graph requires operation, object, value and probability summaries')
    original_names = tuple(value.name if isinstance(value, torch.fx.Node) else '' for value in values)
    for node in program.graph.nodes:
        if node.op != 'call_function':
            continue
        stack = node.meta.get('nn_module_stack', {})
        if isinstance(stack, dict) and stack:
            scope = stack[next(reversed(stack))]
            if isinstance(scope, tuple) and scope and isinstance(scope[0], str) and scope[0]:
                prefix = re.sub(r'\W+', '_', scope[0].removeprefix('policy.'))
                node.name = f'{prefix}_{node.name}'
    renamed = {}
    for value, original_name, name in zip(
        values, original_names, ('operation_logits', 'current_scene_object_logits',
                                'scene_action_value_logits', 'value_probability_mean',
                                'value_probability_variance'), strict=True,
    ):
        if not isinstance(value, torch.fx.Node):
            raise TypeError('model graph outputs must be graph nodes')
        renamed[original_name] = name
        value.name = name
    # FX output nodes and ExportedProgram's tensor signature must agree after
    # renaming. Inputs, state keys, module stacks and traceback metadata stay intact.
    program.graph_signature.output_specs = [
        replace(spec, arg=replace(spec.arg, name=renamed[spec.arg.name]))
        if isinstance(spec.arg, TensorArgument) and spec.arg.name in renamed else spec
        for spec in program.graph_signature.output_specs
    ]
    program.graph.lint()
    program.graph_module.recompile()


def capture_model_graph(model: SceneTracePolicy, *, example: Sequence[TraceStep] | None = None,
                        ) -> tuple[torch.export.ExportedProgram, dict[str, object]]:
    """Capture and verify the fixed CPU forward; preserve the caller's model."""
    policy = copy.deepcopy(model).cpu().eval()
    steps = tuple(example) if example is not None else _example(policy)
    if not steps or steps[-1].space.terminal:
        raise ValueError('model graph example requires a nonterminal final decision')
    with torch.no_grad():
        wrapper = _ModelGraph(policy, steps).eval()
        expected = wrapper(wrapper.inputs)
        program = torch.export.export(wrapper, (wrapper.inputs,), strict=False)
        _name_nodes(program)
        actual = program.module()(wrapper.inputs)
        for original, exported in zip(expected, actual, strict=True):
            torch.testing.assert_close(original, exported)
    metadata = {
        'format': 'torch.export',
        'purpose': 'Fixed-layout inspection only; not general inference export',
        'layout': 'Two scenes by default; completed history then empty current action prefix',
        'scene_count': len(steps),
        'scene_types': [scene.scene_type for scene in wrapper.arrays],
        'config': policy.policy_config.to_dict(),
        'unique_parameter_count': sum(parameter.numel() for parameter in policy.parameters()),
        'vocabulary_fingerprint': policy.vocabulary.fingerprint(),
        'vocabulary_scope': 'Exact caller vocabulary; no categories added for visualization',
        'entity_kinds': sorted(wrapper.batch.groups),
        'references': wrapper.references,
        'actions': [step.action for step in wrapper.steps],
        'inputs': {key: {'shape': list(value.shape), 'dtype': str(value.dtype)}
                   for key, value in wrapper.inputs.items()},
        'outputs': ['operation_logits', 'current_scene_object_logits', 'scene_action_value_logits',
                    'value_probability_mean', 'value_probability_variance'],
        'value_outputs_per_position': 4,
        'value_summary': 'Mean and population variance of four sigmoid probabilities; shared '
                         'backbone and labels make outputs correlated. No calibrated uncertainty '
                         'interpretation is established.',
        'symbols': SYMBOLS,
        'limitations': [
            'Crystal-sphere scenes in either history or the current decision are unsupported; '
            'use an ordinary-scene example.',
            'Scene grouping, block states, relations and reference layout are fixed to the example.',
            'Numeric inputs are packed neural features; values/status/quantity must stay consistent.',
            'Heads expose raw operation/object scores before legal filtering, conditioned on the '
            'current demonstrated operation/source prefix; multi-select scores are fixed once.',
            'Only the example entity kinds, action history and configured loop counts are traced.',
            'No runtime dependency on tests or fixture files.',
        ],
    }
    metadata['execution'] = (
        'CPU evaluation forward with fixed ordinary-scene routing. GDN-2 uses its dense '
        'CPU reference; this is not the packed training, backward or MPS kernel graph.')
    return program, metadata


def export_model_graph(model: SceneTracePolicy, destination: Path, *,
                       example: Sequence[TraceStep] | None = None) -> Path:
    """Export a Netron-readable .pt2 and fixed-example metadata JSON.

    A suffix-free destination is a directory. Explicit files must end in .pt2.
    Custom examples must contain ordinary scenes only. Weights, mode, device and
    vocabulary of the caller are preserved.
    """
    if destination.suffix and destination.suffix != '.pt2':
        raise ValueError('model graph destination must be a directory or a .pt2 file')
    path = destination if destination.suffix else destination / 'scene-trace.pt2'
    program, metadata = capture_model_graph(model, example=example)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.export.save(program, path)
    assert program.example_inputs is not None
    args, kwargs = program.example_inputs
    with torch.no_grad():
        expected = program.module()(*args, **kwargs)
        restored = torch.export.load(path).module()(*args, **kwargs)
        for original, exported in zip(expected, restored, strict=True):
            torch.testing.assert_close(original, exported)
    path.with_suffix('.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return path

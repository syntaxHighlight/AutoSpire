"""Bounded first-order autodiff using native MLX VJPs and Python scheduling.

Each heavy region has a reusable compiled forward and *transformed* backward.
The tape retains evaluated boundary primals, then recomputes one region at a
time. All recurrent memory and convolution adjoints cross chunk boundaries;
this is full BPTT, independent of the eager checkpoint/recompute option.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import accumulate
from typing import TYPE_CHECKING, cast

import mlx.core as mx
from mlx.nn.layers.base import Module
from mlx.utils import tree_flatten, tree_unflatten

from encoding.owner_layout import CONTENT_RELATIONS
from encoding.vocabulary import LAYOUTS
from policy.mlx_execution import ArrayTree, Compilation, execution_for
from policy.mlx_flow_inputs import FlowLayoutArrays
from policy.mlx_gdn import GDN_DIMENSION, GDN_HEADS
from policy.mlx_precision import embedding_weight
from policy.mlx_scene_inputs import SceneArrayInputs
from policy.mlx_subjects import ATTACHMENTS
from policy.mlx_trajectory_inputs import FlowGroupInputs

if TYPE_CHECKING:
    from policy.mlx_model import MLXPolicy, PreparedArrayTrajectory
    from policy.mlx_scene import QuerySceneEncoder

Numerical = Callable[..., ArrayTree]
# MLX 0.32.4's async_eval stub omits its None return annotation.
_async_eval: Callable[..., None] = mx.async_eval


def _leaves(tree: ArrayTree) -> list[mx.array]:
    if isinstance(tree, mx.array):
        return [tree]
    values = tree.values() if isinstance(tree, dict) else tree
    return [array for value in values for array in _leaves(value)]


def _replace(tree: ArrayTree, values: Iterator[mx.array]) -> ArrayTree:
    if isinstance(tree, mx.array):
        return next(values)
    if isinstance(tree, dict):
        return {name: _replace(value, values) for name, value in tree.items()}
    result = [_replace(value, values) for value in tree]
    return tuple(result) if isinstance(tree, tuple) else result


def _parameters(module: Module) -> dict[str, mx.array]:
    result: dict[str, mx.array] = {}
    tree_flatten(module.parameters(), destination=result)  # type: ignore[no-untyped-call]
    return result


def _trainable(module: Module) -> dict[str, mx.array]:
    result: dict[str, mx.array] = {}
    tree_flatten(module.trainable_parameters(), destination=result)  # type: ignore[no-untyped-call]
    return result


def _bind(module: Module | None, function: Numerical, parameters: ArrayTree,
          arguments: ArrayTree) -> ArrayTree:
    assert isinstance(arguments, tuple)
    if module is None:
        return function(*arguments)
    previous = module.parameters()  # type: ignore[no-untyped-call]
    try:
        assert isinstance(parameters, dict)
        module.update(tree_unflatten(parameters))
        return function(*arguments)
    finally:
        module.update(previous)


@dataclass(eq=False)
class Variable:
    value: ArrayTree
    requires_grad: bool
    gradient: list[mx.array] | None = None
    parts: tuple['Variable', ...] | None = None


def _cotangents(value: Variable) -> list[mx.array] | None:
    gradient = value.gradient
    if value.parts is not None:
        pieces = [_cotangents(part) for part in value.parts]
        if any(piece is not None for piece in pieces):
            combined = [array for part, piece in zip(value.parts, pieces, strict=True)
                        for array in (piece if piece is not None else
                                      [mx.zeros_like(array) for array in _leaves(part.value)])]
            gradient = combined if gradient is None else [
                first + second for first, second in zip(gradient, combined, strict=True)]
    return gradient


def _clear_cotangents(value: Variable) -> None:
    value.gradient = None
    if value.parts is not None:
        for part in value.parts:
            _clear_cotangents(part)


@dataclass
class _Node:
    output: Variable
    inputs: tuple[Variable | ArrayTree, ...]
    module: Module | None
    prefix: str
    scope: str
    name: str
    function: Numerical
    parameter_names: tuple[str, ...]
    parameter_paths: tuple[str, ...] | None
    shapeless_vjp: bool


class Tape:
    """A schedule of native autodiff regions; never a hand-written derivative."""

    def __init__(self, model: Module, *, training: bool = True) -> None:
        self.execution = execution_for(model)
        self.training = training
        self.nodes: list[_Node] = []
        self.parameters = _trainable(model) if training else {}
        self.gradients: dict[str, mx.array] = {}

    def call(self, function: Numerical, *inputs: Variable | ArrayTree,
             module: Module | None = None, prefix: str = '', scope: str = '',
             name: str = '', compile: bool = True, shapeless: bool = False,
             shapeless_vjp: bool = False,
             parameter_paths: tuple[str, ...] | None = None) -> Variable:
        arguments = tuple(value.value if isinstance(value, Variable) else value for value in inputs)

        def selected(values: dict[str, mx.array]) -> dict[str, mx.array]:
            if parameter_paths is None:
                return values
            return {key: value for key, value in values.items()
                    if any(key == path or key.startswith(path + '.') for path in parameter_paths)}

        parameters = cast(ArrayTree, {} if module is None else selected(_parameters(module)))
        names = tuple(selected(_trainable(module))) if self.training and module is not None else ()

        def forward(weights: ArrayTree, values: ArrayTree) -> ArrayTree:
            return _bind(module, function, weights, values)

        output = Variable(self._execute(module, scope, name + '/forward', forward,
            (parameters, arguments), compile=compile, shapeless=shapeless),
            self.training and (bool(names) or any(isinstance(value, Variable) and value.requires_grad
                                                  for value in inputs)))
        if module is not None:
            # Submit each bounded graph without making the host wait for it.
            # Public feature calls can run inside outer autodiff; MLX forbids
            # async_eval on tracers, so those retain synchronous evaluation.
            if self.training:
                _async_eval(output.value)
            else:
                mx.eval(output.value)
        if output.requires_grad:
            self.nodes.append(_Node(output, inputs, module, prefix, scope,
                                    name if compile else '', function, names,
                                    parameter_paths, shapeless_vjp))
        return output

    def _execute(self, module: Module | None, scope: str, name: str, function: Numerical,
                 arguments: tuple[ArrayTree, ...], *, compile: bool = True,
                 shapeless: bool = False) -> ArrayTree:
        execution: Compilation | None = self.execution
        if module is None or not compile or execution is None:
            return function(*arguments)
        return execution.numerical(module, scope, name, function, arguments, shapeless=shapeless)

    @staticmethod
    def unpack(value: Variable) -> tuple[Variable, ...]:
        """Expose tuple outputs without repeatedly differentiating tree routing.

        Child cotangents are collected once at the producer's reverse boundary.
        This also lets one native split VJP concatenate all chunk adjoints once.
        """
        if not isinstance(value.value, tuple):
            raise TypeError('bounded output unpacking requires a tuple')
        if value.parts is None:
            value.parts = tuple(Variable(part, value.requires_grad) for part in value.value)
        return value.parts

    def backward(self, loss: Variable) -> dict[str, object]:
        loss.gradient = [mx.ones_like(value) for value in _leaves(loss.value)]
        for node in reversed(self.nodes):
            cotangents = _cotangents(node.output)
            if cotangents is None:
                continue
            arguments = tuple(value.value if isinstance(value, Variable) else value for value in node.inputs)
            input_positions: list[int] = []
            offset = 0
            for value in node.inputs:
                arrays = _leaves(value.value if isinstance(value, Variable) else value)
                if isinstance(value, Variable):
                    input_positions.extend(offset + index for index, array in enumerate(arrays)
                                           if mx.issubdtype(array.dtype, mx.floating))
                offset += len(arrays)
            weights = {} if node.module is None else _parameters(node.module)
            if node.parameter_paths is not None:
                weights = {key: value for key, value in weights.items()
                           if any(key == path or key.startswith(path + '.')
                                  for path in node.parameter_paths)}
            names, positions = node.parameter_names, tuple(input_positions)

            # Bind loop variables into this callable: the compiled cache retains
            # it after this reverse sweep, across lengths and weight updates.
            def make_backward(module: Module | None, function: Numerical,
                              selected: tuple[str, ...], indices: tuple[int, ...]
                              ) -> Numerical:
                def backward(parameters: ArrayTree, inputs: ArrayTree,
                             cotangents: ArrayTree) -> ArrayTree:
                    assert isinstance(parameters, dict)
                    arrays = _leaves(inputs)
                    primals = [cast(mx.array, parameters[key]) for key in selected]
                    primals.extend(arrays[index] for index in indices)

                    def differentiated(*values: mx.array) -> list[mx.array]:
                        bound = dict(parameters)
                        bound.update(zip(selected, values[:len(selected)], strict=True))
                        replaced = list(arrays)
                        for index, value in zip(indices, values[len(selected):], strict=True):
                            replaced[index] = value
                        arguments = _replace(inputs, iter(replaced))
                        return _leaves(_bind(module, function, bound, arguments))

                    _, gradients = mx.vjp(differentiated, primals, _leaves(cotangents))
                    return tuple(gradients)
                return backward

            backward = make_backward(node.module, node.function, names, positions)
            result = self._execute(node.module, node.scope, node.name + '/vjp', backward,
                (cast(ArrayTree, weights), arguments, tuple(cotangents)), compile=bool(node.name),
                shapeless=node.shapeless_vjp)
            gradients = _leaves(result)
            for name, gradient in zip(names, gradients[:len(names)], strict=True):
                key = node.prefix + name
                gradient = gradient.astype(mx.float32)
                self.gradients[key] = self.gradients.get(key, mx.zeros_like(gradient)) + gradient
            by_position = dict(zip(positions, gradients[len(names):], strict=True))
            offset = 0
            for value in node.inputs:
                arrays = _leaves(value.value if isinstance(value, Variable) else value)
                if isinstance(value, Variable) and value.requires_grad:
                    incoming = [by_position.get(offset + index, mx.zeros_like(array))
                                for index, array in enumerate(arrays)]
                    value.gradient = incoming if value.gradient is None else [
                        first + second for first, second in zip(value.gradient, incoming, strict=True)]
                offset += len(arrays)
            if node.module is not None:
                _async_eval([self.gradients[node.prefix + name] for name in names],
                            [value.gradient for value in node.inputs
                             if isinstance(value, Variable) and value.gradient is not None])
            _clear_cotangents(node.output)
        for name, parameter in self.parameters.items():
            if name not in self.gradients:
                self.gradients[name] = mx.zeros_like(parameter)
        return cast(dict[str, object], tree_unflatten(self.gradients))


def scene(tape: Tape, encoder: 'QuerySceneEncoder', inputs: SceneArrayInputs, *,
          prefix: str = '') -> Variable:
    """Schedule independent typed rows, bottom-up messages and regular queries.

    Only fixed-rank message/metadata maps are shapeless. Typed fields retain
    local row-capacity specializations: native column Slice/Take cannot infer
    their changing row axis safely. Native concat VJPs also retain local shapes.
    Gather/scatter routing stays uncompiled; query capacities are independent.
    Each trainable map has its own transformed VJP, so an outer Scene backward
    cannot reintroduce the Cartesian product of sparse input dimensions.
    """
    (field_inputs, subject_inputs, block_ids, block_states, scene_types, context_indices,
     scene_valid, query_indices, query_valid) = inputs
    groups, field_valid = field_inputs
    fields = Variable(mx.zeros((field_valid.shape[0], encoder.fields.dimension),
                               dtype=mx.float32), False)

    def scatter(values: mx.array, updates: mx.array, locations: mx.array,
                valid: mx.array) -> mx.array:
        return values.at[locations].add(updates.astype(mx.float32) * valid[:, None])

    for kind, group in zip(LAYOUTS, groups, strict=True):
        categories, numbers, statuses, act_values, act_statuses, locations, mask = group

        def typed_group(categories: mx.array, values: mx.array, statuses: mx.array,
                        act_values: mx.array, act_statuses: mx.array,
                        kind: str = kind) -> mx.array:
            return encoder.fields._encode_group(kind, categories, values, statuses,
                                                 (act_values, act_statuses))

        encoded = tape.call(typed_group, categories, numbers, statuses, act_values, act_statuses,
            module=encoder.fields, prefix=prefix + 'fields.', scope='scene',
            name='fields/' + kind,
            parameter_paths=encoder.fields.parameter_paths(kind))
        fields = tape.call(scatter, fields, encoded, locations, mask)
    dtype = cast(mx.array, encoded.value).dtype
    fields = tape.call(lambda values, valid: values.astype(dtype) * valid[:, None], fields, field_valid)
    subjects = encoder.subjects
    levels, candidates, content, maps, main_indices, main_valid = subject_inputs
    completed = fields

    def gather(values: mx.array, indices: mx.array) -> mx.array:
        return values[indices]

    def add(first: mx.array, second: mx.array) -> mx.array:
        return first + second

    for indices, children, quantities in levels:
        values = tape.call(lambda values, indices: values[indices].astype(mx.float32), fields, indices)
        for kind, (sources, owners, valid) in zip(ATTACHMENTS, children, strict=True):
            message = subjects.attachments[kind]
            messages = tape.call(message, tape.call(gather, completed, sources), module=message,
                prefix=prefix + 'subjects.attachments.' + kind + '.', scope='scene',
                name='message', shapeless=True, shapeless_vjp=True)
            values = tape.call(subjects.add_messages, values, messages, owners, valid)
        metadata = tape.call(subjects.attachment_metadata, quantities, module=subjects,
            prefix=prefix + 'subjects.', scope='scene', name='attachment_metadata', shapeless=True,
            parameter_paths=('numbers', 'attachment_counts'))
        values = tape.call(add, values, metadata)
        completed = tape.call(subjects.replace_level, completed, indices, values)
    candidate = tape.call(subjects.candidate_values, candidates, module=subjects.candidate,
        prefix=prefix + 'subjects.candidate.', scope='scene', name='candidate', shapeless=True)
    encoded_subjects = tape.call(add, completed, candidate)
    result = tape.call(lambda values: values.astype(mx.float32), encoded_subjects)
    for kind, (sources, owners, valid, targets, quantities) in zip(CONTENT_RELATIONS, content, strict=True):
        message = subjects.content[kind]
        messages = tape.call(message, tape.call(gather, encoded_subjects, sources), module=message,
            prefix=prefix + 'subjects.content.' + kind + '.', scope='scene', name='message',
            shapeless=True, shapeless_vjp=True)
        metadata = tape.call(subjects.content_metadata, quantities, module=subjects,
            prefix=prefix + 'subjects.', scope='scene', name='content_metadata', shapeless=True,
            parameter_paths=('numbers', 'content_count'))
        result = tape.call(subjects.add_relation, result, messages, owners, valid, targets, metadata)
    coordinates, owners, valid, targets, quantities = maps
    messages = tape.call(subjects.map_messages, coordinates, module=subjects,
        prefix=prefix + 'subjects.', scope='scene', name='map_messages', shapeless=True,
        parameter_paths=('numbers', 'map_destination'))
    metadata = tape.call(subjects.map_metadata, quantities, module=subjects,
        prefix=prefix + 'subjects.', scope='scene', name='map_metadata', shapeless=True,
        parameter_paths=('numbers', 'map_count'))
    result = tape.call(subjects.add_relation, result, messages, owners, valid, targets, metadata)
    values = tape.call(lambda values, indices, valid: values[indices].astype(dtype) * valid[:, None],
                       result, main_indices, main_valid)
    return tape.call(encoder.forward_entities, values, main_valid, block_ids, block_states,
        scene_types, context_indices, scene_valid, query_indices, query_valid,
        module=encoder, prefix=prefix, scope='scene', name='scene_core',
        parameter_paths=('blocks', 'block_status', 'scene_types', 'entity_norm',
                         'block_projection', 'queries', 'layers', 'output'))


@dataclass
class Features:
    states: Variable
    actions: Variable
    objects: Variable
    scenes: tuple[Variable, ...]
    history: Variable


def trajectory(tape: Tape, policy: 'MLXPolicy', prepared: 'PreparedArrayTrajectory', *,
               prefix: str = '') -> Features:
    """Bound Scene groups and recurrent chunks, retaining complete boundary states."""
    scene_inputs, summary_indices, action_inputs, history_inputs = prepared.inputs
    scenes = tuple(scene(tape, policy.scene, inputs, prefix=prefix + 'scene.')
                   for inputs in scene_inputs)

    def summaries(*outputs: ArrayTree) -> mx.array:
        rows = cast(tuple[tuple[mx.array, mx.array], ...], outputs[:-1])
        return mx.concatenate([row[0] for row in rows])[cast(mx.array, outputs[-1])]

    def objects(*outputs: ArrayTree) -> mx.array:
        rows = cast(tuple[tuple[mx.array, mx.array], ...], outputs)
        values = mx.concatenate([row[1] for row in rows])
        return mx.concatenate([values, mx.zeros((1, values.shape[-1]), dtype=values.dtype)])

    summary = tape.call(summaries, *scenes, summary_indices)
    entities = tape.call(objects, *scenes)
    actions = tape.call(policy.action_encoder.forward_arrays, entities, action_inputs,
                        module=policy.action_encoder, prefix=prefix + 'action_encoder.', compile=False)
    scene_events = tape.call(policy.scene_input, summary, module=policy.scene_input,
                             prefix=prefix + 'scene_input.', compile=False)
    action_events = tape.call(policy.action_input, actions, module=policy.action_input,
                              prefix=prefix + 'action_input.', compile=False)
    types = tape.call(lambda: embedding_weight(policy.event_types), module=policy.event_types,
                      prefix=prefix + 'event_types.', compile=False)

    def pack(scene: mx.array, action: mx.array, kinds: mx.array,
             indices: mx.array, valid: mx.array) -> mx.array:
        events = mx.concatenate([scene + kinds[0], action + kinds[1]])[indices][None]
        return mx.where(valid[..., None], events, 0)

    events = tape.call(pack, scene_events, action_events, types, history_inputs[0], history_inputs[3])
    width = policy.policy_config.trace_dimension
    count = policy.policy_config.trace_loops * policy.policy_config.trace_layers
    initial = tuple((mx.zeros((1, GDN_HEADS, GDN_DIMENSION, GDN_DIMENSION), dtype=mx.float32),
                     mx.zeros((1, 3, width), dtype=policy.compute_dtype)) for _ in range(count))
    history = Variable(initial, False)
    rows = []
    # A missing eager chunk preference still needs a bounded compiled region.
    chunk_size = policy.graph_chunk_size or 64
    length = history_inputs[0].shape[0]

    def split_events(values: mx.array) -> tuple[mx.array, ...]:
        return tuple(mx.pad(part, [(0, 0), (0, chunk_size - part.shape[1]), (0, 0)])
                     for part in mx.split(values, list(range(chunk_size, length, chunk_size)), axis=1))

    parts = tape.unpack(tape.call(split_events, events))
    for start, part in zip(range(0, length, chunk_size), parts, strict=True):
        stop = min(length, start + chunk_size)
        reset = mx.pad(history_inputs[2][:, start:stop], [(0, 0), (0, chunk_size - stop + start)])
        valid = mx.pad(history_inputs[3][:, start:stop], [(0, 0), (0, chunk_size - stop + start)])
        chunk = tape.call(policy.trace.forward_arrays, part, history, reset, valid,
                          module=policy.trace, prefix=prefix + 'trace.', scope='trace', name='bounded_chunk')
        row, history = tape.unpack(chunk)
        rows.append(row)

    def unpack(*outputs: ArrayTree) -> mx.array:
        chunks = cast(tuple[mx.array, ...], outputs[:-2])
        positions, valid = cast(mx.array, outputs[-2]), cast(mx.array, outputs[-1])
        return mx.concatenate(list(chunks), axis=1)[0, positions] * valid[:, None]

    states = tape.call(unpack, *rows, history_inputs[1], history_inputs[4])
    return Features(states, actions, entities, scenes, history)


def flow_losses(tape: Tape, policy: 'MLXPolicy', features: Features,
                groups: tuple[FlowGroupInputs, ...], *, prefix: str = ''
                ) -> tuple[Variable, tuple[mx.array, ...]]:
    """Differentiate each bounded Flow group after gathering its local inputs."""
    losses = []
    logits = []

    def gather(states: mx.array, objects: mx.array, *indices: ArrayTree) -> ArrayTree:
        state_indices = cast(tuple[mx.array, ...], indices[::2])
        object_indices = cast(tuple[mx.array, ...], indices[1::2])
        selected_states = states[mx.concatenate(list(state_indices))]
        selected_objects = objects[mx.concatenate([index.reshape(-1) for index in object_indices])]
        state_parts = mx.split(selected_states,
            list(accumulate(index.size for index in state_indices))[:-1])
        object_parts = mx.split(selected_objects,
            list(accumulate(index.size for index in object_indices))[:-1])
        return tuple((state, objects_part.reshape(*indices.shape, objects.shape[-1]))
                     for state, objects_part, indices in zip(
                         state_parts, object_parts, object_indices, strict=True))

    local = (() if not groups else tape.unpack(tape.call(gather, features.states, features.objects,
        *(index for group in groups for index in group[:2]))))
    for group, selected in zip(groups, local, strict=True):
        _, _, layout, noisy, times, targets, weights, _ = group
        states, objects = tape.unpack(selected)

        def objective(states: mx.array, objects: mx.array, layout: FlowLayoutArrays,
                      noisy: mx.array, times: mx.array, targets: mx.array,
                      weights: mx.array) -> ArrayTree:
            rows = policy.flow.forward_arrays(states, objects, layout, noisy, times)
            return policy.flow_group_losses_arrays(rows, layout, targets, weights), rows

        output = tape.call(objective, states, objects, layout, noisy, times, targets, weights,
            module=policy.flow, prefix=prefix + 'flow.', scope='flow', name='bounded_flow')
        losses.append(tape.unpack(output)[0])
        logits.append(cast(tuple[mx.array, mx.array], output.value)[1])

    def scatter(*values: ArrayTree) -> mx.array:
        # Layout indices stay explicit runtime inputs, not closure-captured data.
        count = cast(mx.array, values[-1]).shape[0]
        result = mx.zeros((count,), dtype=mx.float32)
        for loss, indices in zip(values[:len(losses)], values[len(losses):-1], strict=True):
            result = result.at[cast(mx.array, indices)].add(cast(mx.array, loss))
        return result

    return tape.call(scatter, *losses, *(group[0] for group in groups), features.states), tuple(logits)


def bc_gradient(policy: 'MLXPolicy', prepared: 'PreparedArrayTrajectory',
                groups: tuple[FlowGroupInputs, ...], denominator: mx.array
                ) -> tuple[tuple[mx.array, tuple[mx.array, ...]], dict[str, object]]:
    tape = Tape(policy)
    features = trajectory(tape, policy, prepared)
    losses, logits = flow_losses(tape, policy, features, groups)
    loss = tape.call(lambda values, count: values.sum() / mx.maximum(count, 1.), losses, denominator)
    gradients = tape.backward(loss)
    return (cast(mx.array, loss.value), logits), gradients

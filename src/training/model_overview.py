"""Netron architecture schematic; never an executable ONNX or torch graph."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

from torch import nn

from policy.gdn2_trace import GDN2TraceBackbone
from policy.trace_backbone import TraceBackbone

if TYPE_CHECKING:
    from policy.scene_trace import SceneTracePolicy

_DOMAIN = 'autospire.diagram'
_OPS = 'autospire.diagram.steps'
_IMPORTS = [{'domain': _DOMAIN, 'version': 1}, {'domain': _OPS, 'version': 1}]
_NOTICE = (
    'Architecture schematic, not executable ONNX. Not a torch computation graph. '
    'Fixed layout / true dynamic logic abstraction: symbolic rows illustrate supplied '
    'observations, demonstration actions and history routing; no generated-result feedback. '
    'Weights are described, not serialized. Parameter counts are inclusive per scope; '
    'nested scopes and shared passes must not be summed. '
    'Parameter-source nodes describe embedding tables: [E:T] trainable, [E:F] frozen, '
    '[E:M] mixed. [fixed] denotes non-learned position encoding. '
    '[index] nodes are supplied runtime routing metadata, hidden from the overview '
    'and shown locally in module definitions; they are not weights or computed constants.'
)
type _Record = dict[str, object]
type _Shape = list[int | str]


class _EmbeddingFacts(TypedDict):
    embeddings: str
    embedding_tables: int
    trainable_embeddings: int
    embedding_inventory: str


def _count(*modules: nn.Module) -> int:
    parameters = {id(p): p for module in modules for p in module.parameters()}
    return sum(p.numel() for p in parameters.values())


def _embeddings(*modules: tuple[str, nn.Module],
                learned: nn.Parameter | None = None) -> _EmbeddingFacts:
    """Describe actual lookup tables, excluding numeric MLPs and fixed features."""
    tables = {id(child.weight): (f'{prefix}.{name}.weight' if name else f'{prefix}.weight',
                                child.weight)
              for prefix, module in modules for name, child in module.named_modules()
              if isinstance(child, nn.Embedding)}
    if learned is not None:
        tables[id(learned)] = ('scene.summary_queries (learned tokens)', learned)
    total = sum(weight.numel() for _, weight in tables.values())
    trainable = sum(weight.numel() for _, weight in tables.values() if weight.requires_grad)
    state = 'trainable' if trainable == total else 'frozen' if trainable == 0 else 'mixed'
    inventory = '\n'.join(
        f'{name or "weight"}: {list(weight.shape)}; '
        f'{"trainable" if weight.requires_grad else "frozen"}; {weight.numel()} parameters'
        for name, weight in tables.values())
    return {'embeddings': state, 'embedding_tables': len(tables),
            'trainable_embeddings': trainable, 'embedding_inventory': inventory}


def _label(op: str, state: str | int | float | None = None, *, fixed: bool = False) -> str:
    # Netron hides attributes by default and truncates titles after 21 characters.
    if state in ('trainable', 'frozen', 'mixed'):
        short = {'HeaderSummaryAssembly': 'Header+Summary',
                 'ActionPositionEmbedding': 'ActionPosEmbed'}.get(op, op)
        badge = {'trainable': 'T', 'frozen': 'F', 'mixed': 'M'}[str(state)]
        return f'[E:{badge}] {short}'
    if fixed:
        return '[fixed] ' + ('SeqPositions' if op == 'AbsolutePositions' else op)
    return op


def _node(op: str, inputs: list[str], outputs: list[str], *,
          name: str | None = None, call: bool = False, note: str = '',
          **attributes: str | int | float) -> _Record:
    attrs: list[_Record] = []
    # Netron's Show Attributes renders these compact facts on each node. Keep
    # verbose implementation details in its sidebar metadata instead.
    details: list[dict[str, str]] = [{'key': 'operation', 'value': op}]
    sidebar_keys = {'module_path', 'weights', 'rope_parameters', 'embedding_inventory',
                    'effective_layer_evaluations', 'entity_offset', 'epsilon', 'bias'}
    for key, value in attributes.items():
        if key in sidebar_keys:
            details.append({'key': key, 'value': str(value)})
            continue
        if isinstance(value, str):
            attrs.append({'name': key, 'type': 'STRING',
                          's': base64.b64encode(value.encode()).decode('ascii')})
        elif isinstance(value, int):
            attrs.append({'name': key, 'type': 'INT', 'i': value})
        else:
            attrs.append({'name': key, 'type': 'FLOAT', 'f': value})
    label = _label(op, attributes.get('embeddings'), fixed=attributes.get('encoding') == 'fixed')
    return {'name': name or label, 'domain': _DOMAIN if call else _OPS,
            'op_type': label, 'input': inputs, 'output': outputs,
            'attribute': attrs, 'metadata_props': details, 'doc_string': note}


def _value(name: str, shape: _Shape, elem_type: int = 1, note: str = '') -> _Record:
    return {'name': name, 'doc_string': note, 'type': {'tensor_type': {
        'elem_type': elem_type, 'shape': {'dim': [
            {'dim_value': dim} if isinstance(dim, int) else {'dim_param': dim}
            for dim in shape]}}}}


def _function(name: str, inputs: list[str], outputs: list[str], nodes: list[_Record],
              *, parameters: int = 0, note: str = '') -> _Record:
    return {'name': name, 'domain': _DOMAIN, 'input': inputs, 'output': outputs,
            'node': nodes, 'attribute': [], 'opset_import': _IMPORTS,
            'doc_string': f'{_NOTICE}\nUnique parameters in this scope: {parameters}. {note}'}


def _linear(op: str, module: nn.Module, inputs: list[str], outputs: list[str],
            path: str) -> _Record:
    weight = module.get_parameter('weight')
    return _node(op, inputs, outputs, module_path=path,
                 input_dimension=weight.shape[1], output_dimension=weight.shape[0],
                 unique_parameters=_count(module), bias=int('bias' in dict(module.named_parameters())))


def _shared_stack(module: nn.Module, inputs: list[str], outputs: list[str], *,
                  path: str, loops: int, heads: int, gate: str, note: str,
                  **attributes: str | int | float) -> _Record:
    layers = list(module.children())
    # Inspect the real stack, rather than re-deriving its FFN widths from defaults.
    widths = [layer.get_submodule(gate).get_parameter('weight').shape[0] for layer in layers]
    return _node('SharedStack', inputs, outputs, name=None, call=False, module_path=path,
                 unique_layers=len(layers), loops=loops,
                 effective_layer_evaluations=len(layers) * loops, heads=heads,
                 ffn_dimensions=json.dumps(widths), unique_parameters=_count(module),
                 weights='One independent weight set per layer; reused across all passes',
                 note=note, **attributes)


def _routing(name: str, outputs: list[str], note: str) -> _Record:
    return _node(f'[index] {name}', [], outputs, note=(
        'Supplied runtime metadata, not a parameter or a computation. '
        'Its external dependency is elided at overview level. ' + note))


def _trace_mixing_nodes(trace: TraceBackbone | GDN2TraceBackbone) -> list[_Record]:
    if isinstance(trace, GDN2TraceBackbone):
        config = trace.config
        return [_shared_stack(
            trace.layers, ['trace_inputs', 'padding'], ['decoded'],
            path='trace.layers', loops=trace.loops, heads=config.num_attention_heads,
            gate='mlp.gate_proj', token_mixer='GDN-2', key_dimension=config.key_dimension,
            value_dimension=config.value_dimension, chunk_size=config.chunk_size,
            state_shape=(f'[B, {config.num_attention_heads}, {config.key_dimension}, '
                         f'{config.value_dimension}] per loop/layer'),
            note='Pre-RMSNorm -> Q/K/V projections + SiLU; Q/K L2 normalization; '
                 'key-channel decay and erase gates, value-channel write gate -> '
                 'GDN-2 causal recurrence -> per-head RMSNorm + SiLU output gate -> '
                 'output projection -> residual; Pre-RMSNorm -> SwiGLU -> residual. '
                 'Shared entire-stack passes; padding freezes recurrent states and clears '
                 'output rows. Independent runtime matrix states per trajectory, layer '
                 'and pass; crop requires retained-prefix replay. No RoPE, position '
                 'embedding, short convolution or KV cache.')]
    return [
        _node('AbsolutePositions', ['trace_inputs'], ['positions'],
              encoding='fixed',
              note='Sequence arange; no learned absolute-position embedding.'),
        _node('CausalPaddingMask', ['trace_inputs', 'padding', 'positions'], ['causal_mask'],
              note='Lower triangular including diagonal; trajectories isolated.'),
        _node('RoPE', ['trace_inputs', 'positions'], ['rotations'],
              encoding='fixed',
              module_path='trace.rotary_emb',
              head_dimension=trace.config.hidden_size // trace.config.num_attention_heads,
              rope_parameters=json.dumps(trace.config.rope_parameters, sort_keys=True),
              note='Compute cos/sin once; rotate freshly projected Q/K in every layer/pass.'),
        _shared_stack(trace.layers,
                      ['trace_inputs', 'causal_mask', 'positions', 'rotations', 'padding'],
                      ['decoded'], path='trace.layers', loops=trace.loops,
                      heads=trace.config.num_attention_heads, gate='mlp.gate_proj',
                      note='HF Llama decoder: Pre-RMSNorm -> Q/K/V projections -> '
                      'RoPE Q/K -> causal SDPA -> output projection -> residual; '
                      'Pre-RMSNorm -> SwiGLU -> residual. Shared entire-stack passes; '
                      'clear padding after each pass. No cross-attention. Incremental '
                      'per-pass KV caches are runtime state, abstracted here.'),
    ]


def model_overview_document(model: SceneTracePolicy) -> dict[str, object]:
    """Describe the hierarchy without executing or changing the supplied model."""
    scene, trace = model.scene, model.trace
    crystal, crystal_head = model.crystal_encoder, model.crystal_head
    d = scene.dimension
    k = scene.summary_queries.shape[0]
    width = model.policy_config.trace_dimension
    head, encoder = model.action_head, model.action_encoder
    action_width = head.operations.embedding_dim
    value_width = model.value_head.output.in_features
    action_context = 'action_context' if isinstance(head.context, nn.Linear) else 'hidden'
    value_input = ('value_features' if isinstance(model.value_head.input, nn.Linear)
                   else 'value_hidden')
    headers = scene.block_types.num_embeddings
    shapes: list[tuple[str, _Shape, int]] = [
        ('summaries', ['S', k, d], 1), ('objects', ['S', 'O', d], 1),
        ('summary_tokens', ['S', 1, width], 1),
        ('action_tokens', ['A', width], 1),
        ('trace_inputs', ['B', 'T', width], 1), ('padding', ['B', 'T'], 9),
        ('hidden', ['Q', width], 1),
        ('value_hidden', ['V', width], 1),
        ('summary_queries', [k, d], 1),
        ('operation_table', list(head.operations.weight.shape), 1),
        ('action_role_table', list(encoder.roles.weight.shape), 1),
        ('query_role_table', list(head.roles.weight.shape), 1),
    ]
    if isinstance(head.context, nn.Linear):
        shapes.append(('action_context', ['Q', action_width], 1))
    if isinstance(model.value_head.input, nn.Linear):
        shapes.append(('value_features', ['V', value_width], 1))
    scene_inputs = ['category_ids', 'numeric_fields', 'block_status', 'entity_valid', 'relations',
                    'field_tables', 'block_tables', 'summary_queries', 'subject_tables']
    functions = [
        _function('Scene', scene_inputs, ['summaries', 'objects'], [
            _routing('SceneRouting', ['entity_layout', 'object_layout', 'map_layout', 'scene_kind'],
                     'Entity kind/root block, scene kind and object/map reference-table rows; '
                     'integer indices. Crystal object routing retains public resource targets.'),
            _node('FieldEncoder', ['category_ids', 'numeric_fields', 'entity_layout', 'entity_valid',
                                   'field_tables'],
                  ['raw_fields'], module_path='scene.fields', dimension=scene.field_dimension,
                  unique_parameters=_count(scene.fields.category_embeddings,
                                           scene.fields.number_embedding, scene.fields.projections,
                                           scene.fields.map_act_projection),
                  note='Category/shared identity and semantic number embeddings, ratio features; '
                       'per-kind concatenation/projection, compact attribute rows. '
                       'All numeric fields and relation counts share one encoder with bounded raw/8, raw/128 and signed-log features. '
                       'References are not features. '
                       'Map roots share Act/row/col numeric fields; '
                       'static maps appear only on updates, current/legal nodes on every step.'),
            _node('OwnerAggregation', ['raw_fields', 'entity_layout'], ['owned_fields'],
                  module_path='scene.main_projection,scene.attachment_gates,scene.attribute_projection',
                  field_dimension=scene.field_dimension, scene_dimension=d,
                  unique_parameters=_count(scene.main_projection, scene.attachment_gates,
                                           scene.attribute_projection),
                  attribute_dimension=scene.attribute_dimension,
                  note='Attachments use x*sigmoid(Wx+b), batched by width and dependency depth. '
                       'Sum in the activation dtype before a width adapter and owner residual. '
                       'No owner query, type softmax or extra attachment count network. '
                       'Empty owners bypass fusion. '
                       'Only subjects retain global positions and action pointers.'),
            _node('SubjectRelationLayout', ['relations', 'numeric_fields', 'entity_layout'],
                  ['subject_relation_layout'],
                  note='CPU routing from public relations and exact map row/column coordinates; '
                       'positive counts and coordinates join one scalar batch with entity fields. '
                       'References and source order are routing metadata, never learned features. '
                       'Content sources fold into their offer/bundle unless independently '
                       'addressable by the complete legal space or active candidates.'),
            _node('SubjectRelations', ['owned_fields', 'subject_relation_layout', 'subject_tables'],
                  ['fields'], module_path='scene.subject_relations', dimension=d,
                  unique_parameters=_count(scene.subject_relations),
                  note='Candidate membership adds a two-state embedding. Completed offered_by '
                       'content enters its offer/provider; member_of content enters its bundle. '
                       'Separate typed MLPs sum content with semantic counts. Directed map '
                       'outgoing destinations encode exact row/column coordinates, then sum '
                       'with outgoing counts into the source node. Add these updates before '
                       'Scene attention; no pairwise relation table or attention bias.'),
            _node('HeaderSummaryAssembly', ['fields', 'block_status', 'entity_layout', 'entity_valid',
                                            'block_tables', 'summary_queries'],
                  ['ordinary_tokens', 'ordinary_valid'], summary_tokens=k, dimension=d,
                  header_tokens=0,
                  unique_parameters=_count(scene.block_types, scene.block_states,
                                           scene.block_projection) + scene.summary_queries.numel(),
                  note='Fixed-order block states project into context; subjects inherit root '
                       'block type. Order: summaries, subjects. No separate block headers.'),
            _node('CrystalChannels', ['raw_fields', 'entity_layout', 'block_tables'],
                  ['crystal_channels', 'crystal_resources'], call=True,
                  channel_tokens=crystal.channels,
                  unique_parameters=_count(crystal, scene.main_projection, scene.block_types),
                  note='Alternative public crystal board preparation, not a second Scene stack.'),
            _node('SelectSceneInputs', ['ordinary_tokens', 'ordinary_valid',
                                      'crystal_channels', 'crystal_resources', 'summary_queries',
                                      'scene_kind'], ['scene_tokens', 'scene_valid'],
                  note='Runtime alternative routes, not simultaneous execution: ordinary rows '
                       'use subject-enriched content and validity; crystal channels '
                       'and resources prepend the same learned summary queries, all rows valid '
                       'and no relation bias. Both routes use the single shared stack below.'),
            _shared_stack(scene.interaction.layers,
                          ['scene_tokens', 'scene_valid'], ['contextual_scene'],
                          path='scene.interaction.layers', loops=scene.loops, heads=scene.heads,
                          attention_backend=scene.attention_backend,
                          gate='linear1', note='Pre-RMSNorm attention and SwiGLU residuals; '
                          'independently initialized layers. Each residual update is scaled '
                          'by 1/sqrt(2*layers*repeats). Mask invalid keys. SDPA by default; '
                          'optional TileLang Metal attention. No relation bias.'),
            _node('SceneInputBypass', ['scene_tokens', 'contextual_scene', 'scene_valid'],
                  ['encoded_scene'], module_path='scene.output_norm',
                  unique_parameters=_count(scene.input_norm, scene.output_norm),
                  note='(Non-affine input RMSNorm + output RMSNorm)/sqrt(2); '
                       'retain a direct object input path and zero invalid rows.'),
            _node('GatherSceneRows', ['encoded_scene', 'object_layout', 'map_layout'],
                  ['summaries', 'objects'], summary_tokens=k,
                  note='First K summaries. Objects in reference-table order: records, maps, '
                       'with no independent attachments. Maps retain reference order.'),
        ], parameters=_count(scene, crystal)),
        _function('CrystalChannels', ['raw_fields', 'entity_layout', 'block_tables'],
                  ['crystal_channels', 'crystal_resources'], [
            _node('PublicBoardOwners', ['raw_fields', 'entity_layout'],
                  ['cell_fields', 'resource_fields', 'coordinates'],
                  module_path='crystal_encoder.attribute_projection',
                  unique_parameters=_count(crystal.attribute_projection),
                  note='One public field set per integer coordinate; fold its attributes into '
                       'its cell by the shared compact gate and sum followed by a width adapter. '
                       'Retain player/context, resources and legal non-click targets. '
                       'Raw typed fields retain identity/category/status encodings.'),
            _node('CellPosition', ['cell_fields', 'coordinates'], ['board_grid'],
                  module_path='crystal_encoder.position', channels=scene.field_dimension,
                  unique_parameters=_count(crystal.position),
                  note='Add normalized x/y projection and reshape the native 11 x 11 board.'),
            _node('SpatialConv2d', ['board_grid'], ['spatial_grid'],
                  module_path='crystal_encoder.spatial', input_channels=scene.field_dimension,
                  output_channels=crystal.channels,
                  convolution_layers=2, kernel=3, unique_parameters=_count(crystal.spatial),
                  note='Multi-channel 3x3 convolution + SiLU twice, preserving the spatial grid.'),
            _node('FlattenBoardChannels', ['spatial_grid'], ['channel_boards'],
                  channel_tokens=crystal.channels, board_width=11, board_height=11,
                  note='Flatten all 121 spatial positions independently for each output channel. '
                       'No spatial pooling; smaller test boards are zero-padded to 11 x 11.'),
            _node('ChannelProjectionIdentity', ['channel_boards'], ['crystal_channels'],
                  module_path='crystal_encoder.channel_projection,crystal_encoder.channel_identity',
                  dimension=d, unique_parameters=_count(crystal.channel_projection)
                  + crystal.channel_identity.numel(),
                  note='One shared Linear(121, Scene width) preserves position-specific weights; '
                       'add a distinct learned identity for each whole-board channel token.'),
            _node('PublicResourceProjection', ['resource_fields', 'block_tables'],
                  ['crystal_resources'], module_path='scene.main_projection,scene.block_types',
                  dimension=d, unique_parameters=_count(scene.main_projection, scene.block_types),
                  note='Shared main-row projection plus block type. Player, context and public '
                       'resource/potion targets remain separate tokens for Scene interaction; '
                       'legal object targets are gathered after the shared Transformer.'),
        ], parameters=_count(crystal, scene.main_projection, scene.block_types),
                  note='Schematic crystal branch; the default captured operator example is '
                       'ordinary and does not execute this path.'),
        _function('SummaryConcat', ['summaries'], ['summary_tokens'], [
            _node('ConcatenateSummaryRows', ['summaries'], ['summary_tokens'],
                  summary_count=k, scene_dimension=d, trace_dimension=width,
                  module_path='scene_to_trace', unique_parameters=_count(model.scene_to_trace),
                  note='Fixed summary-index concatenation, then Identity at equal width or '
                       'bias-free Linear to the configured Trace width.')]),
        _function('CompleteAction', ['objects', 'action_layout', 'operation_table',
                                     'action_role_table'], ['action_tokens'], [
            _node('GatherActionComponents', ['objects', 'action_layout', 'operation_table'],
                  ['components'], module_path='action_head.objects,crystal_head.tools,'
                                             'crystal_head.roles,crystal_head.coordinate',
                  unique_parameters=_count(head.objects, crystal_head.tools, crystal_head.roles,
                                           crystal_head.coordinate),
                  note='Read operation and ordered source/target/selected object content from '
                       'the preceding Scene. Crystal choose_option uses operation plus tool, '
                       'x and y embeddings with distinct roles from crystal_head. Finish is '
                       'grammar, not an object or a history token.'),
            _linear('InputProjection', encoder.input, ['components'], ['action_fields'],
                    'action_encoder.input'),
            _node('RoleOrderCount', ['action_fields', 'action_layout', 'action_role_table'],
                  ['ordered_fields'], module_path='action_encoder.roles',
                  note='Role embedding plus fixed sinusoidal position and count encoding. '
                       'No learned position table or fixed choice-count ceiling.'),
            _node('BidirectionalAction', ['ordered_fields'], ['pooled'],
                  module_path='action_encoder.layers', dimension=128, heads=4,
                  unique_layers=len(encoder.layers), unique_parameters=_count(encoder.layers,
                                                                            encoder.norm),
                  note='Two self-attention/SwiGLU layers; pad by length bucket, normalize, '
                       'then average valid components. Preserve submission order and count.'),
            _linear('OutputProjection', encoder.output, ['pooled'], ['action_tokens'],
                    'action_encoder.output'),
        ], parameters=_count(head.objects, encoder, crystal_head.tools, crystal_head.roles,
                             crystal_head.coordinate)),
        _function('HistoryAssembly', ['summary_tokens', 'action_tokens'],
                  ['trace_inputs', 'padding'], [
            _routing('HistoryRouting', ['history_layout', 'padding'],
                     'Current Scene with previous complete Action from its original Scene; -1 marks padding.'),
            _node('RightShiftActions', ['action_tokens', 'history_layout'], ['previous_actions'],
                  module_path='start_action', unique_parameters=model.start_action.numel(),
                  note='Resolve each complete Action in its original Scene; right shift within '
                       'each trajectory, using a learned start vector for the first decision.'),
            _node('ConcatenateDecision', ['summary_tokens', 'previous_actions'], ['decision_features'],
                  note='One input per nonterminal decision; the current action label is excluded.'),
            _linear('DecisionFusion', model.decision_fusion, ['decision_features'], ['trace_inputs'],
                    'decision_fusion')],
                  parameters=_count(model.decision_fusion) + model.start_action.numel()),
        _function('Trace', ['trace_inputs', 'padding'], ['hidden'], [
            _routing('QueryIndex', ['query_layout'],
                     'Trajectory, preceding prediction position and owning scene. '
                     'Also supplies every valid nonterminal decision value position. '
                     'Action query records match ConditionalAction; not learned summary queries.'),
            *_trace_mixing_nodes(trace),
            _node('FinalRMSNorm', ['decoded', 'padding'], ['normalized'],
                  module_path='trace.norm', unique_parameters=_count(trace.norm),
                  epsilon=trace.norm.variance_epsilon,
                  note='Once after all shared passes; clear padded output rows.'),
            _node('GatherPredictionPositions', ['normalized', 'query_layout'], ['hidden'],
                  note='Each query selects its preceding input position: never the target '
                       'action token itself. Layout also identifies its current scene.'),
        ], parameters=_count(trace), note=f'Trace width={width}; full-prefix view.'),
        _function('ConditionalAction', ['hidden', 'objects', 'prefix_layout', 'operation_table',
                                        'query_role_table'], ['operation_logits', 'object_logits'], [
            _routing('QueryIndex', ['query_layout'],
                     'Query-owning current Scene and supplied complete-action prefix roles.'),
            *([_linear('ContextProjection', head.context, ['hidden'], ['action_context'],
                       'action_head.context')] if isinstance(head.context, nn.Linear) else []),
            _linear('ObjectProjection', head.objects, ['objects'], ['object_values'],
                    'action_head.objects'),
            _node('CurrentSceneRead', [action_context, 'object_values', 'prefix_layout', 'query_layout',
                                       'operation_table', 'query_role_table'], ['queries'],
                  module_path='action_head', dimension=action_width, heads=head.read.num_heads,
                  unique_parameters=_count(head.read, head.read_norm, head.ffn_norm, head.ffn,
                                           head.condition),
                  note='Shared role query: multihead cross-attention over all valid current '
                       'Scene objects plus residual SwiGLU. After each ordinary prefix choice, '
                       'concatenate query and selected operation/object for shared SwiGLU update. '
                       'No Scene/Trace rerun. Multi-select computes object/stop scores once, '
                       'then grammar masks selected objects and enforces min/max/cancel.'),
            _node('CrystalToolXY', ['queries', 'prefix_layout'], ['crystal_coordinate_scores'],
                  module_path='crystal_head', tools=crystal_head.tools.num_embeddings,
                  stages=3, unique_parameters=_count(crystal_head),
                  note='Only exact crystal choose_option: tool -> integer x -> integer y, '
                       'each normalized over the legal conditional subset. Learned tool/role '
                       'tables and one shared numeric coordinate MLP; query advances after '
                       'each selected component. Logical output uses existing command references.'),
            _node('CandidateMatch', ['queries', 'object_values', 'operation_table',
                                    'crystal_coordinate_scores'],
                  ['operation_logits', 'object_logits'],
                  module_path='action_head.score_query,action_head.score_key',
                  scale=action_width ** -0.5,
                  unique_parameters=_count(head.score_query, head.score_key),
                  note='Shared matching for operation embeddings and current Scene objects. '
                       'Independent projections from attention K/V; native grammar defines '
                       'legal candidates and forced probabilities, before action log-prob sum. '
                       'Crystal click candidates use the conditional tool/x/y path instead; '
                       'public score materialization is optional, training reduces bucket rows.'),
        ], parameters=_count(head, crystal_head)),
    ]
    graph: _Record = {
        'name': 'Overview', 'doc_string': _NOTICE,
        'input': [
            _value('category_ids', ['S', 'E', 'C'], 7, 'Categorical field IDs; grouped by kind.'),
            _value('numeric_fields', ['S', 'E', 'N', 'F'], note='Packed semantic numeric fields.'),
            _value('block_status', ['S', headers], 7),
            _value('entity_valid', ['S', 'E'], 9),
            _value('relations', ['R', 4], 7, 'Scene, source entity, relation type, target entity.'),
            _value('action_layout', ['A', 4], 7, 'Supplied demonstration: kind (symbol/object), '
                   'owning scene, operation/object index, role and submission order.'),
            _value('prefix_layout', ['Q', 'P'], 7, 'Ordinary prefix or fixed multi-select query.'),
        ],
        'node': [
            _node('FieldTables', [], ['field_tables'],
                  **_embeddings(('scene.fields.category_embeddings', scene.fields.category_embeddings),
                                ('scene.fields.number_embedding', scene.fields.number_embedding)),
                  note='Parameter bundle: shared identity, category, numeric bucket/status tables. '
                       'Each distinct table is counted once; projections are not embeddings. '
                       'This schematic source references weights, not an executed operation.'),
            _node('BlockTables', [], ['block_tables'],
                  **_embeddings(('scene.block_types', scene.block_types),
                                ('scene.block_states', scene.block_states)),
                  note='Parameter bundle: block type and block availability-state tables.'),
            _node('SummaryQueries', [], ['summary_queries'],
                  **_embeddings(learned=scene.summary_queries),
                  shape=f'{k} x {d}',
                  note='Actual scene.summary_queries Parameter, broadcast across scenes before '
                       'Scene attention. Learned initial summary tokens, not routing indices.'),
            _node('SubjectTables', [], ['subject_tables'],
                  **_embeddings(('scene.subject_relations', scene.subject_relations)),
                  note='Candidate membership and semantic content-count/map-coordinate/count '
                       'lookup tables; typed content and destination projections are not embeddings.'),
            _node('OperationTable', [], ['operation_table'],
                  **_embeddings(('action_head.operations', head.operations)),
                  shape=f'{head.operations.num_embeddings} x {action_width}',
                  note='Shared operation candidate and complete-action input embeddings.'),
            _node('ActionRoles', [], ['action_role_table'],
                  **_embeddings(('action_encoder.roles', encoder.roles)),
                  shape=f'{encoder.roles.num_embeddings} x {encoder.roles.embedding_dim}',
                  note='Semantic component roles within the complete-action encoder.'),
            _node('QueryRoles', [], ['query_role_table'],
                  **_embeddings(('action_head.roles', head.roles)),
                  shape=f'{head.roles.num_embeddings} x {action_width}',
                  note='Shared ordinary query role embeddings; not within-action positions.'),
            _node('Scene', scene_inputs, ['summaries', 'objects'], call=True,
                  dimension=d, heads=scene.heads, layers=len(scene.interaction.layers),
                  loops=scene.loops, unique_parameters=_count(scene, crystal)),
            _node('SummaryConcat', ['summaries'], ['summary_tokens'], call=True,
                  summary_tokens=k, dimension=width, unique_parameters=_count(model.scene_to_trace)),
            _node('CompleteAction', ['objects', 'action_layout', 'operation_table',
                                     'action_role_table'], ['action_tokens'], call=True,
                  dimension=128, layers=len(encoder.layers), heads=4,
                  unique_parameters=_count(head.objects, encoder, crystal_head.tools,
                                           crystal_head.roles, crystal_head.coordinate)),
            _node('HistoryAssembly', ['summary_tokens', 'action_tokens'],
                  ['trace_inputs', 'padding'], call=True),
            _node('Trace', ['trace_inputs', 'padding'], ['hidden'], call=True,
                  dimension=width, heads=trace.config.num_attention_heads,
                  layers=len(trace.layers), loops=trace.loops, unique_parameters=_count(trace)),
            _node('ConditionalAction', ['hidden', 'objects', 'prefix_layout', 'operation_table',
                                        'query_role_table'], ['operation_logits', 'object_logits'],
                  call=True, input_dimension=width, dimension=action_width,
                  unique_parameters=_count(head, crystal_head)),
        ],
        'value_info': [_value(name, shape, dtype) for name, shape, dtype in shapes],
        'output': [_value('operation_logits', ['Q', head.operations.num_embeddings]),
                   _value('object_logits', ['Q', 'O'], note='Only query-scene valid rows count.')],
    }
    value_head = model.value_head
    trace_function = next(function for function in functions if function['name'] == 'Trace')
    trace_function['output'] = ['hidden', 'value_hidden']
    trace_nodes = trace_function['node']
    assert isinstance(trace_nodes, list)
    trace_nodes[-1]['output'] = ['hidden', 'value_hidden']
    trace_nodes[-1]['doc_string'] = (
        'Read decision contexts for action queries and each nonterminal decision '
        'for V supervision. Terminal evidence '
        'provides labels only; it has no model position.')
    value_outputs = ['remaining_returns']
    functions.append(_function('SharedValue', ['value_hidden'], value_outputs, [
        *([_linear('InputProjection', value_head.input, ['value_hidden'], ['value_features'],
                   'value_head.input')] if isinstance(value_head.input, nn.Linear) else []),
        _node('SwiGLUScalarReturn', [value_input], ['remaining_returns'], module_path='value_head',
              dimension=value_width, outputs_per_position=1,
              unique_parameters=_count(value_head.hidden, value_head.output),
              note='Pre-action scalar V once per decision. Configured regression on observed '
                   'terminal trajectories; no sigmoid or independent Q supervision.')],
        parameters=_count(value_head)))
    graph_nodes = graph['node']
    assert isinstance(graph_nodes, list)
    next(node for node in graph_nodes if node['op_type'] == 'Trace')['output'] = [
        'hidden', 'value_hidden']
    graph_nodes.append(_node('SharedValue', ['value_hidden'], value_outputs, call=True,
                             input_dimension=width, dimension=value_width,
                             unique_parameters=_count(value_head)))
    graph_outputs = graph['output']
    assert isinstance(graph_outputs, list)
    graph_outputs.append(_value('remaining_returns', ['V'],
                                note='Scalar remaining progress return per decision.'))
    document = {
        'ir_version': 10, 'producer_name': 'AutoSpire architecture schematic',
        'producer_version': '1', 'domain': _DOMAIN, 'doc_string': _NOTICE,
        'opset_import': _IMPORTS, 'graph': graph, 'functions': functions,
        'metadata_props': [
            {'key': 'purpose', 'value': 'Architecture schematic, not executable ONNX'},
            {'key': 'layout', 'value': 'Fixed layout / true dynamic logic abstraction'},
            {'key': 'unique_parameters', 'value': str(_count(model))},
            {'key': 'trainable_parameters', 'value': str(sum(
                p.numel() for p in model.parameters() if p.requires_grad))},
            {'key': 'dimensions', 'value': f'Scene d={d}; summaries K={k}; Trace D={width}; '
             f'Action head={action_width}; Value head={value_width}'},
            {'key': 'symbols', 'value': str(head.operations.num_embeddings)},
        ],
    }
    return document


def export_model_overview(model: SceneTracePolicy, destination: Path) -> Path:
    """Write a hierarchical Netron diagram without running or changing model."""
    if destination.is_dir() or not destination.suffix:
        path = destination / 'scene-trace-overview.onnx.json'
    elif destination.name.endswith('.onnx.json'):
        path = destination
    else:
        raise ValueError('model overview destination must be a directory or an .onnx.json file')
    document = model_overview_document(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2) + '\n', encoding='utf-8')
    return path

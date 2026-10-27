"""Identity-bound, resumable BC -> closed-return MC -> shared Flow/IQL training.

Only this module owns the training wrapper; deployment saves the standard policy.
Targets run first under no_grad, online Scene/Trace features are shared once, and
all task numerators use denominators from the complete optimizer-update group.
"""

import argparse
import hashlib
import json
import random
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import Tensor, nn

from monitoring.terminal import TrainingUI
from monitoring.tracking import TrackingRun, atomic_json
from policy.contracts import schema_fingerprint
from policy.flow_policy import DecisionFeatures, decode_flow_actions
from policy.iql import QTargetEMA, TwinQHead, TwinQPrediction, iql_losses, mc_losses
from policy.scene_trace import PolicyStep, SceneTraceConfig, SceneTracePolicy
from training.batching import plan_epoch
from training.checkpoints import atomic_save_checkpoint, save_epoch_snapshot
from training.config import effective_compile_targets, resolved_config
from training.data.cache import CachedTrajectories
from training.data.dataset import TraceDataset
from training.data.loading import load_microbatches
from training.data.transitions import CertifiedTrajectory, load_transition_sidecar
from training.memory_guard import MemoryGuard, MemoryGuardEvent, MemoryLimitExceeded
from training.model_setup import configure_model_runtime, model_config
from training.optimizers import build_optimizers, build_schedulers

WORKFLOW_VERSION = 'shared-flow-iql-training-v1'
STAGES = ('bc', 'mc', 'joint')
Q_MODULE_PATHS = (
    'policy.scene', 'policy.scene_to_trace', 'policy.trace', 'policy.action_encoder',
    'policy.decision_fusion', 'policy.crystal_encoder', 'policy.action_head.operations',
    'policy.action_head.objects', 'policy.crystal_head.tools', 'policy.crystal_head.roles',
    'policy.crystal_head.coordinate', 'policy.q_action_encoder', 'q_head',
)


class FlowIQLModel(nn.Module):
    """One trainable policy backbone, with independent complete-action twin Q."""

    def __init__(self, config: SceneTraceConfig) -> None:
        super().__init__()
        if config.action_mode != 'flow':
            raise ValueError('Flow/IQL requires a Flow policy')
        self.policy = SceneTracePolicy(config)
        self.q_head = TwinQHead(config.trace_dimension, config.trace_dimension,
                               hidden_dimension=config.effective_value_head_dimension)

    def features(self, batch: Sequence[tuple[PolicyStep, ...]]) -> DecisionFeatures:
        return self.policy.decision_features(self.policy.encode(batch))

    def predict_q(self, features: DecisionFeatures) -> TwinQPrediction:
        result: TwinQPrediction = self.q_head(features.states, self.policy.encode_current_actions(features))
        return result

    def set_stage(self, stage: str) -> None:
        self.requires_grad_(stage != 'mc')
        if stage == 'mc':
            self.q_head.requires_grad_(True)
            self.policy.value_head.requires_grad_(True)
            assert self.policy.q_action_encoder is not None
            self.policy.q_action_encoder.requires_grad_(True)
        elif stage == 'bc':
            self.q_head.requires_grad_(False)
            self.policy.value_head.requires_grad_(False)
            assert self.policy.q_action_encoder is not None
            self.policy.q_action_encoder.requires_grad_(False)
        elif stage != 'joint':
            raise ValueError('unknown Flow/IQL stage')
        self.train()


def make_target(model: FlowIQLModel, args: argparse.Namespace) -> QTargetEMA[FlowIQLModel]:
    ema = QTargetEMA(model, factory=lambda: FlowIQLModel(model.policy.policy_config),
                     module_paths=Q_MODULE_PATHS, parameter_names=('policy.start_action',),
                     rate=args.iql_ema_rate)
    runtime = argparse.Namespace(**vars(args))
    # The target has no Flow head. Compile only its Scene/history/Q-action paths,
    # never a query closure attached to the online policy or a removed readout.
    runtime.compile_targets = [name for name in effective_compile_targets(args) if name != 'query_head']
    runtime.compile_query_head = False
    configure_model_runtime(ema.target.policy, runtime)
    return ema


@dataclass(frozen=True)
class BoundData:
    certificates: tuple[CertifiedTrajectory, ...]
    sidecar_identity: str
    lengths: dict[int, int]


def bind_data(args: argparse.Namespace, inputs: TraceDataset, *,
              run_hashes: Sequence[str] | None = None) -> BoundData:
    path = Path(args.transition_sidecar)
    certificates = load_transition_sidecar(path, dataset_fingerprint=inputs.fingerprint)
    if run_hashes is None:
        if not isinstance(inputs.trajectories, CachedTrajectories):
            raise ValueError('Flow/IQL requires explicit source identities for uncached trajectories')
        run_hashes = tuple(entry.run_hash for entry in inputs.trajectories.entries)
    if len(run_hashes) != len(inputs.trajectories) or len(set(run_hashes)) != len(run_hashes):
        raise ValueError('transition source mapping differs from dataset')
    missing = set(run_hashes) - certificates.keys()
    if missing:
        raise ValueError(f'transition sidecar is missing {len(missing)} required sources')
    bound = tuple(certificates[run_hash] for run_hash in run_hashes)
    lengths = {index: len(certificate.transitions) for index, certificate in enumerate(bound)}
    if inputs.trace_lengths is not None and any(
        inputs.trace_lengths[index] != count for index, count in lengths.items()
    ):
        raise ValueError('transition decision counts differ from prepared Trace lengths')
    if any(not 0 < count <= args.max_trace_tokens for count in lengths.values()):
        raise ValueError('invalid or oversized trajectory; history was not truncated')
    if not inputs.train or not any(bound[index].mc_returns is not None for index in inputs.train):
        raise ValueError('training sources contain no certified closed MC trajectory')
    if not any(transition.td_valid for index in inputs.train for transition in bound[index].transitions):
        raise ValueError('training sources contain no certified TD transitions')
    return BoundData(bound, hashlib.sha256(path.read_bytes()).hexdigest(), lengths)


def preflight(args: argparse.Namespace, inputs: TraceDataset, data: BoundData) -> dict[str, object]:
    model_config(args, inputs.vocabulary)  # Validate structure without allocating a model.
    return dict(workflow=WORKFLOW_VERSION, dataset=inputs.fingerprint, sidecar=data.sidecar_identity,
                train_trajectories=len(inputs.train), dev_trajectories=len(inputs.validation),
                bc_decisions=sum(data.lengths[index] for index in inputs.train),
                td_decisions=sum(t.td_valid for index in inputs.train
                                 for t in data.certificates[index].transitions),
                mc_trajectories=sum(data.certificates[index].mc_returns is not None
                                    for index in inputs.train),
                stages=dict(bc=args.bc_epochs, mc=args.mc_epochs, joint=args.joint_epochs),
                smoke=bool(args.smoke))


def dry_run(args: argparse.Namespace, ui: TrainingUI) -> int:
    """Read prepared metadata without scanning/rewriting trajectory array blobs."""
    from training.data.splitting import partition_manifest, partition_runs
    from training.preprocessing.loading import load_dataset_metadata

    prepared = load_dataset_metadata(args.dataset)
    rows, entries = prepared.rows, prepared.entries
    vocabulary, fingerprint = prepared.vocabulary, prepared.fingerprint
    if args.catalog:
        catalog = json.loads(Path(args.catalog).read_text())
        if vocabulary.with_catalog(catalog).fingerprint() != vocabulary.fingerprint():
            raise ValueError('prepared catalog differs from configured vocabulary')
    train_indices, dev_indices = partition_runs(rows, validation_fraction=args.validation_fraction,
                                               seed=args.split_seed)
    inputs = TraceDataset(CachedTrajectories(args.dataset, entries), train_indices, dev_indices,
                          vocabulary, fingerprint, partition=partition_manifest(
                              rows, train_indices, dev_indices,
                              validation_fraction=args.validation_fraction, seed=args.split_seed))
    model_config(args, vocabulary)
    if Path(args.transition_sidecar).exists():
        summary = preflight(args, inputs, bind_data(args, inputs))
        summary['needs_transition_preparation'] = False
    else:
        summary = dict(workflow=WORKFLOW_VERSION, dataset=fingerprint,
                       train_trajectories=len(train_indices), dev_trajectories=len(dev_indices),
                       needs_transition_preparation=True, certified_td_decisions=None,
                       certified_mc_trajectories=None,
                       planned_stages=['transition_certification', 'bc', 'mc', 'joint', 'export', 'evaluation'],
                       note='TD/MC counts remain unknown until the normal entry point certifies transitions')
    ui.log(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _validate_batch(batch: Sequence[tuple[PolicyStep, ...]],
                    certificates: Sequence[CertifiedTrajectory]) -> None:
    for steps, certificate in zip(batch, certificates, strict=True):
        decisions = [step for step in steps if not step.space.terminal]
        if (len(decisions) != len(certificate.transitions)
                or any(step.action != transition.action for step, transition in
                       zip(decisions, certificate.transitions, strict=True))):
            raise ValueError(f'complete-action transition binding differs: {certificate.run_hash}')


def update(
    model: FlowIQLModel, optimizers: Sequence[torch.optim.Optimizer],
    batches: Sequence[tuple[list[tuple[PolicyStep, ...]], tuple[CertifiedTrajectory, ...]]], *,
    stage: str, args: argparse.Namespace, generator: torch.Generator,
    ema: QTargetEMA[FlowIQLModel] | None,
) -> dict[str, float]:
    """One online update over a bounded group, with independent task denominators."""
    counts = dict(flow=0, q=0, v=0)
    for batch, certificates in batches:
        _validate_batch(batch, certificates)
        counts['flow'] += sum(len(c.transitions) for c in certificates)
        value_count = (sum(c.mc_returns is not None for c in certificates) if stage == 'mc' else
                       sum(t.td_valid for c in certificates for t in c.transitions))
        counts['q'] += value_count
        counts['v'] += value_count
    for optimizer in optimizers:
        optimizer.zero_grad(set_to_none=True)
    totals: dict[str, Tensor] = {}
    group_counts: dict[str, int] = {}

    def accumulate(name: str, value: Tensor) -> None:
        totals[name] = totals.get(name, value.new_zeros(())) + value.detach()

    for batch, certificates in batches:
        target_q: TwinQPrediction | None = None
        with torch.autocast(model.policy.device.type, dtype=torch.bfloat16,
                            enabled=args.precision == 'bf16'):
            if stage == 'joint':
                if ema is None:
                    raise ValueError('joint IQL requires a synchronized Q target')
                # Release the complete target forward before constructing any
                # online graph. Only detached Q labels survive this scope.
                with torch.no_grad():
                    target_features = ema.target.features(batch)
                    target_q = ema.target.predict_q(target_features)
                    del target_features
            features = model.features(batch)
            weights: Tensor | None = None
            loss: Tensor | None = None
            if stage != 'bc':
                q = model.predict_q(features)
                minimum = q.minimum.detach().float()
                values: Tensor = model.policy.value_head(features.states).float()
                if not bool(torch.isfinite(torch.stack((q.q1.float(), q.q2.float(), values))).all()):
                    raise ValueError('nonfinite online Q/V predictions')
                transitions = [t for certificate in certificates for t in certificate.transitions]
                device = values.device
                if stage == 'mc':
                    returns = [value for certificate in certificates
                               for value in (certificate.mc_returns or (0.,) * len(certificate.transitions))]
                    valid = [certificate.mc_returns is not None for certificate in certificates
                             for _ in certificate.transitions]
                    lengths = [len(certificate.transitions) for certificate in certificates
                               for _ in certificate.transitions]
                    mc = mc_losses(q.q1, q.q2, values, values.new_tensor(returns),
                                   valid=torch.tensor(valid, dtype=torch.bool, device=device),
                                   trajectory_lengths=torch.tensor(lengths, device=device))
                    q_term, v_term = mc.q, mc.v
                else:
                    assert target_q is not None
                    next_positions: list[int] = []
                    offset = 0
                    for certificate in certificates:
                        next_positions.extend(offset + (t.next_index or 0) for t in certificate.transitions)
                        offset += len(certificate.transitions)
                    iql = iql_losses(
                        q.q1, q.q2, values,
                        rewards=values.new_tensor([t.reward if t.reward is not None else 0. for t in transitions]),
                        next_values=values.detach()[torch.tensor(next_positions, device=device)],
                        target_q1=target_q.q1, target_q2=target_q.q2,
                        td_valid=torch.tensor([t.td_valid for t in transitions], device=device),
                        terminated=torch.tensor([t.terminated for t in transitions], device=device),
                        has_successor=torch.tensor([t.next_index is not None for t in transitions], device=device),
                        tau=args.iql_tau, gamma=args.iql_gamma,
                        temperature=args.advantage_temperature,
                        advantage_min=args.advantage_min_weight, advantage_max=args.advantage_max_weight,
                    )
                    q_term, v_term = iql.q, iql.v
                    weights = iql.advantage_weights
                    accumulate('weight_sum', weights.sum())
                    accumulate('unit_weight_fallback', (~iql.valid).sum())
                    residual = minimum[iql.valid] - iql.td_targets[iql.valid]
                    accumulate('td_squared_sum', residual.square().sum())
                    accumulate('td_signed_sum', residual.sum())
                loss = (args.q_loss_weight * q_term.mean(counts['q'])
                        + args.value_loss_weight * v_term.mean(counts['v']))
                accumulate('q_sum', q_term.loss_sum)
                accumulate('v_sum', v_term.loss_sum)
                # Scale/drift diagnostics use pre-update values, including rows
                # lacking anchors; a small residual alone is not policy evidence.
                scenes = features.memory.scene_types
                flat = 0
                groups: dict[str, list[int]] = {}
                for certificate in certificates:
                    for transition in certificate.transitions:
                        scene = scenes[features.scenes[flat]] if scenes is not None else 'unknown'
                        length = len(transition.action)
                        reload = certificate.metadata.get('source_reload', 'unknown')
                        for group in (f'scene/{scene}', f'length/{length}', f'reload/{reload}'):
                            groups.setdefault(group, []).append(flat)
                        flat += 1
                for group, positions in groups.items():
                    group_counts[group] = group_counts.get(group, 0) + len(positions)
                    indices = torch.tensor(positions, device=device)
                    accumulate(f'scale/{group}/q', minimum[indices].sum())
                    accumulate(f'scale/{group}/v', values[indices].sum())
            if stage != 'mc':
                flow = model.policy.flow_supervision(features, action_weights=weights, generator=generator)
                flow_loss = args.flow_loss_weight * flow.loss_sum / counts['flow']
                loss = flow_loss if loss is None else loss + flow_loss
                accumulate('flow_sum', flow.loss_sum)
                accumulate('unweighted_flow_sum', flow.unweighted_loss_sum)
                accumulate('slots', features.states.new_tensor(flow.slot_count))
            assert loss is not None
        if not bool(torch.isfinite(loss)):
            raise ValueError('nonfinite combined Flow/IQL loss')
        torch.autograd.backward(loss)
        del features, loss
    parameters = [p for p in model.parameters() if p.requires_grad]
    shared = [p.grad.detach().float().norm() for name, p in model.policy.named_parameters()
              if p.grad is not None and not name.startswith(('flow_head.', 'value_head.', 'q_action_encoder.'))]
    shared_norm = torch.stack(shared).norm() if shared else torch.zeros(())
    norm = nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
    for optimizer in optimizers:
        optimizer.step()
    if stage == 'joint':
        assert ema is not None
        ema.update(model, optimizer_step_succeeded=True)
    names = list(totals)
    numbers = torch.stack([totals[name].float() for name in names]).cpu().tolist() if names else []
    details = dict(zip(names, numbers, strict=True))
    details.update(flow_count=float(counts['flow']) if stage != 'mc' else 0.,
                   q_count=float(counts['q']) if stage != 'bc' else 0.,
                   v_count=float(counts['v']) if stage != 'bc' else 0.,
                   grad_norm=float(norm), shared_grad_norm=float(shared_norm))
    for name in ('q', 'v'):
        details[name + '_loss'] = details.get(name + '_sum', 0.) / max(details[name + '_count'], 1.)
    for name in ('flow', 'unweighted_flow'):
        details[name + '_loss'] = details.get(name + '_sum', 0.) / max(details['flow_count'], 1.)
    if stage == 'joint':
        details['td_rmse'] = (details['td_squared_sum'] / max(details['q_count'], 1.)) ** .5
        details['td_bias'] = details['td_signed_sum'] / max(details['q_count'], 1.)
    for group, count in group_counts.items():
        for name in ('q', 'v'):
            details[f'scale/{group}/{name}'] /= count
    return details


@torch.no_grad()
def evaluate(model: FlowIQLModel, args: argparse.Namespace, inputs: TraceDataset,
             data: BoundData, *, check_memory: Callable[[str], None] | None = None) -> dict[str, object]:
    """All dev endpoint losses/scales and bounded full-action decoding.

    Histories are demonstrations; the current complete action is generated
    without its label. A private CPU stream fixes noise across evaluations and
    leaves training CPU/device/Flow random streams unchanged.
    """
    generator = torch.Generator().manual_seed(args.seed + 1000000)
    was_training = model.training
    groups: dict[str, dict[str, float]] = {}
    decoded_count = 0
    model.eval()
    try:
        for index in inputs.validation:
            if check_memory is not None:
                check_memory('before_development_trajectory')
            certificate = data.certificates[index]
            batch = [inputs.trajectories[index]]
            _validate_batch(batch, (certificate,))
            with torch.autocast(model.policy.device.type, dtype=torch.bfloat16,
                                enabled=args.precision == 'bf16'):
                features = model.features(batch)
                flow = model.policy.flow_supervision(features, generator=generator)
                q = model.predict_q(features)
                values: Tensor = model.policy.value_head(features.states).float()
                count = max(0, min(len(features.locations), args.eval_action_limit - decoded_count))
                decoded = decode_flow_actions(
                    model.policy, features.memory, features.scenes[:count], features.states[:count],
                    sample=False, generators=[generator] * count) if count else None
            numbers = torch.stack((flow.per_action_loss.float(), q.minimum.float(), values)).cpu()
            if not bool(torch.isfinite(numbers).all()):
                raise ValueError('nonfinite development Flow/Q/V values')
            losses, qs, vs = numbers.tolist()
            scene_types = features.memory.scene_types
            for position, transition in enumerate(certificate.transitions):
                scene = scene_types[features.scenes[position]] if scene_types is not None else 'unknown'
                labels = ('all', f'scene/{scene}', f'length/{len(transition.action)}',
                          f'reload/{certificate.metadata.get("source_reload", "unknown")}')
                for label in labels:
                    row = groups.setdefault(label, dict(count=0., flow_sum=0., q_sum=0., v_sum=0.,
                        decoded=0., correct=0., fallback=0., td_count=0., td_sum=0., td_squared_sum=0.))
                    row['count'] += 1
                    row['flow_sum'] += losses[position]
                    row['q_sum'] += qs[position]
                    row['v_sum'] += vs[position]
                    if transition.td_valid:
                        assert transition.reward is not None
                        bootstrap = (0. if transition.terminated else
                                     vs[transition.next_index] if transition.next_index is not None else None)
                        if bootstrap is None:
                            raise ValueError('qualified development transition lacks a successor')
                        residual = qs[position] - transition.reward - args.iql_gamma * bootstrap
                        row['td_count'] += 1
                        row['td_sum'] += residual
                        row['td_squared_sum'] += residual * residual
                    if decoded is not None and position < count:
                        row['decoded'] += 1
                        row['correct'] += decoded.actions[position] == transition.action
                        row['fallback'] += decoded.fallbacks[position]
            decoded_count += count
            # No device outputs or trajectory batch remain live when reclaiming.
            del features, flow, q, values, numbers, decoded, batch
            if check_memory is not None:
                check_memory('after_development_trajectory')
        result = {}
        for label, row in groups.items():
            result[label] = dict(decisions=int(row['count']),
                unweighted_flow_loss=row['flow_sum'] / row['count'],
                q_mean=row['q_sum'] / row['count'], v_mean=row['v_sum'] / row['count'],
                decoded_actions=int(row['decoded']), correct_actions=int(row['correct']),
                complete_action_match=(row['correct'] / row['decoded'] if row['decoded'] else None),
                fallback_count=int(row['fallback']), td_count=int(row['td_count']),
                td_rmse=((row['td_squared_sum'] / row['td_count']) ** .5 if row['td_count'] else None),
                td_bias=(row['td_sum'] / row['td_count'] if row['td_count'] else None))
        return dict(groups=result, decoded_action_limit=args.eval_action_limit,
                    conditioning='demonstrated history; generated complete current action')
    finally:
        model.train(was_training)


@dataclass
class Progress:
    stage_index: int = 0
    epoch: int = 0
    update_index: int = 0
    global_updates: int = 0
    completed_stages: list[str] = field(default_factory=list)
    history: list[dict[str, object]] = field(default_factory=list)
    validations: list[dict[str, object]] = field(default_factory=list)
    phase: str = 'training'

    @property
    def stage(self) -> str:
        return STAGES[self.stage_index] if self.stage_index < len(STAGES) else 'complete'


def _mapping(value: object) -> dict[str, object]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError('invalid workflow checkpoint mapping')
    return {key: item for key, item in value.items()}


def _integer(value: object) -> int:
    if type(value) is not int or not isinstance(value, int) or value < 0:
        raise ValueError('invalid workflow checkpoint position')
    return value


def _restore_rng(state: Mapping[str, object], device: str, generator: torch.Generator) -> None:
    rng, flow = state['rng'], state['flow_rng']
    if not isinstance(rng, Tensor) or not isinstance(flow, Tensor):
        raise ValueError('invalid workflow RNG checkpoint')
    torch.set_rng_state(rng)
    generator.set_state(flow)
    python_rng = state['python_rng']
    if not isinstance(python_rng, tuple):
        raise ValueError('invalid workflow Python RNG checkpoint')
    random.setstate(python_rng)
    if device == 'mps':
        device_rng = state['device_rng']
        if not isinstance(device_rng, Tensor):
            raise ValueError('invalid MPS RNG checkpoint')
        torch.mps.set_rng_state(device_rng)
    elif device == 'cuda':
        device_rng = state['device_rng']
        if not isinstance(device_rng, list) or any(not isinstance(item, Tensor) for item in device_rng):
            raise ValueError('invalid CUDA RNG checkpoint')
        torch.cuda.set_rng_state_all(device_rng)


def _signature(args: argparse.Namespace, inputs: TraceDataset, data: BoundData,
               cohort: tuple[int, ...]) -> dict[str, object]:
    configuration = resolved_config(args)
    return dict(workflow=WORKFLOW_VERSION, model=model_config(args, inputs.vocabulary).to_dict(),
                dataset=inputs.fingerprint, sidecar=data.sidecar_identity,
                train=cohort, dev=inputs.validation, split=inputs.partition, schema=schema_fingerprint(),
                training=configuration['training'], optimizer=configuration['optimizer'],
                lr_schedule=configuration['lr_schedule'], precision=args.precision,
                evaluation=configuration['evaluation'],
                device=args.device, smoke=bool(args.smoke))


def _configured_memory_guard(args: argparse.Namespace) -> MemoryGuard:
    return MemoryGuard(soft_gib=args.memory_guard_soft_gib, hard_gib=args.memory_guard_hard_gib,
                       cleanup_cooldown_updates=args.memory_guard_cleanup_cooldown_updates,
                       device=args.device)


def _memory_guard_log(ui: TrainingUI, message: str) -> None:
    try:
        ui.log(message)
    except OSError:
        # Console/status storage may also be unavailable; protection takes priority.
        pass


def _record_memory_event(event: MemoryGuardEvent, output: Path, ui: TrainingUI) -> None:
    record = json.dumps(event.to_dict(), ensure_ascii=False)
    _memory_guard_log(ui, 'Memory guard: ' + record)
    try:
        output.mkdir(parents=True, exist_ok=True)
        with (output / 'memory-guard.jsonl').open('a') as stream:
            stream.write(record + '\n')
    except OSError as error:
        # Event logging is best effort; hard-stop checkpoint failures still propagate.
        _memory_guard_log(ui, f'Memory guard event log unavailable: {error}')


def train(args: argparse.Namespace, inputs: TraceDataset, ui: TrainingUI, *,
          run_hashes: Sequence[str] | None = None, stop_after_updates: int | None = None,
          memory_guard: MemoryGuard | None = None) -> int:
    """Run one identity-bound workflow; optional bounded stops save update boundaries."""
    if stop_after_updates is not None and stop_after_updates < 1:
        raise ValueError('bounded update limit must be positive')
    if not Path(args.transition_sidecar).exists() and not args.dry_run:
        from training.data.transition_export import export_prepared_transitions

        ui.stage('导出并认证原生转移 sidecar')
        export_prepared_transitions(args.dataset, Path(args.transition_sidecar))
    data = bind_data(args, inputs, run_hashes=run_hashes)
    summary = preflight(args, inputs, data)
    if args.dry_run:
        ui.log(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    cohort = inputs.train
    if args.smoke:
        closed = next(index for index in cohort if data.certificates[index].mc_returns is not None)
        cohort = tuple(dict.fromkeys((closed, *cohort)))[:2]
    epochs = (1, 1, 1) if args.smoke else (args.bc_epochs, args.mc_epochs, args.joint_epochs)
    output = args.output / 'smoke' if args.smoke else args.output
    checkpoint = output / 'checkpoints' / 'flow-iql-latest.pt'
    signature = _signature(args, inputs, data, cohort)
    state: dict[str, object] | None = None
    if args.resume:
        state = _mapping(torch.load(checkpoint if args.resume == 'latest' else Path(args.resume),
                                    weights_only=True, map_location='cpu'))
        if state.get('version') != WORKFLOW_VERSION or state.get('signature') != signature:
            raise ValueError('incompatible Flow/IQL checkpoint or changed data/configuration')
        if state.get('phase') == 'complete':
            if state.get('stage') != 'complete' or state.get('completed_stages') != list(STAGES):
                raise ValueError('inconsistent completed workflow checkpoint')
            if not (output / 'model' / 'model.pt').exists():
                raise ValueError('completed workflow export is missing; restore its output directory')
            ui.log('Flow/IQL workflow already complete; use --evaluate for a separate game evaluation')
            return 0
    elif any((output / name).exists() for name in ('model', 'checkpoints', 'flow-iql-report.json')):
        raise ValueError('output already contains training artifacts; choose resume or a new output')
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed + 1)
    model = FlowIQLModel(model_config(args, inputs.vocabulary)).to(args.device)
    configure_model_runtime(model.policy, args)
    assert model.policy.flow_head is not None
    optimizers = build_optimizers(model, args, output_heads=(
        model.policy.action_head.score_query, model.policy.action_head.score_key,
        model.policy.value_head.output, model.policy.flow_head.output,
        model.q_head.q1[-1], model.q_head.q2[-1]))

    def epoch_plan(stage_index: int, epoch: int) -> tuple[tuple[tuple[int, ...], ...], ...]:
        indices = tuple(index for index in cohort if stage_index != 1
                        or data.certificates[index].mc_returns is not None)
        plan = plan_epoch(indices, data.lengths, seed=args.seed + stage_index * 10000 + epoch,
                          batch_size=args.batch_size, bucket_size=args.bucket_size,
                          batch_tokens=args.batch_tokens, accumulation_steps=args.accumulation_steps,
                          accumulation_tokens=args.accumulation_tokens)
        return plan[:1] if args.smoke else plan

    total_steps = sum(len(epoch_plan(stage_index, epoch)) for stage_index in range(3)
                      for epoch in range(epochs[stage_index]))
    schedulers = build_schedulers(optimizers, args, total_steps)
    progress = Progress()
    ema: QTargetEMA[FlowIQLModel] | None = None
    if state is not None:
        model.load_state_dict(_mapping(state['model']))
        for key, owners in (('optimizers', optimizers), ('schedulers', schedulers)):
            saved = state[key]
            if not isinstance(saved, list) or len(saved) != len(owners):
                raise ValueError('workflow optimizer/scheduler state differs')
            if key == 'optimizers':
                for optimizer, saved_state in zip(optimizers, saved, strict=True):
                    optimizer.load_state_dict(_mapping(saved_state))
            else:
                for scheduler, saved_state in zip(schedulers, saved, strict=True):
                    scheduler.load_state_dict(_mapping(saved_state))
        stage = state['stage']
        if not isinstance(stage, str) or stage not in (*STAGES, 'complete'):
            raise ValueError('invalid workflow stage')
        progress.stage_index = (*STAGES, 'complete').index(stage)
        progress.epoch = _integer(state['epoch'])
        progress.update_index = _integer(state['update_index'])
        progress.global_updates = _integer(state['global_updates'])
        completed = state['completed_stages']
        if completed != list(STAGES[:progress.stage_index]):
            raise ValueError('inconsistent completed workflow stages')
        progress.completed_stages = list(STAGES[:progress.stage_index])
        phase = state['phase']
        if phase not in ('training', 'evaluation', 'complete') or not isinstance(phase, str):
            raise ValueError('invalid workflow phase')
        progress.phase = phase
        history = state['history']
        if not isinstance(history, list):
            raise ValueError('invalid workflow metric history')
        progress.history = [_mapping(item) for item in history]
        validations = state['validations']
        if not isinstance(validations, list):
            raise ValueError('invalid workflow development metric history')
        progress.validations = [_mapping(item) for item in validations]
        if progress.stage_index >= 2:
            ema = make_target(model, args)
            ema.load_state_dict(_mapping(state['ema']))
        _restore_rng(state, args.device, generator)
        # The loaded CPU checkpoint must not keep a second parameter/optimizer copy alive.
        state = None
        del saved, saved_state
    output.mkdir(parents=True, exist_ok=True)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(output / 'run-config.json', resolved_config(args))
    atomic_json(output / 'preflight.json', summary)
    ui.configure(output=output, experiment=output.name, device=args.device,
                 parameters=sum(parameter.numel() for parameter in model.parameters()))

    def save() -> None:
        atomic_save_checkpoint(checkpoint, dict(
            version=WORKFLOW_VERSION, signature=signature, stage=progress.stage,
            epoch=progress.epoch, update_index=progress.update_index,
            global_updates=progress.global_updates, completed_stages=progress.completed_stages,
            history=progress.history, phase=progress.phase, model=model.state_dict(),
            validations=progress.validations,
            optimizers=[optimizer.state_dict() for optimizer in optimizers],
            schedulers=[scheduler.state_dict() for scheduler in schedulers],
            ema=ema.state_dict() if ema is not None else None,
            rng=torch.get_rng_state(), python_rng=random.getstate(), flow_rng=generator.get_state(),
            device_rng=(torch.mps.get_rng_state() if args.device == 'mps' else
                        torch.cuda.get_rng_state_all() if args.device == 'cuda' else None)))

    tracking = TrackingRun(output, enabled=args.trackio, project=args.trackio_project,
                           name=output.name, directory=args.trackio_directory,
                           config={'configuration': resolved_config(args), 'preflight': summary},
                           resume=bool(args.resume), warning=ui.log)
    writer = None
    if args.tensorboard:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(str(output / 'tensorboard'))
    outcome = 'failed'
    invocation_updates = 0
    guard = memory_guard if memory_guard is not None else _configured_memory_guard(args)

    def check_memory(boundary: str) -> None:
        event = guard.check(progress.global_updates, boundary=boundary)
        if event is not None:
            _record_memory_event(event, output, ui)
            tracking.log({f'memory_guard/{name}': value for name, value in event.to_dict().items()
                          if isinstance(value, (int, float))}, step=progress.global_updates)

    try:
        check_memory('startup')
        while progress.stage_index < 3:
            stage_index = progress.stage_index
            stage = progress.stage
            model.set_stage(stage)
            if progress.epoch > epochs[stage_index]:
                raise ValueError('checkpoint epoch exceeds configured stage')
            while progress.epoch < epochs[stage_index]:
                plan = epoch_plan(stage_index, progress.epoch)
                if progress.update_index > len(plan):
                    raise ValueError('checkpoint update position exceeds epoch plan')
                ui.stage(f'Flow/IQL · {stage} · epoch {progress.epoch + 1}',
                         len(plan), progress.update_index)
                for update_index in range(progress.update_index, len(plan)):
                    check_memory('before_update')
                    selected = plan[update_index]
                    with load_microbatches(inputs.trajectories, selected, workers=args.data_workers,
                                           backend=args.data_backend, prefetch_factor=args.prefetch_factor,
                                           seed=args.seed + progress.global_updates, data_jit=args.data_jit) as loaded:
                        batches = [(batch, tuple(data.certificates[index] for index in indices))
                                   for batch, indices in zip(loaded, selected, strict=True)]
                    started = time.perf_counter()
                    ui.defer_interrupt = True
                    details = update(model, optimizers, batches, stage=stage, args=args,
                                     generator=generator, ema=ema)
                    del batches, loaded
                    details['seconds'] = time.perf_counter() - started
                    for scheduler in schedulers:
                        scheduler.step()
                    progress.global_updates += 1
                    invocation_updates += 1
                    progress.update_index = update_index + 1
                    progress.history.append(dict(stage=stage, epoch=progress.epoch,
                                                 update=progress.global_updates, **details))
                    tracking.log({f'{stage}/{name}': value for name, value in details.items()},
                                 step=progress.global_updates)
                    if writer is not None:
                        for name, value in details.items():
                            writer.add_scalar(f'{stage}/{name}', value, progress.global_updates)
                    ui.summary({'阶段': stage, '更新步': progress.global_updates,
                                'Flow endpoint loss': details['flow_loss'],
                                'Q loss': details['q_loss'], 'V loss': details['v_loss']})
                    ui.update(completed=progress.update_index)
                    check_memory('after_update')
                    stop = ui.stop_requested or (stop_after_updates is not None
                                                  and invocation_updates >= stop_after_updates)
                    if stop or (args.checkpoint_every_steps and
                                progress.global_updates % args.checkpoint_every_steps == 0):
                        save()
                    ui.defer_interrupt = False
                    if stop:
                        outcome = 'interrupted'
                        return 130
                progress.epoch += 1
                progress.update_index = 0
                if args.checkpoint_every_epoch:
                    save()
                    save_epoch_snapshot(checkpoint, sum(epochs[:stage_index]) + progress.epoch,
                                        keep_last=args.checkpoint_keep_last)
            if inputs.validation:
                ui.stage(f'开发验证 · {stage}')
                check_memory('before_development')
                validation = evaluate(model, args, inputs, data, check_memory=check_memory)
                progress.validations.append(dict(stage=stage, **validation))
                atomic_json(output / f'{stage}-development.json', validation)
                for group, metrics in _mapping(validation['groups']).items():
                    tracking.log({f'development/{stage}/{group}/{name}': value
                                  for name, value in _mapping(metrics).items()
                                  if isinstance(value, (float, int))}, step=progress.global_updates)
            progress.completed_stages.append(stage)
            if stage == 'mc':
                ema = make_target(model, args)
            progress.stage_index += 1
            progress.epoch = progress.update_index = 0
            save()
            model.policy.save_pretrained(output / 'stages' / stage)
            check_memory('after_stage')
        # Export is independently loadable without wrapper/Q state. Evaluation
        # resumes its frozen seed journal; it never restarts completed training.
        model.policy.save_pretrained(output / 'model')
        needs_evaluation = progress.phase != 'complete'
        progress.phase = 'evaluation'
        save()
        if needs_evaluation and args.eval_enabled and not args.smoke:
            from training.game_evaluation import prepare_engine, run_games

            check_memory('before_game_evaluation')
            if guard.hard_bytes:
                _memory_guard_log(ui, 'Memory guard samples the main process at game evaluation '
                                  'entry and persisted progress; in-game peaks and worker process '
                                  'memory are outside these checks')
            engine_identity = prepare_engine(args)
            result = run_games(args, model.policy, ui, epoch=sum(epochs),
                               engine_identity=engine_identity, global_step=progress.global_updates,
                               on_progress=lambda _report, _ascension:
                                   check_memory('game_evaluation_progress'))
            atomic_json(output / 'flow-iql-evaluation.json', result)
        atomic_json(output / 'flow-iql-report.json', dict(
            workflow=WORKFLOW_VERSION, completed_stages=progress.completed_stages,
            global_updates=progress.global_updates, updates=progress.history,
            development=progress.validations,
            limitations=['Shared-backbone Flow/IQL is a project adaptation, not an exact paper reproduction',
                         'Low TD residual and demonstration accuracy do not establish autonomous game quality']))
        progress.phase = 'complete'
        save()
        ui.stage('Flow/IQL 完成')
        outcome = 'completed'
        return 0
    except MemoryLimitExceeded as error:
        save()
        _record_memory_event(error.event, output, ui)
        _memory_guard_log(ui, f'{error}; saved latest checkpoint, '
                             'resume after adjusting memory usage or limits')
        outcome = 'interrupted'
        return 130
    finally:
        ui.defer_interrupt = False
        tracking.finish(outcome)
        if writer is not None:
            writer.close()


def evaluate_checkpoint(args: argparse.Namespace, inputs: TraceDataset, ui: TrainingUI, *,
                        memory_guard: MemoryGuard | None = None) -> int:
    from training.game_evaluation import prepare_engine, run_games

    path = args.checkpoint or args.output / 'checkpoints' / 'flow-iql-latest.pt'
    state = _mapping(torch.load(path, weights_only=True, map_location='cpu'))
    signature = _mapping(state.get('signature'))
    config = model_config(args, inputs.vocabulary)
    if (state.get('version') != WORKFLOW_VERSION or signature.get('dataset') != inputs.fingerprint
            or signature.get('model') != config.to_dict()):
        raise ValueError('incompatible Flow/IQL evaluation checkpoint or data/model identity')
    model = FlowIQLModel(config).to(args.device)
    model.load_state_dict(_mapping(state['model']))
    configure_model_runtime(model.policy, args)
    global_updates = _integer(state['global_updates'])
    del state
    guard = memory_guard if memory_guard is not None else _configured_memory_guard(args)

    def check_memory(boundary: str) -> None:
        event = guard.check(global_updates, boundary=boundary)
        if event is not None:
            _record_memory_event(event, args.output, ui)

    try:
        check_memory('before_game_evaluation')
        if guard.hard_bytes:
            _memory_guard_log(ui, 'Memory guard samples the main process at game evaluation entry '
                                 'and persisted progress; in-game peaks and worker process memory '
                                 'are outside these checks')
        result = run_games(args, model.policy, ui,
                           epoch=args.bc_epochs + args.mc_epochs + args.joint_epochs,
                           engine_identity=prepare_engine(args), global_step=global_updates,
                           on_progress=lambda _report, _ascension:
                               check_memory('game_evaluation_progress'))
    except MemoryLimitExceeded as error:
        _record_memory_event(error.event, args.output, ui)
        _memory_guard_log(ui, f'{error}; evaluation stopped, training checkpoint preserved')
        return 130
    atomic_json(args.output / 'flow-iql-evaluation.json', result)
    return 0

"""Imitation checkpoint identity, compatibility and persisted update progress.

Only this module knows the v10 wire format and legacy normalization rules. Torch
checkpoint payloads are dynamic at the serialization seam; live progress has a
fixed representation and training owns all transitions between its phases.
"""

import argparse
import random
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import torch

from policy.contracts import schema_fingerprint
from policy.returns import BOSS_REWARD, FLOOR_REWARD, VICTORY_REWARD
from policy.scene_trace import SceneTraceConfig, SceneTracePolicy
from training.data.dataset import TraceDataset

_CHECKPOINT_VERSION = 'scene-trace-training-v10'
_WORKFLOW_VERSION = 'progress-return-advantage-v1'


def _training_signature(signature: Mapping[str, object]) -> dict[str, object]:
    """Exclude execution choices from older checkpoint compatibility records."""
    runtime = {'scene_attention', 'compile_query_head', 'compile_targets', 'activation_checkpointing',
               'evaluation_engine'}
    result = {key: value for key, value in signature.items()
              if key not in runtime and not key.startswith('eval_')}
    # Earlier checkpoints used Huber before the runtime loss selector existed.
    result.setdefault('value_loss_kind', 'huber')
    trace_heads = result.get('trace_heads', 8)
    inherited_heads = result.get('heads', 4) if trace_heads is None else trace_heads
    if result.get('action_heads', 0) in (0, inherited_heads):
        result.pop('action_heads', None)
    batching = result.get('batching')
    if isinstance(batching, dict) and batching.get('accumulation_tokens', 0):
        # The token target supersedes the inactive fixed microbatch count.
        result.pop('accumulation_steps', None)
    return result


def _model_configuration(config: Mapping[str, object]) -> dict[str, object]:
    """Normalize additive compatibility fields without changing model identity."""
    result = dict(config)
    if result.get('trace_backend', 'sdpa') == 'sdpa':
        # Original v6 SDPA configurations predate the optional recurrent backend.
        for name, default in (('trace_backend', 'sdpa'), ('gdn2_heads', 8),
                              ('gdn2_key_dimension', 32), ('gdn2_value_dimension', 32),
                              ('gdn2_chunk_size', 32)):
            result.setdefault(name, default)
    trace_heads = result.get('trace_heads', 8)
    inherited_heads = result.get('heads', 4) if trace_heads is None else trace_heads
    if result.get('action_heads', 0) in (0, inherited_heads):
        result.pop('action_heads', None)
    return result


def training_signature(args: argparse.Namespace, inputs: TraceDataset,
                       config: SceneTraceConfig, value_loss_kind: str) -> dict[str, object]:
    signature = {k: v for k, v in vars(args).items() if k in (
        'architecture', 'dimension', 'heads', 'trace_heads', 'scene_layers', 'trace_layers',
        'summary_tokens', 'scene_ffn_dimension', 'trace_ffn_dimension',
        'identity_embedding_dim', 'category_embedding_dim', 'number_embedding_dim',
        'attribute_dimension',
        'action_head_dimension', 'action_heads', 'value_head_dimension',
        'max_entities', 'max_action_tokens', 'max_trace_tokens', 'optimizer', 'lr', 'muon_lr',
        'muon_momentum', 'muon_adjust_lr_fn', 'weight_decay', 'batch_size', 'accumulation_steps',
        'seed', 'lr_schedule', 'warmup_ratio', 'min_lr_ratio',
        'device', 'scene_loops', 'trace_loops', 'value_loss_weight', 'value_loss_kind', 'precision',
        'advantage_enabled', 'advantage_warmup_epochs', 'advantage_ramp_epochs',
        'advantage_temperature', 'advantage_min_weight', 'advantage_max_weight',
    )}
    # Preserve v6 SDPA signatures; unused GDN-2 options do not change that model.
    if config.trace_backend == 'gdn2':
        signature.update({name: getattr(config, name) for name in (
            'trace_backend', 'gdn2_heads', 'gdn2_key_dimension', 'gdn2_value_dimension',
            'gdn2_chunk_size',
        )})
    # The full training set and independent loss denominators are checkpoint semantics.
    signature['workflow'] = _WORKFLOW_VERSION
    if inputs.partition is not None:
        signature['dataset_split'] = inputs.partition['fingerprint']
    elif inputs.validation:
        signature['dataset_split'] = dict(train=inputs.train, validation=inputs.validation)
    signature['model_architecture'] = 'scene-trace-v16'
    signature['return_objective'] = dict(floor_reward=FLOOR_REWARD, boss_reward=BOSS_REWARD,
                                       victory_reward=VICTORY_REWARD, discount=1.0,
                                       loss='smooth-l1' if value_loss_kind == 'huber' else 'half-mse',
                                       incomplete='masked')
    if args.bucket_size or args.batch_tokens or args.accumulation_tokens:
        signature['batching'] = dict(version=1, bucket_size=args.bucket_size,
                                    batch_tokens=args.batch_tokens,
                                    accumulation_tokens=args.accumulation_tokens)
    signature['trace_backbone'] = config.trace_metadata()
    signature['schema'] = schema_fingerprint()
    signature['vocabulary'] = inputs.vocabulary.fingerprint()
    if args.lr_schedule != 'constant':
        signature['epochs'] = args.epochs
    return _training_signature(signature)


def load_training(args: argparse.Namespace, inputs: TraceDataset, config: SceneTraceConfig,
                  signature: dict[str, object]) -> dict[str, Any] | None:
    output = Path(args.output)
    checkpoint = output / 'checkpoints' / 'trace-latest.pt'
    resume = None
    if args.resume:
        resume = torch.load(checkpoint if args.resume == 'latest' else Path(args.resume),
                            weights_only=True, map_location='cpu')
        if resume['signature'].get('workflow') != _WORKFLOW_VERSION:
            raise ValueError('incompatible training workflow checkpoint; '
                             'start a new run using all admitted trajectories and game evaluation')
        if resume.get('phase') not in ('training', 'games', 'finalize'):
            raise ValueError('invalid training checkpoint phase')
    if resume is not None:
        saved_model = resume['report']['config']
        # These structural fields were not recorded in older hand-written signatures.
        # Missing fields mean the original SceneTraceConfig defaults, not a wildcard.
        changed_structure = any(saved_model.get(name, default) != getattr(config, name)
                                for name, default in (('trace_width', 0),
                                                      ('field_dimension', 0),
                                                      ('crystal_channels', 4)))
        saved_trace_heads = saved_model.get('trace_heads', 8)
        saved_action_heads = (saved_model.get('action_heads', 0)
                              or (saved_model.get('heads', 4) if saved_trace_heads is None
                                  else saved_trace_heads))
        changed_structure |= saved_action_heads != config.effective_action_heads
        if (_training_signature(resume['signature']) != signature
                or resume['fingerprint'] != inputs.fingerprint
                or resume['version'] != _CHECKPOINT_VERSION or changed_structure):
            raise ValueError('incompatible trace training checkpoint or changed data')
        if args.epochs < resume['epoch']:
            raise ValueError('epochs is smaller than completed checkpoint epochs')
    elif any((output / name).exists() for name in ('model', 'checkpoints', 'bootstrap-metrics.json')):
        raise ValueError('output already contains training artifacts')
    return resume


@dataclass
class TrainingProgress:
    """Completed updates and the resumable evaluation boundary within an epoch."""

    epoch: int = 0
    position: int = 0
    total: float = 0.0
    count: int = 0
    updates: int = 0
    global_updates: int = 0
    value_total: float = 0.0
    value_count: int = 0
    value_positions: int = 0
    weighted_total: float = 0.0
    weight_sum: float = 0.0
    skipped_updates: int = 0
    epoch_seconds: float = 0.0
    phase: str = 'training'
    games: dict[str, Any] | None = None
    evaluation_rounds: list[dict[str, Any]] = field(default_factory=list)
    evaluation_round: int | None = None


def restore_training(state: dict[str, Any] | None, model: SceneTracePolicy,
                     optimizers: list[torch.optim.Optimizer],
                     schedulers: list[torch.optim.lr_scheduler.LRScheduler], *,
                     device: str) -> TrainingProgress:
    if state is None:
        return TrainingProgress()
    model.load_state_dict(state['model'])
    for optimizer, saved in zip(optimizers, state['optimizers'], strict=True):
        optimizer.load_state_dict(saved)
    for scheduler, saved in zip(schedulers, state['schedulers'], strict=True):
        scheduler.load_state_dict(saved)
    progress = TrainingProgress(
        **{field.name: state[field.name] for field in fields(TrainingProgress)
           if field.name not in ('evaluation_rounds', 'evaluation_round')},
        evaluation_rounds=state.get('evaluation_rounds', []),
        evaluation_round=state.get('evaluation_round'))
    if progress.phase == 'games' and 'evaluation_round' not in state:
        # A legacy single epoch-end round retains its journal identity.
        progress.evaluation_round = 1
    torch.set_rng_state(state['rng'])
    random.setstate(state['python_rng'])
    if device == 'mps':
        torch.mps.set_rng_state(state['device_rng'])
    elif device == 'cuda':
        torch.cuda.set_rng_state_all(state['device_rng'])
    return progress


def encode_checkpoint(*, model: SceneTracePolicy, optimizers: list[torch.optim.Optimizer],
                      schedulers: list[torch.optim.lr_scheduler.LRScheduler],
                      signature: dict[str, object], fingerprint: str,
                      progress: TrainingProgress, report: dict[str, Any],
                      device: str) -> dict[str, Any]:
    return dict(version=_CHECKPOINT_VERSION, signature=signature, fingerprint=fingerprint,
                model=model.state_dict(), optimizers=[item.state_dict() for item in optimizers],
                schedulers=[item.state_dict() for item in schedulers], report=report,
                **{field.name: getattr(progress, field.name) for field in fields(TrainingProgress)},
                rng=torch.get_rng_state(), python_rng=random.getstate(),
                device_rng=(torch.mps.get_rng_state() if device == 'mps' else
                            torch.cuda.get_rng_state_all() if device == 'cuda' else None))


def load_evaluation(args: argparse.Namespace, inputs: TraceDataset,
                    config: SceneTraceConfig, checkpoint: Path) -> dict[str, Any]:
    state: dict[str, Any] = torch.load(checkpoint, weights_only=True, map_location='cpu')
    if state.get('version') != _CHECKPOINT_VERSION or state['fingerprint'] != inputs.fingerprint:
        raise ValueError('incompatible checkpoint or changed evaluation source binding')
    saved_loss_kind = state['signature'].get('value_loss_kind', 'huber')
    if saved_loss_kind not in ('huber', 'mse'):
        raise ValueError('checkpoint value loss kind must be huber or mse')
    args.value_loss_kind = saved_loss_kind
    if (_model_configuration(config.to_dict()) != _model_configuration(state['report']['config'])
            or state['signature']['schema'] != schema_fingerprint()
            or state['signature']['trace_backbone'] != config.trace_metadata()):
        raise ValueError('evaluation model configuration differs from checkpoint')
    return state


def evaluation_position(state: dict[str, Any]) -> tuple[int, int]:
    """Recover the journal round for legacy and interrupted training checkpoints."""
    # A checkpoint saved before epoch-finalization still belongs to the current epoch.
    epoch = state['epoch'] + int(state['phase'] != 'training' or state['position'] > 0)
    completed_rounds = state.get('evaluation_rounds', [])
    epoch_snapshot = state['phase'] == 'training' and state['position'] == 0
    if epoch_snapshot and state['report']['epochs']:
        completed_rounds = state['report']['epochs'][-1].get('autonomous_evaluations', [])
    pending_index = state.get('evaluation_round')
    if pending_index is not None:
        round_index = int(pending_index)
    elif state['phase'] == 'games' and 'evaluation_round' not in state:
        round_index = 1
    elif completed_rounds:
        latest = completed_rounds[-1]
        same_boundary = epoch_snapshot or latest['position'] == state['position']
        round_index = int(latest['round']) + int(
            not same_boundary or latest['global_step'] != state['global_updates'])
    else:
        round_index = 1
    return epoch, round_index

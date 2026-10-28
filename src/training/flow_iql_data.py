"""Bind certified Flow/IQL data and inspect training readiness without a model run."""

import argparse
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

from monitoring.terminal import TrainingUI
from training.batching import training_positions
from training.data.cache import CachedTrajectories
from training.data.dataset import TraceDataset
from training.data.transitions import load_transition_sidecar
from training.flow_iql_checkpoint import WORKFLOW_VERSION
from training.flow_iql_learning import BoundData
from training.model_setup import model_config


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
    decision_counts = {index: len(certificate.transitions) for index, certificate in enumerate(bound)}
    lengths = {index: training_positions(count) for index, count in decision_counts.items()}
    if inputs.trace_lengths is not None and any(
        inputs.trace_lengths[index] != count for index, count in lengths.items()
    ):
        raise ValueError('transition event counts differ from prepared Trace lengths')
    if any(not 0 < count <= args.max_decisions for count in decision_counts.values()):
        raise ValueError('invalid or oversized trajectory; history was not truncated')
    if not inputs.train:
        raise ValueError('training sources are empty')
    if args.mc_epochs and not any(bound[index].mc_returns is not None for index in inputs.train):
        raise ValueError('training sources contain no certified closed MC trajectory')
    if not any(transition.td_valid for index in inputs.train for transition in bound[index].transitions):
        raise ValueError('training sources contain no certified TD transitions')
    return BoundData(bound, hashlib.sha256(path.read_bytes()).hexdigest(), lengths)


def preflight(args: argparse.Namespace, inputs: TraceDataset, data: BoundData) -> dict[str, object]:
    model_config(args)  # Validate structure without allocating a model.
    return dict(workflow=WORKFLOW_VERSION, dataset=inputs.fingerprint, sidecar=data.sidecar_identity,
                train_trajectories=len(inputs.train), dev_trajectories=len(inputs.validation),
                bc_decisions=sum(len(data.certificates[index].transitions) for index in inputs.train),
                trace_positions=sum(data.lengths[index] for index in inputs.train),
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
    model_config(args)
    if Path(args.transition_sidecar).exists():
        summary = preflight(args, inputs, bind_data(args, inputs))
        summary['needs_transition_preparation'] = False
    else:
        summary = dict(workflow=WORKFLOW_VERSION, dataset=fingerprint,
                       train_trajectories=len(train_indices), dev_trajectories=len(dev_indices),
                       needs_transition_preparation=True, certified_td_decisions=None,
                       certified_mc_trajectories=None,
                       planned_stages=['transition_certification', 'bc',
                                       *(['mc'] if args.mc_epochs else []), 'joint', 'export', 'evaluation'],
                       note='TD/MC counts remain unknown until the normal entry point certifies transitions')
    ui.log(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0



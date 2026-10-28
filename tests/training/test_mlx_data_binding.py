"""Certified decisions and interleaved resource positions use distinct units."""

import argparse
from dataclasses import replace
from pathlib import Path

import pytest

from encoding.vocabulary import Vocabulary
from tests.training.data.test_certified_transitions import examples
from training.data.dataset import TraceDataset
from training.data.replay import TraceRecordStream
from training.data.transitions import certify_records, write_transition_sidecar
from training.flow_iql_data import bind_data


def test_binding_uses_event_positions_but_limits_decisions(tmp_path: Path) -> None:
    row, records, program = examples()
    stream = TraceRecordStream(row, program)
    for record in records:
        stream.feed(record)
    steps, orders = stream.finish()
    certificate = certify_records(row, program, records, steps=steps, orders=orders)
    path = tmp_path / 'transitions.json'
    write_transition_sidecar(path, [certificate], dataset_fingerprint='binding')
    dataset = TraceDataset((tuple(steps),), (0,), (),
                           Vocabulary.from_observations([s.observation for s in steps]),
                           'binding', trace_lengths=(3,))
    args = argparse.Namespace(transition_sidecar=path, max_decisions=2)
    bound = bind_data(args, dataset, run_hashes=(certificate.run_hash,))
    assert bound.lengths == {0: 3}
    assert len(bound.certificates[0].transitions) == 2
    with pytest.raises(ValueError, match='event counts'):
        bind_data(args, replace(dataset, trace_lengths=(2,)), run_hashes=(certificate.run_hash,))
    args.max_decisions = 1
    with pytest.raises(ValueError, match='oversized'):
        bind_data(args, dataset, run_hashes=(certificate.run_hash,))

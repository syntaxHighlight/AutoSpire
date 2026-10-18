"""Ordered, content-bound native execution records for history training."""

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from autospire.encoding.scene_input import SceneInputAdapter
from autospire.encoding.tensors import Vocabulary
from autospire.game.actions import ActionSpace
from autospire.game.observation import ObservationAdapter
from autospire.policy.scene_trace import TraceStep
from autospire.training.data.splitting import split_runs


@dataclass(frozen=True)
class TraceDataset:
    trajectories: tuple[tuple[TraceStep, ...], ...]
    train: tuple[int, ...]
    validation: tuple[int, ...]
    vocabulary: Vocabulary
    fingerprint: str

    @classmethod
    def prepare(cls, directory: Path, *, boundary: Callable[[dict[str, Any], int], str],
                split_seed: int = 42, validation_fraction: float = 0.2,
                admission: Callable[[dict[str, Any], list[dict[str, Any]]], bytes] | None = None,
                measurement_only: bool = False) -> 'TraceDataset':
        if admission is None and not measurement_only:
            raise ValueError('source screening validator required for training')
        manifest_bytes = (directory / 'trace-manifest.json').read_bytes()
        manifest = json.loads(manifest_bytes)
        if manifest.get('format') != 'autospire-traces-v1':
            raise ValueError('ordered native execution trace manifest required')
        if manifest.get('training_eligible') is False and not measurement_only:
            raise ValueError('dataset is not eligible for training')
        rows = manifest['runs']
        if len({r['run_hash'] for r in rows}) != len(rows):
            raise ValueError('duplicate trace source')
        if any(not isinstance(r.get(key), str) or not r[key]
               for r in rows for key in ('run_hash', 'player_group', 'seed_hash')):
            raise ValueError('trace source/player/seed grouping is required')
        validation, _ = split_runs(rows, split_seed, validation_fraction)
        digest = hashlib.sha256(manifest_bytes)
        trajectories = []
        for row in rows:
            content = (directory / row['records']).read_bytes()
            if hashlib.sha256(content).hexdigest() != row['sha256']:
                raise ValueError('trace records content hash mismatch')
            digest.update(content)
            records = json.loads(content)
            if admission is not None:
                digest.update(admission(row, records))
            adapter = ObservationAdapter(game_build='24724944', ascension=row['ascension'])
            steps = []
            previous = None
            for order, record in enumerate(records):
                if record.get('order') != order:
                    raise ValueError('native record order is incomplete')
                if record['kind'] in ('capture', 'restore'):
                    continue  # Automatic controls do not clear model history.
                if record['kind'] != 'action' or record.get('executed') is not True:
                    raise ValueError('unexecuted native record')
                if record.get('abandoned'):
                    raise ValueError('export the effective retained path before history training')
                before, after = record['observation'], record['after']
                if previous is not None and boundary(previous, row['ascension']) != boundary(
                    before, row['ascension']
                ):
                    raise ValueError('non-continuous retained trajectory')
                observation = adapter.encode(before)
                SceneInputAdapter().encode(observation)
                space = ActionSpace.from_response(before)
                command = {**record['command'], 'cmd': 'action'}
                action = space.tokens(command, revision=space.revision)
                # Execution controls and automatic advances are not policy labels.
                # Their observations still participate in continuity validation.
                if record.get('metadata', {}).get('origin') != 'automatic':
                    steps.append(TraceStep(observation, space, action))
                previous = after
            if not steps:
                raise ValueError('trace contains no decision actions')
            if previous is not None and previous.get('decision') == 'game_over':
                steps.append(TraceStep(adapter.encode(previous), ActionSpace.from_response(previous)))
            trajectories.append(tuple(steps))
        vocabulary = Vocabulary.from_observations(s.observation for t in trajectories for s in t)
        return cls(tuple(trajectories),
                   tuple(i for i, r in enumerate(rows) if r['run_hash'] not in validation),
                   tuple(i for i, r in enumerate(rows) if r['run_hash'] in validation),
                   vocabulary, digest.hexdigest())

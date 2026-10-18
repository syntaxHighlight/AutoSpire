"""Execute already-bound commands; source interpretation and acceptance live outside."""

from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import Any

from autospire.game.engine import EngineClient
from autospire.game.wire import ProtocolError
from autospire.replay_next.host import ReplayEngineHost, ReplaySession
from autospire.replay_next.ir import validate_program


def visible(frame: dict[str, Any]) -> dict[str, Any]:
    extension = deepcopy(frame['autospire'])
    return {**extension['state'], 'autospire': extension}


Observer = Callable[[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]], None]


class Executor:
    def __init__(self, engine: Path, start: dict[str, Any], *, timeout: float = 30,
                 retain_observations: bool = True, observer: Observer | None = None,
                 host: ReplayEngineHost | None = None, deadline: float | None = None,
                 replay_wire_profile: str = 'full') -> None:
        self.observer = observer
        self.engine, self.timeout = engine, timeout
        self.host, self.deadline = host, deadline
        self.replay_wire_profile = replay_wire_profile
        self.start = deepcopy(start)
        self.retain_observations = retain_observations
        self.client: EngineClient | ReplaySession
        if host is not None:
            if host.engine.resolve() != engine.resolve():
                raise ValueError('replay host engine differs from executor engine')
            if host.replay_wire_profile != replay_wire_profile:
                raise ValueError('replay host wire profile differs from executor profile')
            self.client = host.session(start, deadline)
        else:
            self.client = EngineClient(engine, timeout=timeout, allow_replay_checkpoints=True,
                                       allow_replay_reconstruction=True,
                                       replay_wire_profile=replay_wire_profile)
        try:
            if isinstance(self.client, ReplaySession):
                assert self.client.current is not None
                self.frame = self.client.current
            else:
                self.frame = self.client.request(start)
        except BaseException:
            self.client.close()
            raise
        self.records: list[dict[str, Any]] = []
        self._actions = 0
        self._automatic_actions = 0
        self._completed_combats = 0
        self.parent: int | None = None
        self.continuity = 0
        self.failed = False
        self.bookmarks: dict[str, dict[str, Any]] = {}
        self.combat_cursor = self.frame.get("replay_operation", {}).get("finished_combats", 0)

    def close(self) -> None:
        if isinstance(self.client, ReplaySession) and self.failed:
            self.client.failed = True
        self.client.close()

    def import_search_checkpoint(self, payload: str, *, source_sha256: str,
                                 prefix_sha256: str, execution_identity: str) -> dict[str, str]:
        if self.failed or self.records or self.parent is not None:
            raise ProtocolError('search import requires an unused healthy executor')
        self.failed = True
        self.frame = self.client.import_search_checkpoint(payload, source_sha256=source_sha256,
            prefix_sha256=prefix_sha256, execution_identity=execution_identity)
        receipt = self.client.last_search_restore
        expected = dict(source_sha256=source_sha256, prefix_sha256=prefix_sha256,
                        execution_identity=execution_identity)
        if (not isinstance(receipt, dict) or receipt.get('version') != 1
                or any(receipt.get(key) != value for key, value in expected.items())):
            raise ProtocolError('search import receipt identity mismatch')
        references = receipt.get('reference_map')
        if (not isinstance(references, dict)
                or any(not isinstance(key, str) or not key or not isinstance(value, str) or not value
                       for key, value in references.items())
                or len(set(references.values())) != len(references)):
            raise ProtocolError('invalid search object reference map')
        self.failed = False
        return references

    def capture_search_checkpoint(self, *, source_sha256: str, prefix_sha256: str,
                                  execution_identity: str) -> dict[str, Any]:
        if self.failed:
            raise ProtocolError('failed executor cannot capture a search snapshot')
        if self.parent is not None:
            return dict(type='search_checkpoint', supported=False, reason='incomplete_operation')
        self.failed = True
        response = self.client.capture_search_checkpoint(source_sha256=source_sha256,
            prefix_sha256=prefix_sha256, execution_identity=execution_identity)
        if response.get('type') != 'search_checkpoint' or type(response.get('supported')) is not bool:
            raise ProtocolError('invalid search capture response')
        if response['supported']:
            checkpoint = self.frame.get('replay_evidence', {}).get('reconstruction_checkpoint') or {}
            if (not isinstance(response.get('payload'), str) or not response['payload']
                    or not isinstance(response.get('checkpoint_id'), str)
                    or response['checkpoint_id'] != checkpoint.get('id')):
                raise ProtocolError('search capture checkpoint identity mismatch')
        elif not isinstance(response.get('reason'), str) or not response['reason']:
            raise ProtocolError('search capture miss lacks a reason')
        self.failed = False
        return response

    def execute(self, instruction: dict[str, Any]) -> None:
        before = self.frame
        self._execute(instruction)
        if self.observer is not None:
            self.observer(instruction, before, self.frame, self.records[-1])

    def _execute(self, instruction: dict[str, Any]) -> None:
        if self.failed:
            raise ProtocolError('failed execution session cannot continue')
        if instruction['op'] == 'capture':
            self._capture(instruction)
            return
        if instruction['op'] == 'restore':
            self._restore(instruction)
            return
        if instruction['op'] != 'action':
            raise ProtocolError('unsupported instruction')
        before = visible(self.frame) if self.retain_observations else None
        command = dict(cmd='replay_action', action=instruction['action'], args=instruction['args'])
        self.failed = True
        self.frame = self.client.request(command)
        receipt = self.frame.get('replay_operation', {})
        if receipt.get('executed') is not True or type(receipt.get('completed')) is not bool:
            self.close()
            raise ProtocolError('missing native replay operation receipt')
        order = len(self.records)
        record = dict(kind='action', order=order, command=command,
                      metadata=deepcopy(instruction.get('metadata', {})),
                      parent=self.parent, continuity=self.continuity,
                      executed=True, completed=receipt['completed'],
                      completed_combats=receipt.get('finished_combats', 0) - self.combat_cursor)
        self.combat_cursor = receipt.get('finished_combats', 0)
        if before is not None:
            record.update(observation=before, after=visible(self.frame))
        self.records.append(record)
        self._actions += 1
        self._automatic_actions += record['metadata'].get('origin') == 'automatic'
        self._completed_combats += record['completed_combats']
        if receipt['completed']:
            self.parent = None
        elif self.parent is None:
            self.parent = order
        self.failed = False

    def _capture(self, instruction: dict[str, Any]) -> None:
        stages = {'room': 'pre_room', 'reward': 'pre_finished_combat',
                  'event': 'pre_finished_event'}
        evidence = self.frame.get('replay_evidence', {})
        key = 'reconstruction_checkpoint' if self.start['replay_reconstruction'] else 'checkpoint'
        cap = evidence.get(key)
        if (not isinstance(cap, dict) or cap.get('stage') != stages[instruction['mode']]
                or cap.get('epoch') != evidence.get('checkpoint_epoch')):
            raise ProtocolError('native save is unavailable or stale')
        name = instruction['name']
        if name in self.bookmarks:
            raise ProtocolError('duplicate logical save')
        self.bookmarks[name] = deepcopy(cap) | {'order': len(self.records)}
        self.records.append(dict(kind='capture', order=len(self.records), name=name,
                                 mode=instruction['mode'], continuity=self.continuity,
                                 metadata=deepcopy(instruction.get('metadata', {}))))

    def _restore(self, instruction: dict[str, Any]) -> None:
        bookmark = self.bookmarks.get(instruction['name'])
        if bookmark is None or bookmark.get('abandoned'):
            raise ProtocolError('missing or abandoned logical save')
        self.failed = True
        epoch = self.frame['replay_evidence']['checkpoint_epoch']
        restore = (self.client.reload_reconstruction_checkpoint
                   if self.start['replay_reconstruction'] else self.client.restore_replay_checkpoint)
        frame = restore(bookmark['id'], expected_epoch=epoch)
        if frame.get('type') == 'reconstruction_transfer':
            # The handoff is self-contained. Retire before launching its replacement
            # so a lane never holds two live native processes.
            if isinstance(self.client, ReplaySession):
                self.client.failed = True
                self.client.retire_reason = 'reconstruction_transfer'
            self.client.close()
            replacement: EngineClient | ReplaySession
            if self.host is not None:
                replacement = self.host.session(self.start, self.deadline, fresh=True)
            else:
                replacement = EngineClient(self.engine, timeout=self.timeout,
                                           allow_replay_checkpoints=True,
                                           allow_replay_reconstruction=True,
                                           replay_wire_profile=self.replay_wire_profile)
            try:
                if not isinstance(replacement, ReplaySession):
                    replacement.request(self.start)
                frame = replacement.import_reconstruction_reload(frame['payload'])
            except BaseException:
                replacement.close()
                raise
            self.client = replacement
        key = ('restored_reconstruction_checkpoint' if self.start['replay_reconstruction']
               else 'restored_checkpoint')
        receipt = frame.get('replay_evidence', {}).get(key) or {}
        if (any(receipt.get(k) != bookmark[k] for k in
                ('id', 'stage', 'save_sha256', 'build_sha256'))
                or receipt.get('old_epoch') != epoch or receipt.get('epoch') != epoch + 1):
            self.close()
            raise ProtocolError('native restore integrity mismatch')
        self.frame = frame
        for record in self.records[bookmark['order']:]:
            if not record.get('abandoned'):
                self._completed_combats -= record.get('completed_combats', 0)
            record['abandoned'] = True
        for saved in self.bookmarks.values():
            if saved['order'] > bookmark['order']:
                saved['abandoned'] = True
        self.continuity += 1
        completed = frame.get('replay_operation', {}).get('completed')
        if type(completed) is not bool:
            self.close()
            raise ProtocolError('missing native restore operation receipt')
        self.combat_cursor = frame['replay_operation'].get('finished_combats', 0)
        self.parent = None if completed else len(self.records)
        self.records.append(dict(kind='restore', order=len(self.records),
                                 name=instruction['name'], continuity=self.continuity, completed=completed,
                                 metadata=deepcopy(instruction.get('metadata', {}))))
        self.failed = False

    def result(self) -> dict[str, Any]:
        native_result = (('victory' if self.frame.get('victory') else 'death')
                         if self.frame['decision'] == 'game_over' else None)
        return dict(actions=self._actions, records=self.records, native_result=native_result,
                    operation_completed=self.parent is None and not self.failed,
                    external_actions=self._actions - self._automatic_actions,
                    automatic_actions=self._automatic_actions,
                    completed_combats=self._completed_combats)


def replay_program(program: dict[str, Any], engine: Path, *, timeout: float = 30,
                   retain_observations: bool = True,
                   observer: Observer | None = None,
                   host: ReplayEngineHost | None = None,
                   replay_wire_profile: str = 'full') -> dict[str, Any]:
    validate_program(program)
    executor = Executor(engine, program['start'], timeout=timeout,
                        retain_observations=retain_observations, observer=observer, host=host,
                        replay_wire_profile=replay_wire_profile)
    try:
        for instruction in program['instructions']:
            executor.execute(instruction)
        return executor.result()
    finally:
        executor.close()

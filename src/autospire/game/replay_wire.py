"""Versioned, bounded replay-only transport expansion before logical validation."""

import hashlib
import json
from typing import Any

from autospire.game.wire import ProtocolError

VERSION = 1
MAX_ENTRIES = 8
MAX_BYTES = 8 * 1024 * 1024
DESCRIPTORS = ('checkpoint', 'reconstruction_checkpoint', 'restored_checkpoint',
               'restored_reconstruction_checkpoint')
IDENTITY_FIELDS = ('id', 'epoch', 'old_epoch', 'save_generation', 'save_sha256', 'build_sha256')


class ReplayWireDecoder:
    def __init__(self) -> None:
        self._session: str | None = None
        self._generation = 0
        self._contents: dict[str, tuple[int, str]] = {}
        self._allow_new_session = True

    @property
    def cached_bytes(self) -> int:
        return sum(size for size, _ in self._contents.values())

    @property
    def cached_entries(self) -> int:
        return len(self._contents)

    def prepare(self, command: dict[str, Any]) -> None:
        if command.get('cmd') in {'start_run', 'import_reconstruction_reload'}:
            self._allow_new_session = True

    def decode(self, response: dict[str, Any]) -> dict[str, Any]:
        header = response.get('replay_wire')
        if (not isinstance(header, dict) or type(header.get('version')) is not int
                or header.get('version') != VERSION):
            raise ProtocolError('missing or unsupported replay wire envelope')
        session, generation, reset = (header.get('session'), header.get('generation'),
                                      header.get('reset'))
        if (not isinstance(session, str) or not session or type(generation) is not int
                or generation < 1 or type(reset) is not bool):
            raise ProtocolError('invalid replay wire scope')
        new_session = session != self._session
        if new_session:
            if not self._allow_new_session or not reset:
                raise ProtocolError('unexpected replay wire session')
        elif generation < self._generation or (generation != self._generation and not reset):
            raise ProtocolError('stale replay wire generation')
        elif reset and generation <= self._generation:
            raise ProtocolError('reused replay wire generation')
        contents = {} if reset else dict(self._contents)
        published, retained = header.get('content'), header.get('retain')
        if (not isinstance(published, dict) or len(published) > MAX_ENTRIES
                or not isinstance(retained, list) or len(retained) > MAX_ENTRIES
                or any(not isinstance(key, str) for key in retained)
                or len(set(retained)) != len(retained)):
            raise ProtocolError('invalid replay wire content table')
        for key, raw in published.items():
            if not isinstance(raw, str) or len(raw.encode('utf-8')) > MAX_BYTES:
                raise ProtocolError('oversized replay wire content')
            encoded = raw.encode('utf-8')
            if hashlib.sha256(encoded).hexdigest() != key:
                raise ProtocolError('corrupt replay wire content')
            try:
                value = json.loads(raw)
            except ValueError as error:
                raise ProtocolError('invalid replay wire content JSON') from error
            if not isinstance(value, dict):
                raise ProtocolError('invalid saved projection')
            contents[key] = (len(encoded), raw)
        if set(published) - set(retained) or set(retained) - contents.keys():
            raise ProtocolError('unknown retained replay wire content')
        contents = {key: contents[key] for key in retained}
        if sum(size for size, _ in contents.values()) > MAX_BYTES:
            raise ProtocolError('replay wire content cache exceeds bound')
        result = {key: value for key, value in response.items() if key != 'replay_wire'}
        state_keys = header.get('state_keys')
        if (not isinstance(state_keys, list) or any(not isinstance(k, str) for k in state_keys)
                or len(set(state_keys)) != len(state_keys)):
            raise ProtocolError('invalid replay wire state projection')
        if state_keys:
            extension = result.get('autospire')
            state = extension.get('state') if isinstance(extension, dict) else None
            if not isinstance(state, dict) or set(state_keys) - state.keys():
                raise ProtocolError('missing authoritative replay wire state')
            for key in state_keys:
                if key in result:
                    raise ProtocolError('duplicate replay wire state')
                result[key] = state[key]
        evidence = result.get('replay_evidence')
        if isinstance(evidence, dict):
            evidence = dict(evidence)
            result['replay_evidence'] = evidence
            for kind in DESCRIPTORS:
                descriptor = evidence.get(kind)
                if not isinstance(descriptor, dict) or 'saved_projection_ref' not in descriptor:
                    continue
                reference = descriptor['saved_projection_ref']
                identity = {key: descriptor[key] for key in IDENTITY_FIELDS if key in descriptor}
                if (not isinstance(reference, dict) or reference.get('session') != session
                        or reference.get('generation') != generation or reference.get('kind') != kind
                        or reference.get('identity') != identity or 'saved_projection' in descriptor):
                    raise ProtocolError('stale replay projection identity')
                key = reference.get('content')
                if not isinstance(key, str) or key not in contents:
                    raise ProtocolError('unknown replay projection reference')
                evidence[kind] = {k: v for k, v in descriptor.items() if k != 'saved_projection_ref'}
                # The standard JSON decoder materializes an independent tree much
                # faster than Python deepcopy; immutable verified text prevents
                # consumer mutations from reaching later frames.
                evidence[kind]['saved_projection'] = json.loads(contents[key][1])
        # Commit only a complete validated packet. A failed packet cannot poison
        # cache state or authorize a later cross-session reference.
        self._contents, self._session, self._generation = contents, session, generation
        self._allow_new_session = False
        return result

"""PolicySession for ordinary MLX decisions with one encoded Scene per Flow solve."""

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from encoding.map_input import MapVersion
from game.actions import ActionSpace
from game.observation import Observation, ProtocolError
from policy.action_layout import ProjectionDiagnostics
from policy.mlx_execution import execution_for
from policy.mlx_flow import remdm_probabilities, terminal_scores
from policy.mlx_gdn import LayerState
from policy.mlx_model import DecisionFeatures, MLXPolicy


def generate(model: MLXPolicy, features: DecisionFeatures, key: mx.array, *,
             sample: bool, on_iteration: Callable[[mx.array], None] | None = None,
             on_projection: Callable[[ProjectionDiagnostics], None] | None = None
             ) -> tuple[tuple[str, ...], mx.array, mx.array]:
    layout = features.layout
    current = mx.full((len(layout.roles),), -1, dtype=mx.int32)
    if on_iteration is not None:
        on_iteration(current)
    prepared = model.prepare_flow(features)
    slots, categories = prepared.arrays[1].shape[1:]
    steps = model.policy_config.flow_steps
    for index in range(steps):
        time = index / steps
        endpoint_current = current
        logits = model.flow_endpoint_logits_prepared(prepared, current, mx.array(time))
        # Match the array graph's bounded random-draw shapes. Padded categories
        # stay impossible and padded slots are discarded before the next call.
        padded_logits = mx.pad(logits, [(0, slots - logits.shape[0]),
                                        (0, categories - logits.shape[1])],
                               constant_values=-float('inf'))
        padded_logits = mx.where(mx.arange(slots)[:, None] < len(layout.roles), padded_logits, 0.)
        posterior = mx.softmax(padded_logits, axis=-1)
        padded_current = mx.pad(current, [(0, slots - len(layout.roles))], constant_values=-1)
        probabilities = remdm_probabilities(posterior, padded_current, time, (index + 1) / steps)
        key, draw = mx.random.split(key)
        proposed = mx.random.categorical(mx.log(probabilities), key=draw)
        current = mx.where(proposed == categories, -1, proposed.astype(mx.int32))[:len(layout.roles)]
        if on_iteration is not None:
            on_iteration(current)
    valid = prepared.arrays[1][0, :logits.shape[0], :logits.shape[1]]
    log_scores = terminal_scores(logits[None], endpoint_current[None], valid[None])[0]
    if not bool(mx.all(mx.isfinite(mx.exp(log_scores)))):
        raise ProtocolError('MLX Flow endpoint posterior is nonfinite')
    scores = log_scores
    if sample:
        key, draw = mx.random.split(key)
        uniform = mx.random.uniform(low=1e-7, high=1 - 1e-7,
            shape=(slots, categories), key=draw)[:scores.shape[0], :scores.shape[1]]
        scores = terminal_scores(logits[None], endpoint_current[None], valid[None],
                                 gumbel=-mx.log(-mx.log(uniform))[None])[0]
    action, _ = layout.project(scores, beam_width=model.policy_config.flow_beam_width,
                               on_projection=on_projection,
                               visible=tuple(int(value) for value in np.asarray(endpoint_current)))
    target = mx.array(layout.target(action))
    endpoint_score = mx.take_along_axis(log_scores, target[:, None], axis=-1).sum()
    return action, endpoint_score, key


@dataclass(frozen=True)
class SessionDecision:
    scene_event: mx.array
    action_event: mx.array
    map_version: MapVersion | None


class PolicySession:
    def __init__(self, model: MLXPolicy, *, seed: int = 0) -> None:
        self.model = model
        self.key = mx.random.key(seed)
        self._history: tuple[LayerState, ...] | None = None
        self._records: list[SessionDecision] = []
        self._map_version: MapVersion | None = None
        self._terminal = False
        self._version = self._signature()

    def _signature(self) -> tuple[object, ...]:
        return (self.model.weight_version, self.model.policy_config, self.model.compute_dtype,
                tuple((name, id(value), value.dtype, value.shape)
                      for name, value in self.model.parameter_arrays().items()))

    def _check_version(self) -> None:
        if self._version != self._signature():
            raise ProtocolError('stale MLX session after a model update')

    @property
    def history_length(self) -> int:
        return len(self._records)

    @property
    def event_count(self) -> int:
        return 2 * self.history_length

    @property
    def map_version(self) -> MapVersion | None:
        return self._map_version

    def reset(self) -> None:
        """Clear both caches and game metadata, retaining the owned random stream."""
        self._history = None
        self._records = []
        self._map_version = None
        self._terminal = False
        self._version = self._signature()

    def crop(self, length: int) -> None:
        """Replay a decision prefix; recurrent state is not invertible."""
        self._check_version()
        if type(length) is not int or not 0 <= length <= self.history_length:
            raise ProtocolError('MLX crop requires a retained decision prefix length')
        if not length:
            self.reset()
            return
        retained = self._records[:length]
        events = mx.stack([event for row in retained for event in (row.scene_event, row.action_event)])
        _, history = self.model.trace(events[None])
        mx.eval(*(value for layer in history for value in (layer.memory, layer.convolution)))
        self._history = history
        self._records = retained
        self._map_version = retained[-1].map_version
        self._terminal = False

    @contextmanager
    def branch(self) -> Iterator['PolicySession']:
        """Evaluate a temporary prefix extension without committing history or RNG."""
        snapshot = (self._history, self._records, len(self._records), self._map_version,
                    self._terminal, self._version, self.key)
        try:
            yield self
        finally:
            (self._history, self._records, length, self._map_version,
             self._terminal, self._version, self.key) = snapshot
            del self._records[length:]

    def act(self, observation: Observation, space: ActionSpace) -> tuple[str, ...]:
        return self.act_batch([self], [observation], [space])[0][0]

    def sample(self, observation: Observation, space: ActionSpace) -> tuple[tuple[str, ...], mx.array]:
        actions, scores = self.act_batch([self], [observation], [space], sample=True)
        return actions[0], scores[0]

    @staticmethod
    def act_batch(sessions: Sequence['PolicySession'], observations: Sequence[Observation],
                  spaces: Sequence[ActionSpace], *, sample: bool = False
                  ) -> tuple[list[tuple[str, ...]], mx.array]:
        """Share Scene/GDN batches and commit all participants only after evaluation."""
        if not (len(sessions) == len(observations) == len(spaces)):
            raise ProtocolError('MLX session batch size mismatch')
        if not sessions:
            return [], mx.zeros((0,))
        if len({id(session) for session in sessions}) != len(sessions):
            raise ProtocolError('a session can occur only once in an MLX inference batch')
        model = sessions[0].model
        if any(session.model is not model for session in sessions):
            raise ProtocolError('MLX session batch requires one model')
        for session, space in zip(sessions, spaces, strict=True):
            session._check_version()
            if session._terminal:
                raise ProtocolError('terminal MLX session cannot accept another observation')
            if not space.terminal and session.history_length >= model.policy_config.max_decisions:
                raise ProtocolError('MLX decision history budget exceeded')
        active = [index for index, space in enumerate(spaces) if not space.terminal]
        actions: list[tuple[str, ...]] = [()] * len(sessions)
        scores = [mx.array(0.) for _ in sessions]
        if active:
            execution = execution_for(model)
            if execution is not None and execution.mode == 'global':
                features, generated, generated_scores, keys = model.generate_online_batch(
                    [observations[index] for index in active], [spaces[index] for index in active],
                    histories=[sessions[index]._history for index in active],
                    map_versions=[sessions[index]._map_version for index in active],
                    keys=[sessions[index].key for index in active], sample=sample)
            else:
                features = model.decision_features_batch([observations[index] for index in active],
                    [spaces[index] for index in active], histories=[sessions[index]._history for index in active],
                    map_versions=[sessions[index]._map_version for index in active])
                generated, generated_scores, keys = [], [], []
                for index, item in zip(active, features, strict=True):
                    action, score, key = generate(model, item, sessions[index].key, sample=sample)
                    generated.append(action)
                    generated_scores.append(score)
                    keys.append(key)
            for index, action, score in zip(active, generated, generated_scores, strict=True):
                spaces[index].command(action, revision=spaces[index].revision)
                actions[index], scores[index] = action, score
            histories = model.commit_actions(features, [actions[index] for index in active])
            records = []
            for index, item in zip(active, features, strict=True):
                assert item.scene_event is not None
                records.append(SessionDecision(item.scene_event, model.action_event(item.scene, actions[index], item.layout),
                                               item.map_version))
            mx.eval(scores, keys,
                    *(value for history in histories for layer in history
                      for value in (layer.memory, layer.convolution)),
                    *(event for record in records for event in (record.scene_event, record.action_event)))
        # Reference snapshots also cover cancellation while publishing a batch;
        # no per-token matrix snapshots or full history copies are needed.
        snapshots = [(session._history, session._records, len(session._records),
                      session._map_version, session._terminal, session.key) for session in sessions]
        try:
            if active:
                for row, index in enumerate(active):
                    session = sessions[index]
                    session.key, session._history = keys[row], histories[row]
                    session._records.append(records[row])
                    session._map_version = records[row].map_version
            for session, space in zip(sessions, spaces, strict=True):
                session._terminal = space.terminal
        except BaseException:
            for session, snapshot in zip(sessions, snapshots, strict=True):
                (session._history, session._records, length, session._map_version,
                 session._terminal, session.key) = snapshot
                del session._records[length:]
            raise
        return actions, mx.stack(scores)

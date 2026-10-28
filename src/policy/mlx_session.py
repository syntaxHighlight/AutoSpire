"""PolicySession for ordinary MLX decisions with one encoded Scene per Flow solve."""

import math

import mlx.core as mx

from game.actions import ActionSpace
from game.observation import Observation, ProtocolError
from policy.mlx_gdn import LayerState
from policy.mlx_model import DecisionFeatures, MLXPolicy


def generate(model: MLXPolicy, features: DecisionFeatures, key: mx.array, *,
             sample: bool) -> tuple[tuple[str, ...], mx.array, mx.array]:
    layout = features.layout
    key, source = mx.random.split(key)
    counts = mx.array([len(domain) for domain in layout.domains])
    current = mx.floor(mx.random.uniform(shape=counts.shape, key=source) * counts).astype(mx.int32)
    steps = model.policy_config.flow_steps
    for index in range(steps):
        time = index / steps
        logits = model.flow_endpoint_logits(features, current, mx.array(time))
        posterior = mx.softmax(logits, axis=-1)
        if index == steps - 1:
            break
        retained = math.exp(-(1 / steps) / (1 - time))
        own = mx.arange(logits.shape[-1])[None] == current[:, None]
        probabilities = posterior * (1 - retained) + own * retained
        key, draw = mx.random.split(key)
        current = mx.random.categorical(mx.log(probabilities), key=draw)
    log_scores = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    if not bool(mx.all(mx.isfinite(mx.exp(log_scores)))):
        raise ProtocolError('MLX Flow endpoint posterior is nonfinite')
    scores = log_scores
    if sample:
        key, draw = mx.random.split(key)
        uniform = mx.random.uniform(low=1e-7, high=1 - 1e-7, shape=scores.shape, key=draw)
        scores = scores - mx.log(-mx.log(uniform))
    action, _ = layout.project(scores)
    target = mx.array(layout.target(action))
    endpoint_score = mx.take_along_axis(log_scores, target[:, None], axis=-1).sum()
    return action, endpoint_score, key


class PolicySession:
    def __init__(self, model: MLXPolicy, *, seed: int = 0) -> None:
        self.model = model
        self.key = mx.random.key(seed)
        self._history: tuple[LayerState, ...] | None = None
        self._decisions = 0
        self._version = model.weight_version

    @property
    def history_length(self) -> int:
        return self._decisions

    @property
    def event_count(self) -> int:
        return 2 * self._decisions

    def reset(self) -> None:
        self._history = None
        self._decisions = 0
        self._version = self.model.weight_version

    def act(self, observation: Observation, space: ActionSpace) -> tuple[str, ...]:
        return self._act(observation, space, sample=False)[0]

    def sample(self, observation: Observation, space: ActionSpace) -> tuple[tuple[str, ...], mx.array]:
        return self._act(observation, space, sample=True)

    def _act(self, observation: Observation, space: ActionSpace, *,
             sample: bool) -> tuple[tuple[str, ...], mx.array]:
        if self._version != self.model.weight_version:
            raise ProtocolError('stale MLX session after a model update')
        if self._decisions >= self.model.policy_config.max_decisions:
            raise ProtocolError('MLX decision history budget exceeded')
        if space.terminal:
            return (), mx.array(0.)
        features = self.model.decision_features(observation, space, history=self._history)
        action, score, key = generate(self.model, features, self.key, sample=sample)
        space.command(action, revision=space.revision)
        history = self.model.commit_action(features, action)
        mx.eval(score, *(value for layer in history for value in (layer.memory, layer.convolution)), key)
        # Publish only after neural evaluation and legal command validation.
        self.key, self._history = key, history
        self._decisions += 1
        return action, score

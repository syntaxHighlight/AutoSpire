"""Actor/critic adapter without changing the imitation model/checkpoint schema."""

from collections.abc import Sequence
from typing import cast

import torch
from torch import Tensor, nn
from torch.distributions import Categorical

from autospire.encoding.tensors import collate
from autospire.game.actions import ActionSpace
from autospire.game.observation import Observation, ProtocolError
from autospire.policy.model import PolicyMemory, PolicyModel


class ActorCritic(nn.Module):
    def __init__(self, policy: PolicyModel) -> None:
        super().__init__()
        self.policy = policy
        width = policy.policy_config.dimension
        output = nn.Linear(width, 1)
        self.value_head = nn.Sequential(nn.Linear(width, width), nn.Tanh(), output)
        # The initial critic predicts zero; the policy is loaded without modification.
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)
        self.to(policy.device)
        self.eval()

    def encode(self, observations: Sequence[Observation]) -> PolicyMemory:
        return self.policy.encode(collate(observations, self.policy.vocabulary))

    def value(self, memory: PolicyMemory) -> Tensor:
        pooled = memory.hidden.sum(1) / memory.mask.sum(1, keepdim=True).clamp_min(1)
        return cast(Tensor, self.value_head(pooled).squeeze(-1))

    @torch.no_grad()
    def sample(
        self, observation: Observation, space: ActionSpace, *, greedy: bool = False,
    ) -> tuple[tuple[str, ...], float, float]:
        return self.sample_many([observation], [space], greedy=greedy)[0]

    @torch.no_grad()
    def sample_many(
        self, observations: Sequence[Observation], spaces: Sequence[ActionSpace],
        *, greedy: bool = False,
    ) -> list[tuple[tuple[str, ...], float, float]]:
        self.eval()
        if not observations or len(observations) != len(spaces):
            raise ProtocolError("sampling batch size mismatch")
        memory = self.encode(observations)
        prefixes: list[tuple[str, ...]] = [() for _ in spaces]
        log_probs = torch.zeros(len(spaces), device=self.policy.device)
        values = self.value(memory).tolist()
        for _ in range(self.policy.policy_config.max_action_tokens):
            active = [i for i, space in enumerate(spaces) if space.options(prefixes[i])]
            if not active:
                break
            scores = self.policy.score(
                memory.select(active), [prefixes[i] for i in active], [spaces[i] for i in active],
            )
            distribution = Categorical(logits=scores.logits)
            choices = (scores.logits.argmax(-1) if greedy
                       else distribution.sample())  # type: ignore[no-untyped-call]
            indices = torch.tensor(active, device=self.policy.device)
            log_probs[indices] += distribution.log_prob(choices)  # type: ignore[no-untyped-call]
            for b, i in enumerate(active):
                prefixes[i] += (scores.tokens[b][int(choices[b])],)
        for space, prefix in zip(spaces, prefixes, strict=True):
            if space.options(prefix):
                raise ProtocolError("action decoding resource limit exceeded")
            space.command(prefix, revision=space.revision)
        return list(zip(prefixes, log_probs.tolist(), values, strict=True))

    def evaluate_actions(
        self, observations: Sequence[Observation], spaces: Sequence[ActionSpace],
        actions: Sequence[tuple[str, ...]],
    ) -> tuple[Tensor, Tensor, Tensor]:
        self.eval()
        if not observations or len(observations) != len(spaces) or len(spaces) != len(actions):
            raise ProtocolError("actor critic batch size mismatch")
        for action, space in zip(actions, spaces, strict=True):
            space.command(action, revision=space.revision)
        memory = self.encode(observations)
        log_probs = memory.hidden.new_zeros(len(actions))
        # Conditional entropy along the recorded prefixes, not exact joint entropy.
        entropies = memory.hidden.new_zeros(len(actions))
        for step in range(max(map(len, actions))):
            active = [i for i, action in enumerate(actions) if step < len(action)]
            scores = self.policy.score(
                memory.select(active), [actions[i][:step] for i in active],
                [spaces[i] for i in active],
            )
            distribution = Categorical(logits=scores.logits)
            chosen = torch.tensor(
                [scores.tokens[b].index(actions[i][step]) for b, i in enumerate(active)],
                device=self.policy.device,
            )
            indices = torch.tensor(active, device=self.policy.device)
            log_probs = log_probs.index_add(
                0, indices, distribution.log_prob(chosen))  # type: ignore[no-untyped-call]
            entropies = entropies.index_add(
                0, indices, distribution.entropy())  # type: ignore[no-untyped-call]
        return log_probs, entropies, self.value(memory)

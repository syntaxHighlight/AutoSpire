"""Clipped PPO over complete autoregressive actions using PyTorch distributions."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from autospire.training.rl.actor import ActorCritic
from autospire.training.rl.rollout import Transition


@dataclass(frozen=True)
class PPOConfig:
    learning_rate: float = 0.00003
    gamma: float = 0.999
    gae_lambda: float = 0.95
    clip: float = 0.2
    value_coefficient: float = 0.5
    entropy_coefficient: float = 0.0
    max_grad_norm: float = 0.5
    target_kl: float = 0.02
    epochs: int = 4
    minibatch_size: int = 16

    def validate(self) -> None:
        for name in ("learning_rate", "clip", "max_grad_norm", "target_kl"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("gamma", "gae_lambda"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        for name in ("value_coefficient", "entropy_coefficient"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.epochs < 1 or self.minibatch_size < 1:
            raise ValueError("PPO epochs/minibatch_size must be positive")


def advantages(batch: list[Transition], gamma: float, gae_lambda: float) -> tuple[Tensor, Tensor]:
    """Bootstrap truncated lanes, without connecting episodes or parallel environments."""
    result = torch.empty(len(batch), dtype=torch.float32)
    following = 0.0
    for index in reversed(range(len(batch))):
        row = batch[index]
        if row.truncated:
            following = 0.0
        continuation = 0.0 if row.terminated else 1.0
        delta = row.reward + gamma * continuation * row.next_value - row.value
        following = delta + gamma * gae_lambda * continuation * following
        result[index] = following
    return result, result + torch.tensor([row.value for row in batch])


def update(
    actor: ActorCritic, optimizer: torch.optim.Optimizer, batch: list[Transition], config: PPOConfig,
) -> dict[str, float]:
    config.validate()
    if not batch:
        raise ValueError("empty PPO rollout")
    device = actor.policy.device
    advantage, returns = advantages(batch, config.gamma, config.gae_lambda)
    raw_returns = returns
    advantage_mean = float(advantage.mean())
    advantage_std = float(advantage.std(unbiased=False))
    advantage, returns = advantage.to(device), returns.to(device)
    if len(batch) > 1:
        advantage = (advantage - advantage.mean()) / advantage.std(unbiased=False).clamp_min(1e-8)
    old_log_probs = torch.tensor([row.log_prob for row in batch], device=device)
    old_values = torch.tensor([row.value for row in batch], dtype=torch.float32)
    return_variance = raw_returns.var(unbiased=False)
    critic_metrics = {
        "advantage_mean": advantage_mean, "advantage_std": advantage_std,
        "returns_mean": float(raw_returns.mean()),
        "returns_std": float(raw_returns.std(unbiased=False)),
        "value_mean": float(old_values.mean()),
        "value_error_rmse": float((raw_returns - old_values).square().mean().sqrt()),
        "explained_variance_defined": float(return_variance > 1e-12),
    }
    if return_variance > 1e-12:
        critic_metrics["value_error_relative"] = (
            critic_metrics["value_error_rmse"] / critic_metrics["returns_std"]
        )
        critic_metrics["explained_variance"] = float(
            1 - (raw_returns - old_values).var(unbiased=False) / return_variance)
    totals = dict(policy_loss=0.0, value_loss=0.0, conditional_entropy=0.0,
                  approximate_kl=0.0, clipped_fraction=0.0, gradient_norm=0.0)
    samples = updates = 0
    stopped = False
    stopping_kl = 0.0
    for _ in range(config.epochs):
        for indices in torch.randperm(len(batch)).split(config.minibatch_size):  # type: ignore[no-untyped-call]
            rows = [batch[i] for i in indices.tolist()]
            log_prob, entropy, values = actor.evaluate_actions(
                [row.observation for row in rows], [row.space for row in rows],
                [row.action for row in rows],
            )
            indices = indices.to(device)
            log_ratio = log_prob - old_log_probs[indices]
            ratio = log_ratio.exp()
            approximate_kl = ((ratio - 1) - log_ratio).mean()
            if not torch.isfinite(ratio).all() or not torch.isfinite(values).all():
                raise FloatingPointError("non-finite PPO probabilities/value")
            if float(approximate_kl.detach()) > 1.5 * config.target_kl:
                stopped = True
                stopping_kl = float(approximate_kl.detach())
                break
            objective = ratio * advantage[indices]
            clipped = ratio.clamp(1 - config.clip, 1 + config.clip) * advantage[indices]
            policy_loss = -torch.minimum(objective, clipped).mean()
            value_loss = F.mse_loss(values, returns[indices])
            loss = (policy_loss + config.value_coefficient * value_loss
                    - config.entropy_coefficient * entropy.mean())
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite PPO loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()  # type: ignore[no-untyped-call]
            norm = torch.nn.utils.clip_grad_norm_(
                actor.parameters(), config.max_grad_norm, error_if_nonfinite=True,
            )
            optimizer.step()
            values_to_log = (policy_loss, value_loss, entropy.mean(), approximate_kl,
                             ((ratio - 1).abs() > config.clip).float().mean(), norm)
            for key, value in zip(totals, values_to_log, strict=True):
                totals[key] += float(value.detach()) * len(rows)
            samples += len(rows)
            updates += 1
        if stopped:
            break
    planned_updates = config.epochs * math.ceil(len(batch) / config.minibatch_size)
    return {**{key: value / max(samples, 1) for key, value in totals.items()},
            **critic_metrics, "updates": float(updates), "kl_early_stop": float(stopped),
            "stopping_kl": stopping_kl, "planned_updates": float(planned_updates),
            "update_completion_percent": 100 * updates / planned_updates,
            "stopping_kl_ratio": stopping_kl / (1.5 * config.target_kl)}

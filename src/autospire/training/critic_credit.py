"""Full-run Monte Carlo targets and combat-local GAE for Route B."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CriticCreditStep:
    score_before: float
    in_combat: bool
    # Run-local ordinal of the most recently entered battle, or zero before the first.
    battle: int = 0
    act: int = 0
    act_progress_before: float = 0.0
    hp_fraction: float | None = None


def mc_targets(steps: Sequence[CriticCreditStep], score: float) -> tuple[float, ...]:
    """Remaining progress to the true outcome, on the Critic's [0, 1] support."""
    return tuple(min(max(score - step.score_before, 0.0), 1.0) for step in steps)


def act_remaining_targets(
    steps: Sequence[CriticCreditStep], final_act_progress: tuple[float, float, float],
) -> tuple[float, ...]:
    """Remaining progress within the current act on [0, 1] for auxiliary Critic supervision."""
    return tuple(
        min(max(final_act_progress[step.act] - step.act_progress_before, 0.0), 1.0)
        for step in steps
    )


def post_battle_hp_targets(
    steps: Sequence[CriticCreditStep], terminal_hp_fraction: float | None,
) -> tuple[float | None, ...]:
    """Post-battle HP fraction in [0, 1] for combat steps, or None outside combat / when unavailable."""
    count = len(steps)
    targets: list[float | None] = [None] * count
    next_post_hp: float | None = terminal_hp_fraction
    next_battle: int | None = None
    next_in_combat = False
    for i in reversed(range(count)):
        step = steps[i]
        if step.in_combat:
            if not next_in_combat or next_battle != step.battle:
                # Immediately followed by a non-combat step, a different battle, or run termination.
                if i + 1 < count:
                    next_post_hp = steps[i + 1].hp_fraction
                else:
                    next_post_hp = terminal_hp_fraction
            targets[i] = next_post_hp
        else:
            next_post_hp = step.hp_fraction
        next_battle = step.battle
        next_in_combat = step.in_combat
    return tuple(targets)


def policy_advantages(
    steps: Sequence[CriticCreditStep], values: Sequence[float], *, score: float,
    combat_lambda: float, rloo_advantage: float,
    victory_probs: Sequence[float] | None = None, victory_weight: float = 0.0,
    victory_target: float = 0.0,
) -> tuple[float, ...]:
    """Use leave-one-out credit outside combat and a separate GAE trace per battle.

    Each battle's final delta uses the next decision's total predicted progress,
    or the observed score when the run ends on that step.
    """
    count = len(steps)
    if len(values) != count:
        raise ValueError("Expected one frozen Critic prediction per settled step")
    use_victory = victory_probs is not None and victory_weight > 0.0
    if use_victory and len(victory_probs) != count:
        raise ValueError("Expected one frozen Critic victory probability per settled step")
    advantages = [rloo_advantage] * count
    next_prediction = (1.0 - victory_weight) * score + victory_weight * victory_target if use_victory else score
    for i in reversed(range(count)):
        step = steps[i]
        if use_victory:
            assert victory_probs is not None
            prediction = (1.0 - victory_weight) * (step.score_before + values[i]) + victory_weight * victory_probs[i]
        else:
            prediction = step.score_before + values[i]
        if step.in_combat:
            advantages[i] = next_prediction - prediction
            if i + 1 < count and steps[i + 1].in_combat and steps[i + 1].battle == step.battle:
                advantages[i] += combat_lambda * advantages[i + 1]
        next_prediction = prediction
    return tuple(advantages)

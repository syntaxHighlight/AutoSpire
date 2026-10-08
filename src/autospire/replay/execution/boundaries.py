"""Acceptance rules for source, preserved recovery, and discarded attempts."""

from enum import Enum, auto


class RecoveryBoundary(Enum):
    IN_PROCESS = auto()
    EXTERNAL_DISCARD = auto()
    REWARD = auto()
    COMBAT_TAIL = auto()


def source_windows_pending(run, *, discarded_attempt=False):
    """Unfinished inputs survive every boundary, including abandoned combat."""
    return (
        not run.potions.idle
        or run.effect_potion.pending is not None
        or run.passive_turn.pending is not None
        or run.passive_hp.pending is not None
        or run.preplay.pending is not None
        or bool(run.pending_special_reward)
        or bool(run.resources.pending_shop_relic)
        or bool(run.inferred_rest)
        or not discarded_attempt
        and (bool(run.pending_departures) or bool(run.pending_creature_combat))
    )


def recovery_windows_idle(run, boundary):
    """A discard releases attempt evidence, never an unfinished input."""
    if not isinstance(boundary, RecoveryBoundary):
        raise ValueError("unknown recovery boundary")
    discarded = boundary is RecoveryBoundary.EXTERNAL_DISCARD
    if source_windows_pending(run, discarded_attempt=discarded):
        return False
    if boundary is RecoveryBoundary.COMBAT_TAIL:
        return True
    if any(
        (
            run.resources.membership_payment,
            run.started_rewards,
            run.legacy_relic_rewards,
            run.resources.deferred_gold_reward_sequence,
        )
    ):
        return False
    if boundary is RecoveryBoundary.REWARD:
        # The reward caller separately proves energy and combat commitment
        # before sealing the branch; preserve that check's position.
        return True
    if discarded:
        return not any(
            (
                run.resources.pending_book_shop_heal,
                run.inputs.submitted_turn_end,
                run.turn_end_cards.pending_input,
                run.effect_potion.source_to_finalize,
                run.passive_turn.source_to_finalize,
                run.combat_finished,
            )
        )
    return not (run.resources.unresolved_turn_energy or run.combat_finished)


def require_source_idle(run, boundary, *, allow_finished_combat=False):
    run.check(
        not source_windows_pending(run)
        and not run.legacy_relic_rewards
        and (not run.sample_transaction.pending or allow_finished_combat and run.combat_finished),
        boundary + " has pending source obligation",
    )
    run.check(
        not (run.event_choice and run.event_choice.has_pending_rewards),
        boundary + " has pending event reward",
    )


def require_completed_inputs(run, *, abandoned_tail=None):
    """Drain checked evidence in the native input boundary's original order."""
    run.turn_end_cards.require_idle(run)
    run.passive_turn.require_idle(run)
    run.effect_potion.require_idle(run)
    run.passive_hp.require_idle(run)
    run.creature_boundary(abandoned_tail=abandoned_tail)
    run.potions.require_input_ready(run)
    run.preplay.require_idle(run)

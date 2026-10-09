"""Combat scheduling owns submission, source completion and native draining."""

from types import SimpleNamespace

from autospire.replay.execution.combat_inputs import CombatInputs
from autospire.replay.execution.input_order import InputOrder


def run_for(rows):
    order = InputOrder(rows)
    submissions = []
    ready = [False]

    def check(ok, message):
        if not ok:
            raise ValueError(message)

    def submit(run, prefix, *, source_input, **kwargs):
        ordinal = order.mark_submitted(source_input, at_index=run.index)
        submissions.append((source_input.source_index, ordinal, prefix))
        run.state['replay_evidence']['played_cards'] = ['native-pending']

    def play(run, event, event_index, *, source_input):
        submit(run, ('play_card', event['c']), source_input=source_input)

    idle = SimpleNamespace(require_idle=lambda run: None, require_drained=lambda run: None)
    run = SimpleNamespace(
        logs=rows, index=1, e=rows[1], t=rows[1]['t'], input_order=order,
        state={'round': 1, 'decision': 'combat_play', 'replay_evidence': {'played_cards': []}},
        recorder_version=6, check=check, checks={}, creature_ledger=None, creature_enabled=False,
        played_cursor=0, drawn_cursor=0, generated_cursor=0, selection_cursor=0,
        spawned_cursor=0, departure_cursor=0, flush_cursor=0,
        resources=SimpleNamespace(gold_ledger=None),
        passive_turn=SimpleNamespace(pending=None, command_ready=lambda *a, **kw: ready[0]),
        preplay=SimpleNamespace(pending=None), passive_hp=idle, blocked_auto=idle,
        effect_potion=SimpleNamespace(pending=None),
        turn_end_cards=SimpleNamespace(available=False, require_idle=lambda run: None),
        inputs=SimpleNamespace(act=submit, submit_manual_play=play),
    )
    # Real executions use Counter; only card-derived bookkeeping is needed here.
    from collections import Counter
    run.checks = Counter()
    return run, CombatInputs(rows, order), submissions, ready


def at(run, index):
    run.index, run.e = index, run.logs[index]
    run.t = run.e['t']


def test_source_completion_does_not_close_unconsumed_native_effects():
    rows = [{'t': 'header', 's': 0}, {'t': 'play', 's': 1, 'c': 9},
            {'t': 'hit', 's': 2}, {'t': 'hp', 's': 3}]
    run, scheduler, submissions, ready = run_for(rows)
    scheduler.submit_due(run)
    scheduler.after_source(run)
    assert scheduler.order.audit()[0]['source_consumed']
    assert not scheduler.order.audit()[0]['effects_complete']
    at(run, 2)
    scheduler.after_source(run)
    assert len(submissions) == 1 and scheduler.active
    ready[0] = True
    run.played_cursor = len(run.state['replay_evidence']['played_cards'])
    at(run, 3)
    scheduler.after_source(run)
    assert scheduler.order.audit()[0]['effects_complete']
    assert scheduler.active == []


def test_pending_early_end_turn_cannot_be_submitted_again_at_another_callback():
    rows = [{'t': 'header', 's': 0}, {'t': 'play', 's': 1, 'auto': True},
            {'t': 'flush', 's': 2}, {'t': 'end_turn', 's': 3, 'side': 'player', 'n': 1}]
    run, scheduler, submissions, ready = run_for(rows)
    scheduler.submit_due(run)
    assert scheduler.pending_turn.source_index == 3
    at(run, 2)
    scheduler.submit_due(run)
    scheduler.after_source(run)
    at(run, 3)
    scheduler.submit_due(run)
    scheduler.after_source(run)
    assert len(submissions) == 1
    assert scheduler.pending_turn is None and scheduler.active
    ready[0] = True
    run.played_cursor = len(run.state['replay_evidence']['played_cards'])
    scheduler.require_idle(run)
    assert scheduler.order.audit()[0]['effects_complete']


def test_card_induced_end_turn_reuses_parent_ordinal_without_native_submission():
    rows = [{'t': 'header', 's': 0}, {'t': 'play', 's': 1, 'c': 9},
            {'t': 'flush', 's': 2}, {'t': 'end_turn', 's': 3, 'side': 'player', 'n': 1}]
    run, scheduler, submissions, ready = run_for(rows)
    parent = scheduler._submit_play(run, 1)
    run.state['round'] = 2
    scheduler.satisfy_card_turn(run, parent, rows[1], 1, 1, {}, {})
    scheduler.after_source(run)
    assert len(submissions) == 1
    assert scheduler.pending_turn.parent == parent.key
    at(run, 3)
    scheduler.submit_due(run)
    ready[0] = True
    run.played_cursor = len(run.state['replay_evidence']['played_cards'])
    scheduler.after_source(run)
    audit = scheduler.order.audit()
    assert [entry['ordinal'] for entry in audit] == [0, 0]
    assert audit[1]['derived'] and all(entry['effects_complete'] for entry in audit)


def test_duplicate_sequence_numbers_bind_by_source_position():
    rows = [{'t': 'header', 's': 0}, {'t': 'play', 's': 1, 'c': 9},
            {'t': 'resume', 's': 0}, {'t': 'play', 's': 1, 'c': 9}]
    run, scheduler, submissions, ready = run_for(rows)
    ready[0] = True
    run.played_cursor = len(run.state['replay_evidence']['played_cards'])
    scheduler.submit_due(run)
    run.played_cursor = len(run.state['replay_evidence']['played_cards'])
    scheduler.after_source(run)
    at(run, 3)
    scheduler.submit_due(run)
    run.played_cursor = len(run.state['replay_evidence']['played_cards'])
    scheduler.after_source(run)
    assert [index for index, _, _ in submissions] == [1, 3]
    assert [ordinal for _, ordinal, _ in submissions] == [0, 1]


def test_suspended_selection_retains_combat_parent_until_child_finishes():
    rows = [{'t': 'header', 's': 0}, {'t': 'play', 's': 1, 'c': 9},
            {'t': 'pick', 's': 2, 'selector': 'human'}]
    run, scheduler, _, _ = run_for(rows)
    parent = scheduler._submit_play(run, 1)
    run.played_cursor = len(run.state['replay_evidence']['played_cards'])
    run.state['decision'] = 'card_select'
    scheduler.after_source(run)
    assert scheduler.selection_parent == parent
    assert not scheduler.order.audit()[0]['effects_complete']
    at(run, 2)
    child = scheduler.order.prepare(2, parent=parent)
    scheduler.order.mark_submitted(child, at_index=2)
    scheduler.order.consume_source(child, at_index=2)
    run.state['decision'] = 'combat_play'
    scheduler.finish_drained(run)
    assert scheduler.active
    scheduler.order.finish_effects(child, at_index=2)
    scheduler.finish_drained(run)
    assert not scheduler.active


def test_native_pending_selection_cause_retains_combat_parent():
    rows = [{'t': 'header', 's': 0}, {'t': 'play', 's': 1, 'c': 9}]
    run, scheduler, _, _ = run_for(rows)
    scheduler.submit_due(run)
    run.played_cursor = len(run.state['replay_evidence']['played_cards'])
    run.state['replay_evidence']['pending_selection_cause'] = {'card_ref': 'card'}
    scheduler.after_source(run)
    assert scheduler.active
    run.state['replay_evidence']['pending_selection_cause'] = None
    scheduler.require_idle(run)
    assert scheduler.order.audit()[0]['effects_complete']

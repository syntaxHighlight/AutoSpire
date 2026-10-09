from autospire.replay.execution.samples import SampleTransaction, execution_order


def test_publish_keeps_early_parent_before_choice_despite_completion_sequence():
    transaction = SampleTransaction()
    parent = dict(sequence=30, submission_index=12, execution_ordinal=0, action=["potion"])
    child = dict(sequence=20, submission_index=12, execution_ordinal=1, action=["select_cards"])
    transaction.record(parent, combat=True)
    transaction.record(child, combat=True)
    transaction.commit_combat()

    assert transaction.publish(chronological=True) == [parent, child]


def test_source_position_orders_restored_segments_when_ordinals_restart():
    earlier = dict(sequence=90, submission_index=10, execution_ordinal=4)
    restored = dict(sequence=30, submission_index=20, execution_ordinal=0)
    assert sorted([restored, earlier], key=execution_order) == [earlier, restored]


def test_historical_samples_keep_source_order_without_mutation():
    samples = [dict(sequence=3), dict(sequence=1)]
    assert sorted(samples, key=execution_order) == [dict(sequence=1), dict(sequence=3)]
    assert samples == [dict(sequence=3), dict(sequence=1)]

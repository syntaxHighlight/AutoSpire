"""Explicit synthetic v4 completions for test-created native journals.

These factories never upgrade a captured nonempty old history. Physical native
validation belongs to test_turn_end_card_evidence's real engine harness.
"""
from copy import deepcopy


def synthetic_completion(first, *, cursor, target='Discard', ethereal=False, cancelled=False,
                         play_cancelled=False):
    row = deepcopy(first)
    row.update(cursor=cursor, stage='operation_completed', error=None,
               destination=None, index=None, receipt_cursor=None, result_success=None,
               result_old_pile=None, result_target_pile=None, position=None, skip_visuals=None,
               caused_by_ethereal=ethereal, cancellation_reason=None, native_is_ending=None,
               first_cursor=first['cursor'], disposition='ending_cancelled' if cancelled else 'transferred',
               target_pile=None if cancelled else target, play_cancelled=play_cancelled)
    return row


def synthetic_journal(rows):
    """Finish a test-generated diagnostic stream; its identity is the test input."""
    result, firsts = [], {}
    for original in rows:
        row = deepcopy(original)
        row.update(cursor=len(result), cancellation_reason=row.get('cancellation_reason'),
                   native_is_ending=row.get('native_is_ending'),
                   caused_by_ethereal=row.get('caused_by_ethereal'))
        if row['stage'] == 'authorized':
            firsts[row['operation_id']] = row
        result.append(row)
        if row['stage'] in ('to_result_completed', 'to_result_cancelled'):
            first = firsts[row['operation_id']]
            result.append(synthetic_completion(first, cursor=len(result),
                target=row['result_target_pile'], ethereal=row.get('caused_by_ethereal') is True,
                cancelled=row['stage'] == 'to_result_cancelled',
                play_cancelled=any(r['operation_id'] == row['operation_id']
                                   and r['stage'] == 'to_play_cancelled' for r in result)))
    return result

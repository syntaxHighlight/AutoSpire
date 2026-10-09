"""Source-constrained candidate paths accept the first fully validated execution."""

import pytest

from autospire.replay.recovery.input_search import (
    InputAmbiguity,
    SearchAttempt,
    SearchBudget,
    SearchBudgetExceeded,
    activate,
    before_engine_start,
    resolve_input,
    run_search,
)


def resolve(site, candidates):
    return resolve_input(site, candidates, key=lambda value: value['key'], message='missing input')


def execute(body, *, prefix=None):
    try:
        return body()
    except InputAmbiguity as error:
        return {'success': False, 'input_ambiguity': error.as_dict(),
                'error': str(error)}, prefix if prefix is not None else []
    except ValueError as error:
        return {'success': False, 'error': str(error)}, []


def test_no_ambiguity_preserves_original_tuple_and_off_does_not_retry():
    result = ({'success': True}, [])
    assert run_search(lambda: result, SearchBudget(), 'ordinary') is result
    calls = []

    def factory():
        calls.append(1)
        return execute(lambda: resolve('site', [{'key': 1}, {'key': 2}]))

    budget = SearchBudget(0)
    outcome = run_search(factory, budget, 'ordinary')
    assert len(calls) == 1 and outcome[0]['input_ambiguity']
    assert budget.replays == 0


def test_first_validated_nested_path_rebinds_fresh_native_objects():
    calls, returned = [], []

    def body():
        generation = len(calls)
        first = resolve('first', [{'key': i, 'ref': object()} for i in (1, 2)])
        returned.append(first['ref'])
        if first['key'] == 1:
            raise ValueError('source contradicted')
        second = resolve('second', [{'key': i, 'ref': object()} for i in (3, 4)])
        if second['key'] == 3:
            raise ValueError('source contradicted')
        return {'success': True, 'generation': generation}, [{'selected': second['key']}]

    def factory():
        calls.append(1)
        return execute(body)

    result, samples = run_search(factory, SearchBudget(8), 'ordinary')
    assert result['input_search']['status'] == 'feasible'
    assert samples == [{'selected': 4}]
    assert len(calls) == 5 and len(set(returned)) == len(returned)


@pytest.mark.parametrize('solutions,status', [(0, 'no_solution'), (2, 'feasible')])
def test_no_solution_retains_prefix_and_multiple_possible_paths_accept_first(solutions, status):
    prefix = []

    def body():
        selected = resolve('site', [{'key': 1}, {'key': 2}])
        return {'success': selected['key'] <= solutions}, [{'branch': selected['key']}]

    result, samples = run_search(lambda: execute(body, prefix=prefix), SearchBudget(), 'ordinary')
    assert result['input_search']['status'] == status
    if solutions:
        assert samples == [{'branch': 1}] and result['success']
    else:
        assert samples is prefix and 'input_ambiguity' in result


def test_first_solution_on_last_allowed_attempt_is_accepted():
    def body():
        resolve('site', [{'key': 1}, {'key': 2}])
        return {'success': True}, []

    result, _ = run_search(lambda: execute(body), SearchBudget(1), 'ordinary')
    assert result['input_search']['status'] == 'feasible'
    assert result['input_search']['solutions'] == 1 and result['success']


@pytest.mark.parametrize('changed', [[], [{'key': 1}], [{'key': 2}, {'key': 1}],
                                   [{'key': 1}, {'key': 3}]])
def test_planned_candidate_drift_is_conservative(changed):
    calls = []

    def body():
        choices = [{'key': 1}, {'key': 2}] if len(calls) == 1 else changed
        resolve('site', choices)
        return {'success': True}, []

    def factory():
        calls.append(1)
        return execute(body)

    result, _ = run_search(factory, SearchBudget(), 'ordinary')
    assert result['input_search']['status'] == 'replay_mismatch'
    assert not result['success']


def test_site_drift_and_missing_planned_site_are_not_successful_leaves():
    for drift in ('changed', 'missing'):
        calls = []

        def body():
            if len(calls) == 1:
                resolve('site', [{'key': 1}, {'key': 2}])
            elif drift == 'changed':
                resolve('new-site', [{'key': 1}, {'key': 2}])
            return {'success': True}, []

        def factory():
            calls.append(1)
            return execute(body)

        assert run_search(factory, SearchBudget(), 'ordinary')[0]['input_search'][
            'status'] == 'replay_mismatch'


def test_duplicate_keys_and_repeated_shared_site_drift_are_explicit_mismatches():
    with pytest.raises(ValueError, match='duplicate candidate keys'):
        SearchAttempt().resolve('site', [1, 1], key=lambda value: value, message='ambiguous')
    attempt = SearchAttempt()
    assert attempt.resolve('site', [1], key=lambda value: value, message='ambiguous') == 1
    assert attempt.resolve('site', [1], key=lambda value: value, message='ambiguous') == 1
    with pytest.raises(ValueError, match='candidate keys changed'):
        attempt.resolve('site', [1, 2], key=lambda value: value, message='ambiguous')


def test_context_reset_after_exception_and_nested_activation():
    outer, inner = SearchAttempt(), SearchAttempt()
    with activate(outer):
        with pytest.raises(RuntimeError), activate(inner):
            resolve('site', [{'key': 1}])
            raise RuntimeError('failure')
        resolve('site', [{'key': 1}])
    assert resolve('site', [{'key': 1}]) == {'key': 1}
    with pytest.raises(InputAmbiguity):
        resolve('site', [{'key': 1}, {'key': 2}])
    with pytest.raises(ValueError, match='missing input'):
        resolve('site', [])


def test_engine_start_budget_limits_retries_but_not_deterministic_baseline():
    budget = SearchBudget(1)

    def body():
        before_engine_start()
        before_engine_start()
        resolve('site', [{'key': 1}, {'key': 2}])
        return {'success': True}, []

    result, _ = run_search(lambda: execute(body), budget, 'ordinary')
    assert result['input_search']['status'] == 'exhausted'
    assert budget.baseline_engine_starts == 2 and budget.engine_starts == 1
    before_engine_start()  # The factory context must have been removed.


def test_strategy_paths_are_isolated_and_share_retry_budget():
    budget = SearchBudget(1)

    def body():
        choice = resolve('same-site', [{'key': 1}, {'key': 2}])
        return {'success': choice['key'] == 1}, []

    first = run_search(lambda: execute(body), budget, 'ordinary')
    second = run_search(lambda: execute(body), budget, 'native')
    assert first[0]['input_search']['status'] == 'feasible'
    assert second[0]['input_search']['status'] == 'exhausted'
    assert second[0]['input_search']['strategy'] == 'native'


def test_request_must_match_structured_result_not_error_string():
    def factory():
        result, samples = execute(lambda: resolve('site', [{'key': 1}, {'key': 2}]))
        result.pop('input_ambiguity', None)
        return result, samples

    budget = SearchBudget()
    assert run_search(factory, budget, 'ordinary')[0]['input_search']['status'] == 'replay_mismatch'
    assert budget.replays == 0


def test_restart_error_on_ambiguity_does_not_prune_nested_search():
    def factory():
        def body():
            resolve('site', [{'key': 1}, {'key': 2}])
            return {'source_complete': True}, []
        result, samples = execute(body)
        if result.get('input_ambiguity'):
            result['restart_error'] = 'abandoned attempt failed validation'
        return result, samples

    assert run_search(factory, SearchBudget(), 'ordinary')[0]['input_search']['status'] == 'feasible'


def test_recording_exit_is_accepted_but_restart_contradiction_is_not():
    def factory():
        def body():
            choice = resolve('site', [{'key': 1}, {'key': 2}])
            result = {'recording_end': {'checked': True}}
            if choice['key'] == 2:
                result['restart_error'] = 'source contradicted'
            return result, [{'branch': choice['key']}]
        return execute(body)

    result, samples = run_search(factory, SearchBudget(), 'ordinary')
    assert result['input_search']['status'] == 'feasible' and samples == [{'branch': 1}]


def test_request_serialization_does_not_expose_mutable_internal_keys():
    error = InputAmbiguity({'source_index': 1}, [{'slot': 1}, {'slot': 2}], 'ambiguous')
    marker = error.as_dict()
    marker['site']['source_index'] = 4
    marker['candidate_keys'][0]['slot'] = 9
    assert error.as_dict()['site'] == {'source_index': 1}
    assert error.as_dict()['candidate_keys'] == [{'slot': 1}, {'slot': 2}]


def test_first_solution_stops_before_remaining_candidates_exhaust_budget():
    calls = []
    prefix = []

    def body():
        resolve('site', [{'key': i} for i in range(20)])
        return {'success': True}, [{'branch': len(calls)}]

    def factory():
        calls.append(1)
        return execute(body, prefix=prefix)

    result, samples = run_search(factory, SearchBudget(2), 'ordinary')
    assert result['input_search']['status'] == 'feasible'
    assert not result['input_search']['exhausted']
    assert result['input_search']['solutions'] == 1
    assert len(calls) == 2 and samples == [{'branch': 2}]


@pytest.mark.parametrize('limit', [0, 32])
def test_baseline_candidate_enumeration_exhaustion_has_audit_without_request(limit):
    baseline = ({'success': False, 'input_search_budget_exhausted': True}, [{'prefix': True}])
    result, samples = run_search(lambda: baseline, SearchBudget(limit), 'ordinary')
    assert result['input_search']['status'] == 'exhausted'
    assert result['input_search']['attempts'] == 0
    assert samples is baseline[1]


def test_retry_candidate_enumeration_exhaustion_retains_baseline_prefix():
    calls = []
    prefix = [{'prefix': True}]

    def factory():
        calls.append(1)
        if len(calls) == 1:
            return execute(lambda: resolve('site', [{'key': 1}, {'key': 2}]), prefix=prefix)
        resolve('site', [{'key': 1}, {'key': 2}])
        return {'success': False, 'input_search_budget_exhausted': True}, [{'unsafe': True}]

    result, samples = run_search(factory, SearchBudget(), 'ordinary')
    assert result['input_search']['status'] == 'exhausted'
    assert result['input_search']['attempts'] == 1
    assert samples is prefix


@pytest.mark.parametrize('change', ['fresh_refs', 'model', 'action', 'unprojectable',
                                  'missing_sample', 'completed_combats'])
def test_feasible_leaf_must_preserve_real_validated_prefix(change):
    import json
    import re
    from copy import deepcopy

    from tests.replay.recovery.test_projection import opening

    state = opening()
    sample = {'sequence': 27, 'action': ['end_turn'],
              'observation': {k: v for k, v in state.items() if k != 'replay_evidence'}}
    prefix = [sample]
    refs = sorted(set(re.findall(r'"([0-9a-f]{32})"', json.dumps(sample))))
    mapping = {ref: f'{len(refs) - index:032x}' for index, ref in enumerate(refs)}

    def renamed(value):
        if type(value) is str:
            return mapping.get(value, value)
        if type(value) is list:
            return [renamed(item) for item in value]
        if type(value) is dict:
            return {mapping.get(key, key): renamed(item) for key, item in value.items()}
        return value

    following = renamed(deepcopy(sample))
    cards = following['observation']['autospire']['cards']
    draw = iter(sorted((card for card in cards if card['zone'] == 'draw'),
                       key=lambda card: card['ref']))
    following['observation']['autospire']['cards'] = [
        next(draw) if card['zone'] == 'draw' else card for card in cards]
    if change == 'model':
        following['observation']['autospire']['state']['player']['gold'] += 1
    elif change == 'action':
        following['action'] = next(action['tokens'] for action in
            following['observation']['autospire']['legal_actions']
            if action['tokens'][0] == 'play_card')
    elif change == 'unprojectable':
        following.pop('observation')

    def factory():
        def body():
            selected = resolve('site', [{'key': 1}, {'key': 2}])
            if selected['key'] == 2:
                return {'success': False, 'error': 'source contradicted', 'completed_combats': 1}, prefix
            return ({'success': True, 'completed_combats': int(change != 'completed_combats')},
                    [] if change == 'missing_sample' else [following])
        result, samples = execute(body, prefix=prefix)
        if result.get('input_ambiguity'):
            result['completed_combats'] = 1
        return result, samples

    result, samples = run_search(factory, SearchBudget(), 'ordinary', ascension=10)
    if change == 'fresh_refs':
        assert result['input_search']['status'] == 'feasible'
        assert samples == [following] and samples[0] is following
    else:
        assert result['input_search']['status'] == 'replay_mismatch'
        assert samples is prefix and not result['success']


@pytest.mark.parametrize('drift', ['model', 'missing', 'completed_combats'])
def test_validated_path_does_not_visit_later_drifting_candidates(drift):
    from copy import deepcopy

    from tests.replay.recovery.test_projection import opening

    sample = {'sequence': 27, 'observation': opening(), 'action': ['end_turn']}
    prefix = [sample]
    changed = deepcopy(sample)
    changed['observation']['autospire']['state']['player']['gold'] += 1

    def factory():
        def body():
            choice = resolve('site', [{'key': 1}, {'key': 2}])
            if choice['key'] == 1:
                return {'success': True, 'completed_combats': 1}, prefix
            return ({'success': False, 'error': 'source contradicted',
                     'completed_combats': int(drift != 'completed_combats')},
                    [] if drift == 'missing' else [changed] if drift == 'model' else prefix)
        result, samples = execute(body, prefix=prefix)
        if result.get('input_ambiguity'):
            result['completed_combats'] = 1
        return result, samples

    result, samples = run_search(factory, SearchBudget(), 'ordinary', ascension=10)
    assert result['input_search']['status'] == 'feasible'
    assert result['input_search']['solutions'] == 1
    assert result['input_search']['attempts'] == 1
    assert samples is prefix and result['success']


@pytest.mark.parametrize('limit', [-1, True, '32', 1.0])
def test_invalid_budget(limit):
    with pytest.raises(ValueError):
        SearchBudget(limit)


def test_budget_exception_type_and_factory_exception_reset():
    with pytest.raises(SearchBudgetExceeded):
        SearchBudget(0).reserve_replay()

    def factory():
        resolve('site', [{'key': 1}])
        raise RuntimeError('unexpected')

    with pytest.raises(RuntimeError):
        run_search(factory, SearchBudget(), 'ordinary')
    assert resolve('site', [{'key': 1}]) == {'key': 1}


@pytest.mark.parametrize('kind', ['replays', 'engine_starts', 'candidate_enumeration'])
def test_exhaustion_audit_names_the_limiting_budget(kind):
    def body():
        if kind == 'engine_starts':
            before_engine_start()
            before_engine_start()
        resolve('site', [{'key': 1}, {'key': 2}])
        if kind == 'candidate_enumeration':
            return {'input_search_budget_exhausted': True}, []
        return {'success': False}, []

    result, _ = run_search(lambda: execute(body), SearchBudget(1), 'reconstruction')
    assert result['input_search']['status'] == 'exhausted'
    assert result['input_search']['exhausted_by'] == kind


def test_search_exports_first_prefix_difference_without_replacing_baseline():
    from copy import deepcopy

    from tests.replay.recovery.test_acceptance import label

    prefix = [label()]

    def body():
        choice = resolve('site', [{'key': 1}, {'key': 2}])
        if choice['key'] == 2:
            return {'success': False}, []
        following = deepcopy(prefix)
        following[0]['replay_resume_sequence'] = 9
        return {'success': True}, following

    result, samples = run_search(lambda: execute(body, prefix=prefix), SearchBudget(),
                                 'reconstruction', ascension=10)
    assert samples is prefix
    assert result['input_search']['reason'] == 'validated prefix differs'
    assert result['input_search']['prefix_difference'] == {
        'sequence': 27, 'occurrence': 0, 'field': 'replay_resume_sequence'}


def test_first_complete_candidate_is_accepted_without_visiting_another_candidate():
    visited = []

    def body():
        choice = resolve('same-card', [{'key': 0}, {'key': 1}])
        visited.append(choice['key'])
        assert choice['key'] == 0, 'must not search for uniqueness after a validated path'
        return {'source_complete': True}, [{'selected': 0}]

    result, samples = run_search(lambda: execute(body), SearchBudget(1), 'reconstruction')
    assert result['input_search']['status'] == 'feasible'
    assert result['input_search']['policy'] == 'first_validated_path'
    assert result['input_search']['solutions'] == 1
    assert samples == [{'selected': 0}] and visited == [0]

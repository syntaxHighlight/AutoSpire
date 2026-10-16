"""Exercise source construction against a deterministic external engine protocol."""

import gzip
import hashlib
import json
import sys

import pytest

from autospire.replay_next.compiler import compile_replay

# Two identical cards have different native continuation behavior: only the
# second returns to the hand. The source consumes the same object twice.
ENGINE = '''
import json, sys
step = 0
chosen = None
def frame():
    refs = ['a', 'b'] if step == 0 else ['b'] if step == 1 else []
    cards = [dict(ref=r, kind='CARD.DEFEND_IRONCLAD', zone='hand', index=i,
                  upgrade=0) for i,r in enumerate(refs)]
    state = dict(type='decision', decision='combat_play', player={'hp': 80},
                 context={'act':1, 'floor':0}, round=1)
    extension = dict(schema='autospire-observation-v2', state=state,
                     revision=str(step), cards=cards, enemies=[], potions=[],
                     legal_actions=[dict(tokens=['play_card', c['ref']],
                        command=dict(cmd='action',action='play_card',args={'card_index':c['index']}))
                        for c in cards])
    return dict(**state, autospire=extension,
                replay_operation=dict(executed=True,completed=True))
print(json.dumps({'type':'ready', 'replay_execution_version':1}),flush=True)
for line in sys.stdin:
    command=json.loads(line)
    if command['cmd']=='quit': break
    if command['cmd']=='start_run':step=0
    elif command['cmd']=='replay_action':
        if step==0:chosen=['a','b'][command['args']['card_index']]
        step+=1
    print(json.dumps(frame()),flush=True)
'''


@pytest.fixture
def protocol_source(tmp_path, monkeypatch):
    engine = tmp_path / 'engine'
    entry = engine / 'src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll'
    entry.parent.mkdir(parents=True)
    entry.write_text(ENGINE)
    monkeypatch.setenv('AUTOSPIRE_DOTNET', sys.executable)
    rows = [
        dict(t='header', s=0, floor=0, act=1, replay_version=7, build_id='v0.111.0',
             character='IRONCLAD', seed='search-contract', ascension=0, player_count=1,
             game_mode='standard', modifiers=[], mods=[]),
        dict(t='act', s=1, floor=0, act=1, name='UNDERDOCKS'),
        dict(t='combat_start', s=2, floor=0, act=1, combat_id='test', attempt_id=0, enemies=[]),
        dict(t='play', s=3, floor=0, act=1, c=1, id='DEFEND_IRONCLAD', up=0, auto=False),
        dict(t='play', s=4, floor=0, act=1, c=1, id='DEFEND_IRONCLAD', up=0, auto=False),
        dict(t='end', s=5, floor=0, act=1, capture_status='complete'),
    ]
    raw = b'\n'.join(json.dumps(row).encode() for row in rows)
    path = tmp_path / 'source.gz'
    path.write_bytes(gzip.compress(raw))
    return dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest(),
                run_hash='search-contract', build_id='v0.111.0'), engine


def test_later_binding_failure_retries_the_other_instance(protocol_source):
    source, engine = protocol_source
    result = compile_replay(source, engine, verify=True, search_limit=4)
    assert result['error'] == 'source_eof'
    assert result['search_backtracks'] == 1
    assert [i['args']['card_index'] for i in result['program']['instructions']] == [1, 0]
    assert result['actions'] == 2
    assert all(not r.get('abandoned') for r in result['records'])


def test_exhausted_budget_keeps_the_first_complete_operation(protocol_source):
    source, engine = protocol_source
    result = compile_replay(source, engine, verify=True, search_limit=0)
    assert result['actions'] == 1
    assert result['program']['instructions'][0]['args']['card_index'] == 0
    assert 'budget_exhausted' in result['error']


def test_backtrack_distance_does_not_cross_the_configured_limit(protocol_source):
    source, engine = protocol_source
    result = compile_replay(source, engine, verify=True, search_limit=4, backtrack_limit=0)
    assert result['actions'] == 1
    assert result['search_backtracks'] == 0


def test_native_command_rejection_can_try_another_candidate(protocol_source):
    source, engine = protocol_source
    entry = engine / 'src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll'
    entry.write_text(ENGINE.replace("        step+=1", """        if step==0 and chosen=='a':
            print(json.dumps(dict(type='error',message='candidate refused',replay_rejection=True)),flush=True)
            continue
        step+=1"""))
    result = compile_replay(source, engine, verify=True, search_limit=4)
    assert result['actions'] == 2
    assert result['search_backtracks'] == 1


def test_engine_crash_does_not_eliminate_a_candidate(protocol_source):
    source, engine = protocol_source
    entry = engine / 'src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll'
    entry.write_text(ENGINE.replace("    elif command['cmd']=='replay_action':", """    elif command['cmd']=='replay_action':
        sys.exit(2)"""))
    result = compile_replay(source, engine, verify=True, search_limit=4)
    assert result['status'] == 'failed'
    assert result['search_backtracks'] == 0
    assert 'closed stdout' in result['error']


def test_unsupported_source_input_is_not_a_candidate_failure(protocol_source):
    source, engine = protocol_source
    from pathlib import Path
    rows = [json.loads(line) for line in gzip.decompress(Path(source['path']).read_bytes()).splitlines()]
    rows[4] = dict(rows[4], t='decision', decision_id=1, decision_type='unsupported-future-input')
    raw = b'\n'.join(json.dumps(row).encode() for row in rows)
    Path(source['path']).write_bytes(gzip.compress(raw))
    source['sha256'] = hashlib.sha256(raw).hexdigest()
    result = compile_replay(source, engine, verify=True, search_limit=4)
    assert result['search_backtracks'] == 0
    assert 'unsupported decision' in result['error']


def test_nested_choices_rebuild_bindings_without_splicing_branches(protocol_source):
    from pathlib import Path
    source, engine = protocol_source
    script = ENGINE.replace("refs = ['a', 'b'] if step == 0 else ['b'] if step == 1 else []", "refs = [['a','b','c','d'], ['c','d','b'], ['b','d'], ['d'], []][step]")
    script = script.replace("kind='CARD.DEFEND_IRONCLAD'", "kind='CARD.' + ('DEFEND_IRONCLAD' if r in ['a','b'] else 'STRIKE_IRONCLAD')")
    (engine / 'src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll').write_text(script)
    rows = [json.loads(line) for line in gzip.decompress(Path(source['path']).read_bytes()).splitlines()]
    other = dict(rows[3], c=2, id='STRIKE_IRONCLAD')
    rows = rows[:4] + [other, rows[4], other, rows[5]]
    for index, row in enumerate(rows):
        row['s'] = index
    raw = b'\n'.join(json.dumps(row).encode() for row in rows)
    Path(source['path']).write_bytes(gzip.compress(raw))
    source['sha256'] = hashlib.sha256(raw).hexdigest()
    result = compile_replay(source, engine, verify=True, search_limit=12)
    assert result['error'] == 'source_eof'
    assert result['search_backtracks'] == 2
    assert [i['args']['card_index'] for i in result['program']['instructions']] == [1, 1, 0, 0]
    assert result['actions'] == 4


def test_global_time_budget_does_not_publish_an_unexecuted_prefix(protocol_source):
    source, engine = protocol_source
    result = compile_replay(source, engine, verify=True, time_budget=0)
    assert result['status'] == 'failed'
    assert 'program' not in result
    assert 'compilation time limit' in result['error']


def test_transform_invalidates_the_consumed_identity_without_a_deck_scan(protocol_source):
    from pathlib import Path
    source, engine = protocol_source
    script = ENGINE.replace("refs = ['a', 'b'] if step == 0 else ['b'] if step == 1 else []", "refs = ['b'] if step < 2 else []").replace("kind='CARD.DEFEND_IRONCLAD'", "kind='CARD.DEFEND_IRONCLAD' if step == 0 else 'CARD.STRIKE_IRONCLAD'")
    (engine / 'src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll').write_text(script)
    rows = [json.loads(line) for line in gzip.decompress(Path(source['path']).read_bytes()).splitlines()]
    rows = rows[:4] + [dict(t='transform', s=4, act=1, floor=0, from_c=1, to_c=2),
                       dict(rows[4], c=2, id='STRIKE_IRONCLAD'), rows[5]]
    for i, row in enumerate(rows):
        row['s'] = i
    raw = b'\n'.join(json.dumps(row).encode() for row in rows)
    Path(source['path']).write_bytes(gzip.compress(raw))
    source['sha256'] = hashlib.sha256(raw).hexdigest()
    result = compile_replay(source, engine, verify=True)
    assert result['actions'] == 2, result['error']
    assert result['error'] == 'source_eof'


def test_failed_branch_start_keeps_the_earlier_executable_prefix(protocol_source):
    source, engine = protocol_source
    entry = engine / 'src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll'
    script = ENGINE.replace('import json, sys', 'import json, sys\nfrom pathlib import Path')
    script = script.replace("if command['cmd']=='start_run':step=0", """if command['cmd']=='start_run':
        counter=Path(__file__).with_suffix('.count')
        launches=int(counter.read_text())+1 if counter.exists() else 1
        counter.write_text(str(launches))
        if launches==2:sys.exit(2)
        step=0""")
    entry.write_text(script)
    result = compile_replay(source, engine, verify=True, search_limit=4)
    assert result['actions'] == 1
    assert result['failure_kind'] == 'infrastructure'
    assert result['program']['instructions'][0]['args']['card_index'] == 0


def test_first_path_choices_do_not_spend_retry_budget(protocol_source):
    from pathlib import Path
    source, engine = protocol_source
    rows = [json.loads(line) for line in gzip.decompress(Path(source['path']).read_bytes()).splitlines()]
    rows[4]['c'] = 2
    raw = b'\n'.join(json.dumps(row).encode() for row in rows)
    Path(source['path']).write_bytes(gzip.compress(raw))
    source['sha256'] = hashlib.sha256(raw).hexdigest()
    result = compile_replay(source, engine, verify=True, search_limit=0)
    assert result['actions'] == 2
    assert result['search_attempts'] == 0
    assert result['search_backtracks'] == 0


def test_one_retry_budget_executes_one_alternative(protocol_source):
    source, engine = protocol_source
    result = compile_replay(source, engine, verify=True, search_limit=1)
    assert result['actions'] == 2
    assert result['search_attempts'] == result['search_backtracks'] == 1


def test_event_position_orders_same_kind_without_removing_alternatives():
    from autospire.replay_next.candidates import event_candidates
    kind = 'POTIONS.pages.INITIAL.options.POTION'
    offer = dict(decision_type='event', event_id='POTIONS', options=[
        dict(option_index=i, option_id=kind, selectable=True) for i in range(3)])
    frame = dict(decision='event_choice', autospire={'choices': [
        dict(index=i, kind=kind, enabled=True, context='EVENT.POTIONS:INITIAL')
        for i in range(3)]})
    candidates = event_candidates(frame, dict(option_index=2, option_id=kind), offer)
    assert [c['index'] for c in candidates] == [2, 0, 1]


def test_missing_native_enemy_surface_preserves_the_executable_prefix(protocol_source):
    from pathlib import Path
    source, engine = protocol_source
    entry = engine / 'src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll'
    entry.write_text(ENGINE.replace('enemies=[]', 'enemies=None'))
    rows = [json.loads(line) for line in gzip.decompress(Path(source['path']).read_bytes()).splitlines()]
    rows[2]['enemies'] = [dict(cid=1, id='SLIME')]
    rows[4]['target_cid'] = 1
    raw = b'\n'.join(json.dumps(row).encode() for row in rows)
    Path(source['path']).write_bytes(gzip.compress(raw))
    source['sha256'] = hashlib.sha256(raw).hexdigest()
    result = compile_replay(source, engine, verify=True, search_limit=0)
    assert result['actions'] == 1
    assert result['status'] == 'verified_prefix'


@pytest.mark.parametrize('invalid_slot', [None, '0', True, -1])
def test_potion_receipt_retries_same_kind_event_option(protocol_source, invalid_slot):
    from pathlib import Path
    source, engine = protocol_source
    entry = engine / 'src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll'
    entry.write_text('''
import json, sys
chosen = None
def frame():
    state = dict(type='decision', decision='event_choice' if chosen is None else 'map_select',
                 player={'hp':80}, context={'act':1, 'floor':0})
    choices = [dict(ref=str(i),index=i,kind='TEST.pages.INITIAL.options.POTION',
        enabled=True,context='EVENT.TEST:INITIAL',action='choose_option',argument='option_index')
        for i in range(2)] if chosen is None else []
    potions = [dict(ref='p'+str(i), index=i, kind='POTION.'+kind)
        for i,kind in enumerate(['A','B']) if i != chosen]
    extension = dict(schema='autospire-observation-v2',state=state,revision=str(chosen),
        cards=[],enemies=[],potions=potions,choices=choices,
        legal_actions=[dict(tokens=['choose_option',c['ref']],command=dict(
            cmd='action',action='choose_option',args={'option_index':c['index']})) for c in choices])
    return dict(**state,autospire=extension,replay_operation=dict(executed=True,completed=True))
print(json.dumps({'type':'ready','replay_execution_version':1}),flush=True)
for line in sys.stdin:
    command=json.loads(line)
    if command['cmd']=='quit':break
    if command['cmd']=='start_run':chosen=None
    elif command['cmd']=='replay_action':chosen=command['args']['option_index']
    print(json.dumps(frame()),flush=True)
''')
    rows = [json.loads(line) for line in gzip.decompress(Path(source['path']).read_bytes()).splitlines()]
    kind = 'TEST.pages.INITIAL.options.POTION'
    rows = rows[:2] + [
        dict(t='decision', decision_type='event', decision_id=1, event_id='TEST', options=[
            dict(option_index=i,option_id=kind,selectable=True) for i in range(2)]),
        dict(t='outcome', decision_type='event', decision_id=1, outcome='chosen',
             option_index=1, option_id=kind),
        dict(t='potion_dropped', id='A'), rows[-1]]
    if invalid_slot is not None:
        rows[4]['potion_index'] = invalid_slot
    for index, row in enumerate(rows):
        row.update(s=index, act=1, floor=0)
    raw = b'\n'.join(json.dumps(row).encode() for row in rows)
    Path(source['path']).write_bytes(gzip.compress(raw))
    source['sha256'] = hashlib.sha256(raw).hexdigest()
    result = compile_replay(source, engine, verify=True, search_limit=1)
    if invalid_slot is not None:
        assert result['failure_kind'] == 'source'
        assert result['search_backtracks'] == 0
        return
    assert result['error'] == 'source_eof'
    assert result['search_backtracks'] == 1
    assert result['program']['instructions'][0]['args'] == {'option_index': 0}
    assert result['search_failures'][0]['at']['index'] == 4


def test_source_inferred_end_turn_does_not_spend_retry_budget(protocol_source):
    from pathlib import Path
    source, engine = protocol_source
    entry = engine / 'src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll'
    script = ENGINE.replace("for c in cards])", "for c in cards] + [dict(tokens=['end_turn'], command=dict(cmd='action',action='end_turn',args={}))])")
    script = script.replace("        if step==0:chosen=['a','b'][command['args']['card_index']]\n        step+=1", "        step=2")
    script = script.replace("enemies=[], potions=[],", "enemies=[], potions=[], orbs=[dict(ref='orb',kind='ORB.LIGHTNING',position=0)],")
    entry.write_text(script)
    rows = [json.loads(line) for line in gzip.decompress(Path(source['path']).read_bytes()).splitlines()]
    rows = rows[:3] + [dict(t='orb_passive', id='LIGHTNING'),
        dict(t='death', killed_by='LIGHTNING'), dict(t='combat_end', result='victory'), rows[-1]]
    for index, row in enumerate(rows):
        row.update(s=index, act=1, floor=0)
    raw = b'\n'.join(json.dumps(row).encode() for row in rows)
    Path(source['path']).write_bytes(gzip.compress(raw))
    source['sha256'] = hashlib.sha256(raw).hexdigest()
    result = compile_replay(source, engine, verify=True, search_limit=0)
    assert result['error'] == 'source_eof'
    assert result['actions'] == 1
    assert result['search_attempts'] == 0
    assert result['program']['instructions'][0]['action'] == 'end_turn'
    assert result['program']['instructions'][0]['metadata']['inference'] == 'orb_passive:LIGHTNING'


def test_unrelated_missing_object_does_not_search_earlier_ambiguity(protocol_source):
    from pathlib import Path
    source, engine = protocol_source
    rows = [json.loads(line) for line in gzip.decompress(Path(source['path']).read_bytes()).splitlines()]
    rows[4].update(c=2, id='MISSING_CARD')
    raw = b'\n'.join(json.dumps(row).encode() for row in rows)
    Path(source['path']).write_bytes(gzip.compress(raw))
    source['sha256'] = hashlib.sha256(raw).hexdigest()
    result = compile_replay(source, engine, verify=True, search_limit=4)
    assert result['actions'] == 1
    assert result['search_backtracks'] == 0
    assert result['failure_kind'] == 'binding'


def test_rejection_of_unique_later_action_does_not_search_prior_choices(protocol_source):
    from pathlib import Path
    source, engine = protocol_source
    entry = engine / 'src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll'
    entry.write_text(ENGINE.replace("    elif command['cmd']=='replay_action':", """    elif command['cmd']=='replay_action':
        if step==1:
            print(json.dumps(dict(type='error',message='cannot continue',replay_rejection=True)),flush=True)
            continue"""))
    rows = [json.loads(line) for line in gzip.decompress(Path(source['path']).read_bytes()).splitlines()]
    rows[4]['c'] = 2
    raw = b'\n'.join(json.dumps(row).encode() for row in rows)
    Path(source['path']).write_bytes(gzip.compress(raw))
    source['sha256'] = hashlib.sha256(raw).hexdigest()
    result = compile_replay(source, engine, verify=True, search_limit=4)
    assert result['actions'] == 1
    assert result['search_backtracks'] == 0
    assert result['failure_kind'] == 'native_rejection'


@pytest.mark.parametrize('use_slot', [True, False])
def test_recorded_spawn_slot_resolves_same_kind_target_without_search(protocol_source, use_slot):
    from pathlib import Path
    source, engine = protocol_source
    entry = engine / 'src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll'
    script = ENGINE.replace("refs = ['a', 'b'] if step == 0 else ['b'] if step == 1 else []", "refs = ['b']")
    script = script.replace('enemies=[]', "enemies=[dict(ref='enemy'+str(i),kind='MONSTER.WRIGGLER',index=i,slot='wriggler'+str(i+1)) for i in range(2)]")
    script = script.replace("tokens=['play_card', c['ref']]", "tokens=['play_card', c['ref'], 'enemy'+str(target)]")
    script = script.replace("args={'card_index':c['index']}", "args={'card_index':c['index'],'target_index':target}")
    script = script.replace('for c in cards])', 'for c in cards for target in range(2) if target == 1])')
    entry.write_text(script)
    rows = [json.loads(line) for line in gzip.decompress(Path(source['path']).read_bytes()).splitlines()]
    rows = rows[:3] + [dict(t='spawn',cid=7,id='WRIGGLER',side='enemy',slot='wriggler2'),
                       dict(rows[3],target_cid=7), rows[-1]]
    if not use_slot:
        rows[3].pop('slot')
    for index, row in enumerate(rows):
        row.update(s=index, act=1, floor=0)
    raw = b'\n'.join(json.dumps(row).encode() for row in rows)
    Path(source['path']).write_bytes(gzip.compress(raw))
    source['sha256'] = hashlib.sha256(raw).hexdigest()
    result = compile_replay(source, engine, verify=True, search_limit=0)
    assert result['error'] == 'source_eof'
    assert result['search_backtracks'] == 0
    assert result['program']['instructions'][0]['args']['target_index'] == 1


def test_same_kind_discard_does_not_make_a_missing_hand_card_ambiguous(protocol_source):
    from pathlib import Path
    source, engine = protocol_source
    entry = engine / 'src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll'
    script = ENGINE.replace("else ['b'] if step == 1", "else ['a'] if step == 1")
    script = script.replace("zone='hand'", "zone='hand' if step == 0 else 'discard'")
    script = script.replace('for c in cards])', 'for c in cards if step == 0])')
    entry.write_text(script)
    rows = [json.loads(line) for line in gzip.decompress(Path(source['path']).read_bytes()).splitlines()]
    rows[4]['c'] = 2
    raw = b'\n'.join(json.dumps(row).encode() for row in rows)
    Path(source['path']).write_bytes(gzip.compress(raw))
    source['sha256'] = hashlib.sha256(raw).hexdigest()
    result = compile_replay(source, engine, verify=True, search_limit=4)
    assert result['failure_kind'] == 'binding', result
    assert result['actions'] == 1
    assert result['search_backtracks'] == 0


@pytest.mark.parametrize('failure_type, expected_kind', [
    ('unrelated_binding', 'binding'), ('source', 'source'), ('engine', 'infrastructure'),
])
def test_attempt_failure_without_choice_evidence_never_retries(
        protocol_source, monkeypatch, failure_type, expected_kind):
    from autospire.game.engine import EngineError
    from autospire.replay_next.candidates import BindingError, CompilationError
    from autospire.replay_next.compiler import SourceCompiler

    original = SourceCompiler.run
    calls = []

    def run(self, start_index=0):
        calls.append(dict(self.plan))
        try:
            return original(self, start_index)
        except BindingError:
            # The first action created a real ambiguous choice and an executable
            # prefix. None of these failures implicates that choice.
            failures = {
                'unrelated_binding': BindingError('unrelated missing object', {'unknown-choice'}),
                'source': CompilationError('unsupported source operation'),
                'engine': EngineError('engine stopped'),
            }
            raise failures[failure_type]

    monkeypatch.setattr(SourceCompiler, 'run', run)
    source, engine = protocol_source
    result = compile_replay(source, engine, verify=True, search_limit=4)
    assert len(calls) == 1
    assert result['search_backtracks'] == 0
    assert result['failure_kind'] == expected_kind
    assert result['actions'] == 1
    assert result['validation']['independent_replay']
    assert len(result['search_failures']) == (1 if expected_kind == 'binding' else 0)


@pytest.mark.parametrize('limit', [0, 4])
def test_content_conflict_retries_only_inferred_initializations(protocol_source, monkeypatch, limit):
    import autospire.replay_next.initialization as initialization
    from autospire.replay_next.candidates import BindingError
    from autospire.replay_next.compiler import SourceCompiler

    monkeypatch.setattr(initialization, 'infer_initialization', lambda *a, **kw: (
        ['IRONCLAD3_EPOCH'], {'origin': 'inferred', 'candidates': [
            ['IRONCLAD3_EPOCH'], ['IRONCLAD6_EPOCH']]}))
    original = SourceCompiler.run
    attempts = []

    def run(self, start_index=0):
        locked = self.executor.start.get('replay_locked_epochs')
        attempts.append(locked)
        if locked == ['IRONCLAD3_EPOCH']:
            failure = BindingError('missing consumed relic')
            failure.initialization_domains.add('relic')
            raise failure
        return original(self, start_index)

    monkeypatch.setattr(SourceCompiler, 'run', run)
    source, engine = protocol_source
    result = compile_replay(source, engine, verify=True, initialization='infer', search_limit=limit)
    if limit == 0:
        assert result['failure_kind'] == 'budget'
        assert 'program' not in result
        assert attempts == [['IRONCLAD3_EPOCH']]
        return
    assert result['error'] == 'source_eof'
    assert attempts == [['IRONCLAD3_EPOCH'], ['IRONCLAD6_EPOCH'], ['IRONCLAD6_EPOCH']]
    assert result['program']['start']['replay_locked_epochs'] == ['IRONCLAD6_EPOCH']
    assert result['program']['metadata']['initialization']['content_retries'] == 1
    assert result['search_backtracks'] == 1
    assert result['search_attempts'] == 2
    assert result['validation']['independent_replay']


def test_default_content_entry_keeps_default_first_and_retries_card_domain(protocol_source, monkeypatch):
    import autospire.replay_next.initialization as initialization
    from autospire.replay_next.candidates import BindingError
    from autospire.replay_next.compiler import SourceCompiler

    monkeypatch.setattr(initialization, 'infer_initialization', lambda *a, **kw: (
        [], dict(origin='inferred', reason='default_with_content_alternatives', selected=[],
                 candidates=[[], ['IRONCLAD3_EPOCH']])))
    original = SourceCompiler.run
    seen = []

    def run(self, start_index=0):
        locked = self.executor.start.get('replay_locked_epochs')
        seen.append(locked)
        if not locked:
            failure = BindingError('missing consumed card')
            failure.initialization_domains.add('card')
            raise failure
        return original(self, start_index)

    monkeypatch.setattr(SourceCompiler, 'run', run)
    source, engine = protocol_source
    history = [dict(source_sha256='other-source', character='IRONCLAD', locked_epochs=['IRONCLAD3_EPOCH'])]
    result = compile_replay(source, engine, verify=True, initialization='infer',
                            initialization_history=history, search_limit=2)
    assert seen == [[], ['IRONCLAD2_EPOCH'], ['IRONCLAD2_EPOCH']]
    assert result['error'] == 'source_eof'
    assert result['program']['metadata']['initialization']['initial_selected'] == []
    assert result['search_trace'][0]['recommendation']['reason'] == 'initial'
    assert result['search_trace'][1]['recommendation']['domain'] == 'card'
    assert result['search_trace'][2]['recommendation']['reason'] == 'binding_backtrack'


def test_event_without_offer_requires_exact_identity_and_native_context():
    from autospire.replay_next.candidates import CompilationError, event_candidates

    identity = 'THE_LANTERN_KEY.pages.INITIAL.options.RETURN_THE_KEY'
    choice = dict(index=0, kind=identity, enabled=True, context='EVENT.THE_LANTERN_KEY:INITIAL')
    frame = dict(decision='event_choice', autospire=dict(choices=[choice]))
    event = dict(option_index=0, option_id=identity)
    assert event_candidates(frame, event, None) == [choice]
    assert event_candidates(frame, dict(event, option_id=identity+'OTHER'), None) == []
    frame['autospire']['choices'] = [dict(choice, context='EVENT.OTHER:INITIAL')]
    assert event_candidates(frame, event, None) == []
    with pytest.raises(CompilationError, match='exact identity'):
        event_candidates(frame, dict(option_index=0), None)



def test_missing_played_card_is_not_reported_as_a_missing_target(protocol_source):
    from pathlib import Path

    source, engine = protocol_source
    path = Path(source['path'])
    logs = [json.loads(line) for line in gzip.decompress(path.read_bytes()).splitlines()]
    logs[4].update(id='SCOURGE', target_cid=99)
    raw = b'\n'.join(json.dumps(event).encode() for event in logs)
    path.write_bytes(gzip.compress(raw))
    source['sha256'] = hashlib.sha256(raw).hexdigest()
    result = compile_replay(source, engine, verify=True)
    assert result['error'] == 'source_insufficient: played_card has no matching candidate'
    assert result['search_backtracks'] == 0


@pytest.mark.parametrize('search_limit', [0, 4])
def test_default_publishes_executed_prefix_without_second_execution(protocol_source, monkeypatch, tmp_path, search_limit):
    from autospire.replay_next import compiler
    from autospire.replay_next.artifacts import (
        atomic_json,
        identities,
        make_package,
        read_package,
        revalidate_package,
        source_report,
    )

    source, engine = protocol_source
    expected = compile_replay(source, engine, verify=True, search_limit=search_limit)
    def forbidden(*args, **kwargs):
        raise AssertionError('default compilation must not execute independent replay')
    monkeypatch.setattr(compiler, 'verify_program', forbidden)
    result = compile_replay(source, engine, search_limit=search_limit)
    for field in ('actions', 'completed_combats', 'native_result', 'operation_completed', 'digest'):
        assert result[field] == expected[field]
    assert result['program'] == expected['program']
    assert result['status'].startswith('executed_')
    assert result['validation']['independent_replay'] is False
    assert result['timings']['verification'] == 0
    package = make_package(result, identities(engine), 'test')
    path = tmp_path / 'unverified.json'
    atomic_json(path, package)
    assert read_package(path) == package
    assert source_report(source, package)['verification_status'] == 'not_run'
    checked = tmp_path / 'verified.json'
    assert revalidate_package(path, engine, output=checked)['verification_status'] == 'passed'
    assert source_report(source, read_package(checked))['verification_status'] == 'passed'
    assert read_package(path)['verification']['guarantees']['independent_replay'] is False

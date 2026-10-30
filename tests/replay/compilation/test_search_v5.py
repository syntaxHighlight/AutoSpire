"""Exercise source construction against a deterministic external engine protocol."""

import gzip
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from replay.compilation.compiler import compile_replay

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
                     action_ir_schema='autospire-action-ir-v1',
                     revision=str(step), cards=cards, enemies=[], potions=[],
                     legal_actions=[dict(tokens=['play_card', c['ref']],
                        parameters=[dict(role='source',ref=c['ref'])],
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
def protocol_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runtime_engine: Path) -> tuple[dict[str, Any], Path]:
    engine = runtime_engine
    entry = engine / 'src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll'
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


def test_later_binding_failure_retries_the_other_instance(protocol_source: tuple[dict[str, Any], Path]) -> None:
    source, engine = protocol_source
    result = compile_replay(source, engine, verify=True, search_limit=4)
    assert result['error'] == 'source_eof'
    assert result['search_backtracks'] == 1
    assert [i['args']['card_index'] for i in result['program']['instructions']] == [1, 0]
    assert result['actions'] == 2
    assert all(not r.get('abandoned') for r in result['records'])


def test_exhausted_budget_keeps_the_first_complete_operation(protocol_source: tuple[dict[str, Any], Path]) -> None:
    source, engine = protocol_source
    result = compile_replay(source, engine, verify=True, search_limit=0)
    assert result['actions'] == 1
    assert result['program']['instructions'][0]['args']['card_index'] == 0
    assert 'budget_exhausted' in result['error']


def test_backtrack_distance_does_not_cross_the_configured_limit(protocol_source: tuple[dict[str, Any], Path]) -> None:
    source, engine = protocol_source
    result = compile_replay(source, engine, verify=True, search_limit=4, backtrack_limit=0)
    assert result['actions'] == 1
    assert result['search_backtracks'] == 0


def test_native_command_rejection_can_try_another_candidate(protocol_source: tuple[dict[str, Any], Path]) -> None:
    source, engine = protocol_source
    entry = engine / 'src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll'
    entry.write_text(ENGINE.replace("        step+=1", """        if step==0 and chosen=='a':
            print(json.dumps(dict(type='error',message='candidate refused',replay_rejection=True)),flush=True)
            continue
        step+=1"""))
    result = compile_replay(source, engine, verify=True, search_limit=4)
    assert result['actions'] == 2
    assert result['search_backtracks'] == 1


def test_engine_crash_does_not_eliminate_a_candidate(protocol_source: tuple[dict[str, Any], Path]) -> None:
    source, engine = protocol_source
    entry = engine / 'src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll'
    entry.write_text(ENGINE.replace("    elif command['cmd']=='replay_action':", """    elif command['cmd']=='replay_action':
        sys.exit(2)"""))
    result = compile_replay(source, engine, verify=True, search_limit=4)
    assert result['status'] == 'failed'
    assert result['search_backtracks'] == 0
    assert 'closed stdout' in result['error']


def test_unsupported_source_input_is_not_a_candidate_failure(protocol_source: tuple[dict[str, Any], Path]) -> None:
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


def test_nested_choices_rebuild_bindings_without_splicing_branches(protocol_source: tuple[dict[str, Any], Path]) -> None:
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


def test_global_time_budget_does_not_publish_an_unexecuted_prefix(protocol_source: tuple[dict[str, Any], Path]) -> None:
    source, engine = protocol_source
    result = compile_replay(source, engine, verify=True, time_budget=0)
    assert result['status'] == 'failed'
    assert 'program' not in result
    assert 'compilation time limit' in result['error']


def test_transform_invalidates_the_consumed_identity_without_a_deck_scan(protocol_source: tuple[dict[str, Any], Path]) -> None:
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


def test_failed_branch_start_keeps_the_earlier_executable_prefix(protocol_source: tuple[dict[str, Any], Path]) -> None:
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


def test_first_path_choices_do_not_spend_retry_budget(protocol_source: tuple[dict[str, Any], Path]) -> None:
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


def test_one_retry_budget_executes_one_alternative(protocol_source: tuple[dict[str, Any], Path]) -> None:
    source, engine = protocol_source
    result = compile_replay(source, engine, verify=True, search_limit=1)
    assert result['actions'] == 2
    assert result['search_attempts'] == result['search_backtracks'] == 1


def test_event_position_orders_same_kind_without_removing_alternatives() -> None:
    from replay.compilation.candidates import event_candidates
    kind = 'POTIONS.pages.INITIAL.options.POTION'
    offer = dict(decision_type='event', event_id='POTIONS', options=[
        dict(option_index=i, option_id=kind, selectable=True) for i in range(3)])
    frame = dict(decision='event_choice', autospire={'choices': [
        dict(index=i, kind=kind, enabled=True, context='EVENT.POTIONS:INITIAL')
        for i in range(3)]})
    candidates = event_candidates(frame, dict(option_index=2, option_id=kind), offer)
    assert [c['index'] for c in candidates] == [2, 0, 1]


def test_missing_native_enemy_surface_preserves_the_executable_prefix(protocol_source: tuple[dict[str, Any], Path]) -> None:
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
def test_potion_receipt_retries_same_kind_event_option(protocol_source: tuple[dict[str, Any], Path], invalid_slot: int | str | bool | None) -> None:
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
        action_ir_schema='autospire-action-ir-v1',
        cards=[],enemies=[],potions=potions,choices=choices,
        legal_actions=[dict(tokens=['choose_option',c['ref']],
            parameters=[dict(role='choice',ref=c['ref'])],command=dict(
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


def test_source_inferred_end_turn_does_not_spend_retry_budget(protocol_source: tuple[dict[str, Any], Path]) -> None:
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


def test_unrelated_missing_object_does_not_search_earlier_ambiguity(protocol_source: tuple[dict[str, Any], Path]) -> None:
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


def test_rejection_of_unique_later_action_does_not_search_prior_choices(protocol_source: tuple[dict[str, Any], Path]) -> None:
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
def test_recorded_spawn_slot_resolves_same_kind_target_without_search(protocol_source: tuple[dict[str, Any], Path], use_slot: bool) -> None:
    from pathlib import Path
    source, engine = protocol_source
    entry = engine / 'src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll'
    script = ENGINE.replace("refs = ['a', 'b'] if step == 0 else ['b'] if step == 1 else []", "refs = ['b']")
    script = script.replace('enemies=[]', "enemies=[dict(ref='enemy'+str(i),kind='MONSTER.WRIGGLER',index=i,slot='wriggler'+str(i+1)) for i in range(2)]")
    script = script.replace("tokens=['play_card', c['ref']]", "tokens=['play_card', c['ref'], 'enemy'+str(target)]")
    script = script.replace("parameters=[dict(role='source',ref=c['ref'])]",
        "parameters=[dict(role='source',ref=c['ref']), dict(role='target',ref='enemy'+str(target))]")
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


def test_same_kind_discard_does_not_make_a_missing_hand_card_ambiguous(protocol_source: tuple[dict[str, Any], Path]) -> None:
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
        protocol_source: tuple[dict[str, Any], Path], monkeypatch: pytest.MonkeyPatch, failure_type: str, expected_kind: str) -> None:
    from game.engine import EngineError
    from replay.compilation.candidates import BindingError, CompilationError
    from replay.compilation.compiler import SourceCompiler

    original = SourceCompiler.run
    calls = []

    def run(self: SourceCompiler, start_index: int=0) -> None:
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
def test_content_conflict_retries_only_inferred_initializations(protocol_source: tuple[dict[str, Any], Path], monkeypatch: pytest.MonkeyPatch, limit: int) -> None:
    import replay.compilation.initialization as initialization
    from replay.compilation.candidates import BindingError
    from replay.compilation.compiler import SourceCompiler

    monkeypatch.setattr(initialization, 'infer_initialization', lambda *a, **kw: (
        ['IRONCLAD3_EPOCH'], {'origin': 'inferred', 'candidates': [
            ['IRONCLAD3_EPOCH'], ['IRONCLAD6_EPOCH']]}))
    original = SourceCompiler.run
    attempts = []

    def run(self: SourceCompiler, start_index: int=0) -> None:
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


def test_default_content_entry_keeps_default_first_and_retries_card_domain(protocol_source: tuple[dict[str, Any], Path], monkeypatch: pytest.MonkeyPatch) -> None:
    import replay.compilation.initialization as initialization
    from replay.compilation.candidates import BindingError
    from replay.compilation.compiler import SourceCompiler

    monkeypatch.setattr(initialization, 'infer_initialization', lambda *a, **kw: (
        [], dict(origin='inferred', reason='default_with_content_alternatives', selected=[],
                 candidates=[[], ['IRONCLAD3_EPOCH']])))
    original = SourceCompiler.run
    seen = []

    def run(self: SourceCompiler, start_index: int=0) -> None:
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


def test_event_without_offer_requires_exact_identity_and_native_context() -> None:
    from replay.compilation.candidates import CompilationError, event_candidates

    identity = 'THE_LANTERN_KEY.pages.INITIAL.options.RETURN_THE_KEY'
    choice = dict(index=0, kind=identity, enabled=True, context='EVENT.THE_LANTERN_KEY:INITIAL')
    frame: dict[str, Any] = dict(decision='event_choice', autospire=dict(choices=[choice]))
    event = dict(option_index=0, option_id=identity)
    assert event_candidates(frame, event, None) == [choice]
    assert event_candidates(frame, dict(event, option_id=identity+'OTHER'), None) == []
    frame['autospire']['choices'] = [dict(choice, context='EVENT.OTHER:INITIAL')]
    assert event_candidates(frame, event, None) == []
    with pytest.raises(CompilationError, match='exact identity'):
        event_candidates(frame, dict(option_index=0), None)



def test_missing_played_card_is_not_reported_as_a_missing_target(protocol_source: tuple[dict[str, Any], Path]) -> None:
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
@pytest.mark.parametrize('sql', [False, True])
def test_default_publishes_executed_prefix_without_second_execution(protocol_source: tuple[dict[str, Any], Path], monkeypatch: pytest.MonkeyPatch, tmp_path: Path, search_limit: int, sql: bool) -> None:
    from replay.artifacts import read_bytes, write_json
    from replay.compilation import compiler
    from replay.jobs.report import source_report
    from replay.package import make_package, read_package
    from replay.playback.package import replay_package
    from replay.runtime import identities, prepare_snapshot

    source, engine = protocol_source
    expected = compile_replay(source, engine, verify=True, search_limit=search_limit)
    def forbidden(*args: object, **kwargs: object) -> None:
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
    path = tmp_path / 'packages/source/unverified.json' if sql else tmp_path / 'unverified.json'
    write_json(path, package)
    assert read_package(path) == package
    assert source_report(source, package)['verification_status'] == 'not_run'
    before = read_bytes(path)
    assert replay_package(path, engine)['replay_status'] == 'completed'
    assert read_bytes(path) == before
    assert read_package(path)['verification']['guarantees']['independent_replay'] is False
    if search_limit:
        from replay.playback.isolated import run_isolated_replay

        snapshot = prepare_snapshot(tmp_path / 'snapshot-store', engine)
        Path(source['path']).unlink()
        isolated = run_isolated_replay(path, snapshot, dotnet=sys.executable, timeout=15)
        assert isolated['status'] == 'passed', isolated
        assert isolated['digest'] == result['digest']
        assert isolated['record_protocol'] == 'autospire-replay-records-v3'
        assert read_bytes(path) == before


@pytest.fixture
def search_reuse_source(
    protocol_source: tuple[dict[str, Any], Path], monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> tuple[dict[str, Any], Path, Path]:
    from pathlib import Path

    source, engine = protocol_source
    action_log = tmp_path / 'physical-actions.txt'
    monkeypatch.setenv('AUTOSPIRE_TEST_ACTION_LOG', str(action_log))
    script = ENGINE.replace('import json, sys', 'import json, sys, os')
    script = script.replace("refs = ['a', 'b'] if step == 0 else ['b'] if step == 1 else []",
                            "refs = ['prefix'] if step == 0 else ['a','b'] if step == 1 else ['b'] if step == 2 else []")
    script = script.replace("kind='CARD.DEFEND_IRONCLAD'",
                            "kind='CARD.STRIKE_IRONCLAD' if r == 'prefix' else 'CARD.DEFEND_IRONCLAD'")
    script = script.replace("replay_operation=dict(executed=True,completed=True))",
                            "replay_evidence=dict(reconstruction_checkpoint=dict(id='entrance')), "
                            "replay_operation=dict(executed=True,completed=True,finished_combats=0))")
    script = script.replace("'replay_execution_version':1", "'replay_execution_version':1, 'replay_search_checkpoint_version':1")
    script = script.replace("    if command['cmd']=='start_run':step=0", """    if command['cmd']=='capture_search_checkpoint':
        response=dict(type='search_checkpoint',supported=False,reason='not_entrance')
        if step==1:response=dict(type='search_checkpoint',supported=True,payload='prefix',checkpoint_id='entrance')
        print(json.dumps(response),flush=True)
        continue
    if command['cmd']=='import_search_checkpoint':
        step=1
        response=frame()
        response['replay_search_restore']=dict(version=1,reference_map={'a':'a','b':'b'},
            source_sha256=command['source_sha256'],prefix_sha256=command['prefix_sha256'],
            execution_identity=command['execution_identity'])
        print(json.dumps(response),flush=True)
        continue
    if command['cmd']=='start_run':step=0""")
    script = script.replace("        if step==0:chosen=['a','b'][command['args']['card_index']]",
                            """        with open(os.environ['AUTOSPIRE_TEST_ACTION_LOG'],'a') as log:log.write('action\\n')
        if step==1:chosen=['a','b'][command['args']['card_index']]""")
    (engine / 'src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll').write_text(script)
    rows = [json.loads(line) for line in gzip.decompress(Path(source['path']).read_bytes()).splitlines()]
    rows.insert(3, dict(rows[3], c=9, id='STRIKE_IRONCLAD'))
    for index, row in enumerate(rows):
        row['s'] = index
    raw = b'\n'.join(json.dumps(row).encode() for row in rows)
    Path(source['path']).write_bytes(gzip.compress(raw))
    source['sha256'] = hashlib.sha256(raw).hexdigest()
    return source, engine, action_log


def test_search_reuse_skips_prefix_but_preserves_ir_digest_and_budget(
    search_reuse_source: tuple[dict[str, Any], Path, Path],
) -> None:
    from replay.jobs.report import source_report
    from replay.package import make_package
    from replay.runtime import identities

    source, engine, action_log = search_reuse_source
    rebuilt = compile_replay(source, engine, verify=True, search_limit=4)
    physical_rebuild = len(action_log.read_text().splitlines())
    action_log.write_text('')
    reused = compile_replay(source, engine, verify=True, search_limit=4, search_reuse=True)
    assert reused['program'] == rebuilt['program']
    for key in ('digest', 'actions', 'search_attempts', 'reload_attempts', 'search_backtracks', 'failure_kind', 'error'):
        assert reused[key] == rebuilt[key]
    assert reused['search_reuse']['restores'] == 1
    assert reused['search_reuse']['skipped_actions'] == 1
    assert len(action_log.read_text().splitlines()) == physical_rebuild - 1
    package = make_package(reused, identities(engine), 'test')
    assert source_report(source, package)['search_reuse'] == reused['search_reuse']
    assert package['program'] == reused['program']
    assert 'payload' not in json.dumps(package['program'])



@pytest.mark.parametrize('mode', ['no_capability', 'no_safe_point'])
def test_search_reuse_falls_back_to_full_rebuild(
    search_reuse_source: tuple[dict[str, Any], Path, Path], mode: str,
) -> None:
    source, engine, action_log = search_reuse_source
    entry = engine / 'src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll'
    script = entry.read_text()
    if mode == 'no_capability':
        script = script.replace(", 'replay_search_checkpoint_version':1", '')
    else:
        script = script.replace("if step==1:response=dict", "if False:response=dict")
    entry.write_text(script)
    expected = compile_replay(source, engine, verify=True, search_limit=4)
    physical = len(action_log.read_text().splitlines())
    action_log.write_text('')
    actual = compile_replay(source, engine, verify=True, search_limit=4, search_reuse=True)
    assert actual['program'] == expected['program']
    assert actual['digest'] == expected['digest']
    assert actual['search_attempts'] == expected['search_attempts']
    assert actual['search_reuse']['restores'] == 0
    assert actual['search_reuse']['misses']
    assert len(action_log.read_text().splitlines()) == physical


def test_search_import_fault_preserves_previous_best_without_trying_another_candidate(
    search_reuse_source: tuple[dict[str, Any], Path, Path],
) -> None:
    source, engine, _ = search_reuse_source
    entry = engine / 'src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll'
    entry.write_text(entry.read_text().replace("source_sha256=command['source_sha256']", "source_sha256='foreign'"))
    expected = compile_replay(source, engine, verify=True, search_limit=0)
    actual = compile_replay(source, engine, verify=True, search_limit=4, search_reuse=True)
    assert actual['program']['instructions'] == expected['program']['instructions']
    assert actual['digest'] == expected['digest']
    assert actual['actions'] == expected['actions'] == 2
    assert actual['failure_kind'] == 'infrastructure'
    assert actual['search_backtracks'] == 1
    assert actual['search_reuse']['restores'] == 0


def test_deadline_expiring_during_import_does_not_publish_imported_branch(
    search_reuse_source: tuple[dict[str, Any], Path, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    from replay.compilation.budget import Budget, BudgetExceeded

    source, engine, action_log = search_reuse_source
    expected = compile_replay(source, engine, verify=True, search_limit=0)
    entry = engine / 'src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll'
    entry.write_text(entry.read_text().replace("    if command['cmd']=='import_search_checkpoint':",
        "    if command['cmd']=='import_search_checkpoint':\n"
        "        with open(os.environ['AUTOSPIRE_TEST_ACTION_LOG'],'a') as log:log.write('import\\n')"))
    check = Budget.check

    def expired_after_import(budget: Budget) -> None:
        check(budget)
        if 'import' in action_log.read_text().splitlines():
            raise BudgetExceeded('budget_exhausted: compilation time limit')

    monkeypatch.setattr(Budget, 'check', expired_after_import)
    actual = compile_replay(source, engine, verify=True, search_limit=4, search_reuse=True)
    assert actual['failure_kind'] == 'budget'
    assert actual['program']['instructions'] == expected['program']['instructions']
    assert actual['digest'] == expected['digest']
    assert actual['actions'] == 2
    assert actual['search_reuse']['restores'] == 0


@pytest.mark.parametrize('limit', [4, 6])
def test_reuse_preserves_source_restore_budget_and_partial_prefix_exhaustion(
    search_reuse_source: tuple[dict[str, Any], Path, Path], limit: int,
) -> None:
    source, engine, _ = search_reuse_source
    entry = engine / 'src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll'
    script = entry.read_text().replace('step = 0', 'step = 0\nepoch = 1', 1)
    script = script.replace("reconstruction_checkpoint=dict(id='entrance')",
        "checkpoint_epoch=epoch,reconstruction_checkpoint=dict(id='entrance' if step==1 else 'before-prefix',stage='pre_room',epoch=epoch,"
        "entry_act=1,entry_act_floor=0,coord=dict(col=0,row=0),save_sha256='save',build_sha256='build',"
        "saved_projection=dict(num_reloads=0))")
    script = script.replace("    if command['cmd']=='capture_search_checkpoint':", """    if command['cmd']=='reload_reconstruction_checkpoint':
        previous=epoch
        epoch+=1
        step=0
        response=frame()
        response['replay_evidence']['restored_reconstruction_checkpoint']=dict(
            response['replay_evidence']['reconstruction_checkpoint'],old_epoch=previous)
        print(json.dumps(response),flush=True)
        continue
    if command['cmd']=='capture_search_checkpoint':""")
    script = script.replace("        step=1\n        response=frame()", "        step=1\n        epoch=3\n        response=frame()")
    entry.write_text(script)
    path = Path(source['path'])
    rows = [json.loads(line) for line in gzip.decompress(path.read_bytes()).splitlines()]
    room = dict(t='room', act=1, floor=0, kind='combat', room_type='monster',
                id='TEST', depth=1, coord='0,0')
    reload = dict(t='remap', act=1, floor=0, in_process=True)
    rows = rows[:2] + [room.copy(), reload.copy(), room.copy(), room.copy(), reload.copy(), room.copy()] + rows[2:]
    for index, row in enumerate(rows):
        row['s'] = index
    raw = b'\n'.join(json.dumps(row).encode() for row in rows)
    path.write_bytes(gzip.compress(raw))
    source['sha256'] = hashlib.sha256(raw).hexdigest()
    expected = compile_replay(source, engine, verify=True, search_limit=limit, reload_limit=8)
    actual = compile_replay(source, engine, verify=True, search_limit=limit, reload_limit=8, search_reuse=True)
    assert actual['program'] == expected['program']
    for key in ('digest', 'actions', 'search_attempts', 'reload_attempts', 'failure_kind', 'error', 'failure_at'):
        assert actual[key] == expected[key]
    assert expected['reload_attempts'] >= 2
    if limit == 4:
        assert actual['failure_kind'] == 'budget'
        assert actual['search_reuse']['restores'] == 0
    else:
        assert actual['search_reuse']['restores'] == 1
        assert actual['search_reuse']['skipped_actions'] == 1


def test_initialization_change_discards_captured_prefix_before_binding_reuse(
    search_reuse_source: tuple[dict[str, Any], Path, Path], monkeypatch: pytest.MonkeyPatch,
) -> None:
    import replay.compilation.initialization as initialization
    from replay.compilation.candidates import BindingError
    from replay.compilation.session import SourceCompiler

    source, engine, _ = search_reuse_source
    monkeypatch.setattr(initialization, 'infer_initialization', lambda *a, **kw: (
        [], dict(origin='inferred', reason='default_with_content_alternatives', selected=[],
                 candidates=[[], ['IRONCLAD3_EPOCH']])))
    run = SourceCompiler.run

    def consumed_content_conflict(compiler: SourceCompiler, start_index: int = 0) -> None:
        try:
            run(compiler, start_index)
        except BindingError as error:
            if not compiler.executor.start.get('replay_locked_epochs'):
                error.choice_keys.clear()
                error.initialization_domains.add('card')
            raise

    monkeypatch.setattr(SourceCompiler, 'run', consumed_content_conflict)
    expected = compile_replay(source, engine, verify=True, initialization='infer', search_limit=4)
    actual = compile_replay(source, engine, verify=True, initialization='infer', search_limit=4, search_reuse=True)
    assert actual['program'] == expected['program']
    assert actual['digest'] == expected['digest']
    assert actual['search_attempts'] == expected['search_attempts'] == 2
    trace = actual['search_trace']
    assert [row['recommendation']['reason'] for row in trace] == [
        'initial', 'deepest_parent', 'binding_backtrack']
    assert [row['process_cost']['search_restores'] for row in trace] == [0, 0, 1]
    assert actual['search_reuse']['misses']['initialization_changed'] == 1

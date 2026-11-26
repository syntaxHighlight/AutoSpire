import assert from 'node:assert/strict';
import { test } from 'node:test';
import { createCliHistory, isCliHistorySnapshotEligible } from '../../src/schema/cli-history.mjs';
import { createCliSession } from '../../src/schema/cli-session.mjs';

const run_id = 'history-run';
const catalog_id = '1'.repeat(64);
const publication_id = '2'.repeat(64);
const active = { kind: 'active', rules: [{ kind: 'finite', legal: [{ operation: 'end_turn' }] }] };
const before = revision => ({ run_id, revision });
const endTurn = { operation: 'end_turn' };
const request = (revision, request_id, action = endTurn) => ({ before: before(revision), request_id, action });
const known = value => ({ state: 'known', value });
const notice = text => ({ kind: 'notice', content: { kind: 'inline', value: {
  title: { state: 'not_provided' }, description: known([{ kind: 'text', text, emphasis: 'plain' }]),
  notes: { state: 'not_provided' },
} } });

function snapshot(revision, result) {
  return {
    schema: 'scene-action-v2', decision: before(revision), catalog_id, publication_id,
    observation: { scene: result ? { type: 'terminal', result } : { type: 'combat' } },
    actions: result ? { kind: 'terminal' } : active,
  };
}

function receipt(submission, next = snapshot(submission.before.revision + 1), disclosures = []) {
  const result = next.observation.scene.result;
  return {
    before: submission.before, request_id: submission.request_id, next, disclosures,
    continuity: { hand: false, play: false, enemies: false }, progress: { state: 'unknown' },
    ...(result ? { status: 'terminal', outcome_source: result === 'victory' ? 'run_ended_victory' : 'player_death_completed' }
      : { status: 'advanced' }),
  };
}

function shopSnapshot(revision, entry, { relic = 'RELIC.LORDS_PARASOL', room = 'Shop' } = {}) {
  const value = snapshot(revision);
  value.observation.scene = { type: 'shop', room_type: known(room), entries: known([
    { kind: 'removal_service', key: 'remove', price: known(60), ...entry },
  ]) };
  value.observation.player = { relics: known([{ definition: known(relic) }]) };
  return value;
}

test('an unverified Parasol removal domain stops the policy history with a separate reason', () => {
  const bad = shopSnapshot(2, { enabled: known(true) });
  assert.equal(isCliHistorySnapshotEligible(bad), false);
  const history = createCliHistory(snapshot(0));
  const first = request(0, 'first');
  history.apply({ submission: first, receipt: receipt(first) });
  const prefix = history.view();
  const enter = request(1, 'enter-shop');
  assert.equal(history.apply({ submission: enter, receipt: receipt(enter, bad) }), 'committed');
  assert.equal(history.current, bad);
  assert.equal(history.policyInputSource(), null);
  assert.equal(history.firstUnverifiedShopRemovalRevision, 2);
  assert.equal(history.firstUnscopedCombatRevision, null);

  const finish = request(2, 'finish');
  history.apply({ submission: finish, receipt: receipt(finish, snapshot(3, 'defeat')) });
  assert.equal(history.end.result, 'defeat');
  assert.equal(history.firstUnverifiedShopRemovalRevision, 2);
  assert.equal(history.view().length, 1);
  assert.deepEqual([...history.view()], [...prefix]);
  assert.equal(createCliHistory(shopSnapshot(0, { enabled: known(true) })).firstUnverifiedShopRemovalRevision, 0);

  for (const initial of [shopSnapshot(0, { enabled: known(true), used: known(false) }),
    shopSnapshot(0, { enabled: known(true) }, { relic: 'RELIC.VAJRA' }),
    shopSnapshot(0, { enabled: known(true) }, { room: 'Event' })]) {
    assert.equal(isCliHistorySnapshotEligible(initial), true);
    assert.equal(createCliHistory(initial).policyInputSource().observation, initial.observation);
  }
});

test('policy history borrows the published shop observation and keeps the same reference after execution', () => {
  const initial = shopSnapshot(0, { enabled: known(false), used: known(false), card_argument: {
    candidates: ['visible'], minimum: 1, maximum: 1,
  } });
  initial.observation.scene.entries.value.push({ kind: 'card', key: 'other-offer',
    card: { kind: 'reference', key: 'elsewhere' } });
  initial.observation.inspections = known([{ kind: 'detail', subject: { kind: 'object', key: 'inspected' } }]);
  initial.observation.card_refs = ['visible', 'elsewhere', 'inspected', 'other']
    .map(key => ({ zone: 'deck', key }));
  const original = JSON.stringify(initial);
  const history = createCliHistory(initial);
  assert.equal(history.firstUnverifiedShopRemovalRevision, null);
  const { observation } = history.policyInputSource();
  assert.equal(observation, initial.observation);
  const advance = request(0, 'advance');
  const response = receipt(advance);
  history.apply({ submission: advance, receipt: response });
  assert.equal([...history.view()][0].observation, observation);
  assert.equal(history.policyInputSource().observation, response.next.observation);
  assert.equal(JSON.stringify(initial), original);
});

test('history views capture a causal prefix and keep only the current snapshot', () => {
  const initial = snapshot(0);
  initial.observation.player = { hp: known(50) };
  const history = createCliHistory(initial);
  const initialView = history.view();
  assert.equal(history.current, initial);

  const first = request(0, 'first', { operation: 'choose', control: 'submit', selected: ['public-choice'] });
  const disclosed = [notice('first result'), notice('second result of same action')];
  const response = receipt(first, snapshot(1), disclosed);
  response.next.observation.player = { hp: known(46) };
  assert.deepEqual([...history.view()], []);
  assert.equal(history.apply({ submission: first, receipt: response }), 'committed');
  assert.equal(history.current, response.next);
  const followingView = history.view();
  const delayed = followingView[Symbol.iterator]();

  const second = request(1, 'second');
  const later = receipt(second, snapshot(2), [notice('future result')]);
  later.next.observation.player = { hp: known(41) };
  assert.equal(history.apply({ submission: second, receipt: later }), 'committed');
  assert.equal(history.current, later.next);
  assert.equal(initialView.length, 0);
  assert.deepEqual([...initialView], []);
  assert.equal(followingView.length, 1);
  assert.deepEqual([...followingView], [{ before: before(0), observation: initial.observation,
    action: first.action, disclosures: disclosed }]);
  assert.deepEqual([...delayed], [...followingView]);
  const committed = [...history.view()];
  assert.deepEqual(committed.map(entry => entry.disclosures), [disclosed, later.disclosures]);
  assert.equal(committed[0].observation, initial.observation);
  assert.equal(committed[1].observation, response.next.observation);
  assert.deepEqual(committed.map(entry => entry.observation.player.hp.value), [50, 46]);
  assert.equal(history.current.observation.player.hp.value, 41);
  assert.ok([...history.view()].every(entry => !Object.hasOwn(entry, 'next') && !Object.hasOwn(entry, 'request_id')));

  first.action.selected[0] = 'external edit';
  disclosed[0].content.value.description.value[0].text = 'external edit';
  const entry = [...followingView][0];
  assert.deepEqual(entry.action.selected, ['public-choice']);
  assert.equal(entry.disclosures[0].content.value.description.value[0].text, 'first result');
  assert.throws(() => { entry.action.selected[0] = 'external edit'; }, TypeError);
});

test('rejected and replayed receipts never add an extra history entry', () => {
  const history = createCliHistory(snapshot(0));
  const first = request(0, 'first');
  const response = receipt(first);
  const rejected = request(0, 'illegal');
  const failure = { before: rejected.before, request_id: rejected.request_id, status: 'rejected',
    code: 'illegal_action', detail: 'Not in the legal domain' };
  assert.equal(history.apply({ submission: rejected, receipt: failure }), 'rejected');
  assert.equal(history.apply({ submission: rejected, receipt: failure }), 'duplicate');
  assert.throws(() => history.apply({ submission: rejected, receipt: receipt(rejected) }), /different revision or outcome/);

  const conflicting = { ...first, action: { operation: 'open_chest' } };
  assert.equal(history.apply({ submission: conflicting, receipt: { ...failure, request_id: first.request_id, code: 'request_id_conflict' } }), 'rejected');
  assert.equal(history.view().length, 0);
  assert.equal(history.apply({ submission: first, receipt: response }), 'committed');
  assert.equal(history.apply({ submission: request(1, 'second'), receipt: receipt(request(1, 'second')) }), 'committed');
  assert.equal(history.apply({ submission: structuredClone(first), receipt: structuredClone(response) }), 'duplicate');
  assert.throws(() => history.apply({ submission: conflicting, receipt: response }), /different committed facts/);
  assert.throws(() => history.apply({ submission: first, receipt: { ...response, disclosures: [notice('unseen')] } }), /different committed facts/);

  const stale = request(0, 'stale');
  assert.equal(history.apply({ submission: stale, receipt: { ...failure, request_id: stale.request_id, code: 'stale_decision' } }), 'rejected');
  assert.equal(history.current.decision.revision, 2);
  assert.equal(history.view().length, 2);
  const [firstFacts, secondFacts] = history.view();
  assert.equal(firstFacts.disclosures, secondFacts.disclosures);
});

test('a matching request and revision cannot hide changed successor or execution facts', () => {
  const history = createCliHistory(snapshot(0));
  const submission = request(0, 'retry');
  const next = snapshot(1);
  next.observation.player = { hp: known(73) };
  const original = receipt(submission, next, [notice('committed')]);
  assert.equal(history.apply({ submission, receipt: original }), 'committed');
  assert.equal(history.apply({ submission, receipt: original }), 'duplicate');
  assert.equal(history.apply(structuredClone({ submission, receipt: original })), 'duplicate');

  const changedHp = structuredClone(original);
  changedHp.next.observation.player.hp.value = 1;
  const changedActions = structuredClone(original);
  changedActions.next.actions.rules[0].legal = [{ operation: 'open_chest' }];
  for (const reply of [changedHp, changedActions]) {
    assert.throws(() => history.apply({ submission, receipt: reply }), /different successor snapshot/);
  }
  const changedContinuity = { ...original, continuity: { ...original.continuity, play: true } };
  const changedProgress = { ...original, progress: known({ floors_by_act: [1, 0, 0], bosses_by_act: [0, 0, 0] }) };
  for (const reply of [changedContinuity, changedProgress]) {
    assert.throws(() => history.apply({ submission, receipt: reply }), /different committed facts/);
  }
  assert.equal(history.current, next);
  assert.equal(history.current.observation.player.hp.value, 73);
  assert.equal(history.view().length, 1);
});

test('a mutable archive receipt cannot change the progression credited to an existing request', () => {
  const history = createCliHistory(snapshot(0));
  const submission = request(0, 'credited');
  const original = receipt(submission);
  original.progress = known({ floors_by_act: [0, 0, 0], bosses_by_act: [0, 0, 1] });
  const saved = structuredClone(original);
  history.apply({ submission, receipt: original });
  original.progress.value.bosses_by_act[2] = 0;
  assert.throws(() => history.apply({ submission, receipt: original }), /different committed facts/);
  assert.equal(history.apply({ submission, receipt: saved }), 'duplicate');
});

test('a shallow-frozen disclosure list cannot change an older view through its children', () => {
  const disclosures = Object.freeze([notice('committed')]);
  const history = createCliHistory(snapshot(0));
  const first = request(0, 'first');
  history.apply({ submission: first, receipt: receipt(first, snapshot(1), disclosures) });
  const retained = history.view();
  disclosures[0].content.value.description.value[0].text = 'external result';
  const [entry] = retained;
  assert.equal(entry.disclosures[0].content.value.description.value[0].text, 'committed');
  assert.ok(Object.isFrozen(entry.disclosures[0].content.value.description.value[0]));
});

test('the session supplies the submitted action even when the caller edits it while awaiting the receipt', async () => {
  function combatFrame(revision) {
    const state = { type: 'decision', decision: 'combat_play',
      context: { act: 1, floor: 1, ascension: 0, room_type: 'Monster' }, player: { hp: 73, deck: [] } };
    return { ...state, autospire: { schema: 'autospire-observation-v5', action_ir_schema: 'autospire-action-ir-v2',
      revision, character: 'CHARACTER.IRONCLAD', cards: [], enemies: [], legal_actions: [{
        parameters: [], command: { cmd: 'action', action: 'end_turn', args: {} },
      }],
    } };
  }
  const delivered = [];
  const session = createCliSession({ initialFrame: combatFrame('before'),
    run_id, catalog_id, publication_id, send(command) { delivered.push(command); return combatFrame('after'); } });
  assert.ok(session.current, session.interruption?.detail);
  const history = createCliHistory(session.current);
  const original = request(0, 'mutable-caller', { operation: 'end_turn' });
  const pending = session.submit(original);
  original.action.operation = 'open_chest';
  const accepted = await pending;
  assert.equal(accepted.receipt.status, 'advanced', accepted.receipt.reason?.detail);
  assert.deepEqual(delivered, [{ cmd: 'action', action: 'end_turn', args: {} }]);
  assert.deepEqual(accepted.submission.action, endTurn);
  assert.ok(Object.isFrozen(accepted.submission.action));
  assert.equal(history.apply(accepted), 'committed');
  assert.equal([...history.view()][0].action, accepted.submission.action);
});

test('mismatched run, revision, publication and request are diagnosed without moving the cursor', () => {
  const initial = snapshot(0);
  const history = createCliHistory(initial);
  const first = request(0, 'first');
  const expected = receipt(first);
  const mismatches = [
    [{ ...first, before: { ...first.before, run_id: 'other' } }, expected, /another run/],
    [first, { ...expected, before: before(1) }, /before revision/],
    [first, { ...expected, request_id: 'other' }, /request ID/],
    [first, { ...expected, next: snapshot(2) }, /successor identity/],
    [first, { ...expected, next: { ...expected.next, publication_id: 'other' } }, /successor identity/],
    [first, { ...expected, next: { ...expected.next, catalog_id: 'other' } }, /successor identity/],
    [first, { ...expected, next: { ...expected.next, actions: { kind: 'terminal' } } }, /successor scene/],
    [first, { ...expected, status: 'terminal' }, /successor scene/],
    [first, { ...expected, disclosures: [undefined] }, /disclosure kind/],
    [request(1, 'future'), receipt(request(1, 'future')), /current active revision/],
  ];
  for (const [submitted, reply, error] of mismatches) assert.throws(() => history.apply({ submission: submitted, receipt: reply }), error);
  assert.equal(history.current, initial);
  assert.equal(history.view().length, 0);
  assert.throws(() => createCliHistory(snapshot(1)), /revision zero/);
  assert.equal(history.apply({ submission: first, receipt: expected }), 'committed');
});

test('only natural terminal execution commits the last action and keeps the terminal snapshot', () => {
  for (const result of ['victory', 'defeat']) {
    const history = createCliHistory(snapshot(0));
    const final = request(0, 'final');
    const success = receipt(final, snapshot(1, result), [notice('final disclosure')]);
    assert.throws(() => history.apply({ submission: final, receipt: { ...success, outcome_source: 'unknown' } }), /native source/);
    assert.equal(history.apply({ submission: final, receipt: success }), 'committed');
    assert.deepEqual(history.end, { kind: 'terminal', result, outcome_source: success.outcome_source });
    assert.equal(history.current, success.next);
    assert.deepEqual([...history.view()][0].disclosures, success.disclosures);
    assert.equal(history.apply({ submission: final, receipt: success }), 'duplicate');
    const future = request(1, 'future');
    assert.throws(() => history.apply({ submission: future, receipt: receipt(future) }), /current active revision/);
  }

  for (const status of ['abandoned', 'interrupted']) {
    const history = createCliHistory(snapshot(0));
    const first = request(0, 'advance');
    history.apply({ submission: first, receipt: receipt(first) });
    const pending = request(1, 'last');
    const reason = { code: 'result_unconfirmed', detail: 'Lost response after submission' };
    const reply = { before: pending.before, request_id: pending.request_id, observed: null, status,
      ...(status === 'interrupted' ? { reason } : {}) };
    assert.equal(history.apply({ submission: pending, receipt: reply }), status);
    assert.equal(history.current, null);
    assert.deepEqual(history.end, { kind: status, ...(status === 'interrupted' ? { reason } : {}) });
    assert.equal(history.apply({ submission: pending, receipt: reply }), 'duplicate');
    assert.equal(history.view().length, 1);
    assert.throws(() => history.apply({ submission: request(1, 'retry'), receipt: receipt(request(1, 'retry')) }), /current active revision/);
  }
});

test('a retained prefix stays bounded across a long stream', () => {
  const history = createCliHistory(snapshot(0));
  let midpoint;
  for (let index = 0; index < 1024; index++) {
    const item = request(index, 'request-' + index);
    history.apply({ submission: item, receipt: receipt(item) });
    if (index === 511) midpoint = history.view();
  }
  assert.equal(history.view().length, 1024);
  assert.equal(midpoint.length, 512);
  assert.equal([...midpoint].at(-1).before.revision, 511);
});

test('an early view leaves later observations collectible after releasing its cursor', { skip: !globalThis.gc }, async () => {
  function retainedViews() {
    const initial = snapshot(0);
    const history = createCliHistory(initial);
    const opening = history.view();
    const first = request(0, 'first');
    const next = snapshot(1);
    history.apply({ submission: first, receipt: receipt(first, next) });
    const early = history.view();
    const second = request(1, 'second');
    history.apply({ submission: second, receipt: receipt(second) });
    return { opening, early, retained: new WeakRef(initial.observation), future: new WeakRef(next.observation) };
  }
  const { opening, early, retained, future } = retainedViews();
  for (let attempt = 0; attempt < 20; attempt++) {
    await new Promise(resolve => setImmediate(resolve));
    globalThis.gc();
    if (future.deref() === undefined) break;
  }
  assert.deepEqual([...opening], []);
  assert.equal([...early][0].observation, retained.deref());
  assert.equal(future.deref(), undefined);
});

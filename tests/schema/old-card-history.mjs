import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { test } from 'node:test';
import { createCliHistory, isCliHistorySnapshotEligible } from '../../src/schema/cli-history.mjs';
import { readCliDecision } from '../../src/schema/cli-publication.mjs';
import { createCliSession } from '../../src/schema/cli-session.mjs';

const scoped = 'combat_decision_v1';
const gap = 'combat_card_ref_scope_not_provided';
const known = value => ({ state: 'known', value });
const ids = { run_id: 'card-history', catalog_id: '1'.repeat(64), publication_id: '2'.repeat(64) };
const action = { operation: 'end_turn' };

function snapshot(revision, observation, scope) {
  return { schema: 'scene-action-v2', decision: { run_id: ids.run_id, revision },
    catalog_id: ids.catalog_id, publication_id: ids.publication_id,
    observation, actions: { kind: 'active', rules: [{ kind: 'finite', legal: [action] }] },
    ...(scope && { card_ref_scope: scope }) };
}

function commit(history, next) {
  const submission = { before: history.current.decision, request_id: 'request-' + next.decision.revision, action };
  const receipt = { ...submission, status: 'advanced', next, disclosures: [] };
  assert.equal(history.apply({ submission, receipt }), 'committed');
}

test('policy history stops at the first unscoped successor and freezes previously opened prefixes', () => {
  const map = { scene: { type: 'map' } };
  const combat = { scene: { type: 'combat' }, player: { combat: known({ hand: known(['unscoped-instance']) }) } };
  const history = createCliHistory(snapshot(0, map));
  const empty = history.view();
  const firstInput = history.policyInputSource();
  assert.deepEqual(Object.keys(firstInput), ['observation', 'actions', 'history']);
  assert.equal(firstInput.observation, map);
  assert.equal(firstInput.history.length, 0);
  commit(history, snapshot(1, map));
  const retained = history.policyInputSource().history;
  const iterator = retained[Symbol.iterator]();
  const firstUntrusted = snapshot(2, combat);
  commit(history, firstUntrusted);
  assert.equal(history.firstUnscopedCombatRevision, 2);
  assert.equal(history.current, firstUntrusted);
  assert.equal(history.policyInputSource(), null);
  assert.equal(isCliHistorySnapshotEligible(history.current), false);
  assert.equal(history.view().length, 1);

  commit(history, snapshot(3, combat, scoped));
  assert.equal(history.policyInputSource(), null);
  commit(history, snapshot(4, map));
  assert.equal(history.policyInputSource(), null);
  assert.equal(history.firstUnscopedCombatRevision, 2);
  assert.equal(isCliHistorySnapshotEligible(history.current), true);
  assert.deepEqual([...history.view()].map(({ observation, action, disclosures }) => ({ observation, action, disclosures })),
    [...retained]);
  assert.deepEqual([...iterator], [...retained]);
  assert.equal(empty.length, 0);
  assert.equal(firstInput.history.length, 0);
  assert.deepEqual([...empty], []);
});

test('combat offers and keys require scope while permanent and noncombat offers remain usable', () => {
  assert.equal(isCliHistorySnapshotEligible(null), false);
  const live = known({ hand: known([]), play: known([]) });
  const offer = { kind: 'inline', card: { key: 'native-offer', zone: 'offer' } };
  const permanent = { kind: 'reference', key: 'permanent' };
  const selection = candidates => ({ type: 'card_select', selection: { ui: 'grid', candidates } });
  const battlePick = { player: { combat: live }, scene: selection([offer]) };
  const examples = [
    [battlePick, false],
    [{ ...battlePick, scene: selection([permanent]), card_refs: [{ key: 'permanent', zone: 'deck' }] }, true],
    [{ ...battlePick, scene: { type: 'card_reward', cards: [offer] } }, false],
    [{ ...battlePick, scene: { type: 'bundle_select', bundles: [{ cards: [offer] }] } }, false],
    [{ scene: selection([offer]) }, true],
    [{ scene: { type: 'card_reward', cards: [offer] } }, true],
    [{ scene: { type: 'combat' }, card_refs: [{ key: 'draw-ref', zone: 'draw' }] }, false],
    [{ scene: { type: 'combat' }, player: { combat: known({ play: known(['play-key']) }) } }, false],
  ];
  for (const [observation, eligible] of examples) {
    const initial = snapshot(0, observation);
    const history = createCliHistory(initial);
    assert.equal(isCliHistorySnapshotEligible(initial), eligible);
    assert.equal(history.firstUnscopedCombatRevision, eligible ? null : 0);
    assert.equal(history.policyInputSource() !== null, eligible);
    assert.equal(history.current, initial);
  }
});

test('a terminal snapshot remains available without supplying another policy input', () => {
  const history = createCliHistory(snapshot(0, { scene: { type: 'map' } }));
  const next = { ...snapshot(1, { scene: { type: 'terminal', result: 'victory' } }), actions: { kind: 'terminal' } };
  const submission = { before: history.current.decision, request_id: 'terminal', action };
  const receipt = { ...submission, status: 'terminal', outcome_source: 'run_ended_victory', next, disclosures: [] };
  history.apply({ submission, receipt });
  assert.equal(history.current, next);
  assert.equal(history.policyInputSource(), null);
  assert.equal(history.firstUnscopedCombatRevision, null);
  assert.equal(history.view().length, 1);
});

const captures = process.env.AUTOSPIRE_V5_CARD_SCOPE_FIXTURES;
test('native v5 scoped battle history uses the published observations', {
  skip: !captures || !existsSync(join(captures, 'combat.json')),
}, async () => {
  const { before, after, poll } = JSON.parse(readFileSync(join(captures, 'combat.json'), 'utf8'));
  assert.equal(readCliDecision(before).card_ref_scope, scoped);
  assert.throws(() => readCliDecision({ ...before, card_ref_scope: scoped }), /combat card reference scope/);
  assert.throws(() => readCliDecision({ ...before, autospire: { ...before.autospire, card_ref_scope: 'unknown' } }),
    /combat card reference scope/);
  assert.equal(readCliDecision({ ...before, recovered_from: 'diagnostic' }).card_ref_scope, undefined);
  // The producer clears the preceding action's progress when it caches a
  // decision for get_state. Start this fixture from that same publication.
  const { execution_progress, ...initialFrame } = before;
  const session = createCliSession({ ...ids, initialFrame,
    send(command) {
      assert.deepEqual(command, { cmd: 'action', action: 'end_turn', args: {} });
      return after;
    } });
  assert.ok(session.current, session.interruption?.detail);
  const history = createCliHistory(session.current);
  assert.equal(session.current.card_ref_scope, scoped);
  assert.ok(!session.observation_gaps.some(issue => issue.code === gap));
  const execution = await session.submit({ before: session.current.decision, request_id: 'new', action });
  assert.equal(execution.receipt.status, 'advanced', execution.receipt.reason?.detail);
  assert.equal(history.apply(execution), 'committed');
  assert.equal(history.firstUnscopedCombatRevision, null);
  assert.equal(history.view().length, 1);
  assert.equal(history.policyInputSource().history.length, 1);
  assert.equal(history.policyInputSource().observation, history.current.observation);
  assert.equal(history.current.card_ref_scope, scoped);
  assert.equal(readCliDecision(poll).revision, readCliDecision(after).revision);
  const deck = frame => frame.autospire.cards.filter(card => card.zone === 'deck').map(card => card.ref);
  assert.deepEqual(deck(before), deck(after));
});

test('a native combat grid confirms candidate scope even before its selected-card execution',
  { skip: !captures || !existsSync(join(captures, 'combat-prompt.json')) }, () => {
    const frame = JSON.parse(readFileSync(join(captures, 'combat-prompt.json'), 'utf8'));
    const use = initialFrame => createCliSession({ ...ids, initialFrame,
      send() { assert.fail('unexpected command'); } });
    const current = use(frame);
    assert.ok(current.current, current.interruption?.detail);
    assert.equal(current.current.observation.scene.type, 'card_select');
    assert.equal(current.current.observation.scene.selection.candidates.length, 3);
    assert.equal(createCliHistory(current.current).firstUnscopedCombatRevision, null);
    const { card_ref_scope, ...withoutScope } = frame.autospire;
    assert.equal(card_ref_scope, scoped);
    const unscoped = use({ ...frame, autospire: withoutScope });
    assert.ok(unscoped.current, unscoped.interruption?.detail);
    assert.ok(unscoped.observation_gaps.some(issue => issue.code === gap));
    assert.equal(createCliHistory(unscoped.current).firstUnscopedCombatRevision, 0);
    assert.equal(createCliHistory(unscoped.current).policyInputSource(), null);
  });

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import test from 'node:test';
import { createCliHistory } from '../../src/schema/cli-history.mjs';
import { readCliAdvance, readCliDecision, readCliDisclosures } from '../../src/schema/cli-publication.mjs';
import { createCliSession } from '../../src/schema/cli-session.mjs';
import { packCliReceipt, unpackCliReceipt } from '../../src/schema/shared-assets.mjs';
import { parseObservationFixture } from './observation-fixture.mjs';

const scope = 'card_cmd_preview_combat_v2';
const play = card_index => ({ cmd: 'action', action: 'play_card', args: { card_index } });
const end = { cmd: 'action', action: 'end_turn', args: {} };
const face = kind => ({
  kind: 'CARD.' + kind, card_type: 'Skill', rarity: 'Common', target_type: 'Self', upgrade: 0,
  cost_kind: 'fixed', cost: 1, star_cost_kind: 'not_applicable', star_cost: null, keywords: [],
  replay_count: 0, name: 'Shown ' + kind, description: 'Gain 5 Block.',
});

function combat(revision, hand = []) {
  const state = { type: 'decision', decision: 'combat_play',
    context: { act: 1, act_id: 'ACT.OVERGROWTH', floor: 3, ascension: 0, room_type: 'Monster' },
    player: { hp: 70, max_hp: 80 }, round: 1 };
  return { ...state,
    autospire: {
      schema: 'autospire-observation-v5', action_ir_schema: 'autospire-action-ir-v2',
      revision, character: 'CHARACTER.IRONCLAD', card_ref_scope: 'combat_decision_v1',
      cards: hand.map((kind, index) => ({ ref: 'hand:' + index, kind, zone: 'hand', index, can_play: true, stats: [] })),
      enemies: [], legal_actions: [
        ...hand.map((_, index) => ({ command: play(index), parameters: [{ role: 'source', ref: 'hand:' + index }] })),
        { command: end, parameters: [] },
      ],
    } };
}

function preview() {
  const before = combat('before-play', ['CARD.HIDDEN_GEM', 'CARD.DEFEND_IRONCLAD']);
  const after = combat('after-play');
  const command = play(0);
  after.disclosures = { scope, before_revision: 'before-play', after_revision: 'after-play', args: command.args, reveals: [
    { source: 'preview', card: face('Z') },
    { source: 'pile_add', card: face('A') },
    { source: 'pile_add', card: face('A') },
    { source: 'preview', card: face('B') },
  ] };
  return { before, command, after };
}

const read = ({ before, command, after }) => readCliDisclosures(after.disclosures,
  { before: readCliDecision(before), command, after: readCliDecision(after) });
const ids = disclosures => disclosures.map(result => result.after.value.definition.value);
const session = (run_id, initialFrame, send) => createCliSession({ initialFrame, send, run_id,
  catalog_id: 'a'.repeat(64), publication_id: 'b'.repeat(64),
});

test('mixed public card previews preserve native order and equal faces in one model action and in storage', async () => {
  const { before, command, after } = preview();
  const next = combat('after-end');
  const commands = [];
  const run = session('preview-run', before, actual => {
    commands.push(actual);
    return commands.length === 1 ? after : next;
  });
  assert.ok(run.current, run.interruption?.detail);
  const initial = run.current;
  const history = createCliHistory(initial);
  const modelBefore = history.policyInputSource().history;
  const request = { before: initial.decision, request_id: 'play',
    action: { operation: 'use', source: 'hand:0', target: null } };
  const execution = await run.submit(request);
  assert.equal(execution.receipt.status, 'advanced', execution.receipt.reason?.detail);
  assert.equal(execution.evidence.disclosures, 'partial');
  const sources = ['preview', 'pile_add', 'pile_add', 'preview'];
  assert.deepEqual(execution.evidence.disclosure_sources, sources);
  assert.equal(Object.isFrozen(execution.evidence.disclosure_sources), true);
  assert.deepEqual(ids(execution.receipt.disclosures), ['CARD.Z', 'CARD.A', 'CARD.A', 'CARD.B']);
  assert.deepEqual(execution.receipt.disclosures[1], execution.receipt.disclosures[2]);
  assert.equal(Object.isFrozen(execution.receipt.disclosures), true);
  assert.ok(!JSON.stringify(run.current).includes('Shown A'));
  assert.equal(await run.submit(request), execution);
  assert.deepEqual(commands, [command]);

  const archived = JSON.parse(JSON.stringify({
    receipt: packCliReceipt(execution.receipt, initial),
    evidence: execution.evidence,
  }));
  const receipt = unpackCliReceipt(archived.receipt, initial);
  assert.deepEqual(receipt, execution.receipt);
  assert.deepEqual(archived.evidence.disclosure_sources, sources);
  history.apply({ ...execution, receipt });
  history.apply(execution);
  assert.equal(modelBefore.length, 0);
  const modelAfter = history.policyInputSource().history;
  assert.equal(modelAfter.length, 1);
  const entry = [...modelAfter][0];
  assert.deepEqual(ids(entry.disclosures), ['CARD.Z', 'CARD.A', 'CARD.A', 'CARD.B']);
  assert.equal(entry.evidence, undefined);
  assert.ok(entry.disclosures.every(item => !Object.hasOwn(item, 'source')));
  const clean = await run.submit({ before: run.current.decision, request_id: 'end', action: { operation: 'end_turn' } });
  assert.deepEqual(clean.receipt.disclosures, []);
  assert.equal(Object.hasOwn(clean.evidence, 'disclosure_sources'), false);
  assert.deepEqual(commands, [command, end]);
});

const combatFixture = process.env.AUTOSPIRE_COMBAT_CARD_PREVIEW_FIXTURE;
test('real Overclock and Dirge publish native mixed and repeated card previews', { skip: !combatFixture }, async () => {
  const { mixed, batch } = parseObservationFixture(readFileSync(combatFixture, 'utf8'));
  for (const [row, expected, sources] of [
    [mixed, ['CARD.SOOT', 'CARD.BURN'], ['preview', 'pile_add']],
    [batch, ['CARD.SOUL', 'CARD.SOUL', 'CARD.SOUL'], ['pile_add', 'pile_add', 'pile_add']],
  ]) {
    const { before, command, after, poll } = row;
    const { execution_progress: previousProgress, ...initial } = before;
    const run = session('native-combat', initial, actual => { assert.deepEqual(actual, command); return after; });
    assert.ok(run.current, run.interruption?.detail);
    const route = before.autospire.legal_actions.find(({ command: published }) =>
      published.action === 'play_card' && published.args.card_index === command.args.card_index &&
      published.args.target_index === command.args.target_index);
    assert.ok(route, 'Expected the same card play in the native action domain');
    const history = createCliHistory(run.current);
    const action = { operation: 'use', source: route.parameters[0].ref, target: route.parameters[1]?.ref ?? null };
    const execution = await run.submit({ before: run.current.decision, request_id: 'play', action });
    assert.equal(execution.receipt.status, 'advanced', execution.receipt.reason?.detail);
    assert.deepEqual(execution.evidence.disclosure_sources, sources);
    history.apply(execution);
    assert.equal(history.policyInputSource().history.length, 1);
    assert.deepEqual(ids([...history.policyInputSource().history][0].disclosures), expected);
    const { disclosures, execution_progress: progress, ...current } = after;
    assert.deepEqual(disclosures.reveals.map(item => item.source), sources);
    assert.deepEqual(poll, current);
  }
});

test('a malformed card preview batch yields no source evidence or new model entry', async () => {
  const { before, after } = preview();
  after.disclosures.reveals[1].source = 'private_draw';
  const run = session('invalid-preview', before, () => after);
  const history = createCliHistory(run.current);
  const execution = await run.submit({ before: run.current.decision, request_id: 'play',
    action: { operation: 'use', source: 'hand:0', target: null } });
  assert.equal(execution.receipt.status, 'interrupted');
  assert.equal(Object.hasOwn(execution.evidence, 'disclosure_sources'), false);
  assert.equal(history.apply(execution), 'interrupted');
  assert.equal(history.view().length, 0);
});

test('mixed public card previews bind both published revisions and the actual executed card route', () => {
  for (const mutate of [
    row => { row.after.disclosures.before_revision = 'another-before'; },
    row => { row.after.disclosures.after_revision = 'another-after'; },
    row => { row.after.disclosures.args = play(1).args; },
    row => { row.command = play(1); }, // This different card is also legally playable at before.
    row => { row.after.disclosures.args = { ...row.command.args, target_index: null }; },
    row => { row.after.disclosures.reveals = []; },
    row => { row.after.disclosures.reveals = Array(52).fill(row.after.disclosures.reveals[1]); },
    row => { row.after.disclosures.reveals[1] = null; },
    row => { row.after.disclosures.reveals[1].source = 'hidden_draw'; },
    row => { row.after.disclosures.reveals.forEach(item => { item.source = 'preview'; }); },
    row => { row.after.disclosures.reveals[1].card = { ...row.after.disclosures.reveals[1].card, private_ref: 'future' }; },
    row => { row.after.recovered_from = 'unconfirmed'; },
    row => { row.before.recovered_from = 'unconfirmed'; },
    row => { row.after.autospire.character = 'CHARACTER.SILENT'; },
    row => { row.after.context.floor++; },
  ]) {
    const row = preview();
    mutate(row);
    assert.throws(() => read(row), /preview|disclosed card/);
  }

  const row = preview();
  row.after.decision = 'card_select';
  assert.deepEqual(ids(read(row).disclosures), ['CARD.Z', 'CARD.A', 'CARD.A', 'CARD.B']);
  row.after.decision = 'combat_play';
  const { disclosures: batch, ...unattached } = row.after;
  assert.throws(() => readCliDisclosures(batch, { before: readCliDecision(row.before),
    command: row.command, after: readCliDecision(unattached) }), /direct execution response/);
  const before = readCliDecision(row.before);
  assert.throws(() => readCliAdvance(before, { type: 'advance_result', version: 2, start_revision: before.revision,
    stop: 'external', steps: [{ command: row.command, after: unattached, completed: true, disclosures: batch }] }),
  /Invalid or disconnected CLI advance step/);
});

test('experimental travel scopes cannot become execution facts', () => {
  for (const scope of ['stone_cracker_room_upgrade_preview_v1', 'ordered_disclosures_v1']) {
    const row = preview();
    row.after.disclosures.scope = scope;
    assert.throws(() => read(row), /Invalid sts2-cli disclosure batch/);
  }
});

const travelFixtures = process.env.AUTOSPIRE_STONE_CRACKER_FIXTURES;
test('old Stone Cracker captures remain diagnostic in direct and forced travel', { skip: !travelFixtures }, () => {
  for (const mode of ['ordinary', 'compact']) {
    const fixture = route => parseObservationFixture(readFileSync(join(travelFixtures, route + '-' + mode + '.json'), 'utf8'));
    const direct = fixture('direct');
    assert.throws(() => read({ before: direct.before, command: direct.command, after: direct.response }),
      /Invalid sts2-cli disclosure batch/);
    const automatic = fixture('advance');
    assert.throws(() => readCliAdvance(readCliDecision(automatic.before), automatic.response, automatic.command),
      /Invalid sts2-cli disclosure batch/);
  }
});

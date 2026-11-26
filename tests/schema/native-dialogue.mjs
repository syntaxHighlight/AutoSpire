import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import test from 'node:test';
import { createCliHistory } from '../../src/schema/cli-history.mjs';
import { readCliAdvance, readCliDecision, readCliDisclosures } from '../../src/schema/cli-publication.mjs';
import { createCliSession } from '../../src/schema/cli-session.mjs';
import { packCliReceipt, unpackCliReceipt } from '../../src/schema/shared-assets.mjs';
import { parseObservationFixture } from './observation-fixture.mjs';

const earring = 'RELIC.WHISPERING_EARRING';
const fixture = (directory, name) => parseObservationFixture(readFileSync(join(directory, name), 'utf8'));
const jsonRoundTrip = value => JSON.parse(JSON.stringify(value));

function session(initialFrame, send) {
  return createCliSession({ initialFrame, send, run_id: 'dialogue', catalog_id: 'a'.repeat(64), publication_id: 'b'.repeat(64),
    profile: { producer_id: 'c'.repeat(64) } });
}

function mapPair() {
  const command = { cmd: 'action', action: 'select_map_node', args: { col: 2, row: 1 } };
  const node = { ref: 'map:0:1:2', kind: 'Monster', row: 1, col: 2, visited: false, current: false, children: [] };
  const publication = { schema: 'autospire-observation-v5', action_ir_schema: 'autospire-action-ir-v2',
    character: 'CHARACTER.IRONCLAD', relics: [{ kind: earring }], map: [node] };
  const before = { type: 'decision', decision: 'map_select' };
  before.autospire = { ...publication, state: { ...before }, revision: 'map',
    legal_actions: [{ command, parameters: [{ role: 'map_node', ref: node.ref }] }] };
  const after = { type: 'decision', decision: 'combat_play', round: 1, player: { hp: 50 }, context: { room_type: 'Monster' } };
  after.autospire = { ...publication, state: { ...after }, revision: 'battle', player_turn: 1,
    map: [{ ...node, visited: true, current: true }], legal_actions: [] };
  const batch = { scope: 'whispering_earring_talk_v1', source: earring, speaker: 'player', loc_table: 'relics',
    loc_key: 'WHISPERING_EARRING.approval', language: 'en', text: "[red]That's Better[/red]" };
  after.disclosures = batch;
  return { before, command, after, batch };
}

test('Whispering Earring validates its submitted map destination, successor and direct attachment', () => {
  const decode = ({ before, command, after, batch }) => readCliDisclosures(batch,
    { before: readCliDecision(before), command, after: readCliDecision(after) });
  const pair = mapPair();
  assert.equal(decode(pair).disclosures[0].content.value.description.value[0].text, "That's Better");
  for (const mutate of [
    ({ before }) => { before.autospire.relics = []; },
    ({ before }) => { before.autospire.legal_actions[0].parameters[0].role = 'target'; },
    ({ command }) => { command.args.row = 2; },
    ({ before }) => { before.autospire.map[0].kind = 'Unknown'; },
    ({ after }) => { after.autospire.map[0].current = false; },
    ({ after }) => { after.autospire.player_turn = 2; },
    ({ after }) => { after.recovered_from = 'unconfirmed'; },
    ({ batch }) => { batch.speaker = 'enemy'; },
    ({ batch }) => { batch.loc_key = 'WHISPERING_EARRING.description'; },
    ({ batch }) => { batch.text = '{unresolved}'; },
    ({ batch }) => { batch.future_dialogue = ['another line']; },
    (row) => { row.batch = structuredClone(row.batch); },
    ({ after }) => { delete after.disclosures; },
  ]) {
    const invalid = mapPair();
    mutate(invalid);
    assert.throws(() => decode(invalid), /Whispering Earring|direct execution response/);
  }
  const step = { command: pair.command, after: structuredClone(pair.after), completed: true, disclosures: pair.batch };
  delete step.after.disclosures;
  const chain = { type: 'advance_result', version: 2, start_revision: 'map', steps: [step], stop: 'empty' };
  const projected = readCliAdvance(readCliDecision(pair.before), chain);
  assert.deepEqual(projected.transitions[0].disclosures, decode(pair).disclosures);
  assert.equal(projected.final.frame.disclosures, undefined);
  assert.throws(() => readCliDisclosures(step.disclosures,
    { before: projected.transitions[0].before, command: step.command, after: projected.final }), /direct execution response/);
  step.completed = false;
  chain.stop = 'pending';
  assert.throws(() => readCliAdvance(readCliDecision(pair.before), chain), /completed travel/);
});

const whisperFixtures = process.env.AUTOSPIRE_WHISPER_FIXTURES;
test('recorded Whispering Earring dialogue survives the live receipt and its next history prefix', { skip: !whisperFixtures }, async () => {
  for (const [name, expectedKey, words] of [['direct-default-approval.json', 'WHISPERING_EARRING.approval', "That's Better"],
    ['direct-policy-warning.json', 'WHISPERING_EARRING.warning', '这样就好']]) {
    const { before, command, after, poll, lang } = fixture(whisperFixtures, name);
    const run = session(before, actual => { assert.deepEqual(actual, command); return after; });
    const initial = run.current;
    const history = createCliHistory(initial);
    const earlier = history.view();
    const request = { before: initial.decision, request_id: 'enter-monster',
      action: { operation: 'travel', destination: command.args } };
    const result = await run.submit(request);
    assert.equal(result.receipt.status, 'advanced', result.receipt.reason?.detail);
    const [line] = result.receipt.disclosures;
    assert.deepEqual(line, { kind: 'dialogue', source: earring, speaker: 'player', loc_table: 'relics',
      loc_key: expectedKey, language: lang, content: { kind: 'inline', value: { title: { state: 'not_provided' },
        description: { state: 'known', value: [{ kind: 'text', text: words, emphasis: 'negative' }] }, notes: { state: 'not_provided' } } } });
    assert.equal(earlier.length, 0);
    const stored = unpackCliReceipt(jsonRoundTrip(packCliReceipt(result.receipt, initial)), initial);
    assert.deepEqual(stored, result.receipt);
    history.apply({ submission: request, receipt: stored });
    history.apply(await run.submit(request));
    assert.equal(history.view().length, 1);
    assert.deepEqual([...history.view()][0].disclosures, [line]);
    assert.equal(poll.disclosures, undefined);
    assert.ok(!JSON.stringify(run.current).includes(words));
  }
  for (const name of ['direct-default-zero.json', 'direct-default-dead.json']) {
    const { before, after, poll, command } = fixture(whisperFixtures, name);
    const run = session(before, actual => { assert.deepEqual(actual, command); return after; });
    const { receipt } = await run.submit({ before: run.current.decision, request_id: 'travel',
      action: { operation: 'travel', destination: command.args } });
    assert.equal(receipt.status, name.includes('dead') ? 'terminal' : 'advanced', receipt.reason?.detail);
    assert.deepEqual(receipt.disclosures, []);
    assert.equal(poll.disclosures, undefined);
  }
});

test('a real forced map step owns the Earring disclosure', { skip: !whisperFixtures }, () => {
  for (const mode of ['default', 'policy']) {
    const { before, command, after, poll } = fixture(whisperFixtures, 'advance-' + mode + '.json');
    const result = readCliAdvance(readCliDecision(before), after, command);
    assert.equal(result.stop, 'external');
    assert.equal(result.transitions.length, 1);
    const [transition] = result.transitions;
    assert.deepEqual(transition.command, before.autospire.legal_actions[0].command);
    assert.equal(transition.completed, true);
    assert.deepEqual(transition.disclosures[0].content.value.description.value,
      [{ kind: 'text', text: "That's Enough", emphasis: 'negative' }]);
    assert.equal(transition.disclosures[0].loc_key, 'WHISPERING_EARRING.warning');
    assert.deepEqual(result.final.frame, poll);
    assert.equal(poll.disclosures, undefined);
    const moved = structuredClone(after);
    moved.steps[0].after.disclosures = moved.steps[0].disclosures;
    delete moved.steps[0].disclosures;
    assert.throws(() => readCliAdvance(readCliDecision(before), moved, command), /must be on their step/);
  }
});

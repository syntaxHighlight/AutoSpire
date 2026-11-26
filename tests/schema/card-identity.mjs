import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { test } from 'node:test';
import { bindCliActions } from '../../src/schema/cli-actions.mjs';
import { projectCliObservation } from '../../src/schema/cli-observation.mjs';
import { readCliDecision } from '../../src/schema/cli-publication.mjs';
import { parseObservationFixture } from './observation-fixture.mjs';

const cli = process.env.AUTOSPIRE_CARD_IDENTITY_CLI;
const runtime = process.env.AUTOSPIRE_CARD_IDENTITY_RUNTIME;
const capture = process.env.AUTOSPIRE_CARD_IDENTITY_CAPTURE;
const fixtures = process.env.AUTOSPIRE_CARD_IDENTITY_FIXTURES;
const fork = resolve('vendor/sts2-cli');
const action = (name, args = {}) => ({ cmd: 'action', action: name, args });
const pile = (frame, zone) => frame.autospire.cards.filter(row => row.zone === zone);
const keys = (frame, zone) => pile(frame, zone).map(row => row.ref);
function cachedObservation(frame) {
  const { execution_progress, ...observation } = frame;
  return observation;
}

function checkCapture({ identity, opening, first, before, after, pollFirst, poll }) {
  assert.equal(identity.type, 'runtime_identity');
  if (opening) assert.equal(opening.autospire.card_ref_scope, undefined);
  if (pollFirst) assert.deepEqual(pollFirst, cachedObservation(first));
  assert.deepEqual(poll, cachedObservation(after));
  assert.equal(before.round, 1);
  assert.equal(after.round, 2);
  assert.equal(keys(first, 'hand').length, 5);
  assert.equal(keys(before, 'hand').length, 4);
  assert.equal(keys(before, 'discard').length, 1);
  assert.equal(before.draw_pile_count, 0);
  for (const frame of [first, before, after]) {
    assert.equal(frame.autospire.card_ref_scope, 'combat_decision_v1');

    assert.deepEqual(keys(frame, 'deck'), keys(first, 'deck'));
    const handKeys = keys(frame, 'hand');
    const current = readCliDecision(frame);
    const binding = bindCliActions(current);
    assert.equal(binding.kind, 'active');
    const observation = projectCliObservation(current, binding);
    assert.deepEqual(observation.player.combat.value.hand.value.map(card => card.key), handKeys);
    for (const row of frame.autospire.legal_actions) {
      if (row.command.action === 'play_card') {
        assert.deepEqual(row.parameters[0], { role: 'source', ref: handKeys[row.command.args.card_index] });
      }
    }
    for (const row of pile(frame, 'hand')) {
      for (const field of row.stats) assert.equal(field.source_ref, row.ref);
    }
  }
  assert.deepEqual(pile(after, 'hand').map(card => card.kind), Array(5).fill('CARD.BLUDGEON'));
  const publics = new Set();
  for (const frame of [first, before, after]) {
    for (const row of frame.autospire.cards) {
      if (row.zone === 'deck') continue;
      assert.ok(!publics.has(row.ref), 'A combat card alias survived a different published decision');
      publics.add(row.ref);
    }
  }
}

test('combat aliases do not track cards across hidden shuffle', {
  skip: !fixtures && (!cli || !runtime) ? 'Provide AUTOSPIRE_CARD_IDENTITY_FIXTURES or a native CLI and runtime' : false,
}, () => {
  if (fixtures) {
    const current = join(fixtures, 'observation.json');
    const file = existsSync(current) ? current : join(fixtures, 'default.json');
    checkCapture(parseObservationFixture(readFileSync(file, 'utf8')));
    return;
  }
  const commands = [
    { cmd: 'autospire_runtime_identity' },
    { cmd: 'start_run', seed: 'ADVANCE-PROBE', character: 'Ironclad', ascension: 0 },
    action('choose_option', { option_index: 0 }),
    { cmd: 'set_player', deck: Array(5).fill('BLUDGEON'), potions: [] },
    action('select_map_node', { col: 0, row: 1 }),
    { cmd: 'get_state' },
    action('play_card', { card_index: 0, target_index: 0 }),
    action('end_turn'),
    { cmd: 'get_state' },
    { cmd: 'quit' },
  ];
  const result = spawnSync(resolve(runtime), [resolve(cli)], {
    cwd: fork, env: { ...process.env, STS2_LIB: join(fork, 'lib') },
    input: commands.map(JSON.stringify).join('\n') + '\n',
    encoding: 'utf8', timeout: 20000, maxBuffer: 4 << 20,
  });
  assert.ifError(result.error);
  assert.equal(result.status, 0, result.stderr);
  const [ready, ...responses] = result.stdout.trimEnd().split('\n').map(line => JSON.parse(line));
  assert.equal(ready.type, 'ready');
  assert.equal(responses.length, commands.length);
  assert.ok(!responses.some(frame => frame.type === 'error'), JSON.stringify(responses.find(frame => frame.type === 'error')));
  function reply(operation, nth = 0) {
    return responses.filter((_, index) => (commands[index].action ?? commands[index].cmd) === operation)[nth];
  }
  const captured = {
    identity: reply('autospire_runtime_identity'), opening: reply('start_run'),
    first: reply('select_map_node'), before: reply('play_card'), after: reply('end_turn'),
    pollFirst: reply('get_state'), poll: reply('get_state', 1),
  };
  checkCapture(captured);
  if (capture) writeFileSync(join(capture, 'observation.json'), JSON.stringify(captured));
});

import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { createInterface } from 'node:readline';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { readCliDecision } from '../../src/schema/cli-publication.mjs';

const runtime = process.env.AUTOSPIRE_PROGRESS_TEST_RUNTIME;
const executable = process.env.AUTOSPIRE_PROGRESS_TEST_CLI;
const skip = (!runtime || !executable) && 'Provide AUTOSPIRE_PROGRESS_TEST_RUNTIME and AUTOSPIRE_PROGRESS_TEST_CLI';
const fork = fileURLToPath(new URL('../../vendor/sts2-cli/', import.meta.url));
const fixtureSeed = 'PROFILESTART0001';
const nativeStart = { cmd: 'start_run', character: 'Ironclad', act_pool: 'native_profile', seed: fixtureSeed };
const exactRng = { rng_mode: 'exact', rng_implementation: 'native_v1' };
const discoveredDocks = 'ACT.UNDERDOCKS';
const overgrowth = 'ACT.OVERGROWTH';

function readSaveRng(path) {
  const data = JSON.parse(readFileSync(path, 'utf8'), (_key, value, context) =>
    typeof value === 'number' && Number.isInteger(value) && !Number.isSafeInteger(value) ? context.source : value);
  assert.ok(data.rng?.rngs?.up_front?.counter > 0);
  assert.ok(data.players[0].rng?.rngs?.rewards);
  return { run: data.rng, players: data.players.map(player => player.rng) };
}

function saveProfile(t, extra) {
  const directory = mkdtempSync(join(tmpdir(), 'autospire-profile-start-'));
  t.after(() => rmSync(directory, { recursive: true, force: true }));
  const path = join(directory, 'progress.save');
  writeFileSync(path, JSON.stringify({ schema_version: 24, unique_id: 'AUTOSPI', ...extra }));
  return path;
}

function revealed(...epochs) {
  // SerializableEpoch and fixed native EpochState.Revealed.
  return epochs.map(id => ({ id, state: 5, obtain_date: 1 }));
}

async function withCli(t, { profile }, check) {
  const env = { ...process.env, STS2_LIB: join(fork, 'lib') };
  if (profile) env.AUTOSPIRE_PROGRESS_FILE = profile;
  else delete env.AUTOSPIRE_PROGRESS_FILE;
  const child = spawn(resolve(runtime), [resolve(executable)], { cwd: fork, env, signal: t.signal });
  const closed = once(child, 'close');
  const lines = createInterface({ input: child.stdout, crlfDelay: Infinity });
  const reader = lines[Symbol.asyncIterator]();
  let stderr = '';
  child.stderr.setEncoding('utf8').on('data', chunk => { stderr = (stderr + chunk).slice(-6000); });
  async function receive() {
    const item = await reader.next();
    assert.ok(!item.done, stderr);
    return JSON.parse(item.value);
  }
  async function send(command) {
    child.stdin.write(JSON.stringify(command) + '\n');
    return receive();
  }
  try {
    assert.equal((await receive()).type, 'ready');
    await check(send);
  } finally {
    child.stdin.end();
    const [code, signal] = await closed;
    lines.close();
    assert.equal(code, 0, signal ?? stderr);
  }
}

function assertCurrentActOnly(frame, expectedAct) {
  const encoded = JSON.stringify(frame);
  const acts = new Set(encoded.match(/ACT\.[A-Z_]+/g));
  assert.deepEqual(acts, new Set([expectedAct]));
  assert.doesNotMatch(encoded, /"(?:acts|future_acts|act_sequence|encounter_pool|up_front_rng)"\s*:/);
  for (const node of frame.autospire?.map ?? []) {
    assert.match(node.ref, /^map:0:/);
    for (const child of node.children) assert.match(child, /^map:0:/);
  }
}

async function opening(send, { input = {}, act, seed = 'PR0F1LESTART0001', ascension = 0, phase = 'map_select' }) {
  const first = await send({ ...nativeStart, ...input });
  assert.equal(first.type, 'decision', first.message);
  assert.deepEqual(first.run_start, {
    seed, character: 'CHARACTER.IRONCLAD', ascension, act_pool: 'native_profile', ...exactRng,
  });
  assert.equal(first.autospire?.schema, 'autospire-observation-v5');
  assert.equal(first.autospire.run_start, undefined);
  const observed = readCliDecision(first);
  assert.equal(observed.phase, phase);
  assert.equal(observed.state.context.act, 1);
  assert.equal(observed.state.context.act_id, act);
  assert.equal(observed.state.context.ascension, ascension);
  assertCurrentActOnly(first, act);
  const map = await send({ cmd: 'get_map' });
  assert.equal(map.type, 'map', map.message);
  assert.equal(map.context.act_id, act);
  assertCurrentActOnly(map, act);
  assert.equal(Object.hasOwn(first, 'opening_dialogue'), false);
  const { run_start: receipt, ...frame } = first;
  const poll = await send({ cmd: 'get_state' });
  assert.equal(poll.opening_dialogue, undefined);
  assert.deepEqual(poll, frame);
  return { frame, map };
}

function deck(frame) {
  return frame.autospire.cards.filter(card => card.zone === 'deck').map(card => card.kind);
}

function startingRoute(frame, map) {
  const legal = frame.autospire.legal_actions.filter(route => route.command.action === 'select_map_node');
  assert.equal(legal.length, 1);
  assert.deepEqual(legal[0].command.args, { col: map.start.col, row: map.start.row });
  return legal[0].command;
}

async function sampleAttackPotion(send, first, { useOpeningRoute = false } = {}) {
  const prepared = await send({ cmd: 'set_player', potions: ['ATTACK_POTION'] });
  assert.equal(prepared.type, 'decision', prepared.message);
  // Both profile conditions sample the same ordinary encounter. The empty
  // profile must reach that encounter through its original first map node.
  const combat = await send(useOpeningRoute ? startingRoute(prepared, first.map)
    : { cmd: 'enter_room', type: 'combat', encounter: 'NIBBITS_WEAK' });
  assert.equal(combat.type, 'decision', combat.message);
  assert.equal(combat.decision, 'combat_play');
  assert.deepEqual(combat.autospire.enemies.map(enemy => enemy.kind), ['MONSTER.NIBBIT']);
  const potion = combat.autospire.potions.find(row => row.kind === 'POTION.ATTACK_POTION');
  const use = combat.autospire.legal_actions.find(row => row.command.action === 'use_potion' &&
    row.parameters.some(parameter => parameter.role === 'source' && parameter.ref === potion?.ref));
  assert.ok(use, 'Expected a real potion-use route');
  const choice = await send(use.command);
  assert.equal(choice.type, 'decision', choice.message);
  assert.equal(choice.decision, 'card_select');
  assert.equal(choice.autospire.prompt.source, 'POTION.ATTACK_POTION');
  const kinds = choice.autospire.prompt.candidates.map(({ ref }) => choice.autospire.cards.find(card => card.ref === ref)?.kind);
  assert.equal(kinds.length, 3);
  return { kinds, choice };
}

async function requireRejection(send, input, reason) {
  const response = await send(input);
  assert.equal(response.type, 'error', response.message);
  assert.equal(response.error_kind, 'rejection', response.message);
  if (reason) assert.match(response.message, reason);
}

async function finishFirstBattleInDefeat(send) {
  const opened = await send({ cmd: 'action', action: 'skip_select', args: {} });
  assert.equal(opened.decision, 'combat_play', opened.message);
  const weakened = await send({ cmd: 'set_player', hp: 1 });
  assert.equal(weakened.player.hp, 1, weakened.message);
  let frame = weakened;
  for (let turn = 0; turn < 3 && frame.decision === 'combat_play'; turn++) {
    const end = frame.autospire.legal_actions.find(row => row.command.action === 'end_turn');
    assert.ok(end, 'Expected a legal native end turn');
    frame = await send(end.command);
    assert.equal(frame.type, 'decision', frame.message);
  }
  assert.equal(frame.decision, 'game_over');
  assert.equal(frame.victory, false);
  return frame;
}

test('isolated native profile opens the tutorial map and its actual restricted attack pool', { skip, timeout: 20000 }, async t => {
  await withCli(t, {}, async send => {
    await requireRejection(send, { ...nativeStart, character: 'Silent' }, /silent|unlock/i);
    const first = await opening(send, { act: overgrowth });
    const { frame, map } = first;
    assert.equal(frame.context.floor, 0);
    assert.equal(frame.autospire.event_page, undefined);
    assert.equal(Object.hasOwn(frame.autospire, 'compendium_access'), false);
    const { hp, max_hp, gold, max_potion_count } = frame.player;
    assert.deepEqual([hp, max_hp, gold, max_potion_count], [80, 80, 99, 3]);
    assert.deepEqual(frame.autospire.relics.map(row => row.kind), ['RELIC.BURNING_BLOOD']);
    assert.deepEqual(deck(frame), [...Array(5).fill('CARD.STRIKE_IRONCLAD'), ...Array(4).fill('CARD.DEFEND_IRONCLAD'), 'CARD.BASH']);
    assert.equal(map.start.type, 'Monster');
    assert.equal(map.start.ancient_icon_id, undefined);
    assert.equal(map.boss.id, 'VANTOM_BOSS');
    await requireRejection(send, nativeStart, /already|active|reuse/i);
    assert.deepEqual(await send({ cmd: 'get_state' }), frame);

    const { kinds, choice } = await sampleAttackPotion(send, first, { useOpeningRoute: true });
    // Fixed original CardFactory.FilterForCombat/TakeRandom on CombatCardGeneration
    // independently yields these candidates for this seed with no revealed epochs.
    assert.deepEqual(kinds, ['CARD.WHIRLWIND', 'CARD.DISMANTLE', 'CARD.FIEND_FIRE']);
    assertCurrentActOnly(choice, overgrowth);

    // Use the same first battle to reach a real terminal, then prove the locked
    // character preflight preserves both the decision and the reuse slot.
    const terminal = await finishFirstBattleInDefeat(send);
    const { execution_progress: progress, ...terminalDecision } = terminal;
    await requireRejection(send, { ...nativeStart, character: 'Silent', reuse_process: true }, /silent|unlock/i);
    assert.deepEqual(await send({ cmd: 'get_state' }), terminalDecision);
    const reused = await opening(send, { input: { reuse_process: true, rng_mode: 'exact' }, act: overgrowth });
    assert.deepEqual(deck(reused.frame), deck(frame));
    assert.equal(reused.map.start.type, 'Monster');
    assert.equal(reused.map.boss.id, map.boss.id);
  });
});

test('revealed but undiscovered Underdocks overrides the same seed and actual A4 applies', { skip, timeout: 20000 }, async t => {
  const profile = saveProfile(t, {
    epochs: revealed('UNDERDOCKS_EPOCH', 'NEOW_EPOCH', 'IRONCLAD4_EPOCH'),
    character_stats: [{ id: 'CHARACTER.IRONCLAD', total_losses: 1, max_ascension: 4, preferred_ascension: 2 }],
  });
  await withCli(t, { profile }, async send => {
    const first = await opening(send, { input: { ascension: 99 }, act: discoveredDocks, ascension: 4, phase: 'event_choice' });
    assert.equal(first.frame.autospire.event_page.event_id, 'EVENT.NEOW');
    const { hp, max_hp, max_potion_count } = first.frame.player;
    assert.deepEqual([hp, max_hp, max_potion_count], [64, 80, 2]);
    assert.equal(first.map.boss.id, 'WATERFALL_GIANT_BOSS');
  });
});

test('discovered Underdocks returns to the original RNG candidates and reveals the real unlocked attack pool', { skip, timeout: 25000 }, async t => {
  const profile = saveProfile(t, {
    epochs: revealed('UNDERDOCKS_EPOCH', 'IRONCLAD2_EPOCH', 'IRONCLAD4_EPOCH', 'IRONCLAD5_EPOCH', 'IRONCLAD7_EPOCH'),
    discovered_acts: [discoveredDocks],
    character_stats: [{ id: 'CHARACTER.IRONCLAD', total_losses: 1, max_ascension: 4, preferred_ascension: 4 }],
  });
  await withCli(t, { profile }, async send => {
    // Original act_selection chooses the first of the two eligible acts for this seed.
    const first = await opening(send, { act: overgrowth, ascension: 4 });
    const { hp, max_hp, max_potion_count } = first.frame.player;
    assert.deepEqual([hp, max_hp, max_potion_count], [80, 80, 2]);
    const { kinds, choice } = await sampleAttackPotion(send, first);
    assert.deepEqual(kinds, ['CARD.POMMEL_STRIKE', 'CARD.TEAR_ASUNDER', 'CARD.FIGHT_ME']);
    assertCurrentActOnly(choice, overgrowth);
  });
  await withCli(t, { profile }, async send => {
    // Original act_selection chooses the second for this seed.
    await opening(send, { input: { seed: 'PROFILESTART0002' }, seed: 'PR0F1LESTART0002', act: discoveredDocks, ascension: 4 });
  });
});

for (const afterNeow of [false, true]) {
  test(`exact RNG survives the ${afterNeow ? 'map' : 'initial Neow'} save boundary`, { skip, timeout: 20000 }, async t => {
    const directory = mkdtempSync(join(tmpdir(), 'autospire-rng-save-'));
    t.after(() => rmSync(directory, { recursive: true, force: true }));
    const before = join(directory, 'before.save');
    const after = join(directory, 'after.save');
    const seed = 'death-wait';
    const phase = afterNeow ? 'map_select' : 'event_choice';
    let fixedAction;
    let expected;
    await withCli(t, {}, async send => {
      await requireRejection(send, {
        cmd: 'autospire_grpo_start', seed, rng_mode: 'distribution_equivalent',
      }, /Unsupported RNG mode/);
      await requireRejection(send, { cmd: 'start_run', seed, rng_mode: 'distribution_equivalent' }, /Unsupported RNG mode/);
      const initial = await send({ cmd: 'start_run', seed });
      assert.equal(initial.decision, 'event_choice', initial.message);
      fixedAction = initial.autospire.legal_actions[0].command;
      let atBoundary = initial;
      if (afterNeow) atBoundary = await send(fixedAction);
      assert.equal(atBoundary.decision, phase, atBoundary.message);
      assert.equal((await send({ cmd: 'write_continue_save', path: before })).success, true);
      expected = atBoundary.autospire.legal_actions.map(action => action.command);
    });
    await withCli(t, {}, async send => {
      await requireRejection(send, { cmd: 'load_save', path: before, rng_mode: 'distribution_equivalent' }, /Unsupported RNG mode/);
      await requireRejection(send, { cmd: 'load_save', path: before, rng_mode: null }, /must be a string/);
      const restored = await send({ cmd: 'load_save', path: before, ...(afterNeow ? { rng_mode: 'exact' } : {}) });
      assert.equal(restored.decision, phase, restored.message);
      assert.deepEqual(restored.run_start, {
        seed, character: 'CHARACTER.IRONCLAD', ascension: 0, ...exactRng,
      });
      const { run_start: receipt, ...state } = restored;
      assert.equal(state.autospire.run_start, undefined);
      assert.deepEqual(await send({ cmd: 'get_state' }), state);
      assert.deepEqual(restored.autospire.legal_actions.map(action => action.command), expected);
      assert.equal((await send({ cmd: 'write_continue_save', path: after })).success, true);
      assert.deepEqual(readSaveRng(after), readSaveRng(before));
      if (!afterNeow) assert.equal((await send(fixedAction)).decision, 'map_select');
    });
  });
}

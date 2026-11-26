// node tests/schema/training-observation-native.mjs <fork> <dotnet>
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { createInterface } from 'node:readline';

const [forkPath, dotnet] = process.argv.slice(2);
assert.ok(forkPath && dotnet, 'Expected the fork directory and .NET runtime path');
const fork = resolve(forkPath);
const assembly = join(fork, 'src/Sts2Headless/bin/Release/net9.0/Sts2Headless.dll');
const start = { cmd: 'start_run', character: 'Ironclad', seed: 'ADVANCE-PROBE' };

async function withCli(check) {
  const cli = spawn(resolve(dotnet), [assembly], { cwd: fork,
    env: { ...process.env, STS2_LIB: join(fork, 'lib'), AUTOSPIRE_PROGRESS_FILE: '' },
    stdio: ['pipe', 'pipe', 'ignore'] });
  const closed = once(cli, 'close');
  const lines = createInterface({ input: cli.stdout, crlfDelay: Infinity });
  const messages = lines[Symbol.asyncIterator]();
  async function read() {
    const reply = await messages.next();
    assert.ok(!reply.done, 'The CLI closed before replying');
    return JSON.parse(reply.value);
  }
  async function send(command) {
    cli.stdin.write(JSON.stringify(command) + '\n');
    return read();
  }
  try {
    const ready = await read();
    assert.equal(ready.type, 'ready');
    assert.equal(ready.automatic_advance_version, 2);
    assert.equal(Object.hasOwn(ready, 'training_observation_version'), false);
    return await check(send);
  } finally {
    lines.close();
    cli.kill();
    await closed;
  }
}

function assertStructuredPublication(frame) {
  assert.equal(frame.autospire?.schema, 'autospire-observation-v5');
  assert.equal(typeof frame.decision, 'string');
  assert.ok(frame.context && frame.player);
  assert.equal(frame.autospire.state, undefined);
  assert.ok(Array.isArray(frame.autospire.legal_actions));
  for (const row of frame.autospire.legal_actions) assert.deepEqual(Object.keys(row).sort(), ['command', 'parameters']);
  for (const field of ['map_history', 'terminal_badges', 'compendium_access', 'crystal_appearance']) {
    assert.equal(Object.hasOwn(frame.autospire, field), false, field);
  }
  assert.equal(Object.hasOwn(frame, 'opening_dialogue'), false);
}

async function playOpeningAndDefeat(send, checkpointPath) {
  const opening = await send(start);
  assertStructuredPublication(opening);
  const silkenTress = opening.autospire.choices.find(row =>
    row.kind === 'NEOW.pages.INITIAL.options.SILKEN_TRESS');
  assert.ok(silkenTress);
  const map = await send({ cmd: 'action', action: 'choose_option', args: { option_index: silkenTress.index } });
  assert.equal(map.decision, 'map_select');
  assertStructuredPublication(map);
  assert.equal((await send({ cmd: 'get_state' })).autospire.revision, map.autospire.revision);
  if (checkpointPath) {
    const saved = await send({ cmd: 'write_continue_save', path: checkpointPath });
    assert.equal(saved.type, 'save_result', JSON.stringify(saved));
  }

  const weakened = await send({ cmd: 'set_player', hp: 1, relics: [], potions: [],
    deck: Array(5).fill('DEFEND_IRONCLAD') });
  const travel = weakened.autospire.legal_actions.find(row => row.command.action === 'select_map_node');
  assert.ok(travel);
  const combat = await send(travel.command);
  assert.equal(combat.decision, 'combat_play');
  assert.deepEqual(combat.execution_progress, { floors_by_act: [1, 0, 0], bosses_by_act: [0, 0, 0] });
  const explicit = await send({ cmd: 'get_map' });
  assert.equal(explicit.type, 'map');
  assert.deepEqual(explicit.current_coord, travel.command.args);
  assert.equal(Object.hasOwn(explicit, 'map_history'), false);

  const ending = await send({ cmd: 'action', action: 'end_turn' });
  assertStructuredPublication(ending);
  const terminal = ending;
  assert.equal(terminal.decision, 'game_over');
  assert.equal(terminal.victory, false);
  assert.equal(terminal.outcome_source, 'player_death_completed');
  assert.equal(terminal.player.hp, 0);
  assert.equal(combat.context.act, 1);
  assert.equal(combat.context.floor, map.context.floor + 1);
}

const temporary = await mkdtemp(join(tmpdir(), 'autospire-training-observation-'));
const checkpointPath = join(temporary, 'continue.save');
try {
  await withCli(send => playOpeningAndDefeat(send, checkpointPath));
  await withCli(async send => {
    const loaded = await send({ cmd: 'load_save', path: checkpointPath });
    assert.equal(loaded.decision, 'map_select');
    assertStructuredPublication(loaded);
    const map = await send({ cmd: 'get_map' });
    assert.equal(map.type, 'map');
    assert.equal(Object.hasOwn(map, 'map_history'), false);
  });
  console.log('structured observation, map progress, native defeat and continue save passed');
} finally {
  await rm(temporary, { recursive: true, force: true });
}
